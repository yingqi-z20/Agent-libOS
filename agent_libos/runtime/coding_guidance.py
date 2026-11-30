"""Materialize scoped repository guidance as ordinary, labeled coding-process input."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import PurePosixPath
from typing import Any

from agent_libos.capability.lease import reusable_capabilities_only
from agent_libos.config.defaults import is_coding_image
from agent_libos.models import AgentProcess, DataFlowContext, DataFlowOutcome, DataSink, ObjectMetadata, ObjectType, Provenance
from agent_libos.models.exceptions import CapabilityDenied, NotFound, ResourceLimitExceeded, ValidationError
from agent_libos.substrate import HierarchicalPathLock
from agent_libos.tools.coding_workspace import FileExceedsReadLimit, Source, SourceError, read_source


@dataclass
class _GuidanceIndex:
    pid: str
    view_id: str | None = None
    roots: tuple[str, ...] = ()
    checked: set[str] = field(default_factory=set)
    used: int = 0


class CodingGuidance:
    def __init__(self, host: Any) -> None:
        self.files = host.filesystem
        self.process = host.process
        self.memory = host.memory
        self.objects = host.uow.objects
        self.flow = host.data_flow
        self.capability = host.capability
        self.resources = host.resources
        self.manifests = host.authority_manifests
        self.profiles = host.llms
        self.config = host.config
        self._index_for_pid = lru_cache(maxsize=self.config.tools.directory_entry_limit)(_GuidanceIndex)
        self._process_locks = HierarchicalPathLock()

    def root(self, pid: str) -> bool:
        return self._load(pid, ".")

    def target(self, pid: str, path: str, *, cwd: str, directory: bool = False) -> bool:
        proc = self.process.get(pid)
        if not is_coding_image(proc.image_id, self.config.runtime.coding_image_id):
            return False
        _, relative = self.files.resolve_path(path, cwd=cwd)
        target = PurePosixPath(relative)
        parent = target if directory else target.parent
        changed = False
        for scope in (*reversed(parent.parents), parent):
            loaded = self._load(pid, str(scope))
            if scope != PurePosixPath(".") and loaded:
                changed = True
        return changed

    def before_tool(self, pid: str, name: str, path: str) -> None:
        reads = {"read_file_lines", "read_text_file", "read_directory"}
        writes = {"edit_text_file", "write_text_file", "write_directory"}
        if name not in reads | writes:
            return
        cwd = self.process.working_directory(pid)
        if self.target(pid, path, cwd=cwd, directory=name in {"read_directory", "write_directory"}) and name in writes:
            raise ValidationError("New scoped AGENTS.md is in your context. Review it before retrying the edit.")

    def _view_index(self, proc: AgentProcess) -> _GuidanceIndex:
        """Index appended roots once and rebuild after replacing or rewinding a view."""
        index = self._index_for_pid(proc.pid)
        view = proc.memory_view
        view_id = view.view_id if view else None
        roots = tuple(handle.oid for handle in view.roots) if view else ()
        if index.view_id != view_id or roots[:len(index.roots)] != index.roots:
            index.view_id = view_id
            index.roots = ()
            index.used = 0
            index.checked.clear()
        for oid in roots[len(index.roots):]:
            obj = self.objects.get_object(oid)
            if (obj and obj.provenance.created_from_action == "coding.project_guidance"
                    and isinstance(obj.payload, dict) and isinstance(obj.payload.get("path"), str)):
                index.checked.add(obj.payload["path"])
                index.used += len(obj.payload.get("content", ""))
        index.roots = roots
        return index

    def _load(self, pid: str, directory: str) -> bool:
        # Only a single process's readers compete to publish the same new guidance.
        with self._process_locks.hold(pid), self.flow.activate(self.flow.current_context()):
            try:
                return self._load_in_view(pid, directory)
            except (CapabilityDenied, ResourceLimitExceeded, ValidationError, NotFound):
                # Optional input may be unavailable under current policy or budget.
                # Mandatory checks on the requested file and model call still run.
                return False

    def _load_in_view(self, pid: str, directory: str) -> bool:
        proc = self.process.get(pid)
        index = self._view_index(proc)
        requested = str(PurePosixPath(directory) / "AGENTS.md")
        budget = self.config.skills.max_prompt_instruction_chars - index.used
        if requested in index.checked or budget <= 0 or len(index.checked) >= self.config.tools.directory_entry_limit:
            return False
        _, path = self.files.resolve_path(requested, cwd=".")
        if path in index.checked:
            return False
        policy = self.capability.permission_policy(pid, self.files.resource_for(path), "read")
        if policy != self.capability.ALWAYS_ALLOW:
            return False
        profile = proc.llm_profile_id or self.config.llm.default_profile_id
        sink = DataSink(f"llm:{profile}", self.profiles.profile_identity_sha256(profile))
        prospective = DataFlowContext.aggregate((self.flow.current_context(), self.flow.file_context(path)))
        if not self._can_materialize(pid, sink, prospective):
            return False

        max_bytes = self.config.tools.filesystem_read_hard_limit_bytes
        remaining = self.resources.remaining_cumulative(pid, "max_external_read_bytes", "external_read_bytes")
        if remaining is not None:
            max_bytes = min(max_bytes, int(remaining))
        if max_bytes <= 0:
            return False
        try:
            with reusable_capabilities_only():
                source = read_source(self.files, pid, path, ".", max_bytes, require_complete=True)
        except FileExceedsReadLimit:
            return False  # A different budget or file size may allow a complete snapshot.
        except (NotFound, SourceError):
            index.checked.add(path)
            return False
        flow = self.flow.current_context()
        if not self._can_materialize(pid, sink, flow):
            return False
        self._publish(pid, directory, source, flow, budget)
        return True

    def _can_materialize(self, pid: str, sink: DataSink, flow: DataFlowContext) -> bool:
        if self.flow.classify_egress_snapshot(sink=sink, context=flow) == DataFlowOutcome.DENY:
            return False
        self.manifests.assert_data_flow_labels(pid, flow.labels)
        return True

    def _publish(self, pid: str, directory: str, source: Source, flow: DataFlowContext, budget: int) -> None:
        parents, refs = self.flow.provenance_sources(flow)
        content = source.text[:budget]
        with self.memory.lifetime_scope(
            actor=pid, owner_kind="process", owner_id=pid, reason="coding.project_guidance"
        ) as scope:
            handle = scope.create_object(
                pid=pid, object_type=ObjectType.MESSAGE, immutable=True,
                metadata=self.process.flow_metadata((), source_context=flow, base=ObjectMetadata(title="Project guidance")),
                payload={"role": "project_guidance", "scope": directory, "path": source.path,
                         "sha256": source.sha256, "content": content, "truncated": len(content) < len(source.text)},
                provenance=Provenance(created_from_action="coding.project_guidance",
                                      parent_oids=list(parents), source_refs=[*refs, f"workspace:{source.path}@{source.sha256}"]),
            )
            self.process.add_handle_to_process_view(pid, handle)
            scope.commit()

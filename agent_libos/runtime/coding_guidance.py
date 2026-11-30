"""Materialize scoped repository guidance as ordinary, labeled coding-process input."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import PurePosixPath
from typing import Any

from agent_libos.capability.lease import reusable_capabilities_only
from agent_libos.llm.interactive import workspace_coding_process
from agent_libos.models import AgentProcess, DataFlowContext, DataFlowOutcome, DataSink, ObjectHandle, ObjectMetadata, ObjectType, Provenance
from agent_libos.models.exceptions import CapabilityDenied, NotFound, ResourceLimitExceeded, ValidationError
from agent_libos.substrate import FilesystemPathRejected, HierarchicalPathLock
from agent_libos.tools.coding_workspace import FileExceedsReadLimit, Source, SourceError, read_source


class ReviewNewProjectGuidanceBeforeWriting(ValidationError):
    """Value-free error type visible in the model-facing failure envelope."""


@dataclass(frozen=True)
class _Published:
    oid: str
    digest: str
    binding: str | None
    length: int


@dataclass(frozen=True)
class _Probe:
    binding: str
    # An insufficient budget is worth retrying when a larger read becomes possible.
    max_bytes: int | None = None

    def applies(self, binding: str, max_bytes: int) -> bool:
        return self.binding == binding and (self.max_bytes is None or max_bytes <= self.max_bytes)


@dataclass
class _GuidanceIndex:
    pid: str
    view_id: str | None = None
    roots: tuple[str, ...] = ()
    checked: dict[str, _Probe] = field(default_factory=dict)
    published: dict[str, _Published] = field(default_factory=dict)
    last_input: str | None = None
    scoped_revision: object = field(default_factory=object)


class CodingGuidance:
    def __init__(self, host: Any) -> None:
        self.files = host.filesystem
        self.process = host.process
        self.records = host.uow.processes
        self.evidence = host.uow.evidence
        self.transaction = host.uow.transaction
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

    def scoped_revision(self, pid: str) -> object | None:
        return self._index_for_pid(pid).scoped_revision

    def root(self, pid: str) -> bool:
        with self._process_locks.hold(pid):
            proc = self.process.get(pid)
            if not workspace_coding_process(proc, self.config.runtime.coding_image_id):
                return False
            index = self._view_index(proc)
            # The Human boundary commits this receipt with delivery, including
            # for a named CLI human. Acknowledging the same input does not refresh it.
            received = self.evidence.list_audit(limit=1, action="human.message", target=f"process:{pid}")
            last_input = received[0].record_id if received else ""
            directories = ["."]
            if last_input != index.last_input:
                previous = dict.fromkeys((*index.published, *index.checked))
                directories.extend(str(PurePosixPath(path).parent) for path in previous if "/" in path)
                index.checked.clear()
                index.last_input = last_input
            changed = False
            for directory in directories:
                if self._load(proc, index, directory):
                    changed = True
            return changed

    def target(self, pid: str, path: str, *, cwd: str, directory: bool = False) -> bool:
        with self._process_locks.hold(pid):
            proc = self.process.get(pid)
            if not workspace_coding_process(proc, self.config.runtime.coding_image_id):
                return False
            _, relative = self.files.resolve_path(path, cwd=cwd)
            target = PurePosixPath(relative)
            parent = target if directory else target.parent
            index = self._view_index(proc)
            changed = False
            for scope in (*reversed(parent.parents), parent):
                if self._load(proc, index, str(scope)) and scope != PurePosixPath("."):
                    changed = True
        return changed

    def _review_write(self, pid: str, path: str, operation: str) -> None:
        if self.target(pid, path, cwd=".", directory=operation == "write_directory"):
            raise ReviewNewProjectGuidanceBeforeWriting("Review the new scoped AGENTS.md before retrying the write.")

    @contextmanager
    def around_tool(self, pid: str, name: str, path: str) -> Iterator[None]:
        if name in {"edit_text_file", "write_text_file", "write_directory"}:
            with self.files.review_authorized_writes(self._review_write):
                yield
        else:
            yield
            if name in {"read_file_lines", "read_text_file", "read_directory"}:
                self.target(pid, path, cwd=self.process.working_directory(pid), directory=name == "read_directory")

    def _view_index(self, proc: AgentProcess) -> _GuidanceIndex:
        """Index appended roots once and rebuild after replacing or rewinding a view."""
        index = self._index_for_pid(proc.pid)
        view = proc.memory_view
        view_id = view.view_id if view else None
        roots = tuple(handle.oid for handle in view.roots) if view else ()
        if index.view_id != view_id or roots[:len(index.roots)] != index.roots:
            index.view_id = view_id
            index.roots = ()
            index.checked.clear()
            index.published.clear()
            index.last_input = None
        for oid in roots[len(index.roots):]:
            obj = self.objects.get_object(oid)
            if (obj and obj.provenance.created_from_action == "coding.project_guidance"
                    and isinstance(obj.payload, dict) and isinstance(obj.payload.get("path"), str)):
                payload = obj.payload
                index.published[payload["path"]] = _Published(
                    oid, payload.get("sha256", ""), payload.get("binding_version"), len(payload.get("content", ""))
                )
        index.roots = roots
        return index

    def _load(self, proc: AgentProcess, index: _GuidanceIndex, directory: str) -> bool:
        with self.flow.activate(self.flow.current_context()):
            try:
                requested = str(PurePosixPath(directory) / "AGENTS.md")
                _, path = self.files.resolve_path(requested, cwd=".")
                return self._observe(proc, index, directory, path)
            except (CapabilityDenied, ResourceLimitExceeded, ValidationError, NotFound):
                # Optional input may be unavailable under current policy or budget.
                # Mandatory checks on the requested file and model call still run.
                return False

    def _observe(self, proc: AgentProcess, index: _GuidanceIndex, directory: str, path: str) -> bool:
        pid = proc.pid
        previous = index.published.get(path)
        if path not in index.checked and previous is None and len(index.checked) >= self.config.tools.directory_entry_limit:
            return False
        policy = self.capability.permission_policy(pid, self.files.resource_for(path), "read")
        if policy != self.capability.ALWAYS_ALLOW:
            index.checked.pop(path, None)
            return self._remove(index, path)
        profile = proc.llm_profile_id or self.config.llm.default_profile_id
        sink = DataSink(f"llm:{profile}", self.profiles.profile_identity_sha256(profile))
        context, binding = self.flow.file_snapshot(path)
        prospective = DataFlowContext.aggregate((self.flow.current_context(), context))
        if not self._can_materialize(pid, sink, prospective):
            index.checked.pop(path, None)
            return self._remove(index, path)
        return self._read_and_update(index, directory, path, binding, sink)

    def _read_and_update(
        self, index: _GuidanceIndex, directory: str, path: str, binding: str, sink: DataSink,
    ) -> bool:
        pid = index.pid
        max_bytes = self.config.tools.filesystem_read_hard_limit_bytes
        remaining = self.resources.remaining_cumulative(pid, "max_external_read_bytes", "external_read_bytes")
        if remaining is not None:
            max_bytes = min(max_bytes, int(remaining))
        probe = index.checked.get(path)
        if probe is not None and probe.applies(binding, max_bytes):
            return False
        budget = self.config.skills.max_prompt_instruction_chars - sum(
            item.length for key, item in index.published.items() if key != path
        )
        if max_bytes <= 0 or budget <= 0:
            return self._remove(index, path)
        try:
            with reusable_capabilities_only():
                source = read_source(self.files, pid, path, ".", max_bytes, require_complete=True)
        except FileExceedsReadLimit:
            index.checked[path] = _Probe(binding, max_bytes)
            return self._remove(index, path)
        except (NotFound, SourceError, FilesystemPathRejected):
            index.checked[path] = _Probe(binding)
            return self._remove(index, path)
        flow = self.flow.current_context()
        if self.flow.file_state_version(path) != binding or not self._can_materialize(pid, sink, flow):
            return self._remove(index, path)
        previous = index.published.get(path)
        if previous and previous.digest == source.sha256 and previous.binding == binding:
            index.checked[path] = _Probe(binding)
            return False
        with self.memory.ownership_locked(), self.transaction():
            handle = self._publish(pid, directory, source, flow, budget, binding)
            if previous:
                self.records.remove_process_memory_roots(pid, [previous.oid])
                index.roots = tuple(oid for oid in index.roots if oid != previous.oid)
        self._view_index(self.process.get(pid))
        index.checked[path] = _Probe(binding)
        if directory != ".":
            index.scoped_revision = handle.oid
        return True

    def _remove(self, index: _GuidanceIndex, path: str) -> bool:
        old = index.published.get(path)
        if old is None:
            return False
        self.records.remove_process_memory_roots(index.pid, [old.oid])
        index.published.pop(path)
        index.roots = tuple(oid for oid in index.roots if oid != old.oid)
        if "/" in path:
            index.scoped_revision = object()
        return True

    def _can_materialize(self, pid: str, sink: DataSink, flow: DataFlowContext) -> bool:
        if self.flow.classify_egress_snapshot(sink=sink, context=flow) != DataFlowOutcome.ALLOW:
            return False
        try:
            self.manifests.assert_data_flow_labels(pid, flow.labels)
        except CapabilityDenied:
            return False
        return True

    def _publish(
        self, pid: str, directory: str, source: Source, flow: DataFlowContext, budget: int, binding: str,
    ) -> ObjectHandle:
        parents, refs = self.flow.provenance_sources(flow)
        content = source.text[:budget]
        with self.memory.lifetime_scope(
            actor=pid, owner_kind="process", owner_id=pid, reason="coding.project_guidance"
        ) as scope:
            handle = scope.create_object(
                pid=pid, object_type=ObjectType.MESSAGE, immutable=True,
                metadata=self.process.flow_metadata((), source_context=flow, base=ObjectMetadata(title="Project guidance")),
                payload={"role": "project_guidance", "scope": directory, "path": source.path,
                         "sha256": source.sha256, "binding_version": binding,
                         "content": content, "truncated": len(content) < len(source.text)},
                provenance=Provenance(created_from_action="coding.project_guidance",
                                      parent_oids=list(parents), source_refs=[*refs, f"workspace:{source.path}@{source.sha256}"]),
            )
            self.process.add_handle_to_process_view(pid, handle)
            scope.commit()
        return handle

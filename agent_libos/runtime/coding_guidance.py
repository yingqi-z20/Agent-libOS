"""Materialize scoped repository guidance as ordinary, labeled coding-process input."""

from __future__ import annotations

from pathlib import PurePosixPath
from threading import RLock
from typing import Any

from agent_libos.capability.lease import reusable_capabilities_only
from agent_libos.models import DataFlowOutcome, DataSink, ObjectMetadata, ObjectType, Provenance
from agent_libos.models.exceptions import CapabilityDenied, NotFound, ResourceLimitExceeded, ValidationError

from agent_libos.tools.coding_workspace import SourceError, read_source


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
        self._checked: dict[str, set[str]] = {}
        self._used: dict[str, int] = {}
        self._lock = RLock()

    def root(self, pid: str) -> bool:
        return self._load(pid, ".")

    def target(self, pid: str, path: str, *, cwd: str, directory: bool = False) -> bool:
        proc = self.process.get(pid)
        if proc.image_id != self.config.runtime.coding_image_id:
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

    def _restore_view(self, pid: str) -> set[str]:
        """Count guidance already in a resumed process's bounded context."""
        seen: set[str] = set()
        used = 0
        view = self.process.get(pid).memory_view
        for handle in view.roots if view else ():
            obj = self.objects.get_object(handle.oid)
            if (obj and obj.provenance.created_from_action == "coding.project_guidance"
                    and isinstance(obj.payload, dict) and isinstance(obj.payload.get("path"), str)):
                seen.add(obj.payload["path"])
                used += len(obj.payload.get("content", ""))
        self._checked[pid] = seen
        self._used[pid] = used
        return seen

    def _load(self, pid: str, directory: str) -> bool:
        path = str(PurePosixPath(directory) / "AGENTS.md")
        with self._lock:
            checked = self._checked[pid] if pid in self._checked else self._restore_view(pid)
            budget = self.config.skills.max_prompt_instruction_chars - self._used.get(pid, 0)
            if path in checked or budget <= 0 or len(checked) >= self.config.tools.directory_entry_limit:
                return False
            policy = self.capability.permission_policy(pid, self.files.resource_for(path), "read")
            if policy != self.capability.ALWAYS_ALLOW:
                return False
            max_bytes = self.config.tools.filesystem_read_hard_limit_bytes
            remaining = self.resources.remaining_cumulative(pid, "max_external_read_bytes", "external_read_bytes")
            if remaining is not None:
                max_bytes = min(max_bytes, int(remaining))
            if max_bytes == 0:
                return False
            with self.flow.activate(self.flow.current_context()):
                try:
                    with reusable_capabilities_only():
                        source = read_source(self.files, pid, path, ".", max_bytes)
                except (NotFound, SourceError):
                    checked.add(path)
                    return False
                except (CapabilityDenied, ResourceLimitExceeded):
                    return False
                flow = self.flow.current_context()
                profile = self.process.get(pid).llm_profile_id or self.config.llm.default_profile_id
                sink = DataSink(f"llm:{profile}", self.profiles.profile_identity_sha256(profile))
                if self.flow.classify_egress_snapshot(sink=sink, context=flow) == DataFlowOutcome.DENY:
                    return False
                self.manifests.assert_data_flow_labels(pid, flow.labels)
                parents, refs = self.flow.provenance_sources(flow)
                content = source.text[:budget]
                handle = self.memory.create_object(
                    pid=pid, object_type=ObjectType.MESSAGE, immutable=True,
                    metadata=self.process.flow_metadata((), source_context=flow, base=ObjectMetadata(title="Project guidance")),
                    payload={"role": "project_guidance", "scope": directory, "path": source.path,
                             "sha256": source.sha256, "content": content, "truncated": len(content) < len(source.text)},
                    provenance=Provenance(created_from_action="coding.project_guidance",
                                          parent_oids=list(parents), source_refs=[*refs, f"workspace:{source.path}@{source.sha256}"]),
                )
                self.process.add_handle_to_process_view(pid, handle)
            checked.add(path)
            self._used[pid] = self._used.get(pid, 0) + len(content)
            return True

"""Materialize scoped repository guidance as ordinary, labeled coding-process input."""

from __future__ import annotations

import json
import re
from bisect import bisect_right
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import PurePosixPath
from typing import Any

from agent_libos.capability.lease import reusable_capabilities_only
from agent_libos.llm.interactive import workspace_coding_process
from agent_libos.models import AgentProcess, DataFlowContext, DataFlowOutcome, DataSink, MaterializedContext, ObjectHandle, ObjectMetadata, ObjectType, Provenance
from agent_libos.models.exceptions import CapabilityDenied, NotFound, ResourceLimitExceeded, ValidationError
from agent_libos.substrate import FilesystemPathRejected, HierarchicalPathLock
from agent_libos.tools.coding_workspace import FileExceedsReadLimit, Source, SourceError, read_source
from agent_libos.utils.ids import estimate_tokens
from agent_libos.utils.object_payload import object_payload_sha256


class ReviewNewProjectGuidanceBeforeWriting(ValidationError):
    """Value-free error type visible in the model-facing failure envelope."""


class ProjectGuidanceContextTooSmall(ReviewNewProjectGuidanceBeforeWriting):
    """The Host must provide enough context for at least one character of guidance."""


_GUIDANCE_PAYLOAD_START = re.compile(r'\{\s*"binding_version"\s*:')


def _guide_key(path: str) -> str:
    # After deletion a case-insensitive provider can no longer return the
    # on-disk spelling of the previous AGENTS.md. Key the index by its scope.
    return str(PurePosixPath(path).with_name("AGENTS.md"))


def _delivered_guidance(messages: list[dict[str, Any]]) -> Iterator[tuple[str, str]]:
    # Both prompt layouts render Object payloads as key-sorted JSON. Hash
    # the whole labeled excerpt, including version and truncation, even
    # when the append-only context renders it across several lines.
    decoder = json.JSONDecoder()
    for message in messages:
        text = message.get("content")
        if message.get("role") != "user" or not isinstance(text, str):
            continue
        for match in _GUIDANCE_PAYLOAD_START.finditer(text):
            try:
                payload, _ = decoder.raw_decode(text, match.start())
                if payload.get("role") != "project_guidance" or not isinstance(payload.get("path"), str):
                    continue
                digest = object_payload_sha256(payload)
            except (ValueError, RecursionError):
                continue
            yield payload["path"], digest


@dataclass(frozen=True)
class _Published:
    oid: str
    digest: str
    binding: str | None
    length: int
    payload_sha256: str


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
    reviewed: dict[str, str] = field(default_factory=dict)
    too_large: set[str] = field(default_factory=set)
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

    def current_versions(self, pid: str, context: MaterializedContext) -> dict[str, str] | None:
        """Identify active guide excerpts already included in this authorized request."""
        with self._process_locks.hold(pid):
            proc = self.process.get(pid)
            if not workspace_coding_process(proc, self.config.runtime.coding_image_id):
                return None
            index = self._view_index(proc)
            index.too_large = {item["oid"] for item in context.object_manifest
                               if item.get("reason") == "guidance_window_too_small"}
            included = {
                item["oid"] for item in context.object_manifest
                if item.get("disposition") == "included"
                and item.get("transform") in {"verbatim", "project_guidance_excerpt"}
            }
            return {
                str(PurePosixPath(path).parent): guide.digest
                for path, guide in index.published.items() if guide.oid in included
            }

    def pending_review(self, pid: str) -> set[str]:
        with self._process_locks.hold(pid):
            index = self._index_for_pid(pid)
            return {item.oid for path, item in index.published.items()
                    if "/" in path and item.length and index.reviewed.get(path) != item.payload_sha256}

    def record_model_delivery(self, pid: str, refs: Iterable[str], messages: list[dict[str, Any]],
                              *, guide_digests: dict[str, tuple[str, str]] | None = None) -> None:
        """A materialization can omit a guide, or an append-only log can compact its excerpt."""
        with self._process_locks.hold(pid):
            index = self._view_index(self.process.get(pid))
            # The exact approved request can outlive a runtime-only Object
            # payload. Its manifest still binds the Object and the selected excerpt.
            included = set(refs).intersection(index.roots)
            included.difference_update(guide.oid for path, guide in index.published.items()
                                       if index.reviewed.get(path) == guide.payload_sha256)
            digests = guide_digests or {}
            expected = dict(pair for oid, pair in digests.items() if oid in included)
            for path, guide in index.published.items():
                if guide.oid in included and "/" in path and guide.oid not in digests:
                    # Older manifests contained only full, verbatim guide Objects.
                    expected[guide.payload_sha256] = guide.payload_sha256
            if not expected:
                return
            for delivered_path, excerpt_digest in _delivered_guidance(messages):
                digest = expected.get(excerpt_digest)
                if digest:
                    path = _guide_key(delivered_path)
                    active = index.published.get(path)
                    if active is None or active.payload_sha256 == digest:
                        index.reviewed[path] = digest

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

    def target(self, pid: str, path: str, *, cwd: str, directory: bool = False, before_write: bool = False) -> bool:
        with self._process_locks.hold(pid):
            proc = self.process.get(pid)
            if not workspace_coding_process(proc, self.config.runtime.coding_image_id):
                return False
            _, relative = self.files.resolve_path(path, cwd=cwd)
            target = PurePosixPath(relative)
            parent = target if directory else target.parent
            index = self._view_index(proc)
            changed = False
            required: set[str] = set()
            for scope in (*reversed(parent.parents), parent):
                refreshed = self._load(proc, index, str(scope))
                if scope != PurePosixPath("."):
                    changed |= refreshed
                    path_key = str(scope / "AGENTS.md")
                    guide = index.published.get(path_key)
                    if guide and guide.length and index.reviewed.get(path_key) != guide.payload_sha256:
                        required.add(guide.oid)
            if before_write and required:
                if required & index.too_large:
                    raise ProjectGuidanceContextTooSmall("Increase the context budget to review the scoped AGENTS.md.")
                raise ReviewNewProjectGuidanceBeforeWriting("Review the new scoped AGENTS.md before retrying the write.")
        return changed

    def _review_write(self, pid: str, path: str, operation: str) -> None:
        self.target(pid, path, cwd=".", directory=operation == "write_directory", before_write=True)

    @contextmanager
    def around_tool(self, pid: str, name: str, path: str) -> Iterator[None]:
        if name in {"edit_text_file", "write_text_file", "write_object_to_file", "write_directory"}:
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
            retained = set(roots)
            index.reviewed = {path: digest for path, digest in index.reviewed.items()
                              if (old := index.published.get(path)) and old.oid in retained}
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
                index.published[_guide_key(payload["path"])] = _Published(
                    oid, payload.get("sha256", ""), payload.get("binding_version"), len(payload.get("content", "")),
                    object_payload_sha256(payload),
                )
        index.roots = roots
        return index

    def _load(self, proc: AgentProcess, index: _GuidanceIndex, directory: str) -> bool:
        requested = str(PurePosixPath(directory) / "AGENTS.md")
        with self.flow.activate(self.flow.current_context()):
            try:
                _, path = self.files.resolve_path(requested, cwd=".")
            except (OSError, CapabilityDenied, ValidationError, NotFound):
                index.checked.pop(requested, None)
                return self._remove(index, requested)
            try:
                return self._observe(proc, index, directory, path)
            except (CapabilityDenied, ResourceLimitExceeded, ValidationError, NotFound):
                # An unavailable optional input cannot vouch for its old
                # instructions. The requested file and model call run normally.
                index.checked.pop(_guide_key(path), None)
                return self._remove(index, _guide_key(path))

    def _observe(self, proc: AgentProcess, index: _GuidanceIndex, directory: str, path: str) -> bool:
        pid = proc.pid
        key = _guide_key(path)
        previous = index.published.get(key)
        if key not in index.checked and previous is None and len(index.checked) >= self.config.tools.directory_entry_limit:
            return False
        policy = self.capability.permission_policy(pid, self.files.resource_for(path), "read")
        if policy != self.capability.ALWAYS_ALLOW:
            index.checked.pop(key, None)
            return self._remove(index, key)
        profile = proc.llm_profile_id or self.config.llm.default_profile_id
        sink = DataSink(f"llm:{profile}", self.profiles.profile_identity_sha256(profile))
        context, binding = self.flow.file_snapshot(path)
        prospective = DataFlowContext.aggregate((self.flow.current_context(), context))
        if not self._can_materialize(pid, sink, prospective):
            index.checked.pop(key, None)
            return self._remove(index, key)
        return self._read_and_update(index, directory, path, binding, sink)

    def _read_and_update(
        self, index: _GuidanceIndex, directory: str, path: str, binding: str, sink: DataSink,
    ) -> bool:
        pid = index.pid
        max_bytes = self.config.tools.filesystem_read_hard_limit_bytes
        remaining = self.resources.remaining_cumulative(pid, "max_external_read_bytes", "external_read_bytes")
        if remaining is not None:
            max_bytes = min(max_bytes, int(remaining))
        key = _guide_key(path)
        probe = index.checked.get(key)
        if probe is not None and probe.applies(binding, max_bytes):
            return False
        budget = self.config.skills.max_prompt_instruction_chars - sum(
            item.length for other, item in index.published.items() if other != key
        )
        if max_bytes <= 0 or budget <= 0:
            return self._remove(index, key)
        try:
            with reusable_capabilities_only():
                source = read_source(self.files, pid, path, ".", max_bytes, require_complete=True)
        except FileExceedsReadLimit:
            index.checked[key] = _Probe(binding, max_bytes)
            return self._remove(index, key)
        except (NotFound, SourceError, FilesystemPathRejected, OSError):
            # Optional observation failures retain the primitive's original
            # effect receipt. Retry on a new binding or the next human input.
            index.checked[key] = _Probe(binding)
            return self._remove(index, key)
        flow = self.flow.current_context()
        if self.flow.file_state_version(path) != binding or not self._can_materialize(pid, sink, flow):
            return self._remove(index, key)
        previous = index.published.get(key)
        if previous and previous.digest == source.sha256 and previous.binding == binding:
            index.checked[key] = _Probe(binding)
            return False
        with self.memory.ownership_locked(), self.transaction():
            handle = self._publish(pid, directory, source, flow, budget, binding)
            if previous:
                self.records.remove_process_memory_roots(pid, [previous.oid])
                index.roots = tuple(oid for oid in index.roots if oid != previous.oid)
                index.reviewed.pop(key, None)
        self._view_index(self.process.get(pid))
        index.checked[key] = _Probe(binding)
        if directory != ".":
            index.scoped_revision = handle.oid
        return True

    def _remove(self, index: _GuidanceIndex, path: str) -> bool:
        index.reviewed.pop(path, None)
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
        if directory != ".":
            # Bound each scope's share of the retained instruction quota. The
            # materializer fits this excerpt's complete Object to each actual call.
            tokens = max(1, self.resources.context_materialization_window_limit(pid) // 2)

            def prefix_tokens(length: int) -> int:
                return estimate_tokens(json.dumps(content[:length], ensure_ascii=False))

            if prefix_tokens(len(content)) > tokens:
                length = bisect_right(range(len(content) + 1), tokens, key=prefix_tokens) - 1
                content = content[:max(1, length)]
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

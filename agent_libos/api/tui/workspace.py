"""Workspace observations for the TUI. Callers must gate every returned flow."""

from __future__ import annotations

import difflib
import json
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING

from agent_libos.human.terminal import terminal_safe_text
from agent_libos.models import DataFlowContext, GitErrorCode, GitStatusKind
from agent_libos.models.exceptions import CapabilityDenied, GitError, NotFound

from agent_libos.tools.coding_workspace import SourceError, read_source

from .errors import WorkbenchInputError

if TYPE_CHECKING:
    from agent_libos import Runtime


# Quoting is JSON string quoting, so a path can contain spaces, quotes, or "#".
_WORD_BEFORE_MENTION = r"[A-Za-z0-9_@]"
_MENTION = re.compile(
    rf'(?<!{_WORD_BEFORE_MENTION})'
    r'@(?P<path>"(?:[^"\\\n]|\\.)*"|[^\s#@"`，。！？、；,;()\[\]{}]+)'
    r'(?:#(?P<lines>[^\s，。！？、；,;`"()\[\]{}]+))?'
)
_RANGE = re.compile(r"([1-9][0-9]{0,8})(?:-([1-9][0-9]{0,8}))?")
_NO_REPO = {
    GitErrorCode.NOT_REPOSITORY.value,
    GitErrorCode.GIT_UNAVAILABLE.value,
    GitErrorCode.UNSUPPORTED_GIT_VERSION.value,
}
_OMIT_DIRECTORIES = frozenset({".git", ".venv", "node_modules", "__pycache__", ".pytest_cache"})


@dataclass(frozen=True)
class LabeledText:
    text: str
    flow: DataFlowContext


@dataclass(frozen=True)
class FileMatches:
    paths: tuple[str, ...]
    truncated: bool
    flow: DataFlowContext


@dataclass(frozen=True)
class Attachment:
    path: str
    start_line: int | None
    end_line: int | None
    content: str
    sha256: str
    flow: DataFlowContext


def _relative(path: str) -> str:
    posix = PurePosixPath(path)
    windows = PureWindowsPath(path)
    if (
        not posix.parts or posix.is_absolute() or windows.anchor
        or any(part == ".." or part.casefold() == ".git" for part in windows.parts + posix.parts)
        or any(ord(char) < 32 for char in path)
    ):
        raise WorkbenchInputError("file reference must name a relative workspace file")
    return posix.as_posix()


def _selectable(path: str) -> bool:
    try:
        _relative(path)
    except WorkbenchInputError:
        return False
    return True


def accepts_mention_after(previous_character: str) -> bool:
    return not re.fullmatch(_WORD_BEFORE_MENTION, previous_character)


def mention_for_path(path: str) -> str:
    _relative(path)
    if not path.isprintable():
        return "@" + json.dumps(path, ensure_ascii=True)
    candidate = "@" + path
    match = _MENTION.fullmatch(candidate)
    if match and match["path"] == path and not path.endswith(".") and '"' not in path and "\\" not in path:
        return candidate
    return "@" + json.dumps(path, ensure_ascii=False)


def resolve_mentions(runtime: Runtime, pid: str, text: str) -> list[Attachment]:
    result: list[Attachment] = []
    seen: set[tuple[str, int | None, int | None]] = set()
    remaining = runtime.config.tools.message_body_max_chars
    for match in _MENTION.finditer(text):
        path = match["path"]
        if path.startswith('"'):
            try:
                path = json.loads(path)
            except ValueError as exc:
                raise WorkbenchInputError("invalid quoted file reference") from exc
        else:
            path = path.rstrip(".")
        path = _relative(path)
        start = end = None
        if match["lines"] is not None:
            lines = _RANGE.fullmatch(match["lines"].rstrip(".?!:"))
            if not lines:
                raise WorkbenchInputError("use #first-last with positive line numbers")
            start = int(lines[1])
            end = int(lines[2] or lines[1])
            if end < start:
                raise WorkbenchInputError("file range ends before its first line")
        key = path, start, end
        if key in seen:
            continue
        seen.add(key)
        if len(seen) > runtime.config.tools.message_read_limit:
            raise WorkbenchInputError("too many file references")
        with runtime.data_flow.activate(runtime.data_flow.current_context()):
            try:
                guidance = getattr(runtime, "coding_guidance", None)
                if guidance is not None:
                    guidance.target(pid, path, cwd=".")
                file = read_source(runtime.filesystem, pid, path, ".", runtime.config.tools.filesystem_read_hard_limit_bytes)
                content = file.text
                if start is not None and end is not None:
                    rows, _ = file.window(start, end - start + 1, require_end=True)
                    content = "".join(rows)
            except SourceError as exc:
                raise WorkbenchInputError(str(exc)) from exc
            remaining -= len(content)
            if remaining < 0:
                raise WorkbenchInputError("attachment text exceeds the message budget; select a line range")
            result.append(Attachment(
                file.path, start, end, content, file.sha256, runtime.data_flow.current_context()
            ))
    return result


def _file_listing(runtime: Runtime, pid: str, start: str = ".") -> tuple[list[str], bool]:
    """Breadth first traversal with bounded directory reads and total entry count."""
    pending = deque([start])
    files: list[str] = []
    remaining = runtime.config.tools.directory_entry_limit
    truncated = False
    while pending and remaining > 0:
        directory = pending.popleft()
        listing = runtime.filesystem.read_directory(pid, directory, cwd=".", limit=remaining)
        remaining -= max(1, len(listing.entries))
        truncated |= listing.truncated
        for entry in listing.entries:
            if entry.name.casefold() == ".git":
                continue
            if not _selectable(entry.path):
                truncated = True
                continue
            if entry.kind == "file":
                files.append(entry.path)
            elif entry.kind == "directory" and entry.name not in _OMIT_DIRECTORIES:
                pending.append(entry.path)
    return files, truncated or bool(pending)


def search_files(runtime: Runtime, pid: str, query: str) -> FileMatches:
    needle = query.casefold()
    start = "."
    if "/" in query:
        start = _relative(query.rsplit("/", 1)[0] or "/")
    with runtime.data_flow.activate(runtime.data_flow.current_context()):
        try:
            paths, partial = _file_listing(runtime, pid, start)
        except NotFound:
            paths, partial = [], False
        matches = sorted(
            (path for path in paths if needle in path.casefold()),
            key=lambda path: (not path.casefold().startswith(needle), len(path), path),
        )
        limit = runtime.config.gui.snapshot_collection_max_items
        return FileMatches(
            tuple(matches[:limit]), partial or len(matches) > limit, runtime.data_flow.current_context()
        )


@dataclass(frozen=True)
class _File:
    mode: str
    data: bytes | None
    incomplete: bool = False


@dataclass
class Snapshot:
    files: dict[str, _File | None] = field(default_factory=dict)
    clean_before: dict[str, _File | None] = field(default_factory=dict)
    clean_after: set[str] = field(default_factory=set)
    normalized_crlf: set[str] = field(default_factory=set)
    git: bool = False
    head: str | None = None
    repository_id: str | None = None
    token: str | None = None
    stable: bool = True
    partial: bool = False
    patch_limit: int = 0
    flow: DataFlowContext = field(default_factory=DataFlowContext)

    def comparable_to(self, previous: Snapshot) -> bool:
        if not self.stable or not previous.stable or self.git != previous.git:
            return False
        return not self.git or self.repository_id == previous.repository_id


def _working_file(runtime: Runtime, pid: str, path: str, mode: str, limit: int) -> _File | None:
    if mode == "000000":
        return None
    if limit <= 0 or mode in {"120000", "160000"}:
        return _File(mode, None, True)
    try:
        item = runtime.filesystem.read_bytes(pid, _relative(path), cwd=".", max_bytes=limit)
    except NotFound:
        return None
    return _File(mode, item.content, item.truncated)


def _git_files(runtime: Runtime, pid: str, snap: Snapshot) -> dict[str, str]:
    status = runtime.git.status(pid)
    snap.git = True
    snap.head = status.head_oid
    snap.token = status.state.token
    snap.repository_id = status.repository_id
    snap.partial |= status.truncated
    paths: dict[str, str] = {}
    for entry in status.entries:
        if entry.path.lossy or not _selectable(entry.path.display):
            snap.partial = True
            continue
        paths[entry.path.display] = entry.worktree_mode or "100644"
        if entry.original_path:
            if entry.original_path.lossy or not _selectable(entry.original_path.display):
                snap.partial = True
            else:
                paths.setdefault(entry.original_path.display, "000000")
    return paths


def _capture_paths(runtime: Runtime, pid: str, snap: Snapshot, baseline: Snapshot | None) -> dict[str, str]:
    if baseline is None or baseline.git:
        try:
            paths = _git_files(runtime, pid, snap)
            if snap.head or baseline is not None:
                return paths
            # An unborn repository has no immutable tree. Take bounded file
            # snapshots at both ends even if the turn creates a first commit.
            snap.git = False
        except GitError as exc:
            if exc.code not in _NO_REPO:
                raise
    paths, snap.partial = _file_listing(runtime, pid)
    return dict.fromkeys(paths, "100644")


def _comparison_paths(runtime: Runtime, pid: str, before: Snapshot, after: Snapshot) -> set[str]:
    candidates = set(before.files) | set(after.files)
    if after.head == before.head:
        return candidates
    if not after.head or not before.head:
        after.partial = True
        return candidates
    # A commit can leave both boundaries clean. Include every path that
    # changed between the two pinned commits, independent of patch text size.
    change = runtime.git.diff(pid, scope="range", base=before.head, head=after.head, max_bytes=1)
    for path in change.changed_paths:
        if path.lossy or not _selectable(path.display):
            after.partial = True
        else:
            candidates.add(path.display)
    return candidates


def _capture_preimages(
    runtime: Runtime, pid: str, before: Snapshot, after: Snapshot, remaining: int, per_file: int,
) -> None:
    candidates = _comparison_paths(runtime, pid, before, after)
    limit = runtime.config.gui.snapshot_collection_max_items
    selected = sorted(candidates)[:limit]
    for source, destination in ((before, after.clean_before), (after, after.files)):
        missing = [path for path in selected if path not in source.files]
        if not missing or source.partial or not source.head:
            continue
        entries = runtime.git.read_commit_files(
            pid, source.head, missing, max_bytes=per_file, total_bytes=remaining,
        )
        for path in missing:
            entry = entries.get(path)
            destination[path] = None if entry is None else _File(entry.mode, entry.content, entry.content is None)
            if entry and entry.content:
                remaining -= len(entry.content)
        if source is after:
            after.clean_after.update(missing)
    after.partial |= len(candidates) > limit


def capture_snapshot(runtime: Runtime, pid: str, *, baseline: Snapshot | None = None) -> Snapshot:
    """Capture dirty bytes only in Git. Resolve clean preimages from pinned commits."""
    snap = Snapshot(patch_limit=runtime.config.git.patch_max_bytes)
    per_file = min(runtime.config.tools.filesystem_read_max_bytes, runtime.config.git.output_hard_limit_bytes)
    remaining = snap.patch_limit
    limit = runtime.config.gui.snapshot_collection_max_items
    with runtime.data_flow.activate(runtime.data_flow.current_context()):
        paths = _capture_paths(runtime, pid, snap, baseline)
        snap.partial |= len(paths) > limit
        for path in sorted(paths)[:limit]:
            try:
                item = _working_file(runtime, pid, path, paths[path], min(per_file, remaining))
            except CapabilityDenied:
                # Git listed the path, but a separate file read may be denied
                # (including a link/reparse entry). Never expose its bytes.
                item = _File(paths[path], None, True)
            snap.files[path] = item
            if item and item.data:
                remaining -= len(item.data)
        if snap.git:
            crlf = [path for path, item in snap.files.items()
                    if item and not item.incomplete and item.data and b"\r\n" in item.data]
            if crlf:
                snap.normalized_crlf = runtime.git.worktree_crlf_paths(pid, crlf)
        if baseline is not None and baseline.git and snap.git:
            _capture_preimages(runtime, pid, baseline, snap, remaining, per_file)
        if snap.git and paths:
            snap.stable = runtime.git.status(pid).state.token == snap.token
        snap.flow = runtime.data_flow.current_context()
    return snap


def _bounded_text(parts: list[str], limit: int) -> str:
    data = "".join(parts).encode("utf-8")
    if len(data) <= limit:
        return data.decode("utf-8")
    suffix = "\n[diff truncated]".encode()[:limit]
    return data[:limit - len(suffix)].decode("utf-8", errors="ignore") + suffix.decode()


def _file_lines(version: _File | None) -> list[str]:
    if not version or not version.data:
        return []
    if b"\0" in version.data:
        raise ValueError("binary file")
    return version.data.decode("utf-8").splitlines(keepends=True)


def _unified(path: str, old: _File | None, new: _File | None) -> str:
    if any(item and item.incomplete for item in (old, new)):
        return f"[binary, truncated, or unavailable] {path}\n"
    if old == new:
        return ""
    try:
        a = _file_lines(old)
        b = _file_lines(new)
    except ValueError:
        return f"[binary changed] {path}\n"
    kind = "added" if old is None else "deleted" if new is None else "modified"
    header = f"[{kind}] {path}\n"
    if old and new and old.mode != new.mode:
        header += f"mode {old.mode} -> {new.mode}\n"
    rows = difflib.unified_diff(
        a, b, fromfile=f"a/{path}" if old else "/dev/null", tofile=f"b/{path}" if new else "/dev/null"
    )
    return header + "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n" for line in rows)


def _turn_file_diff(path: str, before: Snapshot, after: Snapshot) -> str:
    if path not in before.files and path not in after.clean_before and (before.partial or before.git):
        return f"[baseline unavailable] {path}\n"
    if path not in after.files and (after.partial or after.git):
        return f"[final state unavailable] {path}\n"
    old = before.files.get(path, after.clean_before.get(path))
    new = after.files.get(path)
    # Git stores the clean side as a blob. Match its representation only
    # when the observed worktree policy normalized this file.
    if path in after.clean_before and path in after.normalized_crlf and new and new.data:
        new = _File(new.mode, new.data.replace(b"\r\n", b"\n"), new.incomplete)
    if path in after.clean_after and path in before.normalized_crlf and old and old.data:
        old = _File(old.mode, old.data.replace(b"\r\n", b"\n"), old.incomplete)
    return _unified(path, old, new)


def turn_diff(before: Snapshot | None, after: Snapshot | None) -> LabeledText:
    flow = DataFlowContext.aggregate(snap.flow for snap in (before, after) if snap is not None)
    if before is None or after is None:
        return LabeledText("[turn baseline unavailable]", flow)
    if not after.comparable_to(before):
        return LabeledText("[workspace changed during snapshot; turn diff unavailable]", flow)
    rows: list[str] = []
    if before.partial or after.partial:
        rows.append("[partial workspace snapshot]\n")
    paths = set(before.files) | set(after.files) | set(after.clean_before)
    rows.extend(_turn_file_diff(path, before, after) for path in sorted(paths))
    return LabeledText(_bounded_text(rows, after.patch_limit) or "[no changes]", flow)


def workspace_diff(runtime: Runtime, pid: str) -> LabeledText:
    with runtime.data_flow.activate(runtime.data_flow.current_context()):
        try:
            status = runtime.git.status(pid)
        except GitError as exc:
            if exc.code in _NO_REPO:
                return LabeledText(f"[Git unavailable: {exc.code}]", runtime.data_flow.current_context())
            raise
        limit = runtime.config.git.patch_max_bytes
        parts = []
        for label, scope in (("Staged", "staged"), ("Unstaged", "worktree")):
            delta = runtime.git.diff(pid, scope=scope)
            parts.append(f"{label}\n{delta.patch or '[no changes]'}\n")
            if delta.truncated:
                parts.append("[diff truncated]\n")
            if delta.state.token != status.state.token:
                parts.append("[workspace changed while reading]\n")
        parts.append("Untracked\n")
        untracked = [
            terminal_safe_text(item.path.display)
            for item in status.entries if item.kind == GitStatusKind.UNTRACKED
        ]
        parts.append("\n".join(untracked) or "[none]")
        if status.truncated:
            parts.append("\n[status truncated]")
        return LabeledText(_bounded_text(parts, limit), runtime.data_flow.current_context())

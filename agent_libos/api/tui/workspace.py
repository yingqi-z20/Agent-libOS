"""Workspace observations for the TUI. Callers must gate every returned flow."""

from __future__ import annotations

import difflib
import json
import re
from bisect import bisect_left
from collections import defaultdict, deque
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING

from markdown_it import MarkdownIt

from agent_libos.human.terminal import terminal_safe_text
from agent_libos.models import DataFlowContext, GitErrorCode, GitStatusKind
from agent_libos.models.exceptions import CapabilityDenied, GitError, NotFound

from agent_libos.tools.coding_workspace import SourceError, read_source, source_lines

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
_MARKDOWN_BLOCKS = MarkdownIt("commonmark").disable("inline")
_BLANK_LINE = re.compile(r"^[ \t\r]*$", re.MULTILINE)
_TICKS = re.compile(r"`+")
_INLINE_TOKEN = re.compile(r"\\[\\`@]|`+|@")
_TRAILING_PUNCTUATION = ".?!:"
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


def _prose_ranges(text: str) -> Iterator[tuple[int, int]]:
    """Split at blank lines and fenced blocks while retaining original character offsets."""
    boundaries = [match.span() for match in _BLANK_LINE.finditer(text)]
    if "```" in text or "~~~" in text:
        # CommonMark resolves quotation and list indentation, including a fence
        # implicitly closed by the end of its enclosing container.
        line_starts = [0, *(match.end() for match in re.finditer(r"\r\n?|\n", text)), len(text)]
        for block in _MARKDOWN_BLOCKS.parse(text):
            if block.type == "fence" and block.map:
                first, end = block.map
                boundaries.append((line_starts[first], line_starts[end]))
        boundaries.sort()
    start = 0
    for left, right in boundaries:
        if start < left:
            yield start, left
        start = max(start, right)
    yield start, len(text)


def _mention_matches(text: str, *, editing: bool = False) -> Iterator[re.Match[str]]:
    for start, end in _prose_ranges(text):
        # A code span ends at the next run of exactly as many backticks.
        ticks: dict[int, list[int]] = defaultdict(list)
        for tick in _TICKS.finditer(text, start, end):
            ticks[len(tick[0])].append(tick.start())
        while token := _INLINE_TOKEN.search(text, start, end):
            start = token.end()
            if token[0].startswith("`"):
                width = len(token[0])
                delimiters = ticks[width]
                following = bisect_left(delimiters, start)
                if following < len(delimiters):
                    start = delimiters[following] + width
                elif editing:
                    break
            elif token[0] == "@" and (match := _MENTION.match(text, token.start(), end)):
                yield match
                start = match.end()


def accepts_mention_after(prefix: str) -> bool:
    """Treat the pending keystroke like a reference, including unfinished code spans."""
    return any(match.start() == len(prefix) for match in _mention_matches(prefix + "@x", editing=True))


def mention_for_path(path: str) -> str:
    _relative(path)
    if not path.isprintable():
        return "@" + json.dumps(path, ensure_ascii=True)
    candidate = "@" + path
    match = _MENTION.fullmatch(candidate)
    if (match and match["path"] == path and path[-1] not in _TRAILING_PUNCTUATION
            and '"' not in path and "\\" not in path):
        return candidate
    return "@" + json.dumps(path, ensure_ascii=False)


def resolve_mentions(runtime: Runtime, pid: str, text: str) -> list[Attachment]:
    result: list[Attachment] = []
    seen: set[tuple[str, int | None, int | None]] = set()
    remaining = runtime.config.tools.message_body_max_chars
    for match in _mention_matches(text):
        path = match["path"]
        if path.startswith('"'):
            try:
                path = json.loads(path)
            except ValueError as exc:
                raise WorkbenchInputError("invalid quoted file reference") from exc
        else:
            path = path.rstrip(_TRAILING_PUNCTUATION)
        path = _relative(path)
        start = end = None
        if match["lines"] is not None:
            lines = _RANGE.fullmatch(match["lines"].rstrip(_TRAILING_PUNCTUATION))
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
    mode: str | None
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


def _working_file(runtime: Runtime, pid: str, path: str, mode: str | None, limit: int) -> _File | None:
    if mode == "000000":
        return None
    if limit <= 0 or mode in {"120000", "160000"}:
        return _File(mode, None, True)
    try:
        item = runtime.filesystem.read_bytes(pid, _relative(path), cwd=".", max_bytes=limit)
    except NotFound:
        return None
    if mode is None and item.owner_executable is not None:
        mode = "100755" if item.owner_executable else "100644"
    return _File(mode, item.content, item.truncated)


def _git_files(runtime: Runtime, pid: str, snap: Snapshot) -> dict[str, str | None]:
    status = runtime.git.status(pid)
    snap.git = True
    snap.head = status.head_oid
    snap.token = status.state.token
    snap.repository_id = status.repository_id
    snap.partial |= status.truncated
    paths: dict[str, str | None] = {}
    for entry in status.entries:
        if entry.path.lossy or not _selectable(entry.path.display):
            snap.partial = True
            continue
        paths[entry.path.display] = entry.worktree_mode
        if entry.original_path:
            if entry.original_path.lossy or not _selectable(entry.original_path.display):
                snap.partial = True
            else:
                paths.setdefault(entry.original_path.display, "000000")
    return paths


def _capture_paths(runtime: Runtime, pid: str, snap: Snapshot, baseline: Snapshot | None) -> dict[str, str | None]:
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
    return dict.fromkeys(paths)


def _comparison_paths(runtime: Runtime, pid: str, before: Snapshot, after: Snapshot) -> set[str]:
    candidates = set(before.files) | set(after.files)
    if after.head == before.head:
        return candidates
    if not after.head or not before.head:
        after.partial = True
        return candidates
    # A commit can leave both boundaries clean. Include every path that
    # changed between the two pinned commits, independent of patch text size.
    for path in runtime.git.changed_commit_paths(pid, before.head, after.head):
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


def _normalize_worktree_files(runtime: Runtime, pid: str, snap: Snapshot, modes: dict[str, str | None]) -> None:
    # When fileMode is disabled, Git stages newly added regular files as
    # 100644 even if the underlying filesystem reports an execute bit.
    executable = {path: item for path, item in snap.files.items()
                  if item and modes.get(path) is None and item.mode == "100755"}
    if executable and not runtime.git.worktree_tracks_file_mode(pid):
        for path, item in executable.items():
            snap.files[path] = replace(item, mode="100644")
    crlf = [path for path, item in snap.files.items()
            if item and not item.incomplete and item.data and b"\r\n" in item.data]
    if crlf:
        snap.normalized_crlf = runtime.git.worktree_crlf_paths(pid, crlf)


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
            _normalize_worktree_files(runtime, pid, snap, paths)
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
    return source_lines(version.data.decode("utf-8"))


def _incomplete_diff(path: str, old: _File | None, new: _File | None) -> str | None:
    if old is None or new is None:
        kind = "added" if old is None else "deleted"
        return f"[{kind}, contents unavailable] {path}\n"
    if old.mode and new.mode and old.mode != new.mode:
        return f"[modified, contents unavailable] {path}\nmode {old.mode} -> {new.mode}\n"
    if old.data is not None and new.data is not None:
        common = min(len(old.data), len(new.data))
        # A truncated prefix has at least one more byte beyond those captured.
        grew = new.incomplete and not old.incomplete and len(new.data) >= len(old.data)
        shrank = old.incomplete and not new.incomplete and len(old.data) >= len(new.data)
        if grew or shrank or old.data[:common] != new.data[:common]:
            return f"[modified, contents truncated] {path}\n"
    return None


def _unified(path: str, old: _File | None, new: _File | None) -> str | None:
    if any(item and item.incomplete for item in (old, new)):
        return _incomplete_diff(path, old, new)
    if old == new:
        return None if old and old.mode is None else ""
    mode_change = ""
    if old and new and old.mode != new.mode:
        if old.mode and new.mode:
            mode_change = f"mode {old.mode} -> {new.mode}\n"
        elif old.data == new.data:
            return None
    return _text_patch(path, old, new, mode_change)


def _text_patch(path: str, old: _File | None, new: _File | None, mode_change: str) -> str:
    try:
        a = _file_lines(old)
        b = _file_lines(new)
    except ValueError:
        return f"[binary changed] {path}\n" + mode_change
    kind = "added" if old is None else "deleted" if new is None else "modified"
    header = f"[{kind}] {path}\n" + mode_change
    rows = difflib.unified_diff(
        a, b, fromfile=f"a/{path}" if old else "/dev/null", tofile=f"b/{path}" if new else "/dev/null"
    )
    return header + "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n" for line in rows)


def _turn_file_diff(path: str, before: Snapshot, after: Snapshot) -> str | None:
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


def _turn_diff_paths(before: Snapshot, after: Snapshot) -> set[str]:
    if before.git and before.token is not None and before.token == after.token:
        # Git hashes dirty regular files in full, but only the directory entry
        # for a gitlink or an untracked nested repository.
        return {
            path for snap in (before, after) for path, item in snap.files.items()
            if path.endswith("/") or (item is not None and item.mode == "160000")
        }
    return set(before.files) | set(after.files) | set(after.clean_before)


def turn_diff(before: Snapshot | None, after: Snapshot | None) -> LabeledText:
    flow = DataFlowContext.aggregate(snap.flow for snap in (before, after) if snap is not None)
    if before is None or after is None:
        return LabeledText("[turn baseline unavailable]", flow)
    if not after.comparable_to(before):
        return LabeledText("[workspace changed during snapshot; turn diff unavailable]", flow)
    rows: list[str] = []
    if before.partial or after.partial:
        rows.append("[partial workspace snapshot]\n")
    uncertain = []
    for path in sorted(_turn_diff_paths(before, after)):
        change = _turn_file_diff(path, before, after)
        if change is None:
            uncertain.append(path)
        else:
            rows.append(change)
    if uncertain:
        rows.append("[unable to compare fully]\n")
        rows.extend(path + "\n" for path in uncertain)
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

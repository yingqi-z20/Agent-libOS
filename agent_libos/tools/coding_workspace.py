"""Bounded coding operations. Files and directories are observed through Runtime primitives."""

from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatchcase
import hashlib
from io import StringIO
import json
from pathlib import PurePosixPath
from posixpath import relpath
import re
import time
from typing import Any, Iterator

import regex
from pathspec import GitIgnoreSpec

from agent_libos.capability.lease import reusable_capabilities_only
from agent_libos.models.exceptions import CapabilityDenied, FileReadLimitExceeded, NotFound, ResourceLimitExceeded, ValidationError


class SourceError(ValidationError):
    """A text file cannot be represented by the coding tools."""


class FileExceedsReadLimit(SourceError):
    pass


class BinaryFile(SourceError):
    pass


class FileIsNotUTF8(SourceError):
    pass


class FileVersionChanged(SourceError):
    pass


class TextMatchNotUnique(SourceError):
    pass


def source_lines(text: str) -> list[str]:
    """Git-style lines delimited by LF, preserving CRLF and any final partial line."""
    return StringIO(text, newline="\n").readlines()


@dataclass(frozen=True)
class Source:
    path: str
    text: str
    sha256: str

    def window(self, first: int, count: int, *, require_end: bool = False) -> tuple[list[str], int | None]:
        rows = source_lines(self.text)
        if first < 1 or count < 1 or first > max(1, len(rows)) or (require_end and first + count - 1 > len(rows)):
            raise SourceError("referenced line is outside the file")
        end = min(len(rows), first - 1 + count)
        return rows[first - 1:end], end + 1 if end < len(rows) else None


def read_source(
    filesystem: Any, pid: str, path: str, cwd: str, max_bytes: int, *, require_complete: bool = False
) -> Source:
    options = {"require_complete": True} if require_complete else {}
    try:
        observed = filesystem.read_bytes(pid, path, cwd=cwd, max_bytes=max_bytes, **options)
    except FileReadLimitExceeded as exc:
        raise FileExceedsReadLimit(str(exc)) from exc
    if observed.truncated:
        raise FileExceedsReadLimit("file exceeds the Host read limit")
    if b"\0" in observed.content:
        raise BinaryFile("binary file")
    try:
        text = observed.content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise FileIsNotUTF8("file is not UTF-8 text") from exc
    return Source(observed.path, text, hashlib.sha256(observed.content).hexdigest())


def _remaining_read_bytes(resources: Any, pid: str) -> int | None:
    remaining = resources.remaining_cumulative(pid, "max_external_read_bytes", "external_read_bytes")
    return None if remaining is None else int(remaining)


def _read_limit(resources: Any, pid: str, ceiling: int) -> int:
    remaining = _remaining_read_bytes(resources, pid)
    if remaining == 0:
        raise ResourceLimitExceeded("external read budget exhausted")
    return ceiling if remaining is None else min(ceiling, remaining)


def read_coding_source(runtime: Any, pid: str, path: str, cwd: str) -> Source:
    hard_limit = runtime.config.tools.filesystem_read_hard_limit_bytes
    ceiling = _read_limit(runtime.resources, pid, hard_limit)
    try:
        return read_source(runtime.filesystem, pid, path, cwd, ceiling, require_complete=True)
    except FileExceedsReadLimit as exc:
        if ceiling == hard_limit:
            raise
        raise FileExceedsReadLimit("complete file exceeds remaining external read budget") from exc


def bounded_text(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    return (text[:limit - 1] + "…" if limit > 0 else ""), True


def _matches_file_glob(path: PurePosixPath, pattern: str) -> bool:
    if "/" not in pattern:
        return fnmatchcase(path.name, pattern)
    # Reachable offsets in the relative path after each pattern component.
    # A ** covers any number of directories, including zero.
    parts = path.parts
    offsets = {0}
    selectors = [part for part in pattern.split("/") if part not in {"", "."}]
    if not selectors or pattern.endswith("/"):
        return False
    if selectors[-1] == "**":
        selectors.append("*")
    for selector in selectors:
        if selector == "**":
            offsets = set(range(min(offsets), len(parts) + 1))
        else:
            offsets = {i + 1 for i in offsets if i < len(parts) and fnmatchcase(parts[i], selector)}
            if not offsets:
                return False
    return len(parts) in offsets


def edit_source(runtime: Any, pid: str, cwd: str, path: str, digest: str, old: str, new: str) -> dict:
    limits = runtime.config.tools
    source = read_coding_source(runtime, pid, path, cwd)
    if source.sha256 != digest:
        raise FileVersionChanged("file version changed; read the affected lines again")
    at = source.text.find(old)
    if at < 0 or source.text.find(old, at + 1) >= 0:
        raise TextMatchNotUnique("old_text must match exactly once; read a wider window")
    if old == new:
        raise SourceError("old_text and new_text are identical")
    if "\0" in new:
        raise SourceError("replacement must be UTF-8 text without NUL")
    after = source.text[:at] + new + source.text[at + len(old):]
    try:
        encoded_size = len(after.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise SourceError("replacement must be valid UTF-8 text") from exc
    if encoded_size > limits.filesystem_read_hard_limit_bytes:
        raise SourceError("result exceeds the Host read limit")
    # Hunk boundaries are the complete affected lines, including common fragments
    # at each end. Unrelated lines in a large file never enter the tool result.
    start = source.text.rfind("\n", 0, at) + 1
    stop = at + len(old)
    prefix_and_replacement = source.text[start:at] + new
    if not old.endswith("\n") or (prefix_and_replacement and not prefix_and_replacement.endswith("\n")):
        following = source.text.find("\n", stop)
        stop = len(source.text) if following < 0 else following + 1
    old_lines = source_lines(source.text[start:stop])
    new_lines = source_lines(after[start:stop + len(new) - len(old)])
    line = source.text.count("\n", 0, start) + 1
    hunk = [f"--- a/{source.path}\n+++ b/{source.path}\n",
            f"@@ -{line if old_lines else line - 1},{len(old_lines)} +{line if new_lines else line - 1},{len(new_lines)} @@\n"]
    for prefix, rows in (("-", old_lines), ("+", new_lines)):
        for row in rows:
            hunk.append(prefix + row)
            if not row.endswith("\n"):
                hunk.append("\n\\ No newline at end of file\n")
    diff, truncated = bounded_text("".join(hunk), limits.message_body_max_chars)
    result = runtime.filesystem.write_text(pid, path, after, encoding="utf-8", cwd=cwd,
                                           expected_content_sha256=digest)
    return {"path": relpath(result.path, cwd), "content_sha256": result.content_sha256,
            "start_line": line, "diff": diff, "diff_truncated": truncated}


class WorkspaceSearch:
    def __init__(self, runtime: Any, pid: str, cwd: str, args: Any, *, grep: bool) -> None:
        self.capabilities = runtime.capability
        self.fs = runtime.filesystem
        self.resources = runtime.resources
        self.pid = pid
        self.cwd = cwd
        self.args = args
        self.limits = runtime.config.tools
        self.deadline = time.monotonic() + self.limits.coding_search_timeout_s
        self.remaining_bytes = self.limits.coding_search_scan_bytes
        self.entries_left = self.limits.directory_entry_hard_limit
        _, self.root = self.fs.resolve_path(args.path, cwd=cwd)
        self.root = self.root or "."
        self.reasons: set[str] = set()
        self.grep = grep
        self.pattern = args.include if grep else args.pattern
        self.expression = None
        if grep:
            expression = regex.escape(args.pattern) if args.literal else args.pattern
            try:
                self.expression = regex.compile(expression, 0 if args.case_sensitive else regex.IGNORECASE)
            except regex.error as exc:
                raise SourceError("invalid search expression") from exc
        identity = json.dumps([pid, cwd, self.root, grep, args.model_dump(exclude={"cursor", "limit"})],
                              ensure_ascii=False, sort_keys=True)
        self.query = hashlib.sha256(identity.encode()).hexdigest()
        if args.cursor and args.cursor.query != self.query:
            raise SourceError("cursor belongs to another search")
        self.last: dict | None = None
        self.more = False

    @staticmethod
    def _ignored(path: PurePosixPath, *, directory: bool, rules: list) -> bool:
        ignored = False
        for base, spec in rules:
            local = str(path.relative_to(base)) + ("/" if directory else "")
            decision = spec.check_file(local).include
            if decision is not None:
                ignored = decision
        return ignored

    def _ignore_rules(self, directory: str, known: bool | None) -> GitIgnoreSpec | None:
        if known is False:
            return None
        path = str(PurePosixPath(directory) / ".gitignore")
        scan_limit = min(self.remaining_bytes, self.limits.filesystem_read_hard_limit_bytes)
        budget = _read_limit(self.resources, self.pid, scan_limit)
        if budget <= 0:
            raise SourceError("ignore rules exceed scan byte limit")
        try:
            rules = read_source(self.fs, self.pid, path, ".", budget)
        except NotFound:
            return None
        except SourceError:
            self.remaining_bytes -= budget
            raise
        self.remaining_bytes -= len(rules.text.encode("utf-8"))
        try:
            return GitIgnoreSpec.from_lines(rules.text.splitlines())
        except (ValueError, re.error) as exc:
            raise SourceError("invalid ignore rules") from exc

    def _entries(self, directory: str, parents: list) -> Iterator[tuple[Any, list]]:
        if self.entries_left <= 0 or time.monotonic() >= self.deadline:
            self.reasons.add("directory scan limit")
            return
        try:
            remaining = _remaining_read_bytes(self.resources, self.pid)
            limit = self.entries_left
            if remaining is not None:
                limit = min(limit, self.fs.affordable_directory_entries(remaining))
            if limit <= 0:
                raise ResourceLimitExceeded("directory metadata exceeds remaining read budget")
            listing = self.fs.read_directory(self.pid, directory, cwd=".", limit=limit)
            if listing.truncated:
                self.reasons.add("external read budget" if limit < self.entries_left else "directory scan limit")
            self.entries_left -= max(1, len(listing.entries))
            has_ignore = any(e.name == ".gitignore" for e in listing.entries)
            rules = self._ignore_rules(directory, None if listing.truncated else has_ignore)
        except ResourceLimitExceeded:
            self.reasons.add("external read budget")
            return
        except (CapabilityDenied, NotFound, SourceError):
            self.reasons.add("unavailable directory or ignore rules")
            return
        stack = [*parents, (directory, rules)] if rules else parents
        for entry in sorted(listing.entries, key=lambda item: item.name):
            if time.monotonic() >= self.deadline:
                self.reasons.add("search deadline reached")
                return
            if entry.name.casefold() == ".git" or entry.kind not in {"directory", "file"}:
                continue
            is_dir = entry.kind == "directory"
            if self._ignored(PurePosixPath(entry.path), directory=is_dir, rules=stack):
                continue
            if is_dir or _matches_file_glob(PurePosixPath(entry.path).relative_to(self.root), self.pattern):
                yield entry, stack

    def _files(self) -> Iterator[tuple[str, int | None]]:
        parents = []
        for parent in reversed(PurePosixPath(self.root).parents):
            base = str(parent)
            try:
                spec = self._ignore_rules(base, None)
            except ResourceLimitExceeded:
                self.reasons.add("external read budget")
                return
            except (CapabilityDenied, SourceError):
                self.reasons.add("unavailable ancestor ignore rules")
                return
            if spec:
                parents.append((base, spec))
            child = PurePosixPath(self.root).relative_to(parent).parts[0]
            if self._ignored(parent / child, directory=True, rules=parents):
                self.reasons.add("search root is ignored")
                return
        pending = [self._entries(self.root, parents)]
        while pending:
            item = next(pending[-1], None)
            if item is None:
                pending.pop()
                continue
            entry, rules = item
            if entry.kind == "directory":
                pending.append(self._entries(entry.path, rules))
            else:
                yield entry.path, entry.size_bytes

    def _read_search_text(self, path: str, size: int | None) -> str | None:
        ceiling = self.limits.filesystem_read_hard_limit_bytes
        if size is not None and size > ceiling:
            self.reasons.add("file exceeds the Host read limit")
            return None
        if self.remaining_bytes <= 0 or (size is not None and size > self.remaining_bytes and self.last):
            self.reasons.add("scan byte limit reached")
            self.more = True
            return None
        scan_limit = min(self.remaining_bytes, ceiling)
        try:
            budget = _read_limit(self.resources, self.pid, scan_limit)
            if size is not None and size > budget and budget < scan_limit:
                raise ResourceLimitExceeded("file exceeds remaining external read budget")
            raw = self.fs.read_bytes(self.pid, path, cwd=".", max_bytes=budget)
        except ResourceLimitExceeded:
            self.reasons.add("external read budget")
            return None
        except (CapabilityDenied, NotFound):
            self.reasons.add("access restricted or file disappeared")
            return None
        self.remaining_bytes -= raw.bytes_read
        if raw.truncated:
            reason = "file exceeds the Host read limit" if budget == ceiling else "file exceeded scan byte limit"
            self.reasons.add("external read budget" if budget < scan_limit else reason)
            return None
        try:
            if b"\0" in raw.content:
                self.reasons.add("binary files skipped")
                return None
            return raw.content.decode("utf-8")
        except UnicodeDecodeError:
            self.reasons.add("non-UTF-8 files skipped")
            return None

    def _hits(self, path: str, size: int | None, skip_lines: int) -> Iterator[dict]:
        resource = self.fs.resource_for(path)
        if self.capabilities.permission_policy(self.pid, resource, "read") != self.capabilities.ALWAYS_ALLOW:
            self.reasons.add("access restricted")
            return
        if not self.grep:
            yield {"path": relpath(path, self.cwd)}
            return
        content = self._read_search_text(path, size)
        if content is None:
            return
        for number, row in enumerate(source_lines(content), 1):
            if number <= skip_lines:
                continue
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            row = row.removesuffix("\r\n") if row.endswith("\r\n") else row.removesuffix("\n")
            if self.expression.search(row, timeout=remaining):
                preview, shortened = bounded_text(row, self.limits.coding_line_preview_chars)
                yield {"path": relpath(path, self.cwd), "line": number, "text": preview, "truncated": shortened}

    def run(self) -> dict:
        # A one-shot approval can resume one operation, not an entire walk.
        # Leave it available for a single-path read and report partial coverage.
        with reusable_capabilities_only():
            return self._run_page()

    def _run_page(self) -> dict:
        hits = []
        previous = self.args.cursor
        limit = min(self.args.limit, self.limits.coding_search_page_size)
        for path, size in self._files():
            parts = PurePosixPath(path).parts
            if previous and (parts < PurePosixPath(previous.path).parts
                             or (path == previous.path and previous.line is None)):
                continue
            try:
                for hit in self._hits(path, size, previous.line if previous and previous.path == path else 0):
                    hits.append(hit)
                    self.last = {"query": self.query, "path": path, "line": hit.get("line")}
                    if len(hits) == limit:
                        self.reasons.add("result page limit reached")
                        self.more = True
                        break
            except TimeoutError:
                self.reasons.add("search deadline reached")
                break
            if self.more:
                break
            self.last = {"query": self.query, "path": path, "line": None}
        return {"matches": hits, "cursor": self.last if self.more else None,
                "incomplete": self.more or bool(self.reasons), "reasons": sorted(self.reasons)}

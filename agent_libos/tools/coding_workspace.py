"""Bounded coding operations. Files and directories are observed through Runtime primitives."""

from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatchcase
import hashlib
import json
from pathlib import PurePosixPath
from posixpath import relpath
import time
from typing import Any, Iterator

import regex
from pathspec import GitIgnoreSpec

from agent_libos.models.exceptions import CapabilityDenied, NotFound, ValidationError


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


@dataclass(frozen=True)
class Source:
    path: str
    text: str
    sha256: str

    def window(self, first: int, count: int, *, require_end: bool = False) -> tuple[list[str], int | None]:
        rows = self.text.splitlines(keepends=True)
        if first < 1 or count < 1 or first > max(1, len(rows)) or (require_end and first + count - 1 > len(rows)):
            raise SourceError("referenced line is outside the file")
        end = min(len(rows), first - 1 + count)
        return rows[first - 1:end], end + 1 if end < len(rows) else None


def read_source(filesystem: Any, pid: str, path: str, cwd: str, max_bytes: int) -> Source:
    observed = filesystem.read_bytes(pid, path, cwd=cwd, max_bytes=max_bytes)
    if observed.truncated:
        raise FileExceedsReadLimit("file exceeds the Host read limit")
    if b"\0" in observed.content:
        raise BinaryFile("binary file")
    try:
        text = observed.content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise FileIsNotUTF8("file is not UTF-8 text") from exc
    return Source(observed.path, text, hashlib.sha256(observed.content).hexdigest())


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
    selectors = pattern.removeprefix("/").split("/")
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
    source = read_source(runtime.filesystem, pid, path, cwd, limits.filesystem_read_hard_limit_bytes)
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
    if len(after.encode("utf-8")) > limits.filesystem_read_hard_limit_bytes:
        raise SourceError("result exceeds the Host read limit")
    # Hunk boundaries are the complete affected lines, including common fragments
    # at each end. Unrelated lines in a large file never enter the tool result.
    start = source.text.rfind("\n", 0, at) + 1
    stop = at + len(old)
    if stop == start or source.text[stop - 1] != "\n" or (new and not new.endswith("\n")):
        following = source.text.find("\n", stop)
        stop = len(source.text) if following < 0 else following + 1
    old_lines = source.text[start:stop].splitlines(keepends=True)
    new_lines = after[start:stop + len(new) - len(old)].splitlines(keepends=True)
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

    def _ignore_rules(self, directory: str, known: bool | None) -> GitIgnoreSpec | None:
        if known is False:
            return None
        path = str(PurePosixPath(directory) / ".gitignore")
        budget = min(self.remaining_bytes, self.limits.filesystem_read_hard_limit_bytes)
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
        except ValueError as exc:
            raise SourceError("invalid ignore rules") from exc

    def _entries(self, directory: str, parents: list) -> Iterator[tuple[Any, list]]:
        if self.entries_left <= 0 or time.monotonic() >= self.deadline:
            self.reasons.add("directory scan limit")
            return
        try:
            listing = self.fs.read_directory(self.pid, directory, cwd=".", limit=self.entries_left)
            self.entries_left -= max(1, len(listing.entries))
            if listing.truncated:
                self.reasons.add("directory scan limit")
            has_ignore = any(e.name == ".gitignore" for e in listing.entries)
            rules = self._ignore_rules(directory, None if listing.truncated else has_ignore)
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
            ignored = False
            for base, spec in stack:
                local = str(PurePosixPath(entry.path).relative_to(base)) + ("/" if is_dir else "")
                decision = spec.check_file(local).include
                if decision is not None:
                    ignored = decision
            if ignored:
                continue
            if is_dir or _matches_file_glob(PurePosixPath(entry.path).relative_to(self.root), self.pattern):
                yield entry, stack

    def _files(self) -> Iterator[tuple[str, int | None]]:
        parents = []
        for parent in reversed(PurePosixPath(self.root).parents):
            base = str(parent)
            try:
                spec = self._ignore_rules(base, None)
            except (CapabilityDenied, SourceError):
                self.reasons.add("unavailable ancestor ignore rules")
                return
            if spec:
                parents.append((base, spec))
            child = PurePosixPath(self.root).relative_to(parent).parts[0]
            subdir = str(parent / child)
            ignored = False
            for directory, rules in parents:
                decision = rules.check_file(str(PurePosixPath(subdir).relative_to(directory)) + "/").include
                if decision is not None:
                    ignored = decision
            if ignored:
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

    def _hits(self, path: str, size: int | None, skip_lines: int) -> Iterator[dict]:
        if not self.capabilities.check(self.pid, self.fs.resource_for(path), "read"):
            self.reasons.add("access restricted")
            return
        if not self.grep:
            yield {"path": relpath(path, self.cwd)}
            return
        ceiling = self.limits.filesystem_read_hard_limit_bytes
        if size is not None and size > ceiling:
            self.reasons.add("file exceeds the Host read limit")
            return
        if self.remaining_bytes <= 0 or (size is not None and size > self.remaining_bytes and self.last):
            self.reasons.add("scan byte limit reached")
            self.more = True
            return
        budget = min(self.remaining_bytes, ceiling)
        try:
            raw = self.fs.read_bytes(self.pid, path, cwd=".", max_bytes=budget)
        except (CapabilityDenied, NotFound):
            self.reasons.add("access restricted or file disappeared")
            return
        self.remaining_bytes -= raw.bytes_read
        if raw.truncated:
            self.reasons.add("file exceeds the Host read limit" if budget == ceiling else "file exceeded scan byte limit")
            return
        try:
            if b"\0" in raw.content:
                self.reasons.add("binary files skipped")
                return
            content = raw.content.decode("utf-8")
        except UnicodeDecodeError:
            self.reasons.add("non-UTF-8 files skipped")
            return
        for number, row in enumerate(content.splitlines(), 1):
            if number <= skip_lines:
                continue
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            if self.expression.search(row, timeout=remaining):
                preview, shortened = bounded_text(row, self.limits.coding_line_preview_chars)
                yield {"path": relpath(path, self.cwd), "line": number, "text": preview, "truncated": shortened}

    def run(self) -> dict:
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

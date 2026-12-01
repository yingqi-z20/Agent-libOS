"""Bounded coding operations. Files and directories are observed through Runtime primitives."""

from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatchcase
import hashlib
from io import StringIO
from itertools import chain
import json
import os
from pathlib import PurePosixPath
from posixpath import relpath
import re
import time
from typing import Any, Iterator, TYPE_CHECKING

import regex
from pathspec import GitIgnoreSpec
from pydantic_core import SchemaError

from agent_libos.capability.lease import reusable_capabilities_only
from agent_libos.models.exceptions import CapabilityDenied, FileReadLimitExceeded, NotFound, ResourceLimitExceeded, ValidationError
from agent_libos.substrate import FilesystemPathRejected
from agent_libos.tools.coding_search_patterns import (
    IgnorePageExhausted,
    IgnoreRuleBudget,
    IgnoreRuleLimit,
    grep_expression,
)

if TYPE_CHECKING:
    from agent_libos.primitives.filesystem import DirectoryReadResult


class SourceError(ValidationError):
    """A text file cannot be represented by the coding tools."""


class FileExceedsReadLimit(SourceError):
    pass


class ScanPageExhausted(SourceError):
    """The next search page may have room for a complete read."""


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
        self.result_limit = min(args.limit, self.limits.coding_search_page_size)
        self.deadline = time.monotonic() + self.limits.coding_search_timeout_s
        self.remaining_bytes = self.limits.coding_search_scan_bytes
        self.entries_left = self.limits.directory_entry_hard_limit
        self.ignore_budget = IgnoreRuleBudget(self.limits)
        _, self.root = self.fs.resolve_path(args.path, cwd=cwd)
        self.root = self.root or "."
        self.reasons: set[str] = set()
        self.grep = grep
        self.pattern = args.include if grep else args.pattern
        self.expression = None
        if max(len(self.pattern), len(args.pattern)) > self.limits.coding_search_pattern_max_chars:
            raise SourceError("search pattern exceeds the Host limit")
        if grep:
            try:
                self.expression = grep_expression(args.pattern, literal=args.literal, case_sensitive=args.case_sensitive)
            except SchemaError as exc:
                raise SourceError("invalid, unsupported, or oversized search expression") from exc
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
        path = str(PurePosixPath(directory) / ".gitignore")
        if (known is None and self.fs.supports_directory_paging
                and self.capabilities.permission_policy(self.pid, self.fs.resource_for(path), "read")
                != self.capabilities.ALWAYS_ALLOW):
            # A resumed page can start after .gitignore. An inclusive ordered
            # lookup checks for the name using directory-listing authority.
            page, _ = self._listing(directory, ".gitignore", True, 1)
            if page.entries and page.entries[0].name == ".gitignore":
                known = page.entries[0].kind == "file"
            elif not page.truncated or page.has_more_entries or page.omitted_non_utf8_entries:
                known = False
        if known is False:
            return None
        scan_limit = min(self.remaining_bytes, self.limits.filesystem_read_hard_limit_bytes)
        budget = _read_limit(self.resources, self.pid, scan_limit)
        if budget <= 0:
            raise ScanPageExhausted("ignore rules exceed scan byte limit")
        try:
            rules = read_source(self.fs, self.pid, path, ".", budget)
        except NotFound:
            return None
        except FilesystemPathRejected:
            if known is True:
                raise
            self.reasons.add("unavailable ignore file")
            return None
        except FileExceedsReadLimit as exc:
            self.remaining_bytes -= budget
            full_limit = min(self.limits.coding_search_scan_bytes, self.limits.filesystem_read_hard_limit_bytes)
            if budget == scan_limit < full_limit:
                raise ScanPageExhausted("ignore rules exceed remaining scan byte limit") from exc
            raise
        except SourceError:
            self.remaining_bytes -= budget
            raise
        self.remaining_bytes -= len(rules.text.encode("utf-8"))
        try:
            return self.ignore_budget.compile(rules.text, self.deadline)
        except IgnorePageExhausted as exc:
            raise ScanPageExhausted("ignore pattern limit reached") from exc
        except IgnoreRuleLimit as exc:
            self.reasons.add("ignore pattern limit reached")
            raise SourceError(str(exc)) from exc
        except (ValueError, re.error, regex.error) as exc:
            raise SourceError("invalid ignore rules") from exc

    def _checkpoint(self, path: str, line: int | None = None) -> None:
        self.last = {"query": self.query, "path": path, "line": line}

    def _listing(
        self, directory: str, start: str, inclusive: bool, window_size: int,
    ) -> tuple[DirectoryReadResult, bool]:
        if time.monotonic() >= self.deadline:
            raise TimeoutError
        if self.entries_left <= 0:
            raise ScanPageExhausted("directory scan limit")
        requested = min(window_size, self.entries_left)
        remaining = _remaining_read_bytes(self.resources, self.pid)
        limit = requested if remaining is None else min(requested, self.fs.affordable_directory_entries(remaining))
        if limit <= 0:
            raise ResourceLimitExceeded("directory metadata exceeds remaining read budget")
        listing = self.fs.read_directory(
            self.pid, directory, cwd=".", limit=limit, start_name=start, include_start=inclusive,
            deadline=self.deadline,
        )
        if listing.scan_timed_out:
            raise TimeoutError
        self.entries_left -= max(1, limit if listing.truncated else listing.count)
        if listing.omitted_non_utf8_entries:
            self.reasons.add("non-UTF-8 file names skipped")
        budget_limited = limit < requested and listing.truncated
        if budget_limited:
            self.reasons.add("external read budget")
        elif listing.truncated and (not self.fs.supports_directory_paging or not listing.has_more_entries):
            self.reasons.add("directory scan limit")
        return listing, budget_limited

    def _directory_windows(self, directory: str, start: str, inclusive: bool) -> Iterator[DirectoryReadResult]:
        paged = self.fs.supports_directory_paging
        window_size = self.result_limit if paged else self.entries_left
        while True:
            listing, budget_limited = self._listing(directory, start, inclusive, window_size)
            yield listing
            if not paged or not listing.has_more_entries:
                return
            if budget_limited:
                raise ScanPageExhausted("external read budget")
            if not listing.entries:
                # The provider's entire window (including lookahead) can fall
                # outside the UTF-8 path namespace. Widen from the same anchor.
                wider = min(window_size * 2, self.limits.directory_entry_hard_limit, self.entries_left)
                if not listing.omitted_non_utf8_entries or wider <= window_size:
                    raise ScanPageExhausted("directory scan limit")
                window_size = wider
                continue
            last_name = max(entry.name for entry in listing.entries)
            if last_name < start or (last_name == start and not inclusive):
                self.reasons.add("directory scan limit")
                return
            start, inclusive = last_name, False
            # Sparse matches benefit from wider windows after the first one.
            window_size = min(window_size * 2, self.limits.directory_entry_limit)

    def _listed_ignore_file(self, listing: DirectoryReadResult, start: str) -> bool | None:
        """Return whether .gitignore is a file, or None if this window cannot tell."""
        for entry in listing.entries:
            if entry.name == ".gitignore":
                return entry.kind == "file"
        if not start and not listing.truncated:
            return False
        if (self.fs.supports_directory_paging and listing.has_more_entries and start < ".gitignore"
                and any(entry.name > ".gitignore" for entry in listing.entries)):
            return False
        return None

    def _entries(
        self, directory: str, parents: list, start: str = "", inclusive: bool = False
    ) -> Iterator[tuple[Any, list]]:
        try:
            windows = self._directory_windows(directory, start, inclusive)
            first = next(windows)
            rules = self._ignore_rules(directory, self._listed_ignore_file(first, start))
            stack = [*parents, (directory, rules)] if rules else parents
            for listing in chain((first,), windows):
                for entry in sorted(listing.entries, key=lambda item: item.name):
                    if entry.name < start or (entry.name == start and not inclusive):
                        continue  # Providers with only an initial listing may return earlier entries.
                    if time.monotonic() >= self.deadline:
                        raise TimeoutError
                    if self._selected(entry, stack):
                        yield entry, stack
                    else:
                        self._checkpoint(entry.path)
        except ScanPageExhausted as exc:
            if self.last is None and self.args.cursor:
                # Re-establishing the current ancestry can itself consume the
                # page. Preserve partial coverage and resume later siblings.
                self.reasons.add(str(exc))
                return
            raise
        except ResourceLimitExceeded:
            self.reasons.add("external read budget")
            return
        except (CapabilityDenied, NotFound, PermissionError, SourceError):
            self.reasons.add("unavailable directory or ignore rules")
            return

    def _selected(self, entry: Any, rules: list) -> bool:
        if entry.name.casefold() == ".git" or entry.kind not in {"directory", "file"}:
            return False
        path = PurePosixPath(entry.path)
        directory = entry.kind == "directory"
        return (not self._ignored(path, directory=directory, rules=rules)
                and (directory or _matches_file_glob(path.relative_to(self.root), self.pattern)))

    def _ancestor_rules(self, parent: PurePosixPath, child: PurePosixPath, rules: list, *, outside: bool) -> bool:
        if time.monotonic() >= self.deadline:
            raise TimeoutError
        base = str(parent)
        ignore_file = str(parent / ".gitignore")
        if outside and self.capabilities.permission_policy(
            self.pid, self.fs.resource_for(ignore_file), "read"
        ) != self.capabilities.ALWAYS_ALLOW:
            self.reasons.add("unavailable ancestor ignore rules")
        else:
            try:
                spec = self._ignore_rules(base, None)
            except ScanPageExhausted:
                raise
            except SourceError:
                self.reasons.add("unavailable ancestor ignore rules")
                return False
            if spec:
                rules.append((base, spec))
        if self._ignored(child, directory=True, rules=rules):
            self.reasons.add("search root is ignored")
            return False
        return True

    def _walk_stack(self) -> list:
        root = PurePosixPath(self.root)
        rules: list = []
        for parent in reversed(root.parents):
            child = parent / root.relative_to(parent).parts[0]
            if not self._ancestor_rules(parent, child, rules, outside=True):
                return []
        cursor = self.args.cursor
        if cursor is None:
            return [(self.root, self._entries(self.root, rules))]
        path = PurePosixPath(cursor.path)
        if (not path.is_relative_to(root) or any(part.casefold() in {".git", ".."} for part in path.parts)
                or (os.name == "nt" and "\\" in cursor.path)):
            raise SourceError("cursor is outside the search root")
        directory = path if cursor.path.endswith("/") else path.parent
        if not directory.is_relative_to(root):
            raise SourceError("invalid search cursor")
        # Resume directly in the active directory. Recheck the path's policies
        # and inherited ignore rules before accepting a cursor (which is input,
        # never authority). The parent iterators resume after this subtree.
        pending = []
        parent = root
        for name in directory.relative_to(root).parts:
            base = str(parent)
            child = parent / name
            pending.append((base, self._entries(base, list(rules), name)))
            try:
                available = self._resume_child(base, name) and self._ancestor_rules(parent, child, rules, outside=False)
            except (CapabilityDenied, NotFound, PermissionError):
                self.reasons.add("cursor directory changed or is unavailable")
                return pending
            if not available:
                return pending
            parent = child
        start = "" if cursor.path.endswith("/") else path.name
        pending.append((str(directory), self._entries(str(directory), rules, start, cursor.line is not None)))
        return pending

    def _resume_child(self, parent: str, name: str) -> bool:
        # Re-observe the edge through the primitive. A cursor's path alone
        # cannot attest to continued listing authority, kind or data labels.
        limit = 1 if self.fs.supports_directory_paging else self.entries_left
        remaining = _remaining_read_bytes(self.resources, self.pid)
        if remaining is not None:
            limit = min(limit, self.fs.affordable_directory_entries(remaining))
        if limit <= 0:
            raise ResourceLimitExceeded("directory metadata exceeds remaining read budget")
        listing = self.fs.read_directory(self.pid, parent, cwd=".", start_name=name, include_start=True,
                                         limit=limit, deadline=self.deadline)
        if listing.scan_timed_out:
            raise TimeoutError
        if any(entry.name == name and entry.kind == "directory" for entry in listing.entries):
            return True
        self.reasons.add("cursor directory changed or is unavailable")
        return False

    def _files(self) -> Iterator[tuple[str, int | None]]:
        try:
            pending = self._walk_stack()
        except ScanPageExhausted:
            raise
        except ResourceLimitExceeded:
            self.reasons.add("external read budget")
            return
        except (CapabilityDenied, NotFound, PermissionError):
            self.reasons.add("unavailable ancestor ignore rules")
            return
        while pending:
            directory, children = pending[-1]
            item = next(children, None)
            if item is None:
                pending.pop()
                if pending:
                    self._checkpoint(directory)
                continue
            entry, rules = item
            if entry.kind == "directory":
                # A trailing slash resumes at the beginning of this directory.
                self._checkpoint(entry.path + "/")
                pending.append((entry.path, self._entries(entry.path, rules)))
            else:
                yield entry.path, entry.size_bytes

    def _read_search_text(self, path: str, size: int | None) -> str | None:
        ceiling = self.limits.filesystem_read_hard_limit_bytes
        if size is not None and size > ceiling:
            self.reasons.add("file exceeds the Host read limit")
            return None
        if size is not None and size > self.limits.coding_search_scan_bytes:
            self.reasons.add("file exceeded scan byte limit")
            return None
        if self.remaining_bytes <= 0 or (size is not None and size > self.remaining_bytes):
            if self.last is None:
                self.reasons.add("file exceeds available scan byte limit")
                return None
            raise ScanPageExhausted("scan byte limit reached")
        scan_limit = min(self.remaining_bytes, ceiling)
        try:
            budget = _read_limit(self.resources, self.pid, scan_limit)
            if size is not None and size > budget and budget < scan_limit:
                raise ResourceLimitExceeded("file exceeds remaining external read budget")
            raw = self.fs.read_bytes(self.pid, path, cwd=".", max_bytes=budget)
        except ResourceLimitExceeded:
            self.reasons.add("external read budget")
            return None
        except (CapabilityDenied, NotFound, PermissionError):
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
            matched = self.expression.isinstance_python(row)
            self._checkpoint(path, number)
            if matched:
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
        try:
            for path, size in self._files():
                skip = (previous.line or 0) if previous and previous.path == path else 0
                for hit in self._hits(path, size, skip):
                    hits.append(hit)
                    self._checkpoint(path, hit.get("line"))
                    if len(hits) == self.result_limit:
                        raise ScanPageExhausted("result page limit reached")
                self._checkpoint(path)
        except (TimeoutError, ScanPageExhausted) as exc:
            self.reasons.add("search deadline reached" if isinstance(exc, TimeoutError) else str(exc))
            self.more = self.last is not None and (not previous or self.last != previous.model_dump())
        return {"matches": hits, "cursor": self.last if self.more else None,
                "incomplete": self.more or bool(self.reasons), "reasons": sorted(self.reasons)}

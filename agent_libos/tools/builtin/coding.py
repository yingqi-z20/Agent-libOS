"""Model-facing coding tools composed exclusively from governed workspace operations."""

from __future__ import annotations

from posixpath import relpath
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agent_libos.config import DEFAULT_CONFIG
from agent_libos.tools.base import SyncAgentTool, ToolContext, ToolPolicy
from agent_libos.tools.builtin.filesystem import _WorkspaceFilesystemArgs
from agent_libos.tools.coding_workspace import WorkspaceSearch, bounded_text, edit_source, read_coding_source

_LIMITS = DEFAULT_CONFIG.tools
_READ = ToolPolicy(declared_permissions={"filesystem.read"}, timeout_s=None)


class SearchCursor(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str
    path: str
    line: int | None = Field(default=None, ge=1)


class GlobArgs(_WorkspaceFilesystemArgs):
    pattern: str = Field(
        min_length=1, max_length=_LIMITS.coding_search_pattern_max_chars,
        description="Filename glob, e.g. **/*.py.",
    )
    path: str = Field(default=".", description="Search directory relative to the process cwd.")
    limit: int = Field(default=_LIMITS.coding_search_page_size, ge=1)
    cursor: SearchCursor | None = Field(default=None, description="Copy the previous page's cursor to continue.")


class GrepArgs(GlobArgs):
    pattern: str = Field(
        min_length=1, max_length=_LIMITS.coding_search_pattern_max_chars,
        description="Text or a regular expression to find.",
    )
    include: str = Field(default="**/*", min_length=1, max_length=_LIMITS.coding_search_pattern_max_chars)
    literal: bool = True
    case_sensitive: bool = True


class SearchHit(BaseModel):
    path: str
    line: int | None = None
    text: str | None = None
    truncated: bool = False


class SearchOutput(BaseModel):
    matches: list[SearchHit]
    cursor: SearchCursor | None
    incomplete: bool
    reasons: list[str]


class GlobFilesTool(SyncAgentTool[GlobArgs]):
    name = "glob_files"
    description = "Find workspace file paths by glob with hierarchical .gitignore and bounded, resumable results."
    args_schema = GlobArgs
    output_schema = SearchOutput
    policy = _READ
    tags = ["coding", "filesystem", "search"]

    def run(self, args: GlobArgs, ctx: ToolContext) -> dict:
        return WorkspaceSearch(ctx.runtime, ctx.pid, ctx.runtime.process.working_directory(ctx.pid), args, grep=False).run()


class GrepFilesTool(SyncAgentTool[GrepArgs]):
    name = "grep_files"
    description = "Find source text across workspace files. Returns file, line and preview. Set literal=false for regex."
    args_schema = GrepArgs
    output_schema = SearchOutput
    policy = _READ
    tags = ["coding", "filesystem", "search"]

    def run(self, args: GrepArgs, ctx: ToolContext) -> dict:
        return WorkspaceSearch(ctx.runtime, ctx.pid, ctx.runtime.process.working_directory(ctx.pid), args, grep=True).run()


class ReadLinesArgs(_WorkspaceFilesystemArgs):
    path: str = Field(description="UTF-8 text file relative to the process cwd.")
    start_line: int = Field(default=1, ge=1, description="First one-based line, inclusive.")
    count: int = Field(default=_LIMITS.coding_read_lines, ge=1)


class Line(BaseModel):
    line: int
    text: str
    truncated: bool


class ReadLinesOutput(BaseModel):
    path: str
    content_sha256: str
    lines: list[Line]
    next_line: int | None


class ReadFileLinesTool(SyncAgentTool[ReadLinesArgs]):
    name = "read_file_lines"
    description = "Read numbered lines at any offset within the Host file limit. Returns the complete file SHA-256 for edit_text_file."
    args_schema = ReadLinesArgs
    output_schema = ReadLinesOutput
    policy = _READ
    tags = ["coding", "filesystem", "read"]

    def run(self, args: ReadLinesArgs, ctx: ToolContext) -> dict:
        runtime = ctx.runtime
        limits = runtime.config.tools
        cwd = runtime.process.working_directory(ctx.pid)
        source = read_coding_source(runtime, ctx.pid, args.path, cwd)
        rows, next_line = source.window(args.start_line, min(args.count, limits.coding_read_lines))
        budget = limits.message_body_max_chars
        preview_limit = min(budget, limits.coding_line_preview_chars)
        lines = []
        for number, row in enumerate(rows, args.start_line):
            text, shortened = bounded_text(row, preview_limit)
            if len(text) > budget:
                next_line = number
                break
            lines.append({"line": number, "text": text, "truncated": shortened})
            budget -= len(text)
        return {"path": relpath(source.path, cwd), "content_sha256": source.sha256, "lines": lines, "next_line": next_line}


class EditArgs(_WorkspaceFilesystemArgs):
    path: str = Field(description="Existing UTF-8 file relative to the process cwd.")
    expected_content_sha256: str = Field(pattern="^[0-9a-f]{64}$", description="Complete SHA-256 from the observed file version.")
    old_text: str = Field(min_length=1, description="Exact source text that occurs once, including original line endings.")
    new_text: str = Field(description="Exact replacement. An empty string removes the matching text.")


class EditOutput(BaseModel):
    path: str
    content_sha256: str
    start_line: int
    diff: str
    diff_truncated: bool


class EditTextFileTool(SyncAgentTool[EditArgs]):
    name = "edit_text_file"
    description = "Replace one unique text fragment in the observed file version. A concurrent edit requires a fresh read."
    args_schema = EditArgs
    output_schema = EditOutput
    policy = ToolPolicy(side_effects=True, idempotent=False, declared_permissions={"filesystem.read", "filesystem.write"}, timeout_s=None)
    tags = ["coding", "filesystem", "write"]

    def run(self, args: EditArgs, ctx: ToolContext) -> dict[str, Any]:
        cwd = ctx.runtime.process.working_directory(ctx.pid)
        return edit_source(ctx.runtime, ctx.pid, cwd, args.path, args.expected_content_sha256, args.old_text, args.new_text)

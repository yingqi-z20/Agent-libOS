from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from agent_libos.config import DEFAULT_CONFIG
from agent_libos.tools.base import BaseAgentTool, ToolContext, ToolErrorCode, ToolExecutionError, ToolPolicy

_SHELL_DEFAULTS = DEFAULT_CONFIG.shell
_TOOL_DEFAULTS = DEFAULT_CONFIG.tools


class RunShellCommandArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    argv: list[str] = Field(
        min_length=1,
        description=(
            "Command argv array; shell strings are not accepted. Prefer typed "
            "git_* tools. Direct Git is limited to the Host's finite exact "
            "legacy read allowlist at the Runtime workspace root; extra flags, "
            "paths, mutations, remotes, and wrapped Git argv are rejected."
        ),
    )
    timeout_s: float = Field(
        default=_TOOL_DEFAULTS.shell_timeout_s,
        gt=0,
        le=_SHELL_DEFAULTS.timeout_hard_limit_s,
        description="Command timeout in seconds.",
    )
    max_stdout_chars: int = Field(
        default=_SHELL_DEFAULTS.max_stdout_chars,
        ge=0,
        le=_SHELL_DEFAULTS.stdout_hard_limit_chars,
        description=(
            "Maximum stdout characters retained by this tool after the shell primitive's "
            "own bounded capture; increasing it cannot recover output already truncated below."
        ),
    )
    max_stderr_chars: int = Field(
        default=_SHELL_DEFAULTS.max_stderr_chars,
        ge=0,
        le=_SHELL_DEFAULTS.stderr_hard_limit_chars,
        description=(
            "Maximum stderr characters retained by this tool after the shell primitive's "
            "own bounded capture; increasing it cannot recover output already truncated below."
        ),
    )


class RunShellCommandOutput(BaseModel):
    argv: list[str]
    cwd: str
    returncode: int
    stdout: str
    stderr: str
    stdout_truncated: bool
    stderr_truncated: bool


class RunShellCommandTool(BaseAgentTool[RunShellCommandArgs]):
    name = "run_shell_command"
    description = (
        "Run an argv-only command through the libOS shell primitive. "
        "Prefer typed git_* tools; direct Git is limited to a finite Host-owned "
        "allowlist of exact legacy read argv at the Runtime workspace root, "
        "with all other Git argv rejected. "
        "The primitive enforces shell execution policy, configured allow/ask lists, human approval, audit, and events."
    )
    args_schema = RunShellCommandArgs
    output_schema = RunShellCommandOutput
    policy = ToolPolicy(
        side_effects=True,
        idempotent=False,
        declared_permissions={"shell.execute"},
        timeout_s=None,
    )
    tags = ["shell", "external", "side_effect"]

    async def execute(self, args: RunShellCommandArgs, ctx: ToolContext) -> RunShellCommandOutput:
        runtime = ctx.runtime
        if runtime is None:
            raise ToolExecutionError("Runtime is unavailable.", code=ToolErrorCode.EXECUTION_ERROR)
        cwd = runtime.process.working_directory(ctx.pid)
        try:
            result = await runtime.shell.arun(ctx.pid, args.argv, timeout=args.timeout_s, cwd=cwd)
        except TimeoutError as exc:
            raise ToolExecutionError(
                "Shell command timed out.",
                code=ToolErrorCode.TIMEOUT,
                retryable=self.policy.idempotent,
                details={"argv": args.argv, "timeout_s": args.timeout_s},
            ) from exc
        stdout, stdout_truncated = _truncate(result.stdout, args.max_stdout_chars)
        stderr, stderr_truncated = _truncate(result.stderr, args.max_stderr_chars)
        return RunShellCommandOutput(
            argv=result.argv,
            cwd=cwd,
            returncode=result.returncode,
            stdout=stdout,
            stderr=stderr,
            stdout_truncated=result.stdout_truncated or stdout_truncated,
            stderr_truncated=result.stderr_truncated or stderr_truncated,
        )


def _truncate(value: str, limit: int) -> tuple[str, bool]:
    if len(value) <= limit:
        return value, False
    return value[:limit], True

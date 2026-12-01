"""Host selection of the coding process attached to a live human input channel."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Protocol

from agent_libos.config.defaults import is_coding_image
from agent_libos.llm.client import LLMTransientError
from agent_libos.models import AgentProcess, MaterializedContext, MessageProcessWait, ProcessStatus


class ProjectGuidanceHook(Protocol):
    """Host observations used when selecting and delivering coding-process input."""

    def root(self, pid: str) -> bool: ...
    def scoped_revision(self, pid: str) -> object | None: ...
    def pending_review(self, pid: str) -> set[str]: ...
    def current_versions(self, pid: str, context: MaterializedContext) -> dict[str, str] | None: ...
    def record_model_delivery(self, pid: str, refs: Iterable[str], messages: list[dict[str, Any]],
                              *, guide_digests: dict[str, tuple[str, str]] | None = None) -> None: ...


LEGACY_INTERACTIVE_SUFFIX = (
    "\n\nHost interactive completion contract: finish each user turn by reporting the result "
    "and asking what to do next via human_output, then block in receive_process_messages "
    "using the Host input filters below. The image's terminal review and exit sequence "
    "applies only when the human explicitly asks to end the session."
)

ATTACHED_MODE = "Host completion mode: interactive"
ONE_SHOT_MODE = "Host completion mode: one-shot"
CODING_COMPLETION_CONTRACT = (
    "The Host sets the completion mode on the final line of each process snapshot. "
    f"With '{ATTACHED_MODE}', completing a request keeps this process alive: "
    "report the result and ask what to do next with human_output, then block in "
    "receive_process_messages using the Host's input filters. The image's terminal "
    "review and process_exit sequence applies only when the human explicitly ends the session. "
    f"With '{ONE_SHOT_MODE}', follow the image's terminal review and exit sequence "
    "when the goal is complete."
)


@dataclass(frozen=True)
class CodingConversation:
    pid: str
    human: str
    channel: str
    boundary: AbstractContextManager
    workspace_tools: bool

    def instruction(self) -> str:
        receive = json.dumps({"sender": f"human:{self.human}", "channel": self.channel,
                              "block": True, "include_acked": False, "ack": True})
        workspace = (
            "For a focused change, use the coding workspace tools to find matching files, read just the "
            "lines around a match, and edit the observed version. "
            if self.workspace_tools else ""
        )
        return (
            "Host interactive completion contract for this turn. Treat the initial goal as the first request and each "
            f"new human message as the current request. {workspace}"
            "For a small follow-up, the previous messages and tool receipts are sufficient to track the work. "
            "Run the verification command specified by the user "
            "or applicable repository guidance directly with run_shell_command; its approval card "
            "handles permission. Use the observed failure and the check after the last edit as "
            "verification evidence. When finished, use human_output with its default output channel to summarize "
            "the changes and actual verification results, and ask what to do next in the user's language. "
            "Then call receive_process_messages with exactly " + receive + ". "
            "Work on returned messages. Let an empty mailbox block. For clarification use ask_human "
            f"with human={json.dumps(self.human)}. Use normal command approvals. Only when the user explicitly "
            "ends the session perform the cumulative completion review and call process_exit."
        )


_current: ContextVar[CodingConversation | None] = ContextVar("interactive_coding", default=None)


class InteractiveModelCallNotStarted(LLMTransientError):
    """The workbench detached before any provider dispatch."""


class InteractiveModelCalls:
    """Interrupt a workbench's pending model requests at detach, preserving its processes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._closed = False
        self._calls: dict[Callable[[], None], asyncio.AbstractEventLoop] = {}

    @contextmanager
    def attached(self) -> Iterator[None]:
        token = _model_calls.set(self)
        try:
            yield
        finally:
            _model_calls.reset(token)

    def interrupt(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for cancel, loop in self._calls.items():
                loop.call_soon_threadsafe(cancel)

    @property
    def detached(self) -> bool:
        with self._lock:
            return self._closed

    @contextmanager
    def request(self) -> Iterator[None]:
        task = asyncio.current_task()
        assert task is not None

        def cancel() -> None:
            # The model may have answered before the loop received the
            # callback. Never interrupt a subsequent tool or settlement.
            with self._lock:
                if cancel in self._calls:
                    task.cancel()

        with self._lock:
            if self._closed:
                raise InteractiveModelCallNotStarted("Workbench detached before model selection")
            self._calls[cancel] = asyncio.get_running_loop()
        try:
            yield
        except asyncio.CancelledError as exc:
            if self._closed:
                raise LLMTransientError("Workbench detached during model selection") from exc
            raise
        finally:
            with self._lock:
                del self._calls[cancel]


_model_calls: ContextVar[InteractiveModelCalls | None] = ContextVar("interactive_model_calls", default=None)


def interactive_model_request() -> AbstractContextManager:
    calls = _model_calls.get()
    return calls.request() if calls is not None else nullcontext()


def interactive_attachment() -> InteractiveModelCalls | None:
    """Return the Host that owns input and detach for the current execution."""
    return _model_calls.get()


def coding_root(process: AgentProcess, coding_image: str) -> bool:
    return is_coding_image(process.image_id, coding_image) and process.parent_pid is None and process.task_run_id is None


def workspace_coding_process(process: AgentProcess, coding_image: str) -> bool:
    """Older stores can bind the same coding image ID to its original tool table."""
    return is_coding_image(process.image_id, coding_image) and {
        "glob_files", "grep_files", "read_file_lines", "edit_text_file",
    }.issubset(process.tool_table)


@contextmanager
def interactive_coding(process: AgentProcess, coding_image: str, human: str, channel: str,
                       boundary: AbstractContextManager | None = None) -> Iterator[None]:
    selected = CodingConversation(process.pid, human, channel, boundary or nullcontext(),
                                  workspace_coding_process(process, coding_image))
    token = _current.set(selected if coding_root(process, coding_image) else None)
    try:
        yield
    finally:
        _current.reset(token)


def conversation_for(pid: str) -> CodingConversation | None:
    active = _current.get()
    return active if active and active.pid == pid else None


def waiting_for_input(process: AgentProcess, human: str, channel: str) -> bool:
    wait = process.wait_state
    if process.status != ProcessStatus.WAITING_EVENT or not isinstance(wait, MessageProcessWait):
        return False
    selected = {key: val for key, val in wait.filters.items() if val is not None}
    return selected == {"sender": f"human:{human}", "channel": channel}


def budget_stopped(process: AgentProcess) -> bool:
    return getattr(process.outcome, "code", None) == "resource_limit_exceeded"


def budget_summary(process: AgentProcess) -> str:
    usage = process.resource_usage
    return f"Budget exhausted ({usage.llm_calls} calls, {usage.llm_total_tokens} tokens) · /restart <new task>"

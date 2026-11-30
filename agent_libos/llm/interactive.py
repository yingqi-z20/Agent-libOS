"""Host selection of the coding process attached to a live human input channel."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass

from agent_libos.config.defaults import is_coding_image
from agent_libos.models import AgentProcess, MessageProcessWait, ProcessStatus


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

    def instruction(self) -> str:
        receive = json.dumps({"sender": f"human:{self.human}", "channel": self.channel,
                              "block": True, "include_acked": False, "ack": True})
        return (
            "Host interactive completion contract for this turn. Treat the initial goal as the first request and each "
            "new human message as the current request. For a focused change, use the coding workspace "
            "tools to find matching files, read just the lines around a match, and edit the observed version. "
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


def coding_root(process: AgentProcess, coding_image: str) -> bool:
    return is_coding_image(process.image_id, coding_image) and process.parent_pid is None and process.task_run_id is None


@contextmanager
def interactive_coding(process: AgentProcess, coding_image: str, human: str, channel: str,
                       boundary: AbstractContextManager | None = None) -> Iterator[None]:
    selected = CodingConversation(process.pid, human, channel, boundary or nullcontext())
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

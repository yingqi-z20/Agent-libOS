"""Bind a logical turn to Runtime evidence even when later turns reuse its PID."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agent_libos.llm.interactive import waiting_for_input
from agent_libos.models.human import is_committed_output
from agent_libos.models import AgentProcess, OperationRecord, ProcessMessageStatus
from .history import History, Turn

if TYPE_CHECKING:
    from agent_libos import Runtime


class TurnEvidence:
    def __init__(self, runtime: Runtime, history: History, *, human: str | None = None, channel: str = "tui") -> None:
        self._history = history
        self._messages = runtime.messages
        self._message_limit = min(runtime.config.tools.message_read_hard_limit,
                                  runtime.config.tools.message_filter_ids_hard_limit)
        self._human = human or runtime.config.runtime.default_human
        self._input_channel = channel
        self._output_channel = runtime.config.runtime.terminal_channel
        self._requests = runtime.human.requests
        self._evidence = runtime.uow.evidence
        self._limit = runtime.config.gui.snapshot_event_limit

    def _last_input(self, turn: Turn) -> str:
        refs = self._history.refs(turn.id)
        latest = max((r for k, r in refs if k == "input_at"), default=turn.created_at)
        ids = [r for k, r in refs if k == "user"]
        for start in range(0, len(ids), self._message_limit):
            messages = self._messages.list(turn.pid, include_acked=True, sender=f"human:{self._human}",
                                           channel=self._input_channel, message_ids=ids[start:start + self._message_limit],
                                           limit=self._message_limit)
            for message in messages:
                if message.status == ProcessMessageStatus.ACKED:
                    latest = max(latest, message.updated_at)
        return latest

    def handoff(self, turn: Turn, process: AgentProcess) -> list[tuple[str, str]]:
        if not waiting_for_input(process, self._human, self._input_channel):
            return []
        last_input_at = self._last_input(turn)
        waits = self._evidence.list_audit(actor=process.pid, action="process.message.wait", limit=1)
        if not waits or waits[0].timestamp < last_input_at:
            return []
        wait = waits[0]
        if (wait.decision.get("filters") != process.wait_state.filters or wait.decision.get("include_acked")
                or wait.decision.get("state_generation", process.state_generation) != process.state_generation):
            return []
        requests = self._requests.list(pid=process.pid, human=self._human, status="delivered",
                                       newest=True, limit=self._limit)
        for request in requests:
            if request.created_at < last_input_at:
                break
            if (is_committed_output(request) and request.payload.get("channel") == self._output_channel
                    and request.updated_at <= wait.timestamp):
                return [("handoff_output", request.request_id), ("handoff_wait", wait.record_id),
                        ("wait_generation", str(process.state_generation)), ("sealed_at", wait.timestamp)]
        return []

    def freeze(self, turn: Turn, pids: list[str]) -> list[tuple[str, str]]:
        refs = []
        for pid in pids:
            cursor = None
            while True:
                page = self._evidence.list_operations(pid=pid, limit=self._limit, cursor=cursor)
                for op in page:
                    if op.started_at < turn.created_at:
                        continue
                    if cursor is None and op.kind.value in {"llm_request", "tool_call"}:
                        refs.append(("operation", op.operation_id))
                    if op.name in {"tool.run_shell_command", "tool.edit_text_file"}:
                        refs.append(("coding_step", op.operation_id))
                if len(page) < self._limit or page[-1].started_at < turn.created_at:
                    break
                cursor = page[-1].operation_id
            for req in self._requests.list(pid=pid, newest=True, limit=self._limit):
                if req.created_at >= turn.created_at:
                    refs.append(("human_request", req.request_id))
        return refs

    def operations(self, turn: Turn, pid: str, refs: dict[str, list[str]]) -> list[OperationRecord]:
        if "sealed_at" in refs:
            ids = dict.fromkeys([*refs.get("operation", []), *refs.get("coding_step", [])])
            return [op for key in ids if (op := self._evidence.get_operation(key)) and op.pid == pid]
        return [op for op in self._evidence.list_operations(pid=pid, limit=self._limit)
                if op.started_at >= turn.created_at]

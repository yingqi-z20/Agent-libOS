"""Bind a logical turn to Runtime evidence even when later turns reuse its PID."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING

from agent_libos.llm.interactive import waiting_for_input
from agent_libos.models.human import is_committed_output
from agent_libos.models import AgentProcess, AuditRecord, HumanRequest, OperationRecord, ProcessMessageStatus
from agent_libos.utils.ids import utc_now
from .history import History, Turn
from .workspace import LabeledText, Snapshot, turn_diff

if TYPE_CHECKING:
    from agent_libos import Runtime


class TurnEvidence:
    def __init__(self, runtime: Runtime, history: History, *, human: str | None = None, channel: str = "tui") -> None:
        self._history = history
        self._process = runtime.process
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
        waits = self._evidence.list_audit(actor=process.pid, action="process.message.wait", limit=1)
        if not waits:
            return []
        wait = waits[0]
        if (wait.decision.get("filters") != process.wait_state.filters or wait.decision.get("include_acked")
                or wait.decision.get("state_generation", process.state_generation) != process.state_generation):
            return []
        return self.handoff_at(turn, wait, generation=process.state_generation)

    def handoff_at(self, turn: Turn, wait: AuditRecord, *, generation: int | None) -> list[tuple[str, str]]:
        last_input_at = self._last_input(turn)
        if wait.timestamp < last_input_at:
            return []
        requests = self._requests.list(pid=turn.pid, human=self._human, status="delivered",
                                       newest=True, limit=self._limit, created_through=wait.timestamp)
        for request in self._requests_in_window(turn.pid, requests, last_input_at, wait.timestamp):
            if is_committed_output(request) and request.payload.get("channel") == self._output_channel:
                refs = [("handoff_output", request.request_id), ("handoff_wait", wait.record_id),
                        ("sealed_at", wait.timestamp)]
                if generation is not None:
                    refs.append(("wait_generation", str(generation)))
                return refs
        return []

    def boundary(self, turn: Turn, process: AgentProcess) -> list[tuple[str, str]]:
        if process.status in self._process.TERMINAL_STATUSES:
            # Later resource accounting can advance process.updated_at. The
            # cleanup intent is created in the original terminal transaction.
            return [("sealed_at", self._process.terminal_cleanup_state(process.pid)["created_at"])]
        return self.handoff(turn, process)

    def turn_end(self, turn: Turn) -> str | None:
        sealed = dict(self._history.refs(turn.id)).get("sealed_at")
        if sealed or not turn.pid:
            return sealed
        return dict(self.boundary(turn, self._process.get(turn.pid))).get("sealed_at")

    def patch(self, turn: Turn, pids: list[str], before: Snapshot | None, after: Snapshot | None,
              *, through: str | None = None) -> LabeledText:
        if before is None or after is None or not (before.git and after.git):
            return turn_diff(before, after)
        read_events = getattr(self._evidence, "list_file_mutation_events", None)
        if read_events is None:
            return turn_diff(before, after, receipts_truncated=True)
        events = read_events(
            pids, since=turn.created_at, through=through or utc_now(), limit=self._limit + 1,
        )
        return turn_diff(before, after, write_events=events[:self._limit], receipts_truncated=len(events) > self._limit)

    def _delivered_in_window(self, pid: str, start: str, end: str) -> set[str]:
        ids = set()
        cursor = None
        while True:
            page = self._evidence.list_audit(actor=pid, action="human.output", limit=self._limit, before_record_id=cursor)
            ids.update(row.decision["request_id"] for row in page
                       if start <= row.timestamp <= end and row.decision.get("request_id"))
            if len(page) < self._limit or page[0].timestamp <= start:
                return ids
            cursor = page[0].record_id

    def _requests_in_window(
        self, pid: str, requests: Iterable[HumanRequest | None], start: str, end: str,
    ) -> Iterator[HumanRequest]:
        delivered = None
        for request in requests:
            if not request or request.pid != pid or not start <= request.created_at <= end:
                continue
            if request.payload.get("type") == "output":
                if not is_committed_output(request):
                    continue
                if request.updated_at > end:
                    # A subsequent presentation can also advance updated_at.
                    # Use the original, append-only delivery receipt in that case.
                    if delivered is None:
                        delivered = self._delivered_in_window(pid, start, end)
                    if request.request_id not in delivered:
                        continue
            yield request

    def sealed_requests(self, turn: Turn, pid: str, refs: dict[str, list[str]]) -> Iterator[HumanRequest]:
        requests = (self._requests.get(key) for key in refs.get("human_request", []))
        return self._requests_in_window(pid, requests, turn.created_at, min(refs["sealed_at"]))

    def freeze(self, turn: Turn, pids: list[str], *, through: str) -> list[tuple[str, str]]:
        refs = []
        for pid in pids:
            cursor = None
            while True:
                page = self._evidence.list_operations(pid=pid, limit=self._limit, cursor=cursor, started_through=through)
                for op in page:
                    if op.started_at < turn.created_at or (op.completed_at or op.updated_at) > through:
                        continue
                    if cursor is None and op.kind.value in {"llm_request", "tool_call"}:
                        refs.append(("operation", op.operation_id))
                    if op.completed_at and op.name in {"tool.run_shell_command", "tool.edit_text_file"}:
                        refs.append(("coding_step", op.operation_id))
                if len(page) < self._limit or page[-1].started_at < turn.created_at:
                    break
                cursor = page[-1].operation_id
            requests = self._requests.list(pid=pid, newest=True, limit=self._limit, created_through=through)
            refs.extend(("human_request", req.request_id)
                        for req in self._requests_in_window(pid, requests, turn.created_at, through))
        return refs

    def operations(self, turn: Turn, pid: str, refs: dict[str, list[str]]) -> list[OperationRecord]:
        if "sealed_at" in refs:
            ids = dict.fromkeys([*refs.get("operation", []), *refs.get("coding_step", [])])
            end = min(refs["sealed_at"])
            return [op for key in ids if (op := self._evidence.get_operation(key)) and op.pid == pid
                    and turn.created_at <= op.started_at <= end and (op.completed_at or op.updated_at) <= end]
        return [op for op in self._evidence.list_operations(pid=pid, limit=self._limit)
                if op.started_at >= turn.created_at]

"""Collect coding tool receipts for independent publication to the terminal."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from functools import partial
import json
from threading import RLock
from typing import Any

from agent_libos.capability.lease import reusable_capabilities_only
from agent_libos.models import DataFlowContext
from agent_libos.models.exceptions import CapabilityDenied
from agent_libos.tools.coding_feedback import command_status, result_snapshot
from .history import Turn
from .presentation import terminal_text


def _command_text(data: dict) -> str:
    truncated = [stream for stream in ("stdout", "stderr") if data[stream + "_truncated"]]
    lines = [f"cwd  {data['cwd']}", "argv  " + json.dumps(data["argv"], ensure_ascii=False),
             f"exit  {data['returncode']}", "truncated streams  " + (", ".join(truncated) or "none")]
    for stream in ("stdout", "stderr"):
        value = data[stream]
        if value or data[stream + "_truncated"]:
            lines.extend((stream, value))
            if data[stream + "_truncated"]:
                lines.append("[truncated]")
    return "\n".join(lines)


class ToolFeedback:
    def __init__(
        self, runtime: Any, history: Any,
        snapshot_display: Callable[[str, str, DataFlowContext], DataFlowContext | None], *,
        turn_for: Callable[[str, str], Turn | None] | None = None,
        turn_end: Callable[[Turn], str | None] | None = None,
    ) -> None:
        self._snapshot = partial(result_snapshot, runtime)
        self._manifests = runtime.authority_manifests
        self._turn_for = turn_for or self._tui_turn
        self._turn_end = turn_end
        self._get_operation = runtime.uow.evidence.get_operation
        self._history = history
        self._snapshot_display = snapshot_display
        self._limit = runtime.config.tools.message_body_max_chars
        self._max_live = runtime.config.gui.snapshot_event_limit
        self._live: OrderedDict[str, tuple[str, str, str, str, str]] = OrderedDict()
        self._lock = RLock()
        self._execution = runtime.tools.execution
        self._execution.coding_result_listener = self.capture

    def close(self) -> None:
        if self._execution.coding_result_listener == self.capture:
            self._execution.coding_result_listener = None
        self.clear()

    def clear(self) -> None:
        with self._lock:
            self._live.clear()

    def _detail(self, pid: str, oid: str, name: str, outcome: str) -> tuple[str, str, DataFlowContext] | None:
        observed = self._snapshot(pid, oid, name)
        if observed is None:
            return None
        payload, flow = observed
        data = payload.get("result") or {}
        status = command_status(outcome, payload) if name == "run_shell_command" else outcome
        if name == "edit_text_file" and "diff" in data:
            body = data["diff"] + ("\n[diff truncated]" if data["diff_truncated"] else "")
        elif name == "run_shell_command" and "returncode" in data:
            body = _command_text(data)
        elif status == "timeout" and outcome == "unknown":
            body = "Command timed out. Execution outcome unknown."
        else:
            body = status
        if len(body) > self._limit:
            body = body[:self._limit] + "\n[truncated]"
        return status, terminal_text(body), flow

    def _tui_turn(self, pid: str, started_at: str) -> Turn | None:
        manifest = self._manifests.get_for_process(pid)
        if manifest and manifest.issued_by == "tui.host":
            return self._history.turn_at(manifest.metadata.get("tui_session"), pid, started_at)
        return None

    def capture(self, pid: str, operation_id: str, name: str, result: Any, outcome: str) -> None:
        if not self._history.trusted or not result.result_handle:
            return
        op = self._get_operation(operation_id)
        if op is None or op.pid != pid:
            return
        turn = self._turn_for(pid, op.started_at)
        if turn is None or op.completed_at is None or not turn.created_at <= op.started_at <= op.completed_at:
            return
        end = self._turn_end(turn) if self._turn_end else None
        if end is not None and op.completed_at > end:
            return
        self._history.add_ref(turn.id, "coding_step", operation_id)
        if not self._history.step_in_window(turn.session_id, operation_id, op.started_at, op.completed_at, turn_id=turn.id):
            return
        args = pid, result.result_handle.oid, name, outcome
        with self._lock:
            self._live[operation_id] = (turn.id, *args)
            if len(self._live) > self._max_live:
                self._live.popitem(last=False)
        with reusable_capabilities_only():
            detail = self._detail(*args)
            if detail is None:
                return
            status, text, flow = detail
            try:
                frozen = self._snapshot_display(pid, f"{status}\n{text}", flow)
            except CapabilityDenied:
                return
        if frozen is not None:
            self._history.save_step(turn.id, operation_id, status, text, frozen)

    def _live_entry(
        self, session_id: str, operation_id: str, started_at: str, completed_at: str | None,
    ) -> tuple[str, str, str, str, str] | None:
        with self._lock:
            entry = self._live.get(operation_id)
        if entry and self._history.step_in_window(session_id, operation_id, started_at, completed_at,
                                                  turn_id=entry[0], turn_end=self._turn_end):
            return entry
        return None

    def is_live(self, session_id: str, operation_id: str) -> bool:
        op = self._get_operation(operation_id)
        return op is not None and self._live_entry(session_id, operation_id, op.started_at, op.completed_at) is not None

    def read(self, session_id: str, operation_id: str) -> tuple[str, str, DataFlowContext] | None:
        op = self._get_operation(operation_id)
        if op is None or not self._history.trusted:
            return None
        times = op.started_at, op.completed_at
        stored = self._history.load_step(session_id, operation_id, operation_times=times, turn_end=self._turn_end)
        if stored is not None:
            return stored
        entry = self._live_entry(session_id, operation_id, *times)
        if entry:
            return self._detail(*entry[1:])
        return None

"""Private per-turn review for an interactive CLI attached to an existing root."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING

from agent_libos.capability.lease import reusable_capabilities_only
from agent_libos.human.terminal import terminal_safe_text
from agent_libos.llm.interactive import coding_root, waiting_for_input
from agent_libos.models import ObjectRight, ProcessStatus
from agent_libos.models.exceptions import LibOSError
from agent_libos.utils.ids import new_id
from .tui.errors import WorkbenchInputError
from .tui.history import History, Turn, index_fingerprint
from .tui.presentation import TuiPresentation
from .tui.tool_feedback import ToolFeedback
from .tui.turn_context import add_history, user_flow
from .tui.turn_evidence import TurnEvidence
from .tui.workspace import Snapshot, capture_snapshot, turn_diff

if TYPE_CHECKING:
    from agent_libos import Runtime

_TERMINAL = {ProcessStatus.EXITED, ProcessStatus.FAILED, ProcessStatus.KILLED}


class CliCodingTurns:
    def __init__(self, runtime: Runtime, db: str | Path | None, human: str, channel: str) -> None:
        self._human = human
        self._channel = channel
        self._get_operation = runtime.uow.evidence.get_operation
        self._get_process = runtime.process.get
        self._manifest = runtime.authority_manifests.get_for_process
        self._coding_image = runtime.config.runtime.coding_image_id
        self._snapshot = partial(capture_snapshot, runtime)
        self._require = runtime.capability.require
        self._root = runtime.filesystem.resource_for(".")
        self._git = runtime.git.repository_resource
        self._send = runtime.human.send_process_message
        self._messages = runtime.messages
        self._requests = runtime.human.requests
        self._memory = runtime.memory
        self._object_flow = runtime.data_flow.context_from_object_snapshot
        self._carry_history = partial(add_history, runtime)
        self._retain = runtime.config.llm.persist_full_io
        self._live_turns: set[str] = set()
        self.guard = RLock()
        self.history = History(runtime.workspace_root, db, config=runtime.config,
                               index_scope=index_fingerprint("cli", human, channel))
        # This separate index may retain authorized receipts. Project authority
        # always comes from the selected CLI PID's actual grants.
        self.history.set_trusted(True)
        self.evidence = TurnEvidence(runtime, self.history, human=human, channel=channel)
        self.display = TuiPresentation(runtime, human=human, display_channel=runtime.config.runtime.terminal_channel)
        self.feedback = ToolFeedback(runtime, self.history, self.display.snapshot_tool_display, turn_for=self._owner)
        self.before: dict[str, Snapshot | None] = {}
        self.session_id: str | None = None
        self.selected: str | None = None

    def close(self) -> None:
        self.feedback.close()
        self.history.close()

    def _owner(self, pid: str, instant: str) -> Turn | None:
        if self.selected == pid and self.session_id:
            return self.history.turn_at(self.session_id, pid, instant)
        return None

    def _capture(self, pid: str, before: Snapshot | None = None) -> Snapshot | None:
        try:
            with reusable_capabilities_only():
                for resource in (self._root, self._git):
                    decision = self._require(pid, resource, "read", consume=False)
                    if decision.consume_capability_id is not None:
                        return None
                return self._snapshot(pid, baseline=before)
        except (LibOSError, OSError):
            return None

    def _context(self, session_id: str, recipient_turn: str):
        for turn in reversed(self.history.turns(session_id)):
            if turn.id == recipient_turn or (not self._retain and turn.id not in self._live_turns):
                continue
            records = []
            for kind, key in self.history.refs(turn.id):
                if kind == "user":
                    matches = self._messages.list(turn.pid, include_acked=True, message_ids=[key],
                                                  sender=f"human:{self._human}", channel=self._channel, limit=1)
                    for message in matches:
                        records.append((message.created_at, "user", key, message.body, user_flow(message)))
                elif kind == "handoff_output":
                    req = self._requests.get(key)
                    if req and req.pid == turn.pid and req.human == self._human:
                        if output := self.display.history_output(turn.pid, key):
                            records.append((req.created_at, "assistant", key, *output))
                elif kind == "goal":
                    try:
                        handle = self._memory.handle_for_oid(turn.pid, key, required_rights={ObjectRight.READ.value})
                        obj = self._memory.get_object(turn.pid, handle)
                    except LibOSError:
                        continue
                    if isinstance(obj.payload, dict) and isinstance(obj.payload.get("text"), str):
                        records.append((turn.created_at, "user", key, obj.payload["text"], self._object_flow(obj)))
            for _, role, key, text, flow in sorted(records, key=lambda r: r[0], reverse=True):
                yield role, key, text, flow

    def _start(self, pid: str, *, baseline: bool) -> Turn:
        p = self._get_process(pid)
        previous = self.history.boundary_turn(self.session_id, latest=True)
        turn = self.history.start_turn(self.session_id, new_id("turn"), p.llm_profile_id, kind="cli")
        self.history.bind_pid(turn.id, pid)
        if p.goal_oid and (not previous or previous.pid != pid):
            self.history.add_ref(turn.id, "goal", p.goal_oid)
        if previous and (previous.pid != pid or previous.id not in self._live_turns):
            self._carry_history(pid, p.llm_profile_id, self._context(self.session_id, turn.id))
        self._live_turns.add(turn.id)
        self.before[turn.id] = self._capture(pid) if baseline else None
        return self.history.get_turn(turn.id)

    def observe(self, pid: str) -> Turn | None:
        with self.guard:
            p = self._get_process(pid)
            if not coding_root(p, self._coding_image):
                self.selected = None
                return None
            self.selected = pid
            turn = self.history.latest_for_pid(pid)
            if turn is None:
                manifest = self._manifest(pid)
                previous = (self.history.latest_for_pid(manifest.metadata.get("previous_pid"))
                            if manifest and manifest.issued_by == "cli.interactive" else None)
                self.session_id = previous.session_id if previous else self.history.new_session(p.llm_profile_id).id
                turn = self._start(pid, baseline=not p.resource_usage.llm_calls and p.status not in _TERMINAL)
            self.session_id = turn.session_id
            if turn.status == "awaiting_input" or turn.status in {s.value for s in _TERMINAL}:
                return turn
            if p.status in _TERMINAL:
                status, refs = p.status.value, [("sealed_at", p.updated_at)]
            else:
                refs = self.evidence.handoff(turn, p)
                if not refs:
                    return turn
                status = "awaiting_input"
            before = self.before.get(turn.id)
            patch = turn_diff(before, self._capture(pid, before) if before is not None else None)
            self.history.save_patch(turn.id, patch.text, patch.flow)
            self.history.seal_turn(turn.id, status, refs + self.evidence.freeze(turn, [pid]))
            self.before.pop(turn.id, None)
            return self.history.get_turn(turn.id)

    def send(self, pid: str, body: str, **kwargs):
        with self.guard:
            turn = self.observe(pid)
            if turn and turn.status == "awaiting_input":
                p = self._get_process(pid)
                if (not waiting_for_input(p, self._human, self._channel)
                        or ("wait_generation", str(p.state_generation)) not in self.history.refs(turn.id)):
                    raise WorkbenchInputError("The recorded input wait changed. Review the process before restarting.")
                turn = self._start(pid, baseline=True)
            message = self._send(pid, body, **kwargs)
            if turn:
                self.history.add_ref(turn.id, "user", message.message_id)
                self.history.add_ref(turn.id, "input_at", message.created_at)
            return message

    def summaries(self) -> list[dict]:
        turns = self.history.turns(self.session_id) if self.session_id else []
        return [{"turn": i, "id": t.id, "pid": t.pid, "status": t.status,
                 "coding_steps": [ref for kind, ref in self.history.refs(t.id) if kind == "coding_step"]}
                for i, t in enumerate(turns, 1)]

    def review(self, pid: str, number: str) -> str:
        turn = self.observe(pid)
        if not turn:
            return "No coding turn selected"
        if number:
            turns = self.history.turns(turn.session_id)
            if len(number) > len(str(len(turns))) or not number.isascii() or not number.isdecimal() or not 0 < int(number) <= len(turns):
                return "Use /diff <turn number>"
            turn = turns[int(number) - 1]
        patch = self.history.load_patch(turn.id)
        if patch is None and turn.id in self.before:
            before = self.before[turn.id]
            result = turn_diff(before, self._capture(pid, before) if before else None)
            patch = result.text, result.flow
        lines = []
        if patch:
            lines.append(self.display.display(pid, *patch))
        else:
            lines.append("Turn patch unavailable under Host retention")
        for kind, ref in self.history.refs(turn.id):
            if kind == "coding_step":
                detail = self.feedback.read(turn.session_id, ref)
                if detail:
                    status, text, flow = detail
                    lines.append(self.display.display(pid, f"{status}\n{text}", flow))
                else:
                    op = self._get_operation(ref)
                    status = op.outcome.value if op and op.outcome else "unconfirmed"
                    lines.append(f"{ref} · {status} · result unavailable")
        return terminal_safe_text("\n".join(lines), multiline=True)

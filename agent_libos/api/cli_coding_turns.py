"""Private per-turn review for an interactive CLI attached to an existing root."""

from __future__ import annotations

from collections.abc import Iterator
from functools import partial
from pathlib import Path
from threading import RLock
from typing import Any, TYPE_CHECKING

from agent_libos.capability.lease import reusable_capabilities_only
from agent_libos.human.terminal import terminal_safe_text
from agent_libos.llm.interactive import coding_root, waiting_for_input
from agent_libos.models import (
    AgentProcess, AuditRecord, DataFlowContext, DataFlowOutcome, DataSink, ObjectOwnerKind, ObjectRight, ObjectType,
    ProcessMessage, ProcessStatus, Provenance,
)
from agent_libos.models.exceptions import LibOSError, ValidationError
from agent_libos.utils.ids import new_id, utc_now
from .interactive_coding import coding_process_tree
from .tui.errors import WorkbenchInputError
from .tui.history import History, Turn, index_fingerprint
from .tui.presentation import TuiPresentation
from .tui.tool_feedback import ToolFeedback
from .tui.turn_context import add_history, user_flow
from .tui.turn_evidence import TurnEvidence
from .tui.workspace import LabeledText, Snapshot, capture_snapshot

if TYPE_CHECKING:
    from agent_libos import Runtime

_TERMINAL = {ProcessStatus.EXITED, ProcessStatus.FAILED, ProcessStatus.KILLED}


class CliCodingTurns:
    def __init__(self, runtime: Runtime, db: str | Path | None, human: str, channel: str) -> None:
        self._human = human
        self._channel = channel
        self._get_operation = runtime.uow.evidence.get_operation
        self._wait_transitions = runtime.uow.evidence.list_message_wait_transitions
        self._audit_page_size = runtime.config.gui.snapshot_event_limit
        self._operations = runtime.operations
        self._get_process = runtime.process.get
        self._scope = partial(coding_process_tree, runtime.uow.processes.list_child_processes)
        self._transaction = runtime.uow.transaction
        self._manifest = runtime.authority_manifests.get_for_process
        self._coding_image = runtime.config.runtime.coding_image_id
        self._snapshot = partial(capture_snapshot, runtime)
        self._has_limit = runtime.resources.has_limit
        self._observe_resources = runtime.resources.cli_workspace_observation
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
        self._goal_owner = new_id("cli_transcript")
        self._goal_snapshots: dict[str, tuple[str, DataFlowContext]] = {}
        self._profile_identity = runtime.llms.profile_identity_sha256
        self._classify = runtime.data_flow.classify_egress_snapshot
        self.guard = RLock()
        self.history = History(runtime.workspace_root, db, config=runtime.config, runtime=runtime,
                               index_scope=index_fingerprint("cli", human, channel))
        # This separate index may retain authorized receipts. Project authority
        # always comes from the selected CLI PID's actual grants.
        self.history.set_trusted(True)
        self.evidence = TurnEvidence(runtime, self.history, human=human, channel=channel)
        self.display = TuiPresentation(runtime, human=human, display_channel=runtime.config.runtime.terminal_channel)
        self.feedback = ToolFeedback(runtime, self.history, self.display.snapshot_tool_display,
                                     turn_for=self._owner, turn_end=self.evidence.turn_end)
        self.before: dict[str, Snapshot | None] = {}
        self.session_id: str | None = None
        self.selected: str | None = None

    def close(self) -> None:
        try:
            self.feedback.close()
        finally:
            self.history.close()
            self._memory.release_owner(ObjectOwnerKind.RUNTIME, self._goal_owner, actor="cli.host",
                                       reason="cli transcript closed")
            self._goal_snapshots.clear()

    def _owner(self, pid: str, instant: str) -> Turn | None:
        root = self.selected
        if root and self.session_id and (pid == root or pid in self._scope(root)):
            return self.history.turn_at(self.session_id, root, instant)
        return None

    def _capture(self, turn: Turn, before: Snapshot | None = None) -> Snapshot | None:
        pid = turn.pid
        try:
            if self._has_limit(pid, "max_external_read_bytes"):
                self.history.add_ref(turn.id, "snapshot_skipped", "finite_read_budget")
                return None
            if any(self._has_limit(pid, limit) for limit in (
                "max_subprocess_wall_seconds", "max_subprocess_cpu_seconds", "max_subprocess_memory_bytes",
            )):
                self.history.add_ref(turn.id, "snapshot_skipped", "finite_subprocess_budget")
                return None
            with (self._operations.detached(),
                  self._operations.scope(kind="runtime", actor="cli.host", pid=pid, name="cli.workspace_snapshot"),
                  self._observe_resources(pid),
                  reusable_capabilities_only()):
                for resource in (self._root, self._git):
                    decision = self._require(pid, resource, "read", consume=False)
                    if decision.consume_capability_id is not None:
                        return None
                return self._snapshot(pid, baseline=before)
        except (LibOSError, OSError, UnicodeError):
            return None

    def _patch(self, turn: Turn, *, through: str | None = None, historical: bool = False) -> LabeledText:
        before = self.before.get(turn.id)
        after = self._capture(turn, before) if before is not None and not historical else None
        refs = self.history.refs(turn.id)
        if ("snapshot_skipped", "finite_read_budget") in refs:
            return LabeledText("[turn baseline unavailable: finite external read budget]", DataFlowContext())
        if ("snapshot_skipped", "finite_subprocess_budget") in refs:
            return LabeledText("[turn baseline unavailable: finite subprocess budget]", DataFlowContext())
        return self.evidence.patch(turn, self._scope(turn.pid), before, after, through=through)

    def _goal(self, pid: str, oid: str) -> tuple[str, DataFlowContext] | None:
        try:
            handle = self._memory.handle_for_oid(pid, oid, required_rights={ObjectRight.READ.value})
            obj = self._memory.get_object(pid, handle)
        except LibOSError:
            return None
        if isinstance(obj.payload, dict) and isinstance(obj.payload.get("text"), str):
            return obj.payload["text"], self._object_flow(obj)
        return None

    def _remember_goal(self, process: AgentProcess) -> None:
        """Keep an authorized immutable launch input for the lifetime of this attachment."""
        oid = process.goal_oid
        if not oid or oid in self._goal_snapshots or process.status in _TERMINAL:
            return
        try:
            with reusable_capabilities_only(), self._memory.ownership_locked(), self._transaction():
                handle = self._memory.handle_for_oid(process.pid, oid, required_rights={ObjectRight.READ.value})
                obj = self._memory.get_object(process.pid, handle)
                # A host-supplied handle can refer to arbitrary source material
                # with an independent lifetime. Retain only the literal launch goal.
                if (obj.type != ObjectType.GOAL or not obj.immutable or obj.owner_id != process.pid
                        or obj.provenance.created_from_action != "process.goal" or obj.provenance.parent_oids
                        or not isinstance(obj.payload, dict) or not isinstance(obj.payload.get("text"), str)):
                    return
                sink = DataSink(f"llm:{process.llm_profile_id}", self._profile_identity(process.llm_profile_id))
                if self._classify(sink=sink, context=self._object_flow(obj)) != DataFlowOutcome.ALLOW:
                    return
                copy = self._memory.create_object(
                    process.pid, ObjectType.MESSAGE, {"text": obj.payload["text"]}, metadata=obj.metadata,
                    provenance=Provenance(created_from_action="cli.goal_history", parent_oids=[oid]),
                    owner_kind=ObjectOwnerKind.RUNTIME, owner_id=self._goal_owner,
                )
                snapshot = self._memory.get_object(process.pid, copy)
                self._goal_snapshots[oid] = obj.payload["text"], self._object_flow(snapshot)
        except LibOSError:
            return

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
                    goal = self._goal(turn.pid, key)
                    if not goal and self._get_process(turn.pid).status in _TERMINAL:
                        goal = self._goal_snapshots.get(key)
                    if goal:
                        records.append((turn.created_at, "user", key, *goal))
            for _, role, key, text, flow in sorted(records, key=lambda r: r[0], reverse=True):
                yield role, key, text, flow

    def _start(self, pid: str, *, baseline: bool, pending_input: tuple[str, str] | None = None) -> Turn:
        p = self._get_process(pid)
        previous = self.history.boundary_turn(self.session_id, latest=True)
        turn = self.history.start_turn(self.session_id, new_id("turn"), p.llm_profile_id, kind="cli")
        self.history.bind_pid(turn.id, pid, pending_input=pending_input)
        if p.goal_oid and (not previous or previous.pid != pid):
            self.history.add_ref(turn.id, "goal", p.goal_oid)
        if previous and (previous.pid != pid or previous.id not in self._live_turns):
            self._carry_history(pid, p.llm_profile_id, self._context(self.session_id, turn.id))
        self._live_turns.add(turn.id)
        bound = self.history.get_turn(turn.id)
        self.before[turn.id] = self._capture(bound) if baseline else None
        return bound

    def observe(self, pid: str) -> Turn | None:
        with self.guard:
            p = self._get_process(pid)
            if not coding_root(p, self._coding_image):
                self.selected = None
                return None
            if self.selected != pid:
                self._remember_goal(p)
            self.selected = pid
            turn = self.history.latest_for_pid(pid, skip_not_started=True)
            if turn is None:
                manifest = self._manifest(pid)
                previous = (self.history.latest_for_pid(manifest.metadata.get("previous_pid"))
                            if manifest and manifest.issued_by == "cli.interactive" else None)
                self.session_id = previous.session_id if previous else self.history.new_session(p.llm_profile_id).id
                turn = self._start(pid, baseline=not p.resource_usage.llm_calls and p.status not in _TERMINAL)
            self.session_id = turn.session_id
            if turn.status == "unknown":
                if not self._recover_input(turn):
                    return turn
                turn = self.history.get_turn(turn.id)
            if turn.status in {s.value for s in _TERMINAL}:
                return turn
            refs = dict(self.history.refs(turn.id))
            if turn.status == "awaiting_input" and refs.get("wait_generation") == str(p.state_generation):
                return turn
            turn = self._reconcile_external_wakes(pid, turn, refs)
            if turn.status == "awaiting_input":
                return turn
            refs = self.evidence.boundary(turn, p)
            if not refs:
                return turn
            status = p.status.value if p.status in _TERMINAL else "awaiting_input"
            self._seal(turn, status, refs)
            return self.history.get_turn(turn.id)

    def _reconcile_external_wakes(self, pid: str, turn: Turn, refs: dict[str, str]) -> Turn:
        for wait, message in self._external_wakes(pid, refs.get("sealed_at", turn.created_at)):
            if turn.status == "awaiting_input":
                if refs.get("handoff_wait") != wait.record_id:
                    continue
            else:
                handoff = self.evidence.handoff_at(turn, wait, generation=wait.decision.get("state_generation"))
                if not handoff:
                    continue
                self._seal(turn, "awaiting_input", handoff, historical=True)
            turn = self.history.record_cli_wake(turn, message.message_id, message.created_at)
            refs = dict(self.history.refs(turn.id))
        return turn

    def _seal(self, turn: Turn, status: str, refs: list[tuple[str, str]], *, historical: bool = False) -> None:
        end = dict(refs)["sealed_at"]
        patch = self._patch(turn, through=end, historical=historical)
        self.history.save_patch(turn.id, patch.text, patch.flow)
        refs.extend(self.evidence.freeze(turn, self._scope(turn.pid), through=end))
        self.history.seal_turn(turn.id, status, refs)
        self.before.pop(turn.id, None)

    def _external_wakes(self, pid: str, since: str) -> Iterator[tuple[AuditRecord, ProcessMessage]]:
        through = utc_now()
        cursor = None
        wait = None
        expected = {"sender": f"human:{self._human}", "channel": self._channel}
        while True:
            page = self._wait_transitions(pid, since=since, through=through, after=cursor, limit=self._audit_page_size)
            for record in page:
                filters = {k: v for k, v in record.decision.get("filters", {}).items() if v is not None}
                if record.action == "process.message.wait":
                    wait = record if filters == expected and not record.decision.get("include_acked") else None
                    continue
                if wait is not None and filters == expected:
                    messages = self._messages.list(pid, include_acked=True, message_ids=[record.decision["message_id"]],
                                                   **expected, limit=1)
                    if messages and messages[0].created_at >= wait.timestamp:
                        yield wait, messages[0]
                wait = None
            if len(page) < self._audit_page_size:
                return
            cursor = (page[-1].timestamp, page[-1].record_id)

    def _confirm_input(self, turn: Turn, message: ProcessMessage) -> None:
        self.history.seal_turn(turn.id, "running", [("user", message.message_id), ("input_at", message.created_at)])

    def _recover_input(self, turn: Turn) -> bool:
        refs = dict(self.history.refs(turn.id))
        correlation = refs.get("delivery")
        if not correlation:
            return False
        found = self._messages.list(turn.pid, include_acked=True, correlation_id=correlation,
                                    sender=f"human:{self._human}", channel=self._channel, limit=2)
        if (len(found) != 1 or found[0].created_at < turn.created_at
                or refs.get("input_hash") != index_fingerprint(correlation, found[0].body)):
            return False
        self._confirm_input(turn, found[0])
        return True

    def send(self, pid: str, body: str, **kwargs: Any) -> ProcessMessage:
        with self.guard:
            try:
                self._messages.validate_body(body)
            except ValidationError as exc:
                raise WorkbenchInputError("Message exceeds the configured length limit.") from exc
            turn = self.observe(pid)
            if turn and turn.status == "unknown":
                raise WorkbenchInputError("Prior input delivery is unconfirmed. Review the turn before restarting.")
            if turn and turn.status == "awaiting_input":
                p = self._get_process(pid)
                if (not waiting_for_input(p, self._human, self._channel)
                        or ("wait_generation", str(p.state_generation)) not in self.history.refs(turn.id)):
                    raise WorkbenchInputError("The recorded input wait changed. Review the process before restarting.")
                correlation = kwargs.get("correlation_id") or new_id("cli_input")
                kwargs["correlation_id"] = correlation
                turn = self._start(pid, baseline=True, pending_input=(correlation, index_fingerprint(correlation, body)))
                try:
                    message = self._send(pid, body, **kwargs)
                except ValidationError as exc:
                    self.history.finish(turn.id, "not_started")
                    self.before.pop(turn.id, None)
                    raise WorkbenchInputError("The message was rejected before delivery.") from exc
                self._confirm_input(turn, message)
                return message
            message = self._send(pid, body, **kwargs)
            if turn:
                self.history.add_ref(turn.id, "user", message.message_id)
                self.history.add_ref(turn.id, "input_at", message.created_at)
            return message

    def summaries(self) -> list[dict]:
        turns = self.history.turns(self.session_id) if self.session_id else []
        return [{"turn": i, "id": t.id, "pid": t.pid, "status": t.status,
                 "coding_steps": list(self._coding_steps(t))}
                for i, t in enumerate(turns, 1)]

    def _coding_steps(self, turn: Turn) -> Iterator[str]:
        for kind, key in self.history.refs(turn.id):
            if kind == "coding_step" and (op := self._get_operation(key)) is not None:
                if self.history.step_in_window(turn.session_id, key, op.started_at, op.completed_at, turn_id=turn.id):
                    yield key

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
            result = self._patch(turn)
            patch = result.text, result.flow
        lines = []
        if patch:
            lines.append(self.display.display(pid, *patch))
        else:
            lines.append("Turn patch unavailable under Host retention")
        for ref in self._coding_steps(turn):
            detail = self.feedback.read(turn.session_id, ref)
            if detail:
                status, text, flow = detail
                lines.append(self.display.display(pid, f"{status}\n{text}", flow))
            else:
                op = self._get_operation(ref)
                status = op.outcome.value if op and op.outcome else "unconfirmed"
                lines.append(f"{ref} · {status} · result unavailable")
        return terminal_safe_text("\n".join(lines), multiline=True)

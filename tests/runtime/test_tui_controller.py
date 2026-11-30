"""Exercise turn admission and recovery without a network model or scheduler race."""

from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest

from agent_libos import Runtime
from agent_libos.api.tui.controller import Workbench
from agent_libos.api.tui.errors import SubmissionNotStarted, WorkbenchInputError
from agent_libos.api.tui.history import History
from agent_libos.config import DEFAULT_CONFIG
from agent_libos.models import DataFlowOutcome, EventType, ProcessSignal, ProcessStatus
from agent_libos.models.process import ResourceUsage
from agent_libos.models.exceptions import ProcessError, ProcessMessageWaitRequired, ProcessWaitRequired
from agent_libos.substrate import LocalResourceProviderSubstrate
from tests.providers.test_tui_workbench import _workbench


@contextmanager
def _runtime(project: Path, *, retain: bool = True) -> Iterator[tuple[Runtime, History]]:
    config = replace(DEFAULT_CONFIG, llm=replace(DEFAULT_CONFIG.llm, persist_full_io=retain))
    substrate = LocalResourceProviderSubstrate(project)
    substrate.human.output_sink = lambda _text: None
    runtime = Runtime.open("local", substrate=substrate, config=config)
    history = History(project, "local", config=config)
    try:
        yield runtime, history
    finally:
        runtime.close()
        history.close()


def test_queue_dedup_and_stop_are_scoped_to_admitted_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _runtime(tmp_path) as (rt, history):
        bench = Workbench(rt, history)
        try:
            bench.set_trust(True)
            monkeypatch.setattr(bench, "_schedule", lambda _turn: None)
            turn_id = bench.submit("first input", request_id="first")
            pid = history.get_turn(turn_id).pid
            foreign = rt.process.spawn(goal="another application")
            rt.human.send_process_message(pid, "external host input", channel="tui")
            assert bench.submit("also cover empty inputs", request_id="extra") == turn_id
            assert bench.submit("also cover empty inputs", request_id="extra") == turn_id
            with pytest.raises(WorkbenchInputError, match="different message"):
                bench.submit("conflicting content", request_id="extra")
            inputs = [item["text"] for item in bench.snapshot()["items"] if item["kind"] == "user"]
            assert inputs == ["first input", "also cover empty inputs"]
            assert len([msg for msg in rt.messages.list(pid) if msg.body == inputs[-1]]) == 1
            bench.stop()
            assert history.get_turn(turn_id).status == "killed"
            assert rt.process.get(foreign).status == ProcessStatus.RUNNABLE
        finally:
            bench.close()


def test_stale_stop_never_cancels_another_session_or_turn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with _runtime(tmp_path) as (rt, history):
        bench = Workbench(rt, history)
        try:
            bench.set_trust(True)
            monkeypatch.setattr(bench, "_schedule", lambda _turn: None)
            first = bench.submit("First session")
            assert bench.snapshot()["active_turn_id"] == first
            bench.new_session()
            second = bench.submit("Second session")
            pid = history.get_turn(second).pid
            bench.stop(first)
            assert rt.process.get(pid).status == ProcessStatus.RUNNABLE
            assert not any(event.type == EventType.PROCESS_SIGNAL and event.payload.get("signal") == "cancel"
                           for event in rt.events.list(target=pid))
            bench.stop(second)
            assert bench.snapshot()["active_turn_id"] is None
            assert any(record.action == "process.signal" and record.decision.get("signal") == "cancel"
                       for record in rt.audit.trace(target=f"process:{pid}"))
            successor = bench.submit("/restart Start again")
            bench.stop(second)
            assert rt.process.get(history.get_turn(successor).pid).status == ProcessStatus.RUNNABLE
        finally:
            bench.close()


def test_reconcile_validates_finished_pids_against_authoritative_store(tmp_path: Path) -> None:
    with _runtime(tmp_path) as (rt, history):
        profile_id = rt.config.llm.default_profile_id
        session = history.new_session(profile_id)
        other_pid = rt.process.spawn(goal="another project")
        for turn_id, pid in (("orphan", "pid_missing"), ("foreign", other_pid)):
            history.start_turn(session.id, turn_id, profile_id)
            history.bind_pid(turn_id, pid)
            history.finish(turn_id, "exited")
        bench = Workbench(rt, history)
        try:
            bench.set_trust(True)
            assert all(t.status == "unavailable" for t in history.turns(session.id))
            snap = bench.snapshot()
            assert all(item["text"] == "unavailable" for item in snap["items"])
            assert not snap["requests"]
            assert rt.process.get(other_pid).status == ProcessStatus.RUNNABLE
        finally:
            bench.close()


def test_unretained_initial_prompt_has_no_transcript_mailbox_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _runtime(tmp_path, retain=False) as (rt, history):
        bench = Workbench(rt, history)
        try:
            bench.set_trust(True)
            monkeypatch.setattr(bench, "_schedule", lambda _turn: None)
            turn = bench.submit("nonretained-first", request_id="original")
            assert not rt.messages.list(history.get_turn(turn).pid, include_acked=True)
            assert "nonretained-first" in [i["text"] for i in bench.snapshot()["items"]]
            assert bench.submit("nonretained-first", request_id="original") == turn
            bench.stop()
        finally:
            bench.close()
        recovered = Workbench(rt, history)
        try:
            assert "nonretained-first" not in str(recovered.snapshot())
            assert recovered.submit("nonretained-first", request_id="original") == turn
        finally:
            recovered.close()


def test_follow_up_after_lost_ack_uses_existing_runtime_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _runtime(tmp_path) as (rt, history):
        bench = Workbench(rt, history)
        try:
            bench.set_trust(True)
            monkeypatch.setattr(bench, "_schedule", lambda _turn: None)
            turn_id = bench.submit("first", request_id="attempt")
            pid = history.get_turn(turn_id).pid
            add_ref = history.add_ref

            def lose_receipt(turn: str, kind: str, ref: str) -> None:
                if kind == "user":
                    raise OSError("private index write interrupted")
                add_ref(turn, kind, ref)

            with monkeypatch.context() as fault:
                fault.setattr(history, "add_ref", lose_receipt)
                with pytest.raises(OSError, match="interrupted"):
                    bench.submit("follow-up", request_id="additional")
            assert bench.submit("follow-up", request_id="additional") == turn_id
            assert len([m for m in rt.messages.list(pid) if m.body == "follow-up"]) == 1
            assert "follow-up" in [i["text"] for i in bench.snapshot()["items"]]
        finally:
            bench.close()


def test_changed_attachment_version_is_marked_and_new_bytes_are_excluded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "recipe.txt").write_text("version one\n", encoding="utf-8")
    with _runtime(tmp_path) as (rt, history):
        bench = Workbench(rt, history)
        try:
            bench.set_trust(True)
            monkeypatch.setattr(bench, "_schedule", lambda _turn: None)
            first = bench.submit("Review @recipe.txt")
            bench.stop()
            (tmp_path / "recipe.txt").write_text("external replacement\n", encoding="utf-8")
            second = bench.submit("Review the original file again")
            turn = history.get_turn(second)
            entries = list(bench._context(turn.session_id, second, turn.pid))
            assert any(role == "file_reference" and "unavailable" in text for role, _, text, _ in entries)
            assert not any("external replacement" in text for _, _, text, _ in entries)
            assert first != second
        finally:
            bench.close()


def test_reopening_partial_admission_does_not_schedule_an_incomplete_goal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _runtime(tmp_path) as (rt, history):
        bench = Workbench(rt, history)
        try:
            bench.set_trust(True)
            session = history.sessions()[0]
            turn = history.start_turn(session.id, "interrupted-intent", session.profile_id)
            pid = rt.process.spawn(
                image=rt.config.runtime.coding_image_id,
                goal="not fully admitted",
                authority_manifest=bench.operations.manifest({"tui_session": session.id, "tui_turn": turn.id}),
            )
            # Crash occurred before the private index learned the PID or confirmed
            # attachment and history admission.
        finally:
            bench.close()
        scheduled = []
        monkeypatch.setattr(Workbench, "_schedule", lambda _bench, key: scheduled.append(key))
        opened = Workbench(rt, history)
        try:
            recovered = history.get_turn(turn.id)
            assert recovered.pid == pid
            assert recovered.status == "unknown"
            assert not scheduled
            assert not rt.store.list_llm_calls()
        finally:
            opened.close()


def test_confirmed_unstarted_turn_preserves_its_receipt_across_reopen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import closing

    with _runtime(tmp_path) as (rt, history):
        scheduled = []
        monkeypatch.setattr(Workbench, "_schedule", lambda _bench, key: scheduled.append(key))
        draft = "Review @source.txt"
        with closing(Workbench(rt, history)) as bench:
            bench.set_trust(True)
            with pytest.raises(SubmissionNotStarted):
                bench.submit(draft, request_id="first")
            turn, = history.turns(history.active_session().id)
            assert turn.status == "not_started"
            assert not scheduled
        (tmp_path / "source.txt").write_text("ready\n", encoding="utf-8")
        with closing(Workbench(rt, history)) as bench:
            with pytest.raises(SubmissionNotStarted):
                bench.submit(draft, request_id="first")
            result = bench.submit(draft, request_id="another-try")
            assert bench.submit(draft, request_id="another-try") == result
            assert scheduled == [result]


@pytest.mark.parametrize("old_root_terminal", [False, True])
def test_refused_follow_up_keeps_the_parked_pid_and_restart_stops_its_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, old_root_terminal: bool,
) -> None:
    with _runtime(tmp_path) as (rt, history), closing(Workbench(rt, history)) as bench:
        monkeypatch.setattr(bench, "_schedule", lambda _key: None)
        bench.set_trust(True)
        first = bench.submit("original request")
        pid = history.get_turn(first).pid
        rt.human.output(pid, "Finished the first request. What next?")
        with pytest.raises(ProcessMessageWaitRequired):
            rt.messages.receive(pid, block=True, channel="tui", sender="human:owner")
        bench._finish_turn(history.get_turn(first))
        assert bench.snapshot()["status"] == "awaiting_input"
        original = rt.process.get(pid)
        profile = rt.llms.profile(original.llm_profile_id)
        rt.llms.register_profile("second", replace(profile, model="second"))
        bench.select_model("second")

        def refuse_attachment(*_args):
            raise WorkbenchInputError("Attachment unavailable")

        with monkeypatch.context() as refusal:
            refusal.setattr(bench, "_attach", refuse_attachment)
            with pytest.raises(SubmissionNotStarted):
                bench.submit("Review another file")
        current = rt.process.get(pid)
        assert (current.status, current.state_generation, current.llm_profile_id) == (
            original.status, original.state_generation, original.llm_profile_id
        )
        assert not rt.store.list_audit(actor="tui.host", action="tui.model.select")
        follow = bench.submit("Continue")
        assert history.get_turn(follow).pid == pid
        child = rt.process.spawn_child(pid, "delegated work")
        grandchild = rt.process.spawn_child(child, "nested work")
        foreign = rt.process.spawn(goal="independent work")
        pending = rt.messages.receive(pid, channel="tui", sender="human:owner")
        rt.messages.ack(pid, [m.message_id for m in pending])
        rt.human.output(pid, "Ready for new instructions")
        with pytest.raises(ProcessMessageWaitRequired):
            rt.messages.receive(pid, block=True, channel="tui", sender="human:owner")
        bench._finish_turn(history.get_turn(follow))
        assert bench.snapshot()["status"] == "awaiting_input"
        if old_root_terminal:
            rt.process.cancel(pid, "Host stopped the previous root")
        original_cancel = rt.process.cancel
        published = []

        def cancel_with_pending_launch(target: str, reason: str) -> None:
            if target == grandchild and not published:
                published.append(rt.process.spawn_child(grandchild, "already scheduled work"))
            original_cancel(target, reason)

        monkeypatch.setattr(rt.process, "cancel", cancel_with_pending_launch)
        restarted = bench.submit("/restart Fresh task")
        assert published
        assert all(rt.process.get(old).status == ProcessStatus.KILLED for old in (pid, child, grandchild, *published))
        assert all(rt.process.get(runnable).status == ProcessStatus.RUNNABLE
                   for runnable in (foreign, history.get_turn(restarted).pid))


def test_reopen_advances_admitted_turn_with_runnable_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduled = []
    monkeypatch.setattr(Workbench, "_schedule", lambda _bench, key: scheduled.append(key))
    with _runtime(tmp_path) as (rt, history):
        with closing(Workbench(rt, history)) as bench:
            bench.set_trust(True)
            turn_id = bench.submit("Wait for an assistant")
            pid = history.get_turn(turn_id).pid
            child = rt.process.spawn_child(pid, "continue this child")
            with pytest.raises(ProcessWaitRequired):
                rt.process.wait(pid, child)
        scheduled.clear()
        with closing(Workbench(rt, history)):
            assert scheduled == [turn_id]


@pytest.mark.parametrize("interrupted", [False, True], ids=["cleanup-error", "reopen"])
def test_restart_retries_the_original_tree_before_releasing_a_successor(tmp_path, monkeypatch, interrupted):
    scheduled = []
    monkeypatch.setattr(Workbench, "_schedule", lambda _bench, key: scheduled.append(key))
    project, state = tmp_path / "project", tmp_path / "host"
    project.mkdir()
    state.mkdir(mode=0o700)
    open_workbench = partial(_workbench, project, state)
    with open_workbench() as (bench, rt):
        history = bench.history
        bench.set_trust(True)
        first = bench.submit("first task")
        pid = history.get_turn(first).pid
        child = rt.process.spawn_child(pid, "pending child")
        rt.process.cancel(pid, "Host stopped the original root")
        bench._finish_turn(history.get_turn(first))
        cancel = rt.process.cancel

        def interrupt_retirement(target, reason):
            if target == child:
                candidate = history.boundary_turn(history.active_session().id, latest=True)
                assert candidate.kind == "restart"
                assert rt.process.get(candidate.pid).status == ProcessStatus.PAUSED
                assert candidate.pid not in rt.scheduler.runnable_pids()
                assert rt.run_process_once(candidate.pid)["skipped"]
                if interrupted:
                    raise KeyboardInterrupt
                raise ProcessError("child temporarily busy")
            cancel(target, reason)

        with monkeypatch.context() as fault:
            fault.setattr(rt.process, "cancel", interrupt_retirement)
            with pytest.raises(KeyboardInterrupt if interrupted else SubmissionNotStarted):
                bench.submit("/restart next task", request_id="attempt")
        failed = history.boundary_turn(history.active_session().id, latest=True)
        assert failed.id not in scheduled
        assert rt.process.get(child).status == ProcessStatus.RUNNABLE

    with open_workbench() as (bench, rt):
        history = bench.history
        assert history.get_turn(failed.id).status == "not_started"
        assert rt.process.get(failed.pid).status == ProcessStatus.KILLED
        with pytest.raises(SubmissionNotStarted):
            bench.submit("/restart next task", request_id="attempt")
        fresh = bench.submit("/restart next task", request_id="retry")
        assert bench.submit("/restart next task", request_id="retry") == fresh
        assert rt.process.get(child).status == ProcessStatus.KILLED
        assert rt.process.terminal_cleanup_state(child)["state"] == "completed"
        assert history.get_turn(fresh).pid in rt.scheduler.runnable_pids()
        assert scheduled == [first, fresh]


def test_reopen_releases_only_the_admitted_restart_pause(tmp_path, monkeypatch):
    scheduled = []
    monkeypatch.setattr(Workbench, "_schedule", lambda _bench, key: scheduled.append(key))
    project, state = tmp_path / "project", tmp_path / "host"
    project.mkdir()
    state.mkdir(mode=0o700)
    open_workbench = partial(_workbench, project, state)
    with open_workbench() as (bench, rt):
        history = bench.history
        bench.set_trust(True)
        first = bench.submit("first task")
        bench.stop()
        with monkeypatch.context() as fault:
            def interrupted_resume(*_args, **_kwargs):
                raise KeyboardInterrupt

            fault.setattr(rt.process, "resume", interrupted_resume)
            with pytest.raises(KeyboardInterrupt):
                bench.submit("/restart new task", request_id="retry")
        candidate = history.boundary_turn(history.active_session().id, latest=True)
        assert rt.process.get(candidate.pid).status == ProcessStatus.PAUSED
        assert ("admitted", candidate.id) in history.refs(candidate.id)

    with open_workbench() as (bench, rt):
        assert rt.process.get(candidate.pid).status == ProcessStatus.RUNNABLE
        assert bench.submit("/restart new task", request_id="retry") == candidate.id
        assert scheduled == [first, candidate.id]
        rt.process.pause(candidate.pid, "Host paused for another reason")
    with open_workbench() as (bench, rt):
        assert rt.process.get(candidate.pid).status == ProcessStatus.PAUSED
        assert scheduled == [first, candidate.id]


@pytest.mark.parametrize("fault_phase", ["resume", "schedule"])
def test_retry_after_restart_dispatch_error_uses_the_admitted_pid(tmp_path, monkeypatch, fault_phase):
    with _runtime(tmp_path, retain=False) as (rt, history), closing(Workbench(rt, history)) as bench:
        bench.set_trust(True)
        with monkeypatch.context() as first_turn:
            first_turn.setattr(bench, "_schedule", lambda _key: None)
            bench.submit("first task")
            bench.stop()
        scheduled = []
        monkeypatch.setattr(bench._worker, "submit", lambda _drive, key: scheduled.append(key))
        with monkeypatch.context() as fault:
            def fail_dispatch(*_args, **_kwargs):
                raise OSError("dispatch interrupted")

            if fault_phase == "resume":
                resume = rt.process.resume

                def lose_resume_response(*args, **kwargs):
                    resume(*args, **kwargs)
                    fail_dispatch()

                fault.setattr(rt.process, "resume", lose_resume_response)
            else:
                fault.setattr(bench._worker, "submit", fail_dispatch)
            with pytest.raises(OSError, match="dispatch interrupted"):
                bench.submit("/restart new task", request_id="attempt")
        candidate = history.boundary_turn(history.active_session().id, latest=True)
        assert candidate.status == "unknown" and rt.process.get(candidate.pid).status == ProcessStatus.RUNNABLE
        assert bench.submit("/restart new task", request_id="attempt") == candidate.id
        assert scheduled == [candidate.id]
        assert bench.submit("/restart new task", request_id="attempt") == candidate.id
        assert scheduled == [candidate.id]


@pytest.mark.parametrize("reopen", [False, True])
def test_restart_finds_the_claimed_pid_after_staging_and_cancellation_fail(tmp_path, monkeypatch, reopen):
    scheduled = []
    monkeypatch.setattr(Workbench, "_schedule", lambda _bench, key: scheduled.append(key))
    with _runtime(tmp_path) as (rt, history):
        bench = Workbench(rt, history)
        try:
            bench.set_trust(True)
            first = bench.submit("first task")
            bench.stop()
            signal = rt.process.signal

            def fail_staging_signals(pid, selected, *args, **kwargs):
                if selected in {ProcessSignal.PAUSE, ProcessSignal.CANCEL}:
                    raise ProcessError("signal unavailable")
                return signal(pid, selected, *args, **kwargs)

            with monkeypatch.context() as fault:
                fault.setattr(rt.process, "signal", fail_staging_signals)
                with pytest.raises(ProcessError, match="signal unavailable"):
                    bench.submit("/restart next task", request_id="first-attempt")
            candidate = history.boundary_turn(history.active_session().id, latest=True)
            assert candidate.status == "unknown" and candidate.pid is None
            published, = [p for p in rt.process.list() if bench._turn_binding(p.pid) == (candidate.session_id, candidate.id)]
            assert published.status == ProcessStatus.RUNNING
            if reopen:
                bench.close()
                bench = Workbench(rt, history)
            with pytest.raises(SubmissionNotStarted):
                bench.submit("/restart next task", request_id="first-attempt")
            assert history.get_turn(candidate.id).pid == published.pid
            assert history.get_turn(candidate.id).status == "not_started"
            assert rt.process.get(published.pid).status == ProcessStatus.KILLED
            second = bench.submit("/restart next task", request_id="second-attempt")
            assert scheduled == [first, second]
        finally:
            bench.close()


def test_unconfirmed_restart_cannot_retire_another_turn_from_its_index_refs(tmp_path, monkeypatch):
    monkeypatch.setattr(Workbench, "_schedule", lambda _bench, _turn: None)
    with _runtime(tmp_path) as (rt, history):
        with closing(Workbench(rt, history)) as bench:
            bench.set_trust(True)
            first = history.get_turn(bench.submit("unrelated active turn"))
            other = history.start_turn(first.session_id, "unbound-restart", first.profile_id, kind="restart")
            history.bind_pid(other.id, first.pid)
            history.add_ref(other.id, "launch_turn", first.id)
        with closing(Workbench(rt, history)):
            assert history.get_turn(other.id).status == "unavailable"
            assert rt.process.get(first.pid).status == ProcessStatus.RUNNABLE
            assert not rt.store.list_audit(action="process.signal", target=f"process:{first.pid}")


def test_switching_sessions_invalidates_previous_approval_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _runtime(tmp_path) as (rt, history):
        bench = Workbench(rt, history)
        try:
            bench.set_trust(True)
            monkeypatch.setattr(bench, "_schedule", lambda _turn: None)
            first = bench.submit("ask me about the change")
            turn = history.get_turn(first)
            request_id = rt.human.query(
                turn.pid, rt.config.runtime.default_human, {"type": "question", "question": "Use the new name?"},
            )
            original_card = bench.snapshot()["requests"][0]["id"]
            bench.new_session()
            with pytest.raises(WorkbenchInputError, match="current card"):
                bench.respond(original_card, "answer", "old session")
            assert not bench.snapshot()["requests"]
            bench.select_session(turn.session_id)
            current_card = bench.snapshot()["requests"][0]["id"]
            bench.respond(current_card, "answer", "first session")
            assert rt.human.get(request_id).decision["answer"] == "first session"
        finally:
            bench.close()


def test_snapshot_title_and_usage_follow_trust_and_the_terminal_sink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _runtime(tmp_path) as (rt, history):
        bench = Workbench(rt, history)
        try:
            empty = bench.snapshot()
            assert empty["title"] is None and empty["usage"] is None and empty["theme"] is None
            bench.set_trust(True)
            monkeypatch.setattr(bench, "_schedule", lambda _turn: None)
            turn = bench.submit("Fix the parser\nand add a regression test", request_id="first")
            pid = history.get_turn(turn).pid
            child = rt.process.spawn_child(pid, "helper")
            rt.resources.charge(pid, ResourceUsage(llm_calls=2, llm_total_tokens=1200), source="test")
            rt.resources.charge(child, ResourceUsage(llm_calls=1, llm_total_tokens=300), source="test")
            state = bench.snapshot()
            assert state["title"] == "Fix the parser"
            assert state["usage"] == {"calls": 3, "tokens": 1500}
            assert bench.session_choices() == [{
                "id": state["session_id"], "title": "Fix the parser",
                "created_at": history.active_session().created_at, "current": True,
            }]
            # A title is shown only when the terminal Sink may receive the first input as-is.
            monkeypatch.setattr(bench, "_classify", lambda **_: DataFlowOutcome.RELEASE_REQUIRED)
            assert bench.snapshot()["title"] is None
            assert bench.session_choices()[0]["title"] != "Fix the parser"
            monkeypatch.undo()
            bench.set_trust(False)
            hidden = bench.snapshot()
            assert hidden["title"] is None and hidden["usage"] is None
            assert "Fix the parser" not in str(hidden) and "Fix the parser" not in str(bench.session_choices())
        finally:
            bench.close()


@pytest.mark.parametrize("name", ["", "Nord", "../nord", "nord theme", "-nord", "n" * 65, None])
def test_theme_names_are_validated_before_they_are_remembered(tmp_path: Path, name) -> None:
    with _runtime(tmp_path) as (rt, history):
        bench = Workbench(rt, history)
        try:
            with pytest.raises(WorkbenchInputError, match="Unknown theme"):
                bench.set_theme(name)
            assert bench.snapshot()["theme"] is None
            bench.set_theme("rose-pine-moon")
            assert bench.snapshot()["theme"] == "rose-pine-moon"
        finally:
            bench.close()

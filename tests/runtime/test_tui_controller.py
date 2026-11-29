"""Exercise turn admission and recovery without a network model or scheduler race."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest

from agent_libos import Runtime
from agent_libos.api.tui.controller import Workbench
from agent_libos.api.tui.errors import SubmissionNotStarted, WorkbenchInputError
from agent_libos.api.tui.history import History
from agent_libos.config import DEFAULT_CONFIG
from agent_libos.models import ProcessStatus
from agent_libos.substrate import LocalResourceProviderSubstrate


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

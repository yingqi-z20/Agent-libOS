from __future__ import annotations

import os
import sqlite3
import stat
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

from agent_libos.api.tui.history import History, project_runtime_path
from agent_libos.config import DEFAULT_CONFIG
from agent_libos.models.data_flow import DataFlowContext, DataLabels, DataSensitivity
from agent_libos.models.exceptions import ValidationError
from agent_libos.storage.tui_history import legacy_index_matches


def test_legacy_index_inspection_preserves_missing_and_unreadable_databases(tmp_path: Path) -> None:
    candidate = tmp_path / "history.sqlite"
    with pytest.raises(ValidationError, match="private terminal session index"):
        legacy_index_matches(candidate, "expected", set(), set())
    assert not candidate.exists()
    candidate.write_bytes(b"not a database")
    with pytest.raises(ValidationError, match="private terminal session index"):
        legacy_index_matches(candidate, "expected", set(), set())
    assert candidate.read_bytes() == b"not a database"


def test_session_history_reopens_original_turn_patch_and_refs(tmp_path: Path) -> None:
    work = tmp_path / "repo"
    work.mkdir()
    state = tmp_path / "private"
    db = project_runtime_path(work, state_dir=state)
    history = History(work, db, state_dir=state)
    try:
        assert not history.trusted
        history.set_trusted(True)
        session = history.new_session("model-a")
        newer = history.new_session("model-a")
        assert history.active_session() == newer
        assert history.select_session(session.id) == session
        for number in range(1, 4):
            turn_id = f"t{number}"
            turn = history.start_turn(session.id, turn_id, "model-a")
            assert turn.status == "prepared"
            history.bind_pid(turn_id, f"pid{number}")
            history.save_patch(turn_id, f"patch {number}", DataFlowContext())
            history.finish(turn_id, "exited")
        history.add_ref("t1", "user", "message1")
        history.add_ref("t1", "user", "message1")
        history.save_patch("t1", "changed on a later turn", DataFlowContext())
        history.set_profile(session.id, "model-b")
        assert history.path is not None
        if os.name == "posix":
            assert history.path.stat().st_mode & 0o077 == 0
    finally:
        history.close()
    history = History(work, db, state_dir=state)
    try:
        selected = history.active_session()
        assert selected and selected.id == session.id and selected.profile_id == "model-b"
        assert history.turns(session.id)[0].profile_id == "model-a"
        assert history.trusted
        assert history.refs("t1") == [("user", "message1")]
        assert history.project_pids() == ["pid1", "pid2", "pid3"]
        assert history.load_patch("t1") == ("patch 1", DataFlowContext())
        history.set_trusted(False)
        assert history.load_patch("t1") is None
    finally:
        history.close()


def test_command_admission_is_atomic_and_checked_on_retry(tmp_path: Path) -> None:
    history = History(tmp_path, db="local")
    try:
        session = history.new_session("default")
        def begin(_index: int) -> bool:
            _, created = history.begin_command(session.id, "id", ["some-tool", "argument"], ".")
            return created

        with ThreadPoolExecutor(max_workers=4) as threads:
            assert sum(threads.map(begin, range(10))) == 1
        with pytest.raises(ValidationError, match="different intent"):
            history.begin_command(session.id, "id", ["other"], ".")
        history.update_command("id", expected_status="prepared", status="running", pid="actor")
        with pytest.raises(ValidationError, match="state changed"):
            history.update_command("id", expected_status="prepared", status="running", pid="actor")
        history.update_command("id", expected_status="running", status="unknown")
        record, created = history.begin_command(session.id, "id", ["some-tool", "argument"], ".")
        assert record.status == "unknown"
        assert not created
        assert history.project_pids() == ["actor"]
    finally:
        history.close()


def test_seal_replaces_live_evidence_and_rejects_late_listener_writes(tmp_path: Path) -> None:
    from contextlib import closing

    from agent_libos.utils.ids import utc_now

    with closing(History(tmp_path, "local")) as history:
        history.set_trusted(True)
        session = history.new_session("default")
        turn = history.start_turn(session.id, "t1", "default")
        for kind in ("operation", "coding_step", "human_request"):
            history.add_ref(turn.id, kind, "outside")
        history.add_ref(turn.id, "coding_step", "inside")
        history.add_ref(turn.id, "user", "input")
        flow = DataFlowContext()
        for key in ("outside", "inside"):
            history.save_step(turn.id, key, "succeeded", key, flow)
        boundary = utc_now()
        frozen = [("sealed_at", boundary), ("coding_step", "inside")]
        history.seal_turn(turn.id, "awaiting_input", frozen)
        for kind in ("operation", "coding_step", "human_request"):
            history.add_ref(turn.id, kind, "outside")
        history.save_step(turn.id, "outside", "succeeded", "late", flow)
        assert set(history.refs(turn.id)) == {("user", "input"), *frozen}
        assert history.load_step(session.id, "outside") is None
        assert history.load_step(session.id, "inside") == ("succeeded", "inside", flow)


def test_tool_detail_checks_frozen_interval_for_legacy_and_live_entries(tmp_path: Path, monkeypatch) -> None:
    from contextlib import closing
    from types import SimpleNamespace

    from agent_libos.api.tui.tool_feedback import ToolFeedback
    from agent_libos.utils.ids import utc_now

    flow = DataFlowContext()
    with closing(History(tmp_path, "local")) as history:
        history.set_trusted(True)
        session = history.new_session("default")
        turn = history.start_turn(session.id, "t1", "default")
        start, boundary, late = utc_now(), utc_now(), utc_now()
        ops = {key: SimpleNamespace(pid="writer", started_at=start, completed_at=end)
               for key, end in (("inside", boundary), ("crossing", late))}
        runtime = SimpleNamespace(
            uow=SimpleNamespace(evidence=SimpleNamespace(get_operation=ops.get)), config=DEFAULT_CONFIG,
            authority_manifests=None, tools=SimpleNamespace(execution=SimpleNamespace(coding_result_listener=None)),
        )
        known_end = None
        with closing(ToolFeedback(runtime, history, lambda _pid, _text, labels: labels,
                                  turn_for=lambda _pid, _instant: turn, turn_end=lambda _turn: known_end)) as feedback:
            monkeypatch.setattr(feedback, "_detail", lambda *_args: ("succeeded", "contents", flow))
            result = SimpleNamespace(result_handle=SimpleNamespace(oid="result"))
            for key in ops:
                feedback.capture("writer", key, "edit_text_file", result, "succeeded")
                assert feedback.is_live(session.id, key)
            known_end = boundary
            assert feedback.read(session.id, "crossing") is None
            assert not feedback.is_live(session.id, "crossing")
            ops["after"] = SimpleNamespace(pid="writer", started_at=late, completed_at=late)
            feedback.capture("writer", "after", "edit_text_file", result, "succeeded")
            assert ("coding_step", "after") not in history.refs(turn.id)
            # Older index writers kept both references when the caller discovered the handoff late.
            history.seal_turn(turn.id, "awaiting_input", [
                ("sealed_at", boundary), ("coding_step", "inside"), ("coding_step", "crossing"),
            ])
            known_end = None
            assert feedback.read(session.id, "inside") == ("succeeded", "contents", flow)
            assert feedback.is_live(session.id, "inside")
            assert feedback.read(session.id, "crossing") is None
            assert not feedback.is_live(session.id, "crossing")
            assert feedback.read("other-session", "inside") is None


def test_project_identity_and_runtime_separate_session_history(tmp_path: Path) -> None:
    work = tmp_path / "project"
    work.mkdir()
    private = tmp_path / "private"
    history = History(work, tmp_path / "first.sqlite", state_dir=private)
    try:
        history.set_trusted(True)
        history.new_session("default")
        other_store = History(work, tmp_path / "second.sqlite", state_dir=private)
        try:
            assert other_store.sessions() == []
            assert not other_store.trusted
        finally:
            other_store.close()
        work.rename(tmp_path / "old-project")
        work.mkdir()
        assert not history.trusted
        with pytest.raises(ValidationError, match="identity changed"):
            history.set_trusted(True)
    finally:
        history.close()


def test_metadata_only_retention_purges_original_patch_on_open(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    state = tmp_path / "private"
    db = tmp_path / "db.sqlite"
    secret = "a patch which must be removed"
    history = History(work, db, state_dir=state)
    try:
        history.set_trusted(True)
        session = history.new_session("default")
        history.start_turn(session.id, "t1", "default")
        history.save_patch("t1", secret, DataFlowContext())
        assert history.load_patch("t1") == (secret, DataFlowContext())
    finally:
        history.close()
    config = replace(DEFAULT_CONFIG, llm=replace(DEFAULT_CONFIG.llm, persist_full_io=False))
    history = History(work, db, config=config, state_dir=state)
    try:
        assert history.load_patch("t1") is None
        assert history.path and secret.encode() not in history.path.read_bytes()
    finally:
        history.close()


def test_classified_content_omitted_and_patch_digest_checked(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    history = History(work, tmp_path / "db.sqlite", state_dir=tmp_path / "private")
    try:
        history.set_trusted(True)
        session = history.new_session("model")
        history.start_turn(session.id, "classified", "model")
        flow = DataFlowContext(labels=DataLabels(sensitivity=DataSensitivity.SECRET, tenant="private tenant"))
        history.save_patch("classified", "secret body", flow)
        assert history.load_patch("classified") is None
        assert history.path and b"private tenant" not in history.path.read_bytes()
        history.start_turn(session.id, "normal", "model")
        history.save_patch("normal", "allowed body", DataFlowContext())
        with sqlite3.connect(history.path) as editor:
            editor.execute("UPDATE patches SET body='different bytes' WHERE turn_id='normal'")
        assert history.load_patch("normal") is None
    finally:
        history.close()


def test_memory_store_never_creates_private_files(tmp_path: Path) -> None:
    state_dir = tmp_path / "unused"
    history = History(tmp_path, "sqlite://", state_dir=state_dir)
    try:
        assert history.path is None
        history.set_trusted(True)
        history.new_session("default")
    finally:
        history.close()
    assert not state_dir.exists()


def test_rejects_state_under_project_before_writing(tmp_path: Path) -> None:
    state = tmp_path / "unsafe"
    with pytest.raises(ValidationError, match="outside the local workspace"):
        project_runtime_path(tmp_path, state_dir=state)
    assert not state.exists()


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX permissions")
def test_default_directory_tightens_owned_components_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home, work = tmp_path / "home", tmp_path / "repo"
    work.mkdir()
    root = home / ".agent-libos"
    state = root / "tui"
    state.mkdir(parents=True)
    root.chmod(0o755)
    state.chmod(0o755)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))

    with pytest.raises(ValidationError, match="owner-only"):
        project_runtime_path(work, state_dir=state)
    assert stat.S_IMODE(state.stat().st_mode) == 0o755
    assert project_runtime_path(work).parent == state
    assert stat.S_IMODE(root.stat().st_mode) == stat.S_IMODE(state.stat().st_mode) == 0o700


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX links")
def test_default_directory_rejects_link_without_tightening_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home, work, target = tmp_path / "home", tmp_path / "repo", tmp_path / "target"
    home.mkdir()
    work.mkdir()
    target.mkdir()
    target.chmod(0o755)
    (home / ".agent-libos").symlink_to(target, target_is_directory=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    with pytest.raises(ValidationError, match="symlink"):
        project_runtime_path(work)
    assert stat.S_IMODE(target.stat().st_mode) == 0o755
    assert list(target.iterdir()) == []


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX links")
def test_rejects_linked_state_sidecar_without_touching_target(tmp_path: Path) -> None:
    work = tmp_path / "repo"
    work.mkdir()
    state = tmp_path / "state"
    history = History(work, tmp_path / "runtime.sqlite", state_dir=state)
    index = history.path
    history.close()
    assert index
    target = work / "untouched"
    target.write_bytes(b"untouched")
    Path(str(index) + "-journal").symlink_to(target)
    with pytest.raises(ValidationError, match="owner-only"):
        History(work, tmp_path / "runtime.sqlite", state_dir=state)
    assert target.read_bytes() == b"untouched"


def test_default_project_target_reopens_runtime_and_matching_host_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_libos import Runtime
    from agent_libos.substrate import LocalResourceProviderSubstrate

    home = tmp_path / "home"
    home.mkdir()
    work = tmp_path / "repo"
    work.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    with pytest.raises(ValidationError, match="outside the local workspace"):
        project_runtime_path(home)
    assert not (home / ".agent-libos").exists()

    db = project_runtime_path(work)
    for attempt in range(2):
        reopened_db = project_runtime_path(work)
        assert reopened_db == db
        runtime = Runtime.open(reopened_db, substrate=LocalResourceProviderSubstrate(work))
        try:
            history = History(work, reopened_db, config=runtime.config)
            try:
                if attempt == 0:
                    session = history.new_session("default")
                    turn = history.start_turn(session.id, "first", "default")
                    pid = runtime.process.spawn(image=runtime.config.runtime.coding_image_id, goal="first task")
                    history.bind_pid(turn.id, pid)
                else:
                    current = history.sessions()[0]
                    archived = history.turns(current.id)[0]
                    assert archived.pid == runtime.process.get(pid).pid
                    assert current.id == session.id
            finally:
                history.close()
        finally:
            assert runtime.shutdown(actor="test", reason="reopen")["ok"]


def test_retention_window_removes_labeled_bytes_on_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "repo"
    project.mkdir()
    config = replace(DEFAULT_CONFIG, runtime=replace(
        DEFAULT_CONFIG.runtime, payload_retention_enabled=True, payload_retention_summary_after_seconds=10,
    ))
    timestamp = 100.0
    monkeypatch.setattr("agent_libos.storage.tui_history.time.time", lambda: timestamp)
    history = History(project, tmp_path / "runtime.sqlite", state_dir=tmp_path / "state", config=config)
    try:
        session = history.new_session("default")
        history.set_trusted(True)
        history.start_turn(session.id, "t1", "default")
        history.save_patch("t1", "formerly readable", DataFlowContext())
        timestamp += 9
        assert history.load_patch("t1") is not None
        timestamp += 1
        assert history.load_patch("t1") is None
        assert history.path and b"formerly readable" not in history.path.read_bytes()
    finally:
        history.close()


def test_bounded_pages_mix_turns_and_commands_without_sliding(tmp_path: Path) -> None:
    history = History(tmp_path, "local")
    try:
        session = history.new_session("default")
        history.start_turn(session.id, "t1", "default")
        history.begin_command(session.id, "c1", ["git", "status"], ".")
        history.start_turn(session.id, "t2", "default")
        history.begin_command(session.id, "c2", ["git", "status"], ".")
        history.start_turn(session.id, "t3", "default")
        second = history.page(session.id, 3)
        assert [r.id for r in second.entries] == ["t2", "c2", "t3"]
        assert second.preceding_turns == 1
        assert second.has_older
        cursor = (second.entries[0].created_at, second.entries[0].id)
        history.start_turn(session.id, "t4", "default")
        first = history.page(session.id, 3, cursor)
        assert [r.id for r in first.entries] == ["t1", "c1"]
        assert first.preceding_turns == 0
        assert not first.has_older
        assert history.boundary_turn(session.id, latest=True).id == "t4"
        assert history.boundary_turn(session.id, latest=False).id == "t1"
    finally:
        history.close()


def test_poll_visits_only_visible_page_and_session_titles_are_on_demand(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_libos import Runtime
    from agent_libos.api.tui.controller import Workbench
    from agent_libos.substrate import LocalResourceProviderSubstrate

    config = replace(DEFAULT_CONFIG, gui=replace(DEFAULT_CONFIG.gui, tui_history_page_size=7))
    runtime = Runtime.open("local", substrate=LocalResourceProviderSubstrate(tmp_path), config=config)
    history = History(tmp_path, "local", config=config)
    bench = Workbench(runtime, history)
    try:
        bench.set_trust(True)
        active = bench.snapshot()["session_id"]
        for number in range(12):
            history.start_turn(active, str(number), "default")
            history.finish(str(number), "not_started")
        history.new_session("default")
        assert len(bench.session_choices()) == 2
        # Polling must not enumerate all project sessions or the full transcript.
        monkeypatch.setattr(history, "sessions", lambda: pytest.fail("inactive session scan"))
        monkeypatch.setattr(history, "turns", lambda _: pytest.fail("unbounded transcript read"))
        recent = bench.snapshot()
        assert recent["has_older"] and not recent["has_newer"]
        assert len(recent["turns"]) == 7
        assert recent["turns"][-1]["id"] == "11"
        bench.page_history("older")
        older = bench.snapshot()
        assert older["has_newer"] and not older["has_older"]
        assert older["turns"][0]["id"] == "0"
        assert {t["id"] for t in recent["turns"]}.isdisjoint(t["id"] for t in older["turns"])
        bench.page_history("newer")
        assert bench.snapshot()["turns"] == recent["turns"]
    finally:
        bench.close()
        history.close()
        assert runtime.shutdown(actor="tests", reason="page-test")["ok"]


def test_theme_preference_is_a_per_project_setting(tmp_path: Path) -> None:
    work, other = tmp_path / "repo", tmp_path / "other"
    work.mkdir()
    other.mkdir()
    state = tmp_path / "private"
    db = project_runtime_path(work, state_dir=state)
    history = History(work, db, state_dir=state)
    try:
        assert history.theme is None
        history.set_theme("nord")
        history.set_theme("dracula")
    finally:
        history.close()
    history = History(work, db, state_dir=state)
    try:
        assert history.theme == "dracula"
    finally:
        history.close()
    separate = History(other, project_runtime_path(other, state_dir=state), state_dir=state)
    try:
        assert separate.theme is None
    finally:
        separate.close()

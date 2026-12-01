"""Evidence and mailbox boundaries for interactive coding conversations."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace

import pytest

from agent_libos.api.tui.controller import Workbench
from agent_libos.api.tui.errors import WorkbenchInputError
from agent_libos.llm.interactive import coding_root, conversation_for, interactive_coding, waiting_for_input
from agent_libos.models.exceptions import ProcessMessageWaitRequired
from tests.runtime.test_tui_controller import _runtime


def _wait(rt, pid, *, channel="tui", sender=None, include_acked=False):
    with pytest.raises(ProcessMessageWaitRequired):
        rt.messages.receive(pid, block=True, sender=sender or "human:" + rt.config.runtime.default_human,
                            channel=channel, include_acked=include_acked)


def _output(rt, pid, text="Completed. What next?"):
    rt.human.output(pid, text, channel=rt.config.runtime.terminal_channel)


def test_only_delivered_output_followed_by_exact_human_wait_seals_a_turn(tmp_path, monkeypatch):
    with _runtime(tmp_path) as (rt, history), closing(Workbench(rt, history)) as bench:
        bench.set_trust(True)
        monkeypatch.setattr(bench, "_schedule", lambda _: None)
        first = bench.submit("first")
        pid = history.get_turn(first).pid
        # A matching wait without a delivered result still belongs to the first request.
        _wait(rt, pid)
        assert bench.submit("more details", request_id="supplement") == first
        for msg in rt.messages.unread(pid):
            rt.messages.ack(pid, [msg.message_id])
        _output(rt, pid)
        _wait(rt, pid, channel="elsewhere")
        assert bench._current_turn(history.active_session().id).id == first
        rt.human.send_process_message(pid, "wake the unrelated wait", channel="elsewhere")
        _wait(rt, pid)
        with ThreadPoolExecutor(2) as pool:
            a, b = list(pool.map(lambda s: bench.submit(s, request_id=s), ("second A", "second B")))
        assert a == b != first
        assert history.get_turn(a).pid == pid
        assert bench.submit("more details", request_id="supplement") == first
        assert {m.body for m in rt.messages.unread(pid, channel="tui")} == {"second A", "second B"}
        assert all(bench.submit(s, request_id=s) == a for s in ("second A", "second B"))
        refs = history.refs(first)
        assert len([key for kind, key in refs if kind == "handoff_output"]) == 1
        assert len([key for kind, key in refs if kind == "handoff_wait"]) == 1
        assert len(rt.store.list_audit(target=f"process:{pid}", action="process.message.wait_wake")) == 3


def test_prompt_scope_excludes_other_roots_child_taskrun_and_plain_runs(tmp_path):
    with _runtime(tmp_path) as (rt, _history):
        pid = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="single shot")
        p = rt.process.get(pid)
        image = rt.config.runtime.coding_image_id
        for excluded in (replace(p, parent_pid="parent"), replace(p, task_run_id="run"), replace(p, image_id="base")):
            assert not coding_root(excluded, image)
            with interactive_coding(excluded, image, "operator", "chat"):
                assert conversation_for(pid) is None
        with interactive_coding(p, image, "operator", "chat"):
            assert '"sender": "human:operator"' in conversation_for(pid).instruction()
            assert conversation_for("other") is None
        assert conversation_for(pid) is None
        _wait(rt, pid, sender="human:operator", channel="chat", include_acked=True)
        assert not waiting_for_input(rt.process.get(pid), "operator", "chat")


def test_budget_stop_rejects_plain_text_and_restart_creates_fresh_authority(tmp_path, monkeypatch):
    with _runtime(tmp_path) as (rt, history), closing(Workbench(rt, history)) as bench:
        bench.set_trust(True)
        monkeypatch.setattr(bench, "_schedule", lambda _: None)
        first = bench.submit("first")
        pid = history.get_turn(first).pid
        _output(rt, pid)
        _wait(rt, pid)
        second = bench.submit("second")
        assert history.get_turn(second).pid == pid
        p = rt.process.get(pid)
        rt.uow.processes.patch_process(pid, {"resource_budget": replace(p.resource_budget, max_llm_calls=0)},
                                       expected_revision=p.revision)
        from tests.providers.test_coding_workspace_flow import CodingModel
        rt.llm.client = CodingModel()
        rt.run_until_idle(max_quanta=1, pids=[pid])
        assert rt.process.get(pid).outcome.code == "resource_limit_exceeded"
        with pytest.raises(WorkbenchInputError, match="/restart"):
            bench.submit("accidental rerun")
        assert len(history.turns(history.active_session().id)) == 2
        restarted = bench.submit("/restart fresh goal", request_id="restart")
        assert bench.submit("/restart fresh goal", request_id="restart") == restarted
        new_pid = history.get_turn(restarted).pid
        assert new_pid != pid and rt.process.get(new_pid).resource_usage.llm_calls == 0
        assert rt.authority_manifests.get_for_process(new_pid).manifest_id != rt.authority_manifests.get_for_process(pid).manifest_id


def test_retried_first_input_of_continuation_repairs_the_committed_message_id(tmp_path, monkeypatch):
    with _runtime(tmp_path) as (rt, history), closing(Workbench(rt, history)) as bench:
        bench.set_trust(True)
        monkeypatch.setattr(bench, "_schedule", lambda _: None)
        first = bench.submit("First prompt")
        pid = history.get_turn(first).pid
        _output(rt, pid)
        _wait(rt, pid)
        original_ref = history.add_ref
        def lose_ack(turn, kind, ref):
            if kind == "user":
                raise OSError("interrupted index write")
            original_ref(turn, kind, ref)
        with monkeypatch.context() as fault:
            fault.setattr(history, "add_ref", lose_ack)
            with pytest.raises(OSError, match="interrupted index"):
                bench.submit("next task", request_id="once")
        repaired = bench.submit("next task", request_id="once")
        assert repaired != first and history.get_turn(repaired).pid == pid
        msg, = rt.messages.unread(pid, channel="tui")
        assert ("user", msg.message_id) in history.refs(repaired)
        assert ("admitted", repaired) in history.refs(repaired)
        assert len(history.turns(history.active_session().id)) == 2


def test_external_wake_is_reported_before_explicit_restart(tmp_path, monkeypatch):
    with _runtime(tmp_path) as (rt, history), closing(Workbench(rt, history)) as bench:
        bench.set_trust(True)
        monkeypatch.setattr(bench, "_schedule", lambda _: None)
        first = bench.submit("First request")
        pid = history.get_turn(first).pid
        _output(rt, pid)
        _wait(rt, pid)
        assert bench._current_turn(history.active_session().id) is None
        rt.human.send_process_message(pid, "external wake", channel="tui")
        assert "wait changed" in bench.snapshot()["status"]
        with pytest.raises(WorkbenchInputError, match="/restart"):
            bench.submit("another input")
        second = bench.submit("/restart independent task")
        assert pid != history.get_turn(second).pid
        assert rt.process.get(pid).status.value == "killed"
        assert len(rt.messages.unread(pid, channel="tui")) == 1

"""Exercise the two interactive entry points using the native Human/mailbox tools."""

import asyncio
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from agent_libos import Runtime
from agent_libos.api import cli
from agent_libos.config import DEFAULT_CONFIG
from agent_libos.llm.client import LLMCompletion
from agent_libos.llm.interactive import ATTACHED_MODE, CODING_COMPLETION_CONTRACT, ONE_SHOT_MODE, waiting_for_input
from agent_libos.models import EventType, ProcessStatus
from agent_libos.skills.builtin_catalog import get_builtin_skill_catalog
from agent_libos.substrate import LocalResourceProviderSubstrate
from tests.providers.test_tui_workbench import _until, _workbench


class ReplyAndWait:
    def __init__(self, human="owner", channel="tui"):
        self.human, self.channel = human, channel
        self.outputs = 0
        self.should_wait = False
        self.prompts = []

    def complete_action(self, messages, tools):
        self.prompts.append("\n".join(str(m.get("content")) for m in messages))
        assert messages[0]["role"] == "system" and CODING_COMPLETION_CONTRACT in messages[0]["content"]
        assert any(m["content"].endswith(ATTACHED_MODE) for m in messages if m["role"] == "user")
        if self.should_wait:
            name = "receive_process_messages"
            args = {"sender": "human:" + self.human, "channel": self.channel, "block": True, "ack": True}
        else:
            name = "human_output"
            args = {"message": f"Verified round {self.outputs + 1}. What next?"}
        if name not in {t["function"]["name"] for t in tools}:
            catalog = get_builtin_skill_catalog()
            skill = catalog.get(catalog.skill_for_tool(name))
            name, args = "activate_skill", {"skill_id": skill.name, "expected_package_sha256": skill.package_sha256}
        else:
            self.outputs += int(not self.should_wait)
            self.should_wait = not self.should_wait
        return LLMCompletion(content="", usage={"prompt_tokens": 240, "completion_tokens": 10, "total_tokens": 250},
                             tool_calls=[{"id": f"tool-{len(self.prompts)}", "name": name, "arguments": json.dumps(args)}])


def test_reopened_composer_retries_interrupted_model_in_the_original_turn(tmp_path):
    from textual import events
    from agent_libos.api.interactive_coding import MODEL_RETRY_NOTICE
    from agent_libos.api.tui.app import WorkbenchApp
    from tests.runtime.test_resource_budgets import TransientThenSuccessClient

    project, state = tmp_path / "project", tmp_path / "host"
    project.mkdir()
    state.mkdir(mode=0o700)
    with _workbench(project, state) as (bench, rt):
        rt.llm.client = model = TransientThenSuccessClient()
        bench.set_trust(True)
        turn = bench.submit("Report readiness")
        snap = _until(bench, lambda s: not s["busy"])
        assert snap["status"] == MODEL_RETRY_NOTICE and model.SENTINEL not in str(snap)
        pid = bench.history.get_turn(turn).pid
        assert rt.process.get(pid).resource_usage.llm_calls == model.calls == 1

    with _workbench(project, state) as (bench, rt):
        rt.llm.client = ReplyAndWait()
        assert bench.snapshot()["status"] == MODEL_RETRY_NOTICE

        async def retry():
            app = WorkbenchApp(bench)
            async with app.run_test(size=(80, 24)) as pilot:
                app.composer.post_message(events.Paste("/retry"))
                await pilot.press("enter")
                await asyncio.to_thread(_until, bench, lambda s: s["status"] == "awaiting_input")

        asyncio.run(retry())
        archived, = bench.history.turns(bench.history.active_session().id)
        assert (archived.id, archived.pid) == (turn, pid)
        assert waiting_for_input(rt.process.get(pid), "owner", "tui")
        calls = rt.store.list_llm_calls(pid)
        assert sum(c.status == "error" for c in calls) == 1
        assert len(calls) == rt.process.get(pid).resource_usage.llm_calls > 1


def test_reopen_recovers_waiting_pid_then_uses_selected_model_and_attachment(tmp_path):
    project, state = tmp_path / "src", tmp_path / "host"
    project.mkdir()
    state.mkdir(mode=0o700)
    (project / "guide").write_text("新文件内容\n", encoding="utf-8")
    with _workbench(project, state) as (bench, rt):
        rt.llm.client = ReplyAndWait()
        bench.set_trust(True)
        first = bench.submit("Remember my first request.", request_id="one")
        _until(bench, lambda s: not s["busy"] and s["status"] == "awaiting_input")
        pid = bench.history.get_turn(first).pid
        before = rt.process.get(pid).resource_usage.llm_calls
        initial_patch = bench.diff("turn", first)
    with _workbench(project, state) as (bench, rt):
        assert bench.snapshot()["status"] == "awaiting_input"
        assert not bench.snapshot()["busy"] and rt.process.get(pid).resource_usage.llm_calls == before
        model = ReplyAndWait()
        profile = rt.llms.profile(rt.config.llm.default_profile_id)
        rt.llms.register_profile("second", replace(profile, model="scripted-second"))
        rt.llms.set_test_client("second", model)
        bench.select_model("second")
        assert rt.process.get(pid).llm_profile_id != "second"
        text = "Use @guide#1-1 and the previous reply."
        second = bench.submit(text, request_id="two")
        _until(bench, lambda s: not s["busy"])
        assert bench.history.get_turn(second).status == "awaiting_input"
        assert bench.history.get_turn(second).pid == pid
        assert rt.process.get(pid).llm_profile_id == "second"
        assert any("Verified round 1" in p and "新文件内容" in p for p in model.prompts)
        assert bench.diff("turn", first) == initial_patch
        assert bench.submit(text, request_id="two") == second
        assert len(rt.store.list_audit(actor="tui.host", action="tui.model.select")) == 1


def test_native_replay_rejects_profile_change_before_followup_admission(tmp_path, monkeypatch):
    from agent_libos.api.tui.errors import WorkbenchInputError
    from tests.providers import test_tui_workbench
    from tests.runtime.test_responses_replay_executor import CONFIG, ReplayClient, completion

    class NativeReplyAndWait(ReplayClient):
        async def acomplete_action(self, messages, tools, **kwargs):
            call = script.complete_action(messages, tools).tool_calls[0]
            self.completions.append(completion(len(self.inputs) + 1, name=call["name"],
                                               arguments=json.loads(call["arguments"])))
            return await super().acomplete_action(messages, tools, **kwargs)

    monkeypatch.setattr(test_tui_workbench, "DEFAULT_CONFIG", CONFIG)
    project, state = tmp_path / "src", tmp_path / "host"
    project.mkdir()
    state.mkdir(mode=0o700)
    script = ReplyAndWait()
    with _workbench(project, state) as (bench, rt):
        rt.llm.client = client = NativeReplyAndWait([])
        bench.set_trust(True)
        first = bench.submit("Report readiness.", request_id="first")
        _until(bench, lambda s: not s["busy"] and s["status"] == "awaiting_input")
        pid = bench.history.get_turn(first).pid
        previous = rt.process.get(pid)
        head = rt.store.get_llm_replay_head(pid)
        assert head is not None
        profile = previous.llm_profile_id
        rt.llms.register_profile("other", rt.llms.profile(profile))
        bench.select_model("other")
        with pytest.raises(WorkbenchInputError, match="/restart"):
            bench.submit("Continue.", request_id="second")
        assert rt.process.get(pid) == previous
        assert rt.store.get_llm_replay_head(pid) == head
        assert [turn.id for turn in bench.history.turns(bench.history.active_session().id)] == [first]
        assert not rt.store.list_audit(actor="tui.host", action="tui.model.select")
        bench.select_model(profile)
        calls = len(client.inputs)
        second = bench.submit("Continue.", request_id="second")
        _until(bench, lambda s: not s["busy"] and s["status"] == "awaiting_input")
        assert bench.history.get_turn(second).pid == pid and len(client.inputs) > calls


def test_interactive_cli_continues_in_same_pid_and_detaches_idle(tmp_path, monkeypatch):
    human, channel = "reviewer", "desk"
    config = replace(DEFAULT_CONFIG, llm=replace(DEFAULT_CONFIG.llm, prompt_layout="cache_optimized_v2"))
    with closing(Runtime.open("local", substrate=LocalResourceProviderSubstrate(tmp_path), config=config)) as rt:
        background = rt.process.spawn(goal="unrelated work")
        p = rt.process.spawn(image=config.runtime.coding_image_id, goal="report then wait",
                             capabilities=[{"resource": f"human:{human}", "rights": ["write"]}])
        model = ReplyAndWait(human, channel)
        rt.llm.client = model

        async def post(queue):
            for expected, line in ((1, "接着做第二轮"), (2, "/exit")):
                while not (model.outputs == expected and waiting_for_input(rt.process.get(p), human, channel)):
                    await asyncio.sleep(0.01)
                count = len(model.prompts)
                await asyncio.sleep(0.15)
                assert count == len(model.prompts)
                queue.put_nowait(line)

        feeder = []
        monkeypatch.setattr(cli, "_start_interactive_input_thread",
                            lambda loop, queue, stop: feeder.append(loop.create_task(post(queue))))

        async def run():
            result = await asyncio.wait_for(cli._run_interactive_command(
                rt, SimpleNamespace(pid=p, max_quanta=25, human=human, message_channel=channel)), 25)
            await feeder[0]
            return result

        result = asyncio.run(run())
        assert result["target_pid"] == p and len(result["posted_messages"]) == 1
        assert [t["status"] for t in result["turns"]] == ["awaiting_input", "awaiting_input"]
        assert any("接着做第二轮" in prompt for prompt in model.prompts)
        assert waiting_for_input(rt.process.get(p), human, channel)
        assert rt.process.get(background).status == ProcessStatus.RUNNABLE
        assert rt.process.get(background).resource_usage.llm_calls == 0
        assert not rt.store.list_audit(actor=p, action="process.list_children")
        assert len(rt.human.requests.list(pid=p, human=human, status="delivered")) == 2


def test_cli_restart_recompiles_launch_ceiling_without_spent_or_revoked_grants(tmp_path):
    with closing(Runtime.open("local", substrate=LocalResourceProviderSubstrate(tmp_path))) as rt:
        pid = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="initial",
            capabilities=[{"resource": "human:owner", "rights": ["write"]},
                          {"resource": "human:one-use", "rights": ["write"], "uses_remaining": 1},
                          {"resource": "human:revoked", "rights": ["write"]}])
        revoked = next(c for c in rt.capability.capabilities_for(pid) if c.resource == "human:revoked")
        rt.capability.revoke(revoked.cap_id, revoked_by="host", require_authority=False)
        child = rt.process.spawn_child(pid, "delegated work")
        grandchild = rt.process.spawn_child(child, "nested work")
        foreign = rt.process.spawn(goal="unrelated job")
        rt.process.cancel(pid, "stopped")
        state = {"pid": pid}
        cli._handle_interactive_line(rt, "/restart new task", state, "owner", "human", [])
        successor = state["pid"]
        assert successor != pid and rt.process.get(successor).status == ProcessStatus.RUNNABLE
        assert rt.process.get(foreign).status == ProcessStatus.RUNNABLE
        assert all(rt.process.get(old).status == ProcessStatus.KILLED for old in (child, grandchild))
        manifest = rt.authority_manifests.get_for_process(successor)
        assert manifest.metadata["previous_pid"] == pid
        assert [s["resource"] for s in manifest.authorized_capabilities] == ["human:owner"]


def test_cli_preserves_finite_read_budget_for_the_selected_process(tmp_path):
    from agent_libos.api.cli_coding_turns import CliCodingTurns

    (tmp_path / "ordinary.txt").write_text("ordinary contents")
    with closing(Runtime.open("local", substrate=LocalResourceProviderSubstrate(tmp_path))) as rt:
        pid = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="read the file",
                               resource_budget={"max_external_read_bytes": 1024},
                               capabilities=[{"resource": "human:owner", "rights": ["write"]},
                                             {"resource": rt.filesystem.workspace_resource(), "rights": ["read"]},
                                             {"resource": rt.git.repository_resource, "rights": ["read", "diff"]}])
        with closing(CliCodingTurns(rt, ":memory:", "owner", "human")) as journal:
            journal.observe(pid)
            assert "finite external read budget" in journal.review(pid, "")
            assert rt.process.get(pid).resource_usage.external_read_bytes == 0
            assert rt.filesystem.read_bytes(pid, "ordinary.txt", max_bytes=64).content == b"ordinary contents"


@pytest.mark.parametrize("field", ["max_subprocess_wall_seconds", "max_subprocess_cpu_seconds", "max_subprocess_memory_bytes"])
def test_cli_preserves_finite_subprocess_budget_for_the_selected_process(tmp_path, field, monkeypatch):
    from agent_libos.api.cli_coding_turns import CliCodingTurns

    with closing(Runtime.open("local", substrate=LocalResourceProviderSubstrate(tmp_path))) as rt:
        pid = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="review a file",
                               resource_budget={field: 1},
                               capabilities=[{"resource": "human:owner", "rights": ["write"]}])
        usage = rt.process.get(pid).resource_usage
        with closing(CliCodingTurns(rt, ":memory:", "owner", "human")) as journal:
            monkeypatch.setattr(journal, "_snapshot", lambda *args, **kwargs: pytest.fail("snapshot must be skipped"))
            turn = journal.observe(pid)
            assert ("snapshot_skipped", "finite_subprocess_budget") in journal.history.refs(turn.id)
            assert "finite subprocess budget" in journal.review(pid, "")
        assert rt.process.get(pid).status == ProcessStatus.RUNNABLE
        assert rt.process.get(pid).resource_usage == usage


def test_cli_workspace_snapshot_is_a_host_root_with_separate_usage_projection(tmp_path):
    from agent_libos.api.cli_coding_turns import CliCodingTurns
    from agent_libos.llm.event_projection import project_prompt_events

    (tmp_path / "note.txt").write_text("project note")
    with closing(Runtime.open("local", substrate=LocalResourceProviderSubstrate(tmp_path))) as rt:
        pid = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="review notes", capabilities=[
            {"resource": rt.filesystem.workspace_resource(), "rights": ["read"]},
            {"resource": rt.git.repository_resource, "rights": ["read", "diff"]},
        ])
        with closing(CliCodingTurns(rt, ":memory:", "owner", "human")) as journal:
            with rt.operations.scope(kind="runtime", actor="test", pid=pid, name="test.outer"):
                turn = journal.observe(pid)
            assert journal.before[turn.id] is not None
        operations = rt.uow.evidence.list_operations(pid=pid)
        observation, = [op for op in operations if op.name == "cli.workspace_snapshot"]
        assert observation.actor == "cli.host" and observation.parent_operation_id is None
        reads = [op for op in operations if op.name == "primitive.filesystem.read_bytes"]
        assert reads and all(op.pid == pid and op.root_operation_id == observation.operation_id for op in reads)
        rt.resources.charge(pid, {"external_read_bytes": 1}, source="cli.host", context={"initiated_by": "cli.host"})
        projection = project_prompt_events(rt.events.list(target=pid))
        assert projection.resource_usage_delta == {"external_read_bytes": 1}
        assert projection.host_resource_usage_delta["external_read_bytes"] >= len(b"project note")
        assert projection.model_records[-1]["payload"]["host_resource_usage_delta"] == projection.host_resource_usage_delta
        assert rt.process.get(pid).resource_usage.external_read_bytes == projection.host_resource_usage_delta["external_read_bytes"] + 1


def test_cli_restart_keeps_successor_paused_if_old_tree_cannot_stop(tmp_path, monkeypatch):
    from agent_libos.api.interactive_coding import restart_coding
    from agent_libos.models.exceptions import ProcessError, ProcessMessageWaitRequired

    with closing(Runtime.open("local", substrate=LocalResourceProviderSubstrate(tmp_path))) as rt:
        pid = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="original")
        child = rt.process.spawn_child(pid, "delegated work")
        with pytest.raises(ProcessMessageWaitRequired):
            rt.messages.receive(pid, block=True, sender="human:owner", channel="human")
        cancel = rt.process.cancel

        def stop(target, reason):
            if target == child:
                successor, = [p for p in rt.process.list() if p.pid not in {pid, child}]
                assert successor.status == ProcessStatus.PAUSED
                assert successor.pid not in rt.scheduler.runnable_pids()
                raise ProcessError("process is busy")
            cancel(target, reason)

        monkeypatch.setattr(rt.process, "cancel", stop)
        with pytest.raises(ProcessError, match="busy"):
            restart_coding(rt, pid, "next", "owner", "human")
        assert waiting_for_input(rt.process.get(pid), "owner", "human")
        staged, = [p for p in rt.process.list() if p.pid not in {pid, child}]
        assert staged.status == ProcessStatus.PAUSED
        monkeypatch.setattr(rt.process, "cancel", cancel)
        assert restart_coding(rt, pid, "next", "owner", "human") == staged.pid
        assert restart_coding(rt, pid, "next", "owner", "human") == staged.pid


def test_cli_restart_preparation_failure_preserves_old_tree(tmp_path):
    from agent_libos.api.interactive_coding import restart_coding
    from agent_libos.models.exceptions import ProcessError, ProcessMessageWaitRequired

    with closing(Runtime.open(":memory:", substrate=LocalResourceProviderSubstrate(tmp_path))) as rt:
        pid = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="original")
        child = rt.process.spawn_child(pid, "delegated work")
        with pytest.raises(ProcessMessageWaitRequired):
            rt.messages.receive(pid, block=True, sender="human:owner", channel="human")

        def reject_image(successor, image):
            assert rt.process.get(successor).status == ProcessStatus.CREATED
            raise ProcessError("image configuration unavailable")

        rt.process.add_after_spawn_hook(reject_image)
        with pytest.raises(ProcessError, match="image configuration unavailable"):
            restart_coding(rt, pid, "next", "owner", "human")
        assert {p.pid for p in rt.process.list()} == {pid, child}
        assert waiting_for_input(rt.process.get(pid), "owner", "human")
        assert rt.process.get(child).status == ProcessStatus.RUNNABLE


def test_cli_restart_retries_failed_terminal_cleanup_for_child(tmp_path, monkeypatch):
    from agent_libos.api.interactive_coding import restart_coding
    from agent_libos.models.exceptions import ProcessMessageWaitRequired, ProcessTerminalCleanupRequired

    with closing(Runtime.open(":memory:", substrate=LocalResourceProviderSubstrate(tmp_path))) as rt:
        pid = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="original")
        child = rt.process.spawn_child(pid, "delegated work")
        with pytest.raises(ProcessMessageWaitRequired):
            rt.messages.receive(pid, block=True, sender="human:owner", channel="human")
        finalize = rt.process._finalize_terminal_process

        def fail_child_cleanup(process, **kwargs):
            if process.pid == child:
                raise RuntimeError("child finalizer temporarily unavailable")
            return finalize(process, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(rt.process, "_finalize_terminal_process", fail_child_cleanup)
            with pytest.raises(ProcessTerminalCleanupRequired):
                restart_coding(rt, pid, "next", "owner", "human")
        assert rt.process.get(child).status == ProcessStatus.KILLED
        assert rt.process.terminal_cleanup_state(child)["state"] == "failed"

        successor = restart_coding(rt, pid, "next", "owner", "human")
        assert rt.process.terminal_cleanup_state(child)["state"] == "completed"
        assert rt.process.get(pid).status == ProcessStatus.KILLED
        assert rt.process.get(successor).status == ProcessStatus.RUNNABLE


def test_interactive_cli_can_retry_restart_after_root_cleanup_failure(tmp_path, monkeypatch, capsys):
    from agent_libos.models.exceptions import ProcessMessageWaitRequired

    with closing(Runtime.open(":memory:", substrate=LocalResourceProviderSubstrate(tmp_path))) as rt:
        pid = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="original")
        with pytest.raises(ProcessMessageWaitRequired):
            rt.messages.receive(pid, block=True, sender="human:owner", channel="human")
        finalize = rt.process._finalize_terminal_process

        def fail_root_cleanup(process, **kwargs):
            if process.pid == pid:
                raise RuntimeError("private finalizer detail")
            return finalize(process, **kwargs)

        monkeypatch.setattr(rt.process, "_finalize_terminal_process", fail_root_cleanup)

        def start_input(loop, queue, stop):
            queue.put_nowait("/restart replacement task")

            async def retry_when_prompted():
                assert rt.process.get(pid).status == ProcessStatus.KILLED
                assert rt.process.terminal_cleanup_state(pid)["state"] == "failed"
                staged, = [p for p in rt.process.list() if p.pid != pid]
                assert staged.status == ProcessStatus.PAUSED and staged.pid not in rt.scheduler.runnable_pids()
                message = capsys.readouterr().err
                assert "Retry /restart <new task>" in message
                assert "private finalizer detail" not in message
                monkeypatch.setattr(rt.process, "_finalize_terminal_process", finalize)
                queue.put_nowait("/exit")
                return "/restart replacement task"

            monkeypatch.setattr(queue, "get", retry_when_prompted)

        monkeypatch.setattr(cli, "_start_interactive_input_thread", start_input)
        result = asyncio.run(cli._run_interactive_command(
            rt, SimpleNamespace(pid=pid, max_quanta=1, human="owner", message_channel="human"),
        ))
        successor = result["target_pid"]
        assert successor != pid
        assert {p.pid for p in rt.process.list()} == {pid, successor}
        assert rt.process.get(successor).status == ProcessStatus.RUNNABLE
        assert rt.process.terminal_cleanup_state(pid)["state"] == "completed"
        assert rt.authority_manifests.get_for_process(successor).metadata["previous_pid"] == pid


@pytest.mark.parametrize("close_journal", [True, False])
def test_cli_goal_history_expires_on_close_or_runtime_reopen(tmp_path, close_journal):
    from agent_libos.api.cli_coding_turns import CliCodingTurns
    from agent_libos.models import ObjectLifecycleState, ObjectOwnerKind

    project = tmp_path / "workspace"
    project.mkdir()
    substrate = LocalResourceProviderSubstrate(project)
    db = tmp_path / "host.sqlite"
    with closing(Runtime.open(db, substrate=substrate)) as rt:
        pid = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="original launch input")
        journal = CliCodingTurns(rt, ":memory:", "owner", "human")
        journal.observe(pid)
        owner = journal._goal_owner
        oid, = rt.store.list_object_oids_owned_by(ObjectOwnerKind.RUNTIME, owner)
        rt.process.cancel(pid, "stopped")
        if close_journal:
            journal.close()
            assert rt.store.get_object(oid) is None
        else:
            # Model loss of the attachment before its goal-owner cleanup.
            journal.feedback.close()
            journal.history.close()
    with closing(Runtime.open(db, substrate=substrate)) as reopened:
        assert not reopened.store.list_object_oids_owned_by(ObjectOwnerKind.RUNTIME, owner)
        assert reopened.store.get_object(oid) is None
        state = reopened.store.get_persisted_object_state(oid)
        assert state.lifecycle_state == ObjectLifecycleState.RELEASED and not state.payload_present


@pytest.mark.parametrize("effect", ["deny", "ask"])
def test_cli_restart_preserves_restrictions_when_compiling_fresh_authority(tmp_path, effect):
    with closing(Runtime.open("local", substrate=LocalResourceProviderSubstrate(tmp_path))) as rt:
        workspace = rt.filesystem.workspace_resource()
        pid = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="initial",
                               capabilities=[{"resource": workspace, "rights": ["read"]}])
        rt.capability.issue_trusted(pid, rt.filesystem.resource_for("restricted.txt"), ["read"],
                                    issued_by="test.host", effect=effect)
        rt.process.cancel(pid, "stopped")
        state = {"pid": pid}
        cli._handle_interactive_line(rt, "/restart new task", state, "owner", "human", [])
        successor = state["pid"]
        manifest = rt.authority_manifests.get_for_process(successor)
        assert manifest.metadata["previous_pid"] == pid
        assert manifest.authorized_capabilities == []
        assert not rt.capability.check(successor, workspace, "read")
        binding, = rt.store.list_audit(actor="cli.interactive", action="authority_manifest.bind",
                                       target=f"process:{successor}")
        assert binding.decision["manifest_hash"] == manifest.manifest_hash
        assert binding.decision["authorized_capabilities"] == 0
        assert any(event.type == EventType.PROCESS_CREATED for event in rt.events.list(target=successor))


def test_cli_stop_and_restart_freeze_edit_and_command_receipts(tmp_path, monkeypatch):
    from agent_libos.api.cli_coding_turns import CliCodingTurns
    from tests.support.checkpoints import ClassifiedShellProvider

    project = tmp_path / "project"
    project.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    path = project / "target.txt"
    path.write_bytes(b"old\n")
    db = tmp_path / "host.sqlite"
    substrate = LocalResourceProviderSubstrate(project)
    substrate.shell = ClassifiedShellProvider()
    with closing(Runtime.open(db, substrate=substrate)) as rt, closing(CliCodingTurns(rt, db, "owner", "human")) as journal:
        pid = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="Edit and check", capabilities=[
            {"resource": "human:owner", "rights": ["write"]},
            {"resource": rt.filesystem.workspace_resource(), "rights": ["read", "write"]},
            {"resource": rt.git.repository_resource, "rights": ["read", "diff"]},
        ])
        rt.shell.grant_policy(pid, rt.config.shell.allowlist_auto_else_ask_level, issued_by="test")
        journal.observe(pid)
        catalog = get_builtin_skill_catalog()
        for tool, args in (
            ("edit_text_file", {"path": path.name, "old_text": "old", "new_text": "edited",
                                "expected_content_sha256": sha256(b"old\n").hexdigest()}),
            ("run_shell_command", {"argv": ["git", "status", "--short"]}),
        ):
            skill = catalog.get(catalog.skill_for_tool(tool))
            assert rt.tools.call(pid, "activate_skill", {
                "skill_id": skill.name, "expected_package_sha256": skill.package_sha256}).ok
            result = rt.tools.call(pid, tool, args)
            assert result.ok, result.error

        state = {"pid": pid, "journal": journal}
        queue = asyncio.Queue()
        for line in ("/stop", "/restart next task"):
            queue.put_nowait(line)
        cli._drain_interactive_queue(rt, queue, state, "owner", "human", [])
        successor = state["pid"]
        assert successor != pid
        journal.observe(successor)
        context = [rt.memory.get_object(successor, h).payload for h in rt.process.get(successor).memory_view.roots]
        assert any(isinstance(payload, dict) and payload.get("content") == "Edit and check" for payload in context)
        first, second = journal.summaries()
        assert (first["pid"], first["status"], second["pid"]) == (pid, "killed", successor)
        assert len(first["coding_steps"]) == 2
        rt.filesystem.write_text(successor, path.name, "next turn\n")

    with closing(Runtime.open(db, substrate=substrate)) as rt, closing(CliCodingTurns(rt, db, "owner", "human")) as journal:
        review = journal.review(successor, "1")
        assert "+edited" in review and "next turn" not in review
        assert "succeeded\n--- a/target.txt" in review
        assert 'argv  ["git",' in review and '"status", "--short"]' in review
        assert "exit  0" in review and "stdout\nok" in review


def test_cli_collects_delegated_receipts_with_independent_display_operations(tmp_path):
    from agent_libos.api.cli_coding_turns import CliCodingTurns
    from tests.support.checkpoints import ClassifiedShellProvider

    substrate = LocalResourceProviderSubstrate(tmp_path)
    substrate.shell = ClassifiedShellProvider()
    with (
        closing(Runtime.open(":memory:", substrate=substrate)) as rt,
        closing(CliCodingTurns(rt, ":memory:", "owner", "human")) as journal,
    ):
        root = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="check delegated work")
        rt.capability.grant(root, "process:spawn", ["write"], issued_by="host")
        child = rt.process.fork(root, goal="verify")
        other = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="independent")
        turn = journal.observe(root)
        catalog = get_builtin_skill_catalog()
        skill = catalog.get(catalog.skill_for_tool("run_shell_command"))
        for actor in (child, other):
            rt.capability.grant(actor, "human:owner", ["write"], issued_by="host")
            rt.shell.grant_policy(actor, rt.config.shell.allowlist_auto_else_ask_level, issued_by="host")
            assert rt.tools.call(actor, "activate_skill", {
                "skill_id": skill.name, "expected_package_sha256": skill.package_sha256,
            }).ok
            with rt.operations.scope(kind="runtime", name="test.model_action", actor=actor, pid=actor):
                assert rt.tools.call(actor, "run_shell_command", {"argv": ["git", "status", "--short"]}).ok

        ref, = journal.summaries()[0]["coding_steps"]
        assert rt.uow.evidence.get_operation(ref).pid == child
        assert journal.feedback.read(turn.session_id, ref)[0] == "succeeded"
        displays = rt.uow.evidence.list_operations(pid=child, name="primitive.human.write")
        assert displays and all(op.parent_operation_id is None for op in displays)
        rt.process.cancel(root, "finish the turn")
        journal.observe(root)
        assert journal.summaries()[0]["coding_steps"] == [ref]


def test_cli_late_child_receipt_stays_out_of_handed_off_turn(tmp_path):
    from agent_libos.api.cli_coding_turns import CliCodingTurns
    from agent_libos.models.exceptions import ProcessMessageWaitRequired
    from tests.support.checkpoints import ClassifiedShellProvider

    substrate = LocalResourceProviderSubstrate(tmp_path)
    substrate.shell = ClassifiedShellProvider()
    substrate.human.output_sink = lambda _: None
    with closing(Runtime.open(":memory:", substrate=substrate)) as rt, closing(CliCodingTurns(rt, ":memory:", "owner", "human")) as journal:
        root = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="review delegated checks")
        rt.capability.grant(root, "process:spawn", ["write"], issued_by="host")
        rt.capability.grant(root, "human:owner", ["write"], issued_by="host")
        child = rt.process.fork(root, goal="check")
        rt.shell.grant_policy(child, rt.config.shell.allowlist_auto_else_ask_level, issued_by="host")
        skill = get_builtin_skill_catalog().get(get_builtin_skill_catalog().skill_for_tool("run_shell_command"))
        assert rt.tools.call(child, "activate_skill", {"skill_id": skill.name, "expected_package_sha256": skill.package_sha256}).ok
        turn = journal.observe(root)
        assert rt.tools.call(child, "run_shell_command", {"argv": ["git", "status"]}).ok
        valid, = journal.summaries()[0]["coding_steps"]
        rt.human.output(root, "Finished. What next?")
        with pytest.raises(ProcessMessageWaitRequired):
            rt.messages.receive(root, block=True, sender="human:owner", channel="human")
        assert rt.tools.call(child, "run_shell_command", {"argv": ["git", "status", "--short"]}).ok
        late = rt.uow.evidence.list_operations(pid=child, name="tool.run_shell_command", limit=1)[0]
        assert late.operation_id != valid
        assert journal.feedback.read(turn.session_id, late.operation_id) is None
        assert journal.observe(root).status == "awaiting_input"
        assert journal.summaries()[0]["coding_steps"] == [valid]
        assert "--short" not in journal.review(root, "1")


def test_cli_reviews_original_per_turn_patch_after_reattaching(tmp_path, monkeypatch):
    from agent_libos.api.cli_coding_turns import CliCodingTurns
    from agent_libos.models.exceptions import ProcessMessageWaitRequired
    import pytest

    project = tmp_path / "project"
    project.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    db = tmp_path / "host.sqlite"
    substrate = LocalResourceProviderSubstrate(project)
    substrate.human.output_sink = lambda _: None
    with closing(Runtime.open(db, substrate=substrate)) as rt:
        pid = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="two files", capabilities=[
            {"resource": "human:owner", "rights": ["write"]},
            {"resource": rt.filesystem.workspace_resource(), "rights": ["read", "write"]},
            {"resource": rt.git.repository_resource, "rights": ["read", "diff"]},
        ])
        with closing(CliCodingTurns(rt, db, "owner", "human")) as archive:
            archive.observe(pid)
            for number in (1, 2):
                if number == 2:
                    from agent_libos.models.exceptions import ValidationError

                    with pytest.raises(ValidationError):
                        archive.send(pid, "x" * (rt.config.tools.message_body_max_chars + 1))
                    assert [item["status"] for item in archive.summaries()] == ["awaiting_input"]
                    m = archive.send(pid, "second", human="owner", channel="human")
                    # Restore the index state from before receipt confirmation;
                    # the durable mailbox already contains the accepted input.
                    current = archive.history.latest_for_pid(pid)
                    archive.history.finish(current.id, "unknown")
                    assert archive.observe(pid).status == "running"
                    assert [row.message_id for row in rt.messages.list(pid, correlation_id=m.correlation_id)] == [m.message_id]
                    rt.messages.ack(pid, [m.message_id])
                rt.filesystem.write_text(pid, f"file{number}.txt", f"version {number}\n")
                rt.human.output(pid, f"Completed {number}. What next?")
                with pytest.raises(ProcessMessageWaitRequired):
                    rt.messages.receive(pid, block=True, sender="human:owner", channel="human")
                assert archive.observe(pid).status == "awaiting_input"
    with closing(Runtime.open(db, substrate=substrate)) as rt, closing(CliCodingTurns(rt, db, "owner", "human")) as archive:
        first, second = archive.review(pid, "1"), archive.review(pid, "2")
        assert "+version 1" in first and "+version 2" not in first
        assert "+version 2" in second and "+version 1" not in second
        assert [t["pid"] for t in archive.summaries()] == [pid, pid]

        from agent_libos.api.interactive_coding import restart_coding
        from agent_libos.llm.interactive import interactive_coding
        fresh = restart_coding(rt, pid, "Recall the last response.", "owner", "human")
        archive.observe(fresh)
        context = [rt.memory.get_object(fresh, handle).payload for handle in rt.process.get(fresh).memory_view.roots]
        assert any(isinstance(payload, dict) and payload.get("content") == "two files" for payload in context)
        rt.llm.client = model = ReplyAndWait(channel="human")
        with interactive_coding(rt.process.get(fresh), rt.config.runtime.coding_image_id, "owner", "human"):
            rt.run_until_idle(pids=[fresh], max_quanta=12)
        assert model.prompts
        assert any("Completed 2. What next?" in text for text in model.prompts)
        assert any("two files" in text for text in model.prompts)
        assert [t["pid"] for t in archive.summaries()] == [pid, pid, fresh]


def test_supplement_during_command_approval_stays_in_current_turn(tmp_path):
    class CheckThenReply(ReplyAndWait):
        started = False

        def complete_action(self, messages, tools):
            if self.started:
                return super().complete_action(messages, tools)
            name = "run_shell_command"
            args = {"argv": ["python", "-V"]}
            if name in {t["function"]["name"] for t in tools}:
                self.started = True
            else:
                catalog = get_builtin_skill_catalog()
                skill = catalog.get(catalog.skill_for_tool(name))
                name, args = "activate_skill", {"skill_id": skill.name, "expected_package_sha256": skill.package_sha256}
            return LLMCompletion(content="", usage={"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55},
                                 tool_calls=[{"id": name, "name": name, "arguments": json.dumps(args)}])

    project, state = tmp_path / "src", tmp_path / "host"
    project.mkdir()
    state.mkdir(mode=0o700)
    (project / "note.txt").write_text("待核对的补充\n", encoding="utf-8")
    with _workbench(project, state) as (bench, rt):
        model = CheckThenReply()
        rt.llm.client = model
        bench.set_trust(True)
        first = bench.submit("Check the interpreter")
        pending = _until(bench, lambda s: bool(s["requests"]))
        text = "Also review @note.txt#1-1"
        assert bench.submit(text, request_id="during-approval") == first
        bench.respond(pending["requests"][0]["id"], "approve")
        end = _until(bench, lambda s: not s["busy"] and s["status"] == "awaiting_input")
        assert model.outputs == 2
        assert any("待核对的补充" in p for p in model.prompts)
        assert {item["turn_id"] for item in end["items"]} == {first}
        assert bench.submit(text, request_id="during-approval") == first
        assert len(rt.store.list_audit(actor=bench.history.get_turn(first).pid, action="primitive.shell.run")) == 1


def test_explicit_end_reviews_cumulative_messages_and_exits_same_pid(tmp_path):
    from tests.providers.test_tui_workbench import _review_in

    class UntilEnd(ReplyAndWait):
        reviewed = False

        def complete_action(self, messages, tools):
            if "END-TRACE-51" not in "\n".join(str(m.get("content")) for m in messages):
                return super().complete_action(messages, tools)
            review = _review_in(messages)
            args = {}
            if review:
                assert "END-TRACE-51" in json.dumps(review["requirements"])
                self.reviewed = True
                args = {"review_token": review["review_token"], "completion_evidence": {
                    "acceptance_checks": [{"status": "completed", "evidence_tool_calls": ["human_output"],
                                           "evidence_summary": "Delivered the requested readiness report."}
                                          for _ in review["requirements"]], "final_verification": ["human_output"]}}
            return LLMCompletion(content="", usage={"prompt_tokens": 60, "completion_tokens": 10, "total_tokens": 70},
                                 tool_calls=[{"id": f"end-{self.reviewed}", "name": "process_exit", "arguments": json.dumps(args)}])

    root, state = tmp_path / "project", tmp_path / "host"
    root.mkdir()
    state.mkdir(mode=0o700)
    with _workbench(root, state) as (bench, rt):
        rt.llm.client = model = UntilEnd()
        bench.set_trust(True)
        first = bench.submit("Tell me when you are ready.")
        _until(bench, lambda s: not s["busy"] and s["status"] == "awaiting_input")
        final = bench.submit("结束会话 END-TRACE-51")
        _until(bench, lambda s: not s["busy"])
        assert model.reviewed
        assert bench.history.get_turn(final).pid == bench.history.get_turn(first).pid
        assert bench.history.get_turn(final).status == "exited"


def test_one_shot_coding_reaches_review_and_exit_without_interactive_prompt(tmp_path):
    from tests.providers.test_tui_workbench import _EditModel

    config = replace(DEFAULT_CONFIG, llm=replace(DEFAULT_CONFIG.llm, prompt_layout="cache_optimized_v2"))
    substrate = LocalResourceProviderSubstrate(tmp_path)
    substrate.human.output_sink = lambda _: None
    with closing(Runtime.open("local", substrate=substrate, config=config)) as rt:
        pid = rt.process.spawn(image=config.runtime.coding_image_id, goal="Write result.txt and report its creation.",
            capabilities=[{"resource": rt.filesystem.workspace_resource(), "rights": ["read", "write"]},
                          {"resource": "human:owner", "rights": ["write"]}])
        rt.llm.client = model = _EditModel("single task\n", "Created the result.")
        rt.run_until_idle(pids=[pid], max_quanta=20)
        assert rt.process.get(pid).status == ProcessStatus.EXITED
        assert (tmp_path / "result.txt").read_text() == "single task\n"
        assert all("Host interactive completion contract" not in p for p in model.prompts)
        for prompt in model.prompts:
            system, snapshot = json.loads(prompt)
            assert system["role"] == "system" and CODING_COMPLETION_CONTRACT in system["content"]
            assert snapshot["role"] == "user" and snapshot["content"].endswith(ONE_SHOT_MODE)


def test_cli_final_publication_failure_keeps_previous_handoff(tmp_path, monkeypatch):
    from agent_libos.api.interactive_coding import restart_coding
    from agent_libos.models.exceptions import ProcessError, ProcessMessageWaitRequired

    with closing(Runtime.open(":memory:", substrate=LocalResourceProviderSubstrate(tmp_path))) as rt:
        pid = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="parked root")
        with pytest.raises(ProcessMessageWaitRequired):
            rt.messages.receive(pid, block=True, sender="human:owner", channel="human")

        def unavailable(*args, **kwargs):
            raise ProcessError("publication temporarily unavailable")

        with monkeypatch.context() as fault:
            fault.setattr(rt.process, "_commit_launch_publication", unavailable)
            with pytest.raises(ProcessError, match="publication temporarily unavailable"):
                restart_coding(rt, pid, "replacement", "owner", "human")
        assert waiting_for_input(rt.process.get(pid), "owner", "human")
        assert [p.pid for p in rt.process.list()] == [pid]
        successor = restart_coding(rt, pid, "replacement", "owner", "human")
        assert rt.process.get(successor).status == ProcessStatus.RUNNABLE


def test_cli_stop_reports_and_retries_descendant_cleanup(tmp_path, monkeypatch, capsys):
    with closing(Runtime.open(":memory:", substrate=LocalResourceProviderSubstrate(tmp_path))) as rt:
        pid = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="active root")
        child = rt.process.spawn_child(pid, "child")
        finalize = rt.process._finalize_terminal_process

        def unavailable(process, **kwargs):
            if process.pid == child:
                raise RuntimeError("private finalizer detail")
            return finalize(process, **kwargs)

        state = {"pid": pid}
        with monkeypatch.context() as fault:
            fault.setattr(rt.process, "_finalize_terminal_process", unavailable)
            assert cli._coding_cli_command(rt, {"command": "stop"}, state, "owner", "human")
        assert rt.process.get(pid).status == rt.process.get(child).status == ProcessStatus.KILLED
        assert rt.process.terminal_cleanup_state(child)["state"] == "failed"
        notice = capsys.readouterr().err
        assert "Retry /stop" in notice and "private finalizer" not in notice
        assert cli._coding_cli_command(rt, {"command": "stop"}, state, "owner", "human")
        assert rt.process.terminal_cleanup_state(child)["state"] == "completed"
        assert cli._coding_cli_command(rt, {"command": "stop"}, state, "owner", "human")
        assert "No active coding turn" in capsys.readouterr().err


def test_concurrent_retries_after_reopen_restore_one_cli_successor(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from agent_libos.api.interactive_coding import restart_coding
    from agent_libos.models.exceptions import ProcessMessageWaitRequired

    project = tmp_path / "workspace"
    project.mkdir()
    db = tmp_path / "runtime.sqlite"
    with closing(Runtime.open(db, substrate=LocalResourceProviderSubstrate(project))) as rt:
        pid = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="first request")
        with pytest.raises(ProcessMessageWaitRequired):
            rt.messages.receive(pid, block=True, sender="human:owner", channel="human")

        def unavailable(*args, **kwargs):
            raise OSError("interrupted before resume")

        with monkeypatch.context() as fault:
            fault.setattr(rt.process, "resume", unavailable)
            with pytest.raises(OSError, match="before resume"):
                restart_coding(rt, pid, "next task", "owner", "human")
        staged, = [p for p in rt.process.list() if p.pid != pid]
        assert staged.status == ProcessStatus.PAUSED
    with closing(Runtime.open(db, substrate=LocalResourceProviderSubstrate(project))) as rt:
        with ThreadPoolExecutor(max_workers=2) as workers:
            futures = [workers.submit(restart_coding, rt, pid, "next task", "owner", "human") for _ in range(2)]
            assert [future.result(timeout=5) for future in futures] == [staged.pid, staged.pid]
        assert {p.pid for p in rt.process.list()} == {pid, staged.pid}
        assert rt.process.get(staged.pid).status == ProcessStatus.RUNNABLE
        rt.process.exit(staged.pid)
        assert restart_coding(rt, pid, "next task", "owner", "human") == staged.pid


def test_cli_stop_cancels_live_descendants_after_parent_handoff(tmp_path):
    from agent_libos.api.interactive_coding import stop_coding
    from agent_libos.models.exceptions import ProcessMessageWaitRequired

    with closing(Runtime.open("local", substrate=LocalResourceProviderSubstrate(tmp_path))) as rt:
        root = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="parent")
        child = rt.process.spawn_child(root, "delegated work")
        grandchild = rt.process.spawn_child(child, "nested work")
        rt.process.cancel(child, "retire the intermediate parent")
        with pytest.raises(ProcessMessageWaitRequired):
            rt.messages.receive(root, sender="human:owner", channel="human", block=True)
        assert stop_coding(rt, rt.process.get(root), "owner", "human")
        assert rt.process.get(grandchild).status == ProcessStatus.KILLED
        assert rt.process.get(root).status == ProcessStatus.KILLED


@pytest.mark.parametrize("already_handed_off", [False, True])
def test_cli_reattach_recovers_standalone_message_as_a_new_turn(tmp_path, monkeypatch, already_handed_off):
    from agent_libos.api.cli_coding_turns import CliCodingTurns
    from agent_libos.models.exceptions import ProcessMessageWaitRequired

    workspace, home, db = tmp_path / "repo", tmp_path / "home", tmp_path / "runtime.sqlite"
    workspace.mkdir()
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    substrate = LocalResourceProviderSubstrate(workspace)
    substrate.human.output_sink = lambda _: None

    def handoff(rt, pid):
        rt.human.output(pid, "Ready for the next request.")
        with pytest.raises(ProcessMessageWaitRequired):
            rt.messages.receive(pid, block=True, sender="human:owner", channel="human")

    with closing(Runtime.open(db, substrate=substrate)) as rt, closing(CliCodingTurns(rt, db, "owner", "human")) as journal:
        pid = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="first task",
                               capabilities=[{"resource": "human:owner", "rights": ["write"]}])
        first = journal.observe(pid)
        handoff(rt, pid)
        assert journal.observe(pid).status == "awaiting_input"
        first_refs = journal.history.refs(first.id)

    with closing(Runtime.open(db, substrate=substrate)) as rt:
        unrelated = rt.human.send_process_message(pid, "other channel", human="owner", channel="elsewhere")
        msg = rt.human.send_process_message(pid, "standalone follow-up", human="owner", channel="human")
        if already_handed_off:
            rt.messages.ack(pid, [msg.message_id])
            handoff(rt, pid)

    with closing(Runtime.open(db, substrate=substrate)) as rt, closing(CliCodingTurns(rt, db, "owner", "human")) as journal:
        second = journal.observe(pid)
        assert second.id != first.id and second.created_at == msg.created_at
        assert second.status == ("awaiting_input" if already_handed_off else "running")
        assert ("user", msg.message_id) in journal.history.refs(second.id)
        assert ("user", unrelated.message_id) not in journal.history.refs(second.id)
        assert journal.history.refs(first.id) == first_refs
        assert journal.observe(pid).id == second.id
        journal.send(pid, "one more request", human="owner", channel="human")
        assert len(journal.summaries()) == (3 if already_handed_off else 2)


@pytest.mark.parametrize("terminal", [False, True])
def test_cli_reattach_recovers_each_offline_handoff(tmp_path, monkeypatch, terminal):
    from agent_libos.api.cli_coding_turns import CliCodingTurns
    from agent_libos.models.exceptions import ProcessMessageWaitRequired

    monkeypatch.setenv("HOME", str(tmp_path))
    db = tmp_path / "runtime.sqlite"
    workspace = tmp_path / "repo"
    workspace.mkdir()
    with closing(Runtime.open(db, substrate=LocalResourceProviderSubstrate(workspace))) as rt:
        pid = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="first task",
                               capabilities=[{"resource": "human:owner", "rights": ["write"]}])

        def wait():
            with pytest.raises(ProcessMessageWaitRequired):
                rt.messages.receive(pid, block=True, sender="human:owner", channel="human")

        with closing(CliCodingTurns(rt, db, "owner", "human")) as journal:
            first = journal.observe(pid)
            rt.human.output(pid, "initial reply")
            wait()
            if not terminal:
                assert journal.observe(pid).status == "awaiting_input"

        rounds = []
        for index in range(2):
            message = rt.human.send_process_message(pid, f"follow-up {index}", human="owner", channel="human")
            rt.messages.ack(pid, [message.message_id])
            output = rt.human.output(pid, f"reply {index}")
            rounds.append((message, output["request_id"]))
            if terminal and index == 1:
                rt.process.cancel(pid, "finished offline")
            else:
                wait()

        with closing(CliCodingTurns(rt, db, "owner", "human")) as journal:
            journal._audit_page_size = 1  # Wait and wake arrive on different pages.
            last = journal.observe(pid)
            assert journal.observe(pid) == last
            initial, second, third = journal.history.turns(first.session_id)
            assert initial.id == first.id and third == last
            for turn, (msg, output_id) in zip((second, third), rounds, strict=True):
                refs = journal.history.refs(turn.id)
                assert turn.created_at == msg.created_at
                assert [value for kind, value in refs if kind == "user"] == [msg.message_id]
                assert [value for kind, value in refs if kind == "human_request"] == [output_id]
                if turn.status == "awaiting_input":
                    assert ("handoff_output", output_id) in refs
            assert second.status == "awaiting_input"
            assert third.status == ("killed" if terminal else "awaiting_input")


@pytest.mark.parametrize("line", ["/exit", None])
def test_cli_detach_interrupts_pending_model_and_preserves_retry(tmp_path, monkeypatch, line):
    import threading
    from agent_libos.api.interactive_coding import can_retry_model

    started = threading.Event()
    interrupted = threading.Event()

    class WaitingModel:
        async def acomplete_action(self, messages, tools, **kwargs):
            started.set()
            try:
                await asyncio.wait_for(asyncio.Event().wait(), timeout=8)
            except asyncio.CancelledError:
                interrupted.set()
                raise

    with closing(Runtime.open("local", substrate=LocalResourceProviderSubstrate(tmp_path))) as rt:
        pid = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="work")
        rt.llm.client = WaitingModel()

        async def detach(queue):
            assert await asyncio.to_thread(started.wait, 5)
            queue.put_nowait(line)

        monkeypatch.setattr(cli, "_start_interactive_input_thread", lambda loop, queue, _: loop.create_task(detach(queue)))
        result = asyncio.run(cli._run_interactive_command(
            rt, SimpleNamespace(pid=pid, max_quanta=1, human="owner", message_channel="human")))
        assert interrupted.is_set() and can_retry_model(rt, rt.process.get(pid))
        assert result["target_pid"] == pid and len(rt.store.list_llm_calls(pid)) == 1


def test_cli_detaches_from_mailbox_syscall_and_keeps_wakeable_wait(tmp_path, monkeypatch):
    from agent_libos.models.exceptions import ProcessMessageWaitRequired
    from agent_libos.runtime.syscalls import LibOSSyscallSession

    with closing(Runtime.open("local", substrate=LocalResourceProviderSubstrate(tmp_path))) as rt:
        pid = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="wait for instructions")

        async def wait_for_input(target):
            with pytest.raises(ProcessMessageWaitRequired):
                await LibOSSyscallSession(rt, target).handle("process.receive_messages", {
                    "sender": "human:owner", "channel": "human", "block": True})
            return {"waiting_message": True}

        monkeypatch.setattr(rt, "arun_process_once", wait_for_input)

        async def detach(queue):
            while not waiting_for_input(rt.process.get(pid), "owner", "human"):
                await asyncio.sleep(0.01)
            queue.put_nowait("/exit")

        monkeypatch.setattr(cli, "_start_interactive_input_thread", lambda loop, queue, _: loop.create_task(detach(queue)))
        result = asyncio.run(asyncio.wait_for(cli._run_interactive_command(
            rt, SimpleNamespace(pid=pid, max_quanta=1, human="owner", message_channel="human")), timeout=6))
        assert result["results"] == [{"waiting_message": True}]
        assert waiting_for_input(rt.process.get(pid), "owner", "human")
        rt.human.send_process_message(pid, "wake up", human="owner", channel="human")
        assert rt.process.get(pid).status == ProcessStatus.RUNNABLE


def test_cli_detach_drains_dispatched_filesystem_write(tmp_path, monkeypatch):
    import threading
    from agent_libos.llm.interactive import interactive_attachment

    dispatched = threading.Event()
    with closing(Runtime.open("local", substrate=LocalResourceProviderSubstrate(tmp_path))) as rt:
        pid = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="edit",
                               capabilities=[{"resource": rt.filesystem.workspace_resource(), "rights": ["write"]}])
        provider_write = rt.substrate.filesystem.write_text

        def slow_write(*args, **kwargs):
            import time
            dispatched.set()
            deadline = time.monotonic() + 5
            attachment = interactive_attachment()
            while not attachment.detached:
                if time.monotonic() >= deadline:
                    raise AssertionError("CLI did not detach during the provider write")
                time.sleep(0.01)
            return provider_write(*args, **kwargs)

        monkeypatch.setattr(rt.substrate.filesystem, "write_text", slow_write)

        async def edit_file(target):
            await asyncio.to_thread(rt.filesystem.write_text, target, "done.txt", "finished")
            return {"wrote_file": True}

        async def detach(queue):
            assert await asyncio.to_thread(dispatched.wait, 5)
            queue.put_nowait("/exit")

        monkeypatch.setattr(rt, "arun_process_once", edit_file)
        monkeypatch.setattr(cli, "_start_interactive_input_thread", lambda loop, queue, _: loop.create_task(detach(queue)))
        result = asyncio.run(cli._run_interactive_command(
            rt, SimpleNamespace(pid=pid, max_quanta=1, human="owner", message_channel="human")))
        assert result["results"] == [{"wrote_file": True}]
        assert (tmp_path / "done.txt").read_text() == "finished"


@pytest.mark.parametrize("reply", ["/exit", "/answer ready"])
def test_cli_owns_input_for_blocking_human_syscall(tmp_path, monkeypatch, reply):
    from agent_libos.models.exceptions import HumanResponseRequired
    from agent_libos.runtime.syscalls import LibOSSyscallSession

    with closing(Runtime.open("local", substrate=LocalResourceProviderSubstrate(tmp_path))) as rt:
        pid = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="ask a question",
                               capabilities=[{"resource": "human:owner", "rights": ["write"]}])
        state = {}
        present = rt.human.present_terminal_request

        def presented(request, **kwargs):
            result = present(request, **kwargs)
            state["queue"].put_nowait(reply)
            return result

        monkeypatch.setattr(rt.human, "present_terminal_request", presented)
        monkeypatch.setattr(rt.human, "aprocess_next_terminal", lambda **kwargs: pytest.fail("concurrent terminal read"))
        monkeypatch.setattr(cli, "_start_interactive_input_thread", lambda loop, queue, _: state.update(queue=queue))

        async def ask(target):
            try:
                return await LibOSSyscallSession(rt, target).handle("human.ask", {"question": "Ready?"})
            except HumanResponseRequired as exc:
                return {"request_id": exc.request_id, "status": "pending"}

        monkeypatch.setattr(rt, "arun_process_once", ask)
        result = asyncio.run(asyncio.wait_for(cli._run_interactive_command(
            rt, SimpleNamespace(pid=pid, max_quanta=1, human="owner", message_channel="human")), timeout=8))
        response, = result["results"]
        if reply == "/exit":
            assert response["status"] == "pending"
            assert rt.process.get(pid).status == ProcessStatus.WAITING_HUMAN
            assert rt.human.get(response["request_id"]).status.value == "pending"
        else:
            assert response["answer"] == "ready"

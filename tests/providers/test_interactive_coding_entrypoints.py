"""Exercise the two interactive entry points using the native Human/mailbox tools."""

import asyncio
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json
from types import SimpleNamespace

from agent_libos import Runtime
from agent_libos.api import cli
from agent_libos.config import DEFAULT_CONFIG
from agent_libos.llm.client import LLMCompletion
from agent_libos.llm.interactive import waiting_for_input
from agent_libos.models import ProcessStatus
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
        assert "Host interactive completion contract" in messages[0]["content"]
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
    (project / "guide").write_text("新文件内容\n")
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


def test_interactive_cli_continues_in_same_pid_and_detaches_idle(tmp_path, monkeypatch):
    human, channel = "reviewer", "desk"
    config = replace(DEFAULT_CONFIG, llm=replace(DEFAULT_CONFIG.llm, prompt_layout="cache_optimized_v2"))
    with closing(Runtime.open("local", substrate=LocalResourceProviderSubstrate(tmp_path), config=config)) as rt:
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
        assert len(rt.human.requests.list(pid=p, human=human, status="delivered")) == 2


def test_cli_restart_recompiles_launch_ceiling_without_spent_or_revoked_grants(tmp_path):
    with closing(Runtime.open("local", substrate=LocalResourceProviderSubstrate(tmp_path))) as rt:
        pid = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="initial",
            capabilities=[{"resource": "human:owner", "rights": ["write"]},
                          {"resource": "human:one-use", "rights": ["write"], "uses_remaining": 1},
                          {"resource": "human:revoked", "rights": ["write"]}])
        revoked = next(c for c in rt.capability.capabilities_for(pid) if c.resource == "human:revoked")
        rt.capability.revoke(revoked.cap_id, revoked_by="host", require_authority=False)
        rt.process.cancel(pid, "stopped")
        state = {"pid": pid}
        cli._handle_interactive_line(rt, "/restart new task", state, "owner", "human", [])
        successor = state["pid"]
        assert successor != pid and rt.process.get(successor).status == ProcessStatus.RUNNABLE
        manifest = rt.authority_manifests.get_for_process(successor)
        assert manifest.metadata["previous_pid"] == pid
        assert [s["resource"] for s in manifest.authorized_capabilities] == ["human:owner"]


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
                    m = archive.send(pid, "second", human="owner", channel="human")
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
        rt.llm.client = model = ReplyAndWait(channel="human")
        with interactive_coding(rt.process.get(fresh), rt.config.runtime.coding_image_id, "owner", "human"):
            rt.run_until_idle(pids=[fresh], max_quanta=12)
        assert any("Completed 2. What next?" in text for text in model.prompts)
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
    (project / "note.txt").write_text("待核对的补充\n")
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

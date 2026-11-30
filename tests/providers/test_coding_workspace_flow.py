"""Symptom-only coding task with a scripted model and genuine tool/command receipts."""

import json
import os
import re
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from agent_libos.config import DEFAULT_CONFIG
from agent_libos.llm.client import LLMCompletion
from agent_libos.skills.builtin_catalog import get_builtin_skill_catalog
from benchmarks.long_horizon_agent.coding_workspace import CHECK, run_trial, trial_config
from tests.providers.test_tui_workbench import _review_in


def prompt_rows(messages, field):
    """Read a structured array from the latest matching tool result delivered to the model."""
    for message in reversed(messages):
        content = message.get("content")
        if not isinstance(content, str):
            continue
        for match in reversed(list(re.finditer(r'"' + field + r'"\s*:\s*\[', content))):
            try:
                rows, _ = json.JSONDecoder().raw_decode(content[match.end() - 1:])
            except ValueError:
                continue
            if rows and isinstance(rows[0], dict):
                yield from rows


class CodingModel:
    def __init__(self, *, wait_for_followup=False):
        self.wait_for_followup = wait_for_followup
        self.step = 0
        self.calls = 0
        self.digest = ""
        self.saw_nested = False
        self.source_path = self.test_path = self.old_line = ""
        self.line = 1

    def complete_action(self, messages, tools):
        self.calls += 1
        text = "\n".join(str(m.get("content")) for m in messages)
        self.saw_nested |= "Keep the public parse_fields" in text
        if self.step == 1:
            self.test_path = next(r["path"] for r in prompt_rows(messages, "matches") if r["path"].startswith("tests/"))
        if self.step == 2:
            found = next(r for r in prompt_rows(messages, "matches") if "def parse_fields" in (r.get("text") or ""))
            self.source_path, self.line = found["path"], found["line"]
            assert self.line > 1000
        if self.step == 3:
            self.old_line = next(r["text"].rstrip("\r\n") for r in prompt_rows(messages, "lines") if "return [" in r["text"])
        steps = (
            ("glob_files", {"pattern": "**/*.py"}),
            ("grep_files", {"pattern": "def parse_fields", "include": "*.py"}),
            ("read_file_lines", {"path": self.source_path, "start_line": self.line}),
            ("run_shell_command", {"argv": CHECK}),
            ("edit_text_file", {"path": self.source_path, "old_text": self.old_line,
                                "new_text": '    if not value.strip():\n        return []\n' + self.old_line}),
            ("read_file_lines", {"path": self.test_path}),
            ("edit_text_file", {"path": self.test_path, "old_text": "    def test_nonempty(self):",
                                "new_text": '    def test_empty(self):\n        self.assertEqual(parse_fields(""), [])\n\n    def test_nonempty(self):'}),
            ("run_shell_command", {"argv": CHECK}),
            ("human_output", {"message": "Fixed blank records and verified the regression."}),
        )
        if self.wait_for_followup:
            steps += (("receive_process_messages", {
                "sender": f"human:{DEFAULT_CONFIG.runtime.default_human}", "channel": "tui",
                "block": True, "include_acked": False, "ack": True,
            }),)
        else:
            steps += (("process_exit", {}), ("process_exit", {}))
        assert self.step < len(steps)
        name, args = steps[self.step]
        schema = {row["function"]["name"] for row in tools}
        if name not in schema:
            skill = next((r for r in prompt_rows(messages, "skills")
                          if name in r.get("allowed_tools", []) and r.get("package_sha256")), None)
            if skill:
                name, args = "activate_skill", {"skill_id": skill["skill_id"], "expected_package_sha256": skill["package_sha256"]}
            else:
                name, args = "discover_skills", {"text": name}
        else:
            digests = re.findall(r'content_sha256[^0-9a-f]{1,18}([a-f0-9]{64})', text)
            if self.step in (3, 6):
                assert digests, text[-500:]
                self.digest = digests[-1]
            if name == "edit_text_file":
                args["expected_content_sha256"] = self.digest
            if name == "process_exit" and self.step == len(steps) - 1:
                review = _review_in(messages)
                assert review, text[-500:]
                checks = review["command_verification"]
                assert [(r["status"], r["timing"], r["exit_code"]) for r in checks] == [
                    ("failed", "before_latest_edit", 1), ("succeeded", "after_latest_edit", 0)]
                args = {"review_token": review["review_token"], "completion_evidence": {
                    "acceptance_checks": [{"status": "completed", "evidence_tool_calls": ["edit_text_file", "run_shell_command"],
                                           "evidence_summary": "Changed source and regression. The project check exited zero."}
                                          for _ in review["requirements"]], "final_verification": ["run_shell_command"]}}
            self.step += 1
        return LLMCompletion(content="", usage={"prompt_tokens": 400, "completion_tokens": 80, "total_tokens": 480}, tool_calls=[{"id": f"coding-{self.calls}", "name": name, "arguments": json.dumps(args)}])


@pytest.mark.timeout(180)
@pytest.mark.skipif(os.name == "nt", reason="Host oracle requires subprocess resource limits")
@pytest.mark.parametrize("wait_for_followup", [False, True], ids=["exit", "handoff"])
def test_daily_coding_task_uses_real_verification_and_preserves_dirty_source(tmp_path: Path, wait_for_followup) -> None:
    model = CodingModel(wait_for_followup=wait_for_followup)
    result = run_trial(tmp_path, model)
    assert result["passed"], json.dumps(result)
    assert result["stop"] == ("awaiting_input" if wait_for_followup else "exited")
    assert model.saw_nested
    assert result["check_exit_codes"] == [1, 0]

    from agent_libos import Runtime
    from agent_libos.api.tui.controller import Workbench
    from agent_libos.api.tui.history import History
    from agent_libos.substrate import LocalResourceProviderSubstrate

    project, db = tmp_path / "project", tmp_path / "host.sqlite"
    with closing(Runtime.open(db, substrate=LocalResourceProviderSubstrate(project))) as runtime:
        history = History(project, db, config=runtime.config, state_dir=tmp_path / "index")
        bench = Workbench(runtime, history)
        try:
            rows = bench.snapshot()["items"]
            details = [bench.tool_detail(r["id"]) for r in rows if r.get("has_detail")]
            assert any("+++ b/fieldkit/parser.py\n@@" in body and "+        return []" in body for body in details)
            assert any("+++ b/tests/test_fields.py" in body for body in details)
            assert any("failed\ncwd  .\nargv" in body and "exit  1" in body and "FAILED" in body for body in details)
            assert any("succeeded\ncwd  .\nargv" in body and "exit  0" in body and "OK" in body for body in details)
        finally:
            bench.close()
            history.close()


@pytest.mark.parametrize("layout", ["legacy_v1", "cache_optimized_v2"])
def test_interactive_trial_preserves_host_prompt_layout(tmp_path, monkeypatch, layout):
    host_config = replace(DEFAULT_CONFIG, llm=replace(DEFAULT_CONFIG.llm, prompt_layout=layout))
    monkeypatch.setattr("agent_libos.config.load_config_from_project_root", lambda: host_config)
    monkeypatch.setattr("agent_libos.api.tui._host_profiles", lambda config, project: config)

    config = trial_config(tmp_path, client=None, interactive=True)
    assert config.llm.prompt_layout == layout


def test_old_terminal_session_gets_workspace_skill_on_its_next_turn(tmp_path, monkeypatch):
    """Reopen a pre-workspace store, replay its live PID, dispatch its queued TaskRun, and launch a new turn."""
    from hashlib import sha256

    from agent_libos.llm.interactive import conversation_for, interactive_coding
    from agent_libos.models import TaskRunRetention, TaskRunSpecV1, TaskRunStatus
    from agent_libos.models.task_runs import canonical_task_run_json
    from agent_libos.modules import core
    from agent_libos.utils.serde import to_jsonable
    from tests.providers import test_tui_workbench
    from tests.providers.test_tui_workbench import _workbench
    from tests.runtime.test_responses_replay_executor import CONFIG, ReplayClient, completion

    project, state = tmp_path / "project", tmp_path / "host"
    project.mkdir()
    state.mkdir(mode=0o700)
    (project / "parser.py").write_text("def parse(): pass\n")
    build_images = core.build_default_images
    added = {"glob_files", "grep_files", "read_file_lines", "edit_text_file"}
    config = replace(CONFIG, task_runs=replace(CONFIG.task_runs, plaintext_payloads_enabled=True))
    monkeypatch.setattr(test_tui_workbench, "DEFAULT_CONFIG", config)

    def previous_images(config):
        images = build_images(config)
        image = images[config.runtime.coding_image_id]
        prompt = re.sub(r"3\. For repository fixes,.*?   Edit deliberately\.", "3. Edit deliberately.",
                        image.system_prompt, count=1, flags=re.DOTALL)
        images[image.image_id] = replace(image, system_prompt=prompt,
                                         default_tools=[t for t in image.default_tools if t not in added])
        # Pin the complete default v0 manifest shipped at 85e8ff9. The old
        # store must keep exercising that release when the current image evolves.
        encoded = canonical_task_run_json(to_jsonable(images[image.image_id])).encode("utf-8")
        assert sha256(encoded).hexdigest() == "6c6ff2baed343ad7eff5c5085587adf54afeef681f2bb72c113c7a3bc3d2c7fd"
        return images

    with monkeypatch.context() as previous:
        previous.setattr(core, "build_default_images", previous_images)
        # The old one-shot Host sent the image's system prompt without a
        # coding-session contract. Its persisted Responses prefix must replay.
        previous.setattr("agent_libos.llm.executor.coding_root", lambda *_: False)
        previous.setattr(test_tui_workbench, "DEFAULT_CONFIG", replace(
            config, runtime=replace(config.runtime, coding_image_id="coding-agent:v0"),
        ))
        with _workbench(project, state) as (bench, runtime):
            bench.set_trust(True)
            session = bench.snapshot()["session_id"]
            previous.setattr(bench, "_schedule", lambda turn_id: None)
            original = bench.submit("Remember the parser", request_id="old")
            pid = bench.history.get_turn(original).pid
            assert not added.intersection(runtime.process.get(pid).tool_table)
            runtime.process.exit(pid)
            live = runtime.process.spawn(image="coding-agent:v0", goal="Resume the old binding")
            runtime.llm.client = old = ReplayClient([completion(1, name="discover_skills", arguments={"query": "time"})])
            assert runtime.run_process_once(live)["ok"]
            queued = runtime.task_runs.create(TaskRunSpecV1(
                goal="Review project", display_title="Old coding run", image_id="coding-agent:v0",
                retention=TaskRunRetention.PERMANENT,
            ), client_request_id="old-coding")

    with _workbench(project, state) as (bench, runtime):
        assert bench.snapshot()["session_id"] == session
        assert bench.history.get_turn(original).pid == pid
        assert not runtime.store.list_audit(actor="module:agent-libos-core:v0", action="image.replace")
        probed = []
        load_guidance = runtime.llm._load_project_guidance

        def observe_guidance(actor):
            probed.append(actor)
            return load_guidance(actor)

        monkeypatch.setattr(runtime.llm, "_load_project_guidance", observe_guidance)
        with interactive_coding(runtime.process.get(live), config.runtime.coding_image_id, "owner", "cli"):
            assert "coding workspace tools" not in conversation_for(live).instruction()
        runtime.llm.client = resumed = ReplayClient([
            completion(2, name="discover_skills", arguments={"query": "time"}),
            completion(3, name="discover_skills", arguments={"query": "time"}),
        ])
        assert runtime.run_process_once(live)["ok"]
        assert resumed.inputs[0][0] == old.inputs[0][0]
        recovered = runtime.task_runs.get(queued.run_id)
        assert recovered.status == TaskRunStatus.QUEUED
        advanced = runtime.task_runs.run_until_blocked(
            queued.run_id, expected_revision=recovered.revision, command_id="continue", max_quanta=1,
        )
        assert advanced.status == TaskRunStatus.RUNNING, advanced.blockers
        assert resumed.inputs[1][0] == old.inputs[0][0]
        assert not probed
        monkeypatch.setattr(bench, "_schedule", lambda turn_id: None)
        current = bench.submit("Find it again", request_id="new")
        new_pid = bench.history.get_turn(current).pid
        assert runtime.process.get(new_pid).image_id == "coding-agent:v1"
        skill = get_builtin_skill_catalog().get("agent-libos-coding-workspace")
        activated = runtime.tools.call(new_pid, "activate_skill", {
            "skill_id": skill.skill_id, "expected_package_sha256": skill.package_sha256})
        assert activated.ok
        found = runtime.tools.call(new_pid, "glob_files", {"pattern": "*.py"})
        assert found.ok and found.payload["matches"][0]["path"] == "parser.py"
        assert not added.intersection(runtime.process.get(pid).tool_table)


class InteractiveCodingModel(CodingModel):
    def __init__(self):
        super().__init__()
        self.handoffs = []
        self.reported = set()

    def complete_action(self, messages, tools):
        from benchmarks.long_horizon_agent.interactive_coding import SECOND

        prompt = "\n".join(str(m.get("content")) for m in messages)
        assert any("Host interactive completion contract" in m["content"] for m in messages if m["role"] == "user")
        if self.step in (5, 8) and self.step not in self.reported:
            self.reported.add(self.step)
            receive = {"sender": f"human:{DEFAULT_CONFIG.runtime.default_human}", "channel": "tui",
                       "block": True, "include_acked": False, "ack": True}
            steps = [] if self.step == 8 else [("run_shell_command", {"argv": CHECK})]
            steps.extend([("human_output", {"message": "项目测试退出码为 0。接下来要做什么？"}),
                          ("receive_process_messages", receive)])
            self.handoffs = steps
        action = self.handoffs[0] if self.handoffs else None
        if action is None:
            if self.step == 5:
                assert SECOND in prompt
            return super().complete_action(messages, tools)
        name, args = action
        if name not in {t["function"]["name"] for t in tools}:
            catalog = get_builtin_skill_catalog()
            skill = catalog.get(catalog.skill_for_tool(name))
            name, args = "activate_skill", {"skill_id": skill.skill_id, "expected_package_sha256": skill.package_sha256}
        else:
            self.handoffs.pop(0)
        self.calls += 1
        return LLMCompletion(content="", usage={"prompt_tokens": 400, "completion_tokens": 80, "total_tokens": 480},
                             tool_calls=[{"id": f"coding-{self.calls}", "name": name, "arguments": json.dumps(args)}])


@pytest.mark.timeout(180)
@pytest.mark.skipif(os.name == "nt", reason="Host oracle requires subprocess resource limits")
def test_two_coding_turns_use_one_composer_and_pid_with_independent_evidence(tmp_path):
    from benchmarks.long_horizon_agent.interactive_coding import run_interactive_trial

    report = run_interactive_trial(tmp_path, InteractiveCodingModel())
    assert report["passed"], json.dumps(report, ensure_ascii=False)
    assert [t["check_exit_codes"] for t in report["turns"]] == [[1, 0], [0]]
    for turn in report["turns"]:
        assert "接下来要做什么" in turn["reply"]
        assert [d["choice"] for d in turn["human_decisions"]] == ["approve"] * len(turn["check_exit_codes"])
    first, second = report["turns"]
    assert 0 < first["cumulative_model_calls"] < second["cumulative_model_calls"] == report["llm_calls"]


@pytest.mark.skipif(os.name == "nt", reason="Host oracle requires subprocess resource limits")
def test_interrupted_acceptance_reports_the_provider_stop_without_sending_another_request(tmp_path):
    from benchmarks.long_horizon_agent.interactive_coding import run_interactive_trial
    from tests.runtime.test_resource_budgets import TransientThenSuccessClient

    model = TransientThenSuccessClient()
    report = run_interactive_trial(tmp_path, model)
    assert not report["passed"] and report["stop"] == "paused"
    assert report["llm_calls"] == model.calls == 1
    assert report["wait_kind"] == "host_resume" and report["final_wait"] is None
    assert report["provider_stop"] == {"retryable": True, "categories": {"provider_error": 1}}
    assert model.SENTINEL not in json.dumps(report)

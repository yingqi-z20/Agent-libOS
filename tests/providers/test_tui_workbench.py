"""Run the workbench with a real store and Git worktree and a scripted LLM."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import TYPE_CHECKING, Any

import pytest

from agent_libos import Runtime
from agent_libos.config import DEFAULT_CONFIG
from agent_libos.llm.client import LLMCompletion
from agent_libos.skills.builtin_catalog import get_builtin_skill_catalog
from agent_libos.substrate import LocalResourceProviderSubstrate

if TYPE_CHECKING:
    from agent_libos.api.tui.controller import Workbench


_TURN_TIMEOUT_S = 300 if os.name == "nt" else 120


def _review_in(value: Any) -> dict[str, Any] | None:
    """Read the completion contract from exactly the prompt delivered to the client."""
    if isinstance(value, str):
        marker = '"completion_review":'
        if marker in value:
            _, _, raw = value.rpartition(marker)
            try:
                review, _ = json.JSONDecoder().raw_decode(raw.lstrip())
            except ValueError:
                return None
            return _review_in(review)
        return None
    if isinstance(value, dict):
        if isinstance(value.get("review_token"), str) and "requirements" in value:
            return value
        value = list(value.values())
    if isinstance(value, list):
        for child in reversed(value):
            found = _review_in(child)
            if found is not None:
                return found
    return None


class _EditModel:
    def __init__(self, content: str, reply: str) -> None:
        self.content = content
        self.reply = reply
        self.prompts: list[str] = []
        self.actions: list[str] = []
        self.steps = iter(("read_process_messages", "write_text_file", "human_output", "process_exit", "confirm"))
        self.next_step = next(self.steps)

    def complete_action(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> LLMCompletion:
        self.prompts.append(json.dumps(messages, ensure_ascii=False))
        step = self.next_step
        name = "process_exit" if step == "confirm" else step
        visible = {tool["function"]["name"] for tool in tools}
        args: dict[str, Any] = {}
        if name not in visible:
            catalog = get_builtin_skill_catalog()
            skill = catalog.get(catalog.skill_for_tool(name))
            assert skill is not None
            name = "activate_skill"
            args = {"skill_id": skill.name, "expected_package_sha256": skill.package_sha256}
        else:
            if step == "write_text_file":
                args = {"path": "result.txt", "content": self.content}
            elif step == "human_output":
                args = {"message": self.reply}
            elif step == "confirm":
                review = _review_in(messages)
                assert review is not None, "model did not receive completion review"
                args = {
                    "review_token": review["review_token"],
                    "completion_evidence": {
                        "acceptance_checks": [
                            {"status": "completed", "evidence_tool_calls": ["write_text_file"],
                             "evidence_summary": "Wrote the requested result."}
                            for _ in review["requirements"]
                        ],
                        "final_verification": ["write_text_file"],
                    },
                }
            self.next_step = next(self.steps, "done")
        self.actions.append(name)
        assert len(self.actions) < 16, self.actions
        return LLMCompletion(content="", tool_calls=[{
            "id": f"edit-{len(self.actions)}", "name": name, "arguments": json.dumps(args),
        }])


@contextmanager
def _workbench(project: Path, state: Path) -> Iterator[tuple[Workbench, Runtime]]:
    from agent_libos.api.tui.controller import Workbench
    from agent_libos.api.tui.history import History

    config = replace(DEFAULT_CONFIG, llm=replace(DEFAULT_CONFIG.llm, prompt_layout="cache_optimized_v2"))
    db = state / "runtime.sqlite"
    history = History(project, db, state_dir=state / "tui", config=config)
    substrate = LocalResourceProviderSubstrate(project)
    substrate.human.output_sink = lambda _message: None
    runtime = Runtime.open(db, substrate=substrate, config=config)
    try:
        controller = Workbench(runtime, history)
        try:
            yield controller, runtime
        finally:
            controller.close()
    finally:
        runtime.close()
        history.close()


def _until(workbench: Workbench, condition: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    deadline = time.monotonic() + (90 if os.name == "nt" else 40)
    while True:
        state = workbench.snapshot()
        if condition(state):
            return state
        if time.monotonic() > deadline:
            pytest.fail(f"timed out waiting for workbench: {state!r}")
        time.sleep(0.05)


def _completed_turn(workbench: Workbench) -> dict[str, Any]:
    # Queue one observation behind the submitted turn on its single worker.
    state = workbench._worker.submit(workbench.snapshot).result(timeout=_TURN_TIMEOUT_S)
    assert state["turns"] and not state["busy"], state
    return state


def _turn(
    workbench: Workbench, runtime: Runtime, prompt: str, *, content: str, reply: str
) -> tuple[str, _EditModel]:
    model = _EditModel(content, reply)
    runtime.llm.client = model
    request_id = f"write-{content.strip()}"
    turn_id = workbench.submit(prompt, request_id=request_id)
    state = _completed_turn(workbench)
    assert reply in [item["text"] for item in state["items"]], (state, model.actions)
    assert model.next_step == "done", model.actions
    assert workbench.submit(prompt, request_id=request_id) == turn_id
    assert not workbench.snapshot()["busy"]
    return turn_id, model


@pytest.mark.timeout(2 * _TURN_TIMEOUT_S)
@pytest.mark.skipif(shutil.which("git") is None, reason="requires a host Git executable")
@pytest.mark.parametrize("replace_attachment", [False, True], ids=["original-attachment", "changed-attachment"])
def test_file_attachment_changes_and_prior_reply_survive_reopening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replace_attachment: bool,
) -> None:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    project = tmp_path / "project"
    project.mkdir()
    state = tmp_path / "host"
    state.mkdir(mode=0o700)
    subprocess.run(["git", "init", "--quiet"], cwd=project, check=True)
    (project / "recipe.txt").write_bytes(b"preamble\nTANGERINE-SOURCE\n")
    (project / "existing.txt").write_bytes(b"baseline\n")
    subprocess.run(["git", "add", "."], cwd=project, check=True)
    subprocess.run(["git", "-c", "commit.gpgsign=false", "-c", "user.name=Fixture",
                    "-c", "user.email=fixture@example.invalid", "commit", "-qm", "baseline"],
                   cwd=project, check=True)
    (project / "existing.txt").write_bytes(b"preexisting-dirty-line\n")

    with _workbench(project, state) as (bench, runtime):
        bench.set_trust(True)
        session_id = bench.snapshot()["session_id"]
        assert "recipe.txt" in bench.files("recipe")
        first, model = _turn(bench, runtime, "Use @recipe.txt#2-2 to write result.txt.",
                             content="first draft\n", reply="The release name is kumquat.")
        assert any("TANGERINE-SOURCE" in prompt for prompt in model.prompts)
        historical = bench.diff("turn", first)
        assert "+first draft" in historical
        assert "preexisting-dirty-line" not in historical
        assert "preexisting-dirty-line" in bench.diff("workspace")
    with _workbench(project, state) as (bench, runtime):
        bench.select_session(session_id)
        assert bench.diff("turn", first) == historical
        if replace_attachment:
            (project / "recipe.txt").write_bytes(b"preamble\nREPLACED-SOURCE\n")
        _, model = _turn(bench, runtime, "Use the release name in the previous reply.",
                         content="kumquat\n", reply="Release name applied.")
        assert any("The release name is kumquat." in prompt for prompt in model.prompts)
        if replace_attachment:
            assert all("REPLACED-SOURCE" not in prompt for prompt in model.prompts)
            assert any("referenced version unavailable" in prompt for prompt in model.prompts)
        else:
            assert any("TANGERINE-SOURCE" in prompt for prompt in model.prompts)
        assert (project / "result.txt").read_text(encoding="utf-8") == "kumquat\n"
        assert bench.diff("turn", first) == historical


@pytest.mark.skipif(os.name != "posix", reason="uses the POSIX printf executable")
def test_direct_command_can_be_reviewed_once_and_replayed_after_restart(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    state = tmp_path / "state"
    state.mkdir(mode=0o700)
    command = "!printf command-result-%s approved"
    with _workbench(project, state) as (bench, runtime):
        bench.set_trust(True)
        session_id = bench.snapshot()["session_id"]
        bench.submit(command, request_id="user-command-1")
        pending = bench.snapshot()
        assert not pending["turns"]
        assert len(pending["requests"]) == 1
        assert pending["items"][0]["exit_code"] is None
        assert all("command-result-approved" not in item["text"] for item in pending["items"])
        request = pending["requests"][0]
        assert "printf" in request["prompt"] + request["detail"]
        bench.respond(request["id"], "approve")
        done = bench.snapshot()
        assert any("command-result-approved" in i["text"] for i in done["items"])
        assert done["items"][0]["exit_code"] == 0
        assert not done["requests"]
        assert not runtime.store.list_llm_calls()
    with _workbench(project, state) as (bench, runtime):
        bench.select_session(session_id)
        bench.submit(command, request_id="user-command-1")
        done = bench.snapshot()
        assert not done["requests"]
        assert sum("command-result-approved" in i["text"] for i in done["items"]) == 1
        assert len(bench.history.commands(session_id)) == 1
        assert not runtime.store.list_llm_calls()


@pytest.mark.timeout(_TURN_TIMEOUT_S)
def test_keyboard_coding_workflow_reopens_the_reviewed_file(tmp_path: Path) -> None:
    from textual import events
    from textual.widgets import Static
    from agent_libos.api.tui.app import Approval, TurnDiff, WorkbenchApp
    from tests.support.tui import press_button_and_wait

    project = tmp_path / "项目"
    project.mkdir()
    state = tmp_path / "host"
    state.mkdir(mode=0o700)
    (project / "资料 清单.txt").write_text("ignored\nTANGERINE-SOURCE\n", encoding="utf-8")
    reply = "## 已写入\n\n```python\nprint('kumquat')\n```"

    async def edit(bench: Workbench, runtime: Runtime) -> str:
        model = _EditModel("verified draft\n", reply)
        runtime.llm.client = model
        app = WorkbenchApp(bench, language="zh")
        async with app.run_test(size=(120, 32)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.press("读", "@", "资")
            await app.workers.wait_for_complete()
            assert [c.key for c in app.prompt.matches] == ["资料 清单.txt"]
            await pilot.press("enter")
            assert app.composer.text == '读@"资料 清单.txt"'
            app.composer.post_message(events.Paste("#2-2 写入 result.txt"))
            await pilot.press("enter")
            await app.workers.wait_for_complete()
            finished = await asyncio.to_thread(_completed_turn, bench)
            assert any(item["text"] == reply for item in finished["items"]), finished
            await app.refresh_view()
            assert any("TANGERINE-SOURCE" in p for p in model.prompts)
            assert any("python\nprint('kumquat')" in getattr(widget.content, "plain", "")
                       for widget in app.entries.query(Static))

            app.composer.post_message(events.Paste("!python --version"))
            await pilot.press("enter")
            await app.workers.wait_for_complete()
            card = app.query_one(Approval)
            approve = next(b for b, decision in card.actions.items() if decision == "approve")
            await press_button_and_wait(pilot, approve, "mutate")
            assert not app.state["requests"], (card.request["request_id"], app.state["requests"])
            assert any(i["kind"] == "command" and "Python 3." in i["text"] for i in app.state["items"])
            await press_button_and_wait(pilot, app.query_one(TurnDiff), "read_diff")
            await pilot.press("down")
            assert app.review.selected.path == "result.txt"
            assert "+verified draft" in app.review.patch.content.plain
            return app.review.patch.content.plain

    with _workbench(project, state) as (bench, runtime):
        bench.set_trust(True)
        frozen = asyncio.run(edit(bench, runtime))
    (project / "result.txt").write_text("later version\n", encoding="utf-8")

    async def reopen(bench: Workbench) -> None:
        app = WorkbenchApp(bench, language="zh")
        async with app.run_test(size=(80, 24)) as pilot:
            await app.workers.wait_for_complete()
            await press_button_and_wait(pilot, app.query_one(TurnDiff), "read_diff")
            await pilot.press("down")
            assert app.screen.has_class("review-only")
            assert app.review.selected.path == "result.txt" and app.review.patch.content.plain == frozen
            assert not app.prompt.sent

    with _workbench(project, state) as (bench, _):
        asyncio.run(reopen(bench))

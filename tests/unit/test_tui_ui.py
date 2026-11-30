"""Exercise the workbench through Textual's keyboard, paste, and resize events."""
from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import pytest
from textual import events
from textual.widgets import Collapsible, Static

from agent_libos.api.tui.app import Activity, Approval, WorkbenchApp
from agent_libos.api.tui.ui_dialogs import Picker
from agent_libos.config import DEFAULT_CONFIG


class WorkbenchFixture:
    config = DEFAULT_CONFIG

    def __init__(self) -> None:
        self.state = {
            "project": "/tmp/示例", "trusted": True, "model": "local", "status": "ready",
            "session_id": "one", "sessions": [{"id": "one", "title": "First"}],
            "models": [{"id": "local", "label": "Local", "missing_env": "TEST_KEY"}],
            "items": [], "requests": [], "turns": [],
        }
        self.sent: list[tuple[str, str]] = []
        self.decisions: list[tuple[str, str, str]] = []

    def snapshot(self):
        return deepcopy(self.state)

    def submit(self, text: str, *, request_id: str) -> None:
        self.sent.append((text, request_id))
        self.state["items"].append({"id": "u", "kind": "user", "text": text})
        self.state["items"].append({"id": "t", "kind": "tool", "title": "read_file", "text": "file read"})

    def set_trust(self, enabled: bool) -> None:
        self.state["trusted"] = enabled

    def files(self, query: str):
        return [p for p in ["src/parser.py", "src/中文 file.py"] if query in p]

    def diff(self, scope: str, turn_id: str | None = None) -> str:
        return f"{scope} {turn_id}\n+new\n-old"

    def respond(self, request_id: str, choice: str, answer: str) -> None:
        self.decisions.append((request_id, choice, answer))
        self.state["requests"] = []

    def session_choices(self):
        return self.state["sessions"]

    def select_session(self, session_id: str) -> None:
        self.state["session_id"] = session_id


def test_poll_timer_uses_host_interval() -> None:
    async def scenario():
        bench = WorkbenchFixture()
        bench.config = replace(DEFAULT_CONFIG, gui=replace(DEFAULT_CONFIG.gui, tui_poll_interval_s=1.25))
        app = WorkbenchApp(bench, language="en")
        with patch.object(app, "set_interval", wraps=app.set_interval) as timer:
            async with app.run_test() as pilot:
                await pilot.pause()
                timer.assert_any_call(1.25, app.poll)

    asyncio.run(scenario())


def test_composer_and_filtered_pickers_support_cjk_newlines_and_paste() -> None:
    async def scenario():
        bench = WorkbenchFixture()
        app = WorkbenchApp(bench, language="zh")
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            assert app.focused is app.composer
            app.composer.post_message(events.Paste("看这个文件"))
            await pilot.press("ctrl+j", "给", "@")
            await pilot.pause(0.3)
            assert app.prompt.options.display and app.focused is app.composer
            await pilot.press("p", "a", "r")
            await pilot.pause(0.3)
            assert app.prompt.options.option_count == 1
            await pilot.press("enter")
            await pilot.pause()
            assert app.composer.text == "看这个文件\n给@src/parser.py"
            await pilot.press("enter")
            await pilot.pause()
            assert bench.sent[0][0] == "看这个文件\n给@src/parser.py"
            assert app.composer.text == ""
            assert app.query_one(Collapsible).collapsed
            await pilot.press("ctrl+p", "m", "o", "d", "enter")
            await pilot.pause()
            assert isinstance(app.screen, Picker)
            assert app.screen.matches[0].label.endswith("TEST_KEY")

    asyncio.run(scenario())


def test_typing_a_literal_at_sign_does_not_open_the_attachment_picker() -> None:
    async def scenario():
        app = WorkbenchApp(WorkbenchFixture(), language="en")
        async with app.run_test() as pilot:
            await pilot.pause()
            for prefix in ("explain `", "escaped \\", "```python\n", "~~~\n", "user",
                           "> ~~~python\n> ", "1. Example\n\n   - ```python\n\n     "):
                app.composer.load_text("")
                app.composer.post_message(events.Paste(prefix))
                await pilot.pause()
                await pilot.press("@")
                assert app.composer.text == prefix + "@"
                assert app.prompt.anchor is None
            app.composer.load_text("")
            app.composer.post_message(events.Paste("```\n@literal\n```\nSee "))
            await pilot.pause()
            await pilot.press("@")
            await pilot.pause()
            assert app.prompt.trigger == "@"

    asyncio.run(scenario())


def test_explicit_project_trust_then_approval_uses_projected_id() -> None:
    async def scenario():
        bench = WorkbenchFixture()
        bench.state["trusted"] = False
        app = WorkbenchApp(bench, language="en")
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            app.composer.load_text("work on the project")
            await pilot.press("enter", "enter")
            await pilot.pause()
            assert not bench.sent
            assert app.composer.text == "work on the project"
            await pilot.press("enter", "down", "enter")
            await pilot.pause()
            assert bench.state["trusted"]
            assert len(bench.sent) == 1
            bench.state["requests"] = [{
                "id": "r@revision2", "prompt": "Read x?", "detail": "Path: x",
                "choices": [{"id": "reject", "label": "Reject"}],
            }]
            await app.refresh_view()
            button = next(iter(app.query_one(Approval).actions))
            button.press()
            await pilot.pause()
            assert bench.decisions == [("r@revision2", "reject", "")]
            assert not list(app.query(Approval))

    asyncio.run(scenario())


def test_diff_moves_from_split_view_to_fullscreen_and_drafts_follow_sessions() -> None:
    async def scenario():
        bench = WorkbenchFixture()
        bench.state["sessions"].append({"id": "two", "title": "Second"})
        app = WorkbenchApp(bench, language="en")
        async with app.run_test(size=(120, 32)) as pilot:
            await pilot.pause()
            app.composer.load_text("draft in first")
            app.command("/diff")
            await pilot.pause()
            assert app.review.display
            await pilot.resize_terminal(80, 24)
            await pilot.pause()
            assert app.screen.has_class("review-only")
            await pilot.press("escape", "ctrl+o", "down", "enter")
            await pilot.pause()
            assert app.state["session_id"] == "two"
            assert app.composer.text == ""
            await pilot.press("ctrl+o", "enter")
            await pilot.pause()
            assert app.composer.text == "draft in first"
            app.command("/diff")
            await pilot.pause()
            assert app.screen.has_class("review-only")

    asyncio.run(scenario())


def test_new_events_preserve_scrollback_and_approval_answer_draft() -> None:
    async def scenario():
        bench = WorkbenchFixture()
        bench.state["items"] = [
            {"id": str(i), "kind": "assistant", "text": f"Line {i}"} for i in range(32)
        ]
        bench.state["requests"] = [{
            "id": "r", "prompt": "Details?", "choices": [{"id": "answer", "label": "Answer"}],
            "allow_answer": True,
        }]
        app = WorkbenchApp(bench, language="en")
        async with app.run_test(size=(80, 24)) as pilot:
            from textual.widgets import Input
            await app.workers.wait_for_complete()
            await pilot.pause()
            answer = app.query_one(Approval).query_one(Input)
            answer.value = "Still typing"
            assert app.log_view.max_scroll_y > 8
            app.log_view.scroll_to(y=8, animate=False, immediate=True)
            assert app.log_view.scroll_y == 8
            bench.state["items"].append({"id": "33", "kind": "tool", "text": "running",
                                         "title": "[link=hidden]literal[/link]"})
            await app.refresh_view()
            await pilot.pause()
            assert app.log_view.scroll_y == 8
            assert app.query_one(Approval).query_one(Input).value == "Still typing"
            assert "[link=hidden]literal[/link]" in app.query_one(Collapsible).title.plain

    asyncio.run(scenario())


def test_unrelated_approval_changes_preserve_the_focused_answer() -> None:
    from textual.widgets import Input

    async def scenario():
        bench = WorkbenchFixture()
        question = {"id": "one", "prompt": "First question", "allow_answer": True,
                    "choices": [{"id": "answer", "label": "Answer"}]}
        bench.state["requests"] = [question]
        app = WorkbenchApp(bench, language="en")
        async with app.run_test() as pilot:
            await pilot.pause()
            answer = app.query_one(Approval).query_one(Input)
            answer.focus()
            answer.value = "Still typing"
            bench.state["requests"].insert(0, dict(question, id="two"))
            await app.refresh_view()
            assert [card.request["id"] for card in app.query(Approval)] == ["two", "one"]
            assert app.focused is answer and answer.value == "Still typing"
            bench.state["requests"].pop(0)
            await app.refresh_view()
            assert app.focused is answer and answer.value == "Still typing"
            bench.state["requests"] = [dict(question, id="one-revised")]
            await app.refresh_view()
            assert app.query_one(Approval).query_one(Input).value == ""

    asyncio.run(scenario())


def test_send_reuses_uncertain_receipts_and_rotates_a_confirmed_unstarted_receipt() -> None:
    from agent_libos.api.tui.errors import SubmissionNotStarted, WorkbenchInputError

    async def scenario():
        bench = WorkbenchFixture()
        attempts = []
        def submit(text, *, request_id):
            attempts.append(request_id)
            if len(attempts) == 1:
                raise OSError("Acknowledgement unavailable")
            if len(attempts) == 2:
                raise SubmissionNotStarted(WorkbenchInputError("Turn did not start"))
        bench.submit = submit
        app = WorkbenchApp(bench, language="en")
        async with app.run_test() as pilot:
            await pilot.pause()
            app.composer.load_text("try this task")
            for _ in range(2):
                await pilot.press("enter")
                await app.workers.wait_for_complete()
                assert app.composer.text == "try this task"
            await pilot.press("enter")
            await app.workers.wait_for_complete()
            assert attempts[0] == attempts[1] != attempts[2]
            assert app.composer.text == ""
            assert list(app.prompt.sent["one"]) == ["try this task"]

    asyncio.run(scenario())


def test_revoking_trust_clears_diff_and_discards_inflight_review() -> None:
    import threading

    async def scenario():
        bench = WorkbenchFixture()
        app = WorkbenchApp(bench, language="en")
        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            app.command("/diff")
            await pilot.pause()
            assert app.review.display
            started, finish = threading.Event(), threading.Event()
            def slow_diff(scope: str, turn_id: str | None):
                started.set()
                finish.wait(3)
                return "old patch"
            bench.diff = slow_diff
            app.command("/diff")
            await pilot.pause()
            assert started.is_set()
            app.command("/permissions")
            await pilot.press("down", "enter")
            await pilot.pause()
            assert not app.review.display
            assert not bench.state["trusted"]
            finish.set()
            await pilot.pause(0.1)
            assert not app.review.display
            assert not app.review.patch.content
            assert app.review.document is None and app.review.choices.option_count == 0

    asyncio.run(scenario())


def test_session_switch_and_duplicate_send_during_admission_keep_original_session() -> None:
    import threading

    async def scenario():
        bench = WorkbenchFixture()
        bench.state["sessions"].append({"id": "two", "title": "Second"})
        started, finish = threading.Event(), threading.Event()
        accepted = []
        def slow_submit(text: str, *, request_id: str):
            started.set()
            finish.wait(3)
            accepted.append((bench.state["session_id"], text))
        bench.submit = slow_submit
        app = WorkbenchApp(bench, language="en")
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            app.composer.load_text("for one")
            await pilot.press("enter")
            await pilot.pause()
            assert started.is_set()
            await pilot.press("enter", "ctrl+o", "down", "enter")
            await pilot.pause()
            assert app.state["session_id"] == "one"
            finish.set()
            await pilot.pause(0.1)
            assert accepted == [("one", "for one")]

    asyncio.run(scenario())


def test_per_project_session_list_loads_on_demand_and_history_pages() -> None:
    async def scenario():
        bench = WorkbenchFixture()
        calls = []
        def sessions():
            calls.append("sessions")
            return [{"id": "one", "title": "First"}]
        def page(direction):
            calls.append(direction)
            bench.state.update(has_older=False, has_newer=True)
            bench.state["items"] = [{"id": "old", "kind": "user", "text": "Earlier prompt"}]
        bench.session_choices = sessions
        bench.page_history = page
        del bench.state["sessions"]
        bench.state["has_older"] = True
        app = WorkbenchApp(bench, language="en")
        async with app.run_test() as pilot:
            await pilot.pause()
            assert calls == []
            app.older.press()
            await pilot.pause()
            assert calls == ["older"]
            assert app.older.disabled and not app.newer.disabled
            assert app.state["items"][0]["id"] == "old"
            await pilot.press("ctrl+o")
            await pilot.pause()
            assert calls == ["older", "sessions"]
            assert app.screen.matches[0].label == "First"

    asyncio.run(scenario())


def test_unexpected_provider_error_text_cannot_reach_widgets() -> None:
    from agent_libos.api.tui.errors import WorkbenchInputError
    from agent_libos.api.tui.ui_labels import problem_text
    from agent_libos.models.exceptions import ValidationError

    assert "private" not in problem_text(ValidationError("private token"))
    assert problem_text(WorkbenchInputError("select a line range")) == "select a line range"

def test_consecutive_activity_is_compact_and_stays_open_as_the_turn_progresses() -> None:
    async def scenario():
        bench = WorkbenchFixture()
        bench.state["items"] = [
            {"id": "u", "kind": "user", "text": "Inspect this file", "turn_id": "t1"},
            {"id": "m", "kind": "tool", "title": "Model request", "text": "succeeded", "turn_id": "t1"},
            {"id": "r", "kind": "tool", "title": "read_file", "text": "running", "turn_id": "t1"},
        ]
        app = WorkbenchApp(bench, language="en")
        async with app.run_test() as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            group = app.query_one(Activity)
            assert group.collapsed
            assert group.size.height == 1
            assert "2 steps   read_file  ·  running" == group.title.plain
            group.collapsed = False
            bench.state["items"][-1]["text"] = "succeeded"
            bench.state["items"].append({"id": "w", "kind": "tool", "title": "write_file",
                                          "text": "waiting", "turn_id": "t1"})
            await app.refresh_view()
            assert app.query_one(Activity) is group and not group.collapsed
            assert str(group.detail.content).splitlines() == [
                "Model request  ·  succeeded", "read_file  ·  succeeded", "write_file  ·  waiting",
            ]
            bench.state["items"].extend([
                {"id": "a", "kind": "assistant", "text": "Done", "turn_id": "t1"},
                {"id": "e", "kind": "tool", "title": "process_exit", "text": "succeeded", "turn_id": "t1"},
            ])
            await app.refresh_view()
            groups = list(app.query(Activity))
            assert groups[0] is group and not group.collapsed
            assert len(groups) == 2 and groups[1].collapsed

    asyncio.run(scenario())


def test_expanding_coding_steps_presents_edit_diff_and_nonzero_command_receipt() -> None:
    async def scenario():
        bench = WorkbenchFixture()
        bench.state["items"] = [{"id": key, "kind": "tool", "title": name, "turn_id": "t",
                                 "text": "completed", "has_detail": True}
                                for key, name in (("a", "tool.edit_text_file"), ("b", "tool.run_shell_command"))]
        opened = []
        def detail(key):
            opened.append(key)
            return "@@ -9 +9 @@\n-old\n+new" if key == "a" else "failed\ncwd  .\nexit  1\nstderr\nassertion failed"
        bench.tool_detail = detail
        app = WorkbenchApp(bench, language="en")
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            activity = app.query_one(Activity)
            assert activity.collapsed and not opened
            activity.collapsed = False
            await pilot.pause()
            assert opened == ["a", "b"]
            assert "+new" in str(activity.detail.content)
            assert "exit  1" in str(activity.detail.content)
    asyncio.run(scenario())


def test_detail_read_refused_during_expand_or_refresh_keeps_workbench_usable() -> None:
    from agent_libos.models.exceptions import CapabilityDenied

    async def scenario():
        bench = WorkbenchFixture()
        step = {"id": "first", "kind": "tool", "title": "edit_text_file", "turn_id": "t",
                "text": "completed", "has_detail": True}
        bench.state["items"] = [step]
        opened = []

        def denied(key):
            opened.append(key)
            raise CapabilityDenied("private backend detail")

        bench.tool_detail = denied
        app = WorkbenchApp(bench, language="en")
        async with app.run_test() as pilot:
            await pilot.pause()
            activity = app.query_one(Activity)
            activity.collapsed = False
            await pilot.pause()
            assert activity.results == {"first": "Tool result unavailable"}
            bench.state["items"].append(dict(step, id="next"))
            await app.refresh_view()
            await app.workers.wait_for_complete()
            assert opened == ["first", "next"]
            assert activity.results["next"] == "Tool result unavailable"
            assert "private" not in str(activity.detail.content)
            app.composer.focus()
            await pilot.press("a")
            assert app.composer.text == "a"

    asyncio.run(scenario())


@pytest.mark.parametrize(("size", "language", "query"), [((80, 24), "zh", "模型"), ((120, 32), "en", "mod")])
def test_home_inline_commands_and_literal_paste(size, language, query) -> None:
    async def scenario():
        bench = WorkbenchFixture()
        app = WorkbenchApp(bench, language=language)
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            assert app.query_one("#chat").has_class("home")
            assert app.composer.region.y < size[1] * 0.65
            assert "TEST_KEY" in str(app.status_line.content) and app.model_button.display
            await pilot.click("#open-models")
            assert isinstance(app.screen, Picker)
            await pilot.press("escape")
            app.composer.focus()
            await pilot.press("/", *query, "tab")
            assert app.composer.text == "/models" and app.prompt.anchor is None
            await pilot.press("enter")
            assert isinstance(app.screen, Picker)
            await pilot.press("escape", "/", *"rest", "enter")
            assert app.composer.text == "/restart " and not bench.sent
            app.composer.clear()
            await pilot.press("/", "s", "escape")
            assert app.composer.text == "/s" and app.prompt.anchor is None
            app.composer.clear()
            app.composer.post_message(events.Paste("/models\n@src/a.py"))
            await pilot.pause()
            assert app.composer.text == "/models\n@src/a.py"
            assert app.prompt.anchor is None and not bench.sent
            bench.state.update(has_history=True, trusted=False)
            await app.refresh_view()
            await pilot.pause()
            assert not app.query_one("#chat").has_class("home")
            assert app.composer.region.bottom >= size[1] - 2

    asyncio.run(scenario())


def test_multiline_history_restores_drafts_and_only_keeps_confirmed_inputs_per_session() -> None:
    async def scenario():
        bench = WorkbenchFixture()
        bench.config = replace(DEFAULT_CONFIG, gui=replace(DEFAULT_CONFIG.gui, tui_input_history_limit=2))
        app = WorkbenchApp(bench, language="en")
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            for text in ("discarded", "next", "last\nline"):
                app.prompt.set_text(text)
                await pilot.press("enter")
                await app.workers.wait_for_complete()
            app.prompt.set_text("draft\nmine")
            await pilot.press("up")
            assert app.composer.text == "draft\nmine" and app.composer.cursor_location[0] == 0
            await pilot.press("up")
            assert app.composer.text == "last\nline"
            await pilot.press("up", "up")
            assert app.composer.text == "next"
            await pilot.press("down", "down")
            assert app.composer.text == "draft\nmine"
            bench.select_session("two")
            await app.refresh_view()
            await pilot.press("up")
            assert app.composer.text == ""
            bench.select_session("one")
            await app.refresh_view()
            assert app.composer.text == "draft\nmine"
            await pilot.press("up", "up")
            assert app.composer.text == "last\nline"
            bench.select_session("two")
            await app.refresh_view()
            bench.select_session("one")
            await app.refresh_view()
            await pilot.press("down")
            assert app.composer.text == "draft\nmine"
            assert list(app.prompt.sent["one"]) == ["next", "last\nline"]
        assert not app.prompt.sent and not app.prompt.drafts and not app.composer.text

    asyncio.run(scenario())


@pytest.mark.parametrize("change", ["query", "session", "trust"])
def test_stale_file_search_cannot_repopulate_inline_choices(change) -> None:
    import threading

    async def scenario():
        bench = WorkbenchFixture()
        started, release = threading.Event(), threading.Event()

        def search(query):
            if query == "a":
                started.set()
                release.wait(5)
                return ["private-old-name"]
            return ["fresh"] if query else []

        bench.files = search
        app = WorkbenchApp(bench, language="en")
        async with app.run_test() as pilot:
            await pilot.pause()
            await pilot.press("@", "a")
            try:
                assert await asyncio.to_thread(started.wait, 3)
                if change == "query":
                    await pilot.press("b")
                else:
                    if change == "trust":
                        bench.set_trust(False)
                    else:
                        bench.select_session("two")
                    await app.refresh_view()
            finally:
                release.set()
            await app.workers.wait_for_complete()
            assert [c.key for c in app.prompt.matches] == (["fresh"] if change == "query" else [])
            assert "private-old-name" not in app.composer.text

    asyncio.run(scenario())


def test_review_selection_survives_both_layouts_and_uses_one_released_patch() -> None:
    async def scenario():
        bench = WorkbenchFixture()
        patch_text = ("Staged\ndiff --git a/one b/one\n--- a/one\n+++ b/one\n@@\n+one\n"
                      "Unstaged\ndiff --git a/two b/two\n--- a/two\n+++ b/two\n@@\n+two\n"
                      "Untracked\n中文 文件\n")
        with patch.object(bench, "diff", return_value=patch_text) as diff:
            app = WorkbenchApp(bench, language="zh")
            async with app.run_test(size=(120, 32)) as pilot:
                await pilot.pause()
                app.command("/diff")
                await pilot.pause()
                review = app.review
                assert review.choices.option_count == 4 and review.patch.content.plain == patch_text
                await pilot.press("down", "down")
                assert review.selected.path == "two" and "+one" not in review.patch.content.plain
                await pilot.resize_terminal(80, 24)
                await pilot.pause()
                assert review.region.width == 80 and not app.query_one("#chat").display
                assert review.selected.group == "Unstaged"
                await pilot.resize_terminal(120, 32)
                await pilot.pause()
                assert review.selected.path == "two" and app.query_one("#chat").display
                await pilot.press("down", "enter")
                assert app.focused is review.body
                assert review.patch.content.plain.strip() == "中文 文件"
                diff.assert_called_once_with("workspace", None)
                bench.select_session("two")
                await app.refresh_view()
                assert review.document is None and review.choices.option_count == 0

    asyncio.run(scenario())


def test_changed_earlier_row_preserves_later_markdown_widget_and_docked_decision() -> None:
    async def scenario():
        bench = WorkbenchFixture()
        bench.state["items"] = [{"id": str(i), "kind": "assistant", "text": "# Reply\n\n- item"} for i in range(20)]
        bench.state["requests"] = [{"id": "request", "prompt": "Read the project?", "detail": "path\n" * 40,
                                    "choices": [{"id": "reject", "label": "Reject"}]}]
        app = WorkbenchApp(bench, language="en")
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            last = app.row_widgets[-1]
            assert "• item" in last.query(Static).last().content.plain
            app.log_view.scroll_home(animate=False, immediate=True)
            assert app.decision_dock.region.bottom <= app.composer.region.y
            assert 0 < app.decision_dock.region.height <= 8
            bench.state["items"][0]["text"] = "Updated"
            await app.refresh_view()
            assert app.row_widgets[-1] is last
            assert app.log_view.scroll_y == 0
            anchor = app.row_widgets[5]
            top = anchor.virtual_region.y
            app.log_view.scroll_to(y=top, animate=False, immediate=True)
            bench.state["items"][0]["text"] = "A longer update\n" * 6
            await app.refresh_view()
            await pilot.pause()
            assert app.log_view.scroll_y == anchor.virtual_region.y
            button = next(iter(app.query_one(Approval).actions))
            button.focus()
            await pilot.press("enter")
            assert bench.decisions == [("request", "reject", "")]

    asyncio.run(scenario())


def test_denied_file_presentation_removes_previous_review_and_hides_provider_details() -> None:
    from agent_libos.models.exceptions import CapabilityDenied

    async def scenario():
        bench = WorkbenchFixture()
        bench.set_trust(False)
        app = WorkbenchApp(bench, language="en")
        with patch.object(bench, "files", side_effect=CapabilityDenied("private-path")) as search:
            async with app.run_test(size=(120, 32)) as pilot:
                await pilot.pause()
                await pilot.press("@")
                await app.workers.wait_for_complete()
                search.assert_not_called()
                await pilot.press("escape")
                bench.set_trust(True)
                await app.refresh_view()
                app.composer.clear()
                await pilot.press("@")
                await app.workers.wait_for_complete()
                search.assert_called_once_with("")
                assert app.prompt.note.display and "private-path" not in str(app.prompt.note.content)
                assert not app.prompt.matches
                await pilot.press("escape")
                app.command("/diff workspace")
                await app.workers.wait_for_complete()
                assert app.review.display
                with patch.object(bench, "diff", side_effect=CapabilityDenied("private-patch")):
                    app.review.refresh_button.press()
                    await pilot.pause()
                    await app.workers.wait_for_complete()
                assert not app.review.display and app.review.document is None
                assert not app.review.patch.content and app.review.choices.option_count == 0
                assert all("private-patch" not in note.message for note in app._notifications)

    asyncio.run(scenario())

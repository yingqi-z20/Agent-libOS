"""Exercise the workbench through Textual's keyboard, paste, and resize events."""
from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import time
from unittest.mock import patch

import pytest
from textual import events
from textual.widgets import Collapsible, OptionList, Static

from agent_libos.api.tui.app import Activity, Approval, WorkbenchApp, _relative_time
from agent_libos.api.tui.ui_chrome import Sidebar
from agent_libos.api.tui.ui_dialogs import HelpScreen, LeaderScreen, Picker
from agent_libos.api.tui.ui_labels import state_label
from agent_libos.api.tui.ui_transcript import CommandBlock, TurnFooter
from agent_libos.config import DEFAULT_CONFIG
from tests.support.tui import WorkbenchFixture, press_button_and_wait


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


def test_snapshot_finishing_after_shutdown_leaves_the_screen_closed() -> None:
    async def scenario():
        bench = WorkbenchFixture()
        app = WorkbenchApp(bench)
        started, release = asyncio.Event(), asyncio.Event()

        async def delayed_snapshot(method):
            started.set()
            await release.wait()
            return method()

        with patch.object(app, "poll"), patch.object(app, "call", delayed_snapshot):
            async with app.run_test():
                refresh = asyncio.create_task(app.refresh_view())
                await started.wait()
            release.set()
            await refresh
        assert app.state == {}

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
            await app.workers.wait_for_complete()
            app.composer.load_text("work on the project")
            await pilot.press("enter", "enter")
            await pilot.pause()
            assert not bench.sent
            assert app.composer.text == "work on the project"
            await pilot.press("enter", "down", "enter")
            # Granting trust starts a second worker to submit the pending draft.
            while app.workers:
                await app.workers.wait_for_complete()
            assert bench.state["trusted"]
            assert len(bench.sent) == 1
            bench.state["requests"] = [{
                "id": "r@revision2", "prompt": "Read x?", "detail": "Path: x",
                "choices": [{"id": "reject", "label": "Reject"}],
            }]
            await app.refresh_view()
            button = next(iter(app.query_one(Approval).actions))
            await press_button_and_wait(pilot, button, "mutate")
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
            # The session list opens on the current session.
            await pilot.press("ctrl+o", "up", "enter")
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
        bench.state.update(has_older=True, items=[{"id": "latest", "kind": "user", "text": "Latest prompt"}])
        app = WorkbenchApp(bench, language="en")
        async with app.run_test() as pilot:
            await app.workers.wait_for_complete()
            assert calls == []
            assert not app.older.disabled and app.newer.disabled
            await press_button_and_wait(pilot, app.older, "mutate")
            assert calls == ["older"]
            assert app.older.disabled and not app.newer.disabled
            assert app.state["items"][0]["id"] == "old"
            await pilot.press("ctrl+o")
            assert isinstance(app.screen, Picker)
            await app.workers.wait_for_complete()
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
            # A running group leads with a spinner frame and names what is running.
            assert group.title.plain[1:] == " Running Read file…  ·  1 model call"
            group.collapsed = False
            bench.state["items"][-1]["text"] = "succeeded"
            bench.state["items"].append({"id": "w", "kind": "tool", "title": "write_file",
                                          "text": "waiting", "turn_id": "t1"})
            await app.refresh_view()
            assert app.query_one(Activity) is group and not group.collapsed
            lines = str(group.detail.content).splitlines()
            assert lines[:2] == ["  ◇ Model request", "  • Read file"]
            assert lines[2][3:] == " Write file  ·  Waiting"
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
            assert {key: text.plain.strip() for key, text in activity.results.items()} == {
                "first": "Tool result unavailable"}
            bench.state["items"].append(dict(step, id="next"))
            await app.refresh_view()
            await app.workers.wait_for_complete()
            assert opened == ["first", "next"]
            assert activity.results["next"].plain.strip() == "Tool result unavailable"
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
                return {"paths": ["private-old-name"], "truncated": True}
            return {"paths": ["fresh"] if query else [], "truncated": False}

        bench.file_choices = search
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
            assert "Search incomplete" not in str(app.prompt.note.content)

    asyncio.run(scenario())


@pytest.mark.parametrize("paths", [[], ["src/parser.py"]])
def test_file_picker_marks_partial_searches_even_with_no_matches(paths: list[str]) -> None:
    async def scenario():
        bench = WorkbenchFixture()
        app = WorkbenchApp(bench, language="en")
        with patch.object(bench, "file_choices", return_value={"paths": paths, "truncated": True}):
            async with app.run_test() as pilot:
                await app.workers.wait_for_complete()
                await pilot.press("@")
                await app.workers.wait_for_complete()
                assert [choice.key for choice in app.prompt.matches] == paths
                assert "Search incomplete" in str(app.prompt.note.content)
                assert "No matches" not in str(app.prompt.note.content)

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
            await app.workers.wait_for_complete()
            await app.wait_for_refresh()
            last = app.row_widgets[-1]
            assert "• item" in last.query(Static).last().content.plain
            app.log_view.scroll_home(animate=False, immediate=True)
            assert app.decision_dock.region.bottom <= app.composer.region.y
            assert 0 < app.decision_dock.region.height <= 8
            bench.state["items"][0]["text"] = "Updated"
            await app.refresh_view()
            await app.wait_for_refresh()
            assert app.row_widgets[-1] is last
            assert app.log_view.scroll_y == 0
            anchor = app.row_widgets[5]
            top = anchor.virtual_region.y
            app.log_view.scroll_to(y=top, animate=False, immediate=True)
            bench.state["items"][0]["text"] = "A longer update\n" * 6
            await app.refresh_view()
            await app.wait_for_refresh()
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
        with patch.object(bench, "file_choices", side_effect=CapabilityDenied("private-path")) as search:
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


def test_leader_key_runs_the_next_letter_and_any_other_key_cancels() -> None:
    async def scenario():
        bench = WorkbenchFixture()
        bench.state["sessions"].append({"id": "two", "title": "Second"})
        created = []
        bench.new_session = lambda: created.append(True)
        app = WorkbenchApp(bench, language="en")
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await pilot.press("ctrl+x")
            assert isinstance(app.screen, LeaderScreen)
            await pilot.press("n")
            await app.workers.wait_for_complete()
            assert created == [True] and len(app.screen_stack) == 1
            await pilot.press("ctrl+x", "z")
            await pilot.pause()
            # The cancelling key is consumed, not typed into the composer.
            assert len(app.screen_stack) == 1 and created == [True] and app.composer.text == ""
            await pilot.press("ctrl+x", "l")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert isinstance(app.screen, Picker)
            assert [choice.key for choice in app.screen.matches] == ["one", "two"]
            await pilot.press("escape", "f1")
            assert isinstance(app.screen, HelpScreen)
            await pilot.press("escape")
            assert len(app.screen_stack) == 1
            app.composer.load_text("keep cut")
            app.composer.select_all()
            await pilot.press("ctrl+x")
            assert len(app.screen_stack) == 1 and app.composer.text == ""
            results = []
            app.push_screen(LeaderScreen("ctrl+x", [("n", "/new", "New session")], timeout=0.05), results.append)
            await pilot.pause(0.3)
            assert results == [None] and len(app.screen_stack) == 1

    asyncio.run(scenario())


def test_escape_twice_interrupts_a_running_turn() -> None:
    async def scenario():
        bench = WorkbenchFixture()
        bench.state.update(busy=True, active_turn_id="turn-a")
        stops = []
        bench.stop = stops.append
        app = WorkbenchApp(bench, language="en")
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            assert app.activity.display and "esc interrupt" in str(app.activity.content)
            await pilot.press("escape")
            await pilot.pause()
            assert not stops and "esc again to interrupt" in str(app.activity.content)
            await pilot.press("escape")
            await app.workers.wait_for_complete()
            assert stops == ["turn-a"]
            # A first press outside the window does not combine with a later one.
            app.interrupt_armed_at = time.monotonic() - 60
            await pilot.press("escape")
            await app.workers.wait_for_complete()
            assert stops == ["turn-a"]
            # The outstanding first press cannot carry across a session or turn switch.
            for session, turn in [("two", "turn-b"), ("two", "turn-c")]:
                bench.state.update(session_id=session, active_turn_id=turn)
                await app.refresh_view()
                await pilot.press("escape")
                await app.workers.wait_for_complete()
                assert stops == ["turn-a"]
            await pilot.press("escape")
            await app.workers.wait_for_complete()
            assert stops == ["turn-a", "turn-c"]
            bench.state["busy"] = False
            await app.refresh_view()
            await pilot.press("escape", "escape")
            await app.workers.wait_for_complete()
            assert stops == ["turn-a", "turn-c"] and not app.activity.display and app.trust_button.display

    asyncio.run(scenario())


def test_ctrl_c_clears_the_draft_and_quits_only_when_pressed_twice() -> None:
    async def scenario():
        app = WorkbenchApp(WorkbenchFixture(), language="en")
        async with app.run_test() as pilot:
            await pilot.pause()
            app.composer.load_text("draft")
            with patch.object(app, "exit") as exit_app:
                await pilot.press("ctrl+c")
                assert app.composer.text == "" and not exit_app.called
                await pilot.press("ctrl+c")
                assert not exit_app.called
                await pilot.press("ctrl+c")
                exit_app.assert_called_once()

    asyncio.run(scenario())


def test_command_palette_groups_suggestions_and_ranks_typed_queries() -> None:
    async def scenario():
        app = WorkbenchApp(WorkbenchFixture(), language="en")
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await pilot.press("ctrl+p")
            picker = app.screen
            assert isinstance(picker, Picker)
            assert picker.rows[0] is None and picker.matches[0].key == "/new"
            assert picker.matches[0].hint == "ctrl+x n"
            assert picker.query_one(OptionList).highlighted == 1
            await pilot.press(*"them")
            assert picker.matches[0].key == "/themes" and None not in picker.rows
            assert len({choice.key for choice in picker.matches}) == len(picker.matches)
            await pilot.press(*"zzz")
            assert not picker.matches and picker.query_one("#picker-empty").display

    asyncio.run(scenario())


def test_theme_picker_previews_reverts_and_remembers_the_choice() -> None:
    async def scenario():
        bench = WorkbenchFixture()
        saved = []
        bench.set_theme = saved.append
        app = WorkbenchApp(bench, language="en")
        async with app.run_test() as pilot:
            await pilot.pause()
            original = app.theme
            app.command("/themes")
            await pilot.pause()
            await pilot.press("down")
            assert app.theme != original
            await pilot.press("escape")
            assert app.theme == original and not saved
            app.command("/themes")
            await pilot.pause()
            await pilot.press(*"nord", "enter")
            await app.workers.wait_for_complete()
            assert app.theme == "nord" and saved == ["nord"]
            bench.state["theme"] = "dracula"
            await app.refresh_view()
            assert app.theme == "dracula"
            bench.state["theme"] = "not-a-textual-theme"
            await app.refresh_view()
            assert app.theme == "dracula"

    asyncio.run(scenario())


def test_sidebar_shows_session_context_only_on_wide_terminals() -> None:
    async def scenario():
        bench = WorkbenchFixture()
        bench.state.update(has_history=True, title="Fix the parser\x1b[31m", usage={"tokens": 12345, "calls": 3},
                           turns=[{"id": "t1", "title": "Turn 1 · exited"}],
                           items=[{"id": "u", "kind": "user", "text": "Fix the parser", "turn_id": "t1"}])
        app = WorkbenchApp(bench, language="en")
        async with app.run_test(size=(140, 32)) as pilot:
            await pilot.pause()
            sidebar = app.query_one(Sidebar)
            assert sidebar.display
            assert str(sidebar.heading.content) == r"Fix the parser\x1b[31m"
            assert "12.3K tokens · 3 calls" in str(sidebar.context.content)
            assert "tokens" not in str(app.hint.content)
            app.command("/sidebar")
            await pilot.pause()
            assert not sidebar.display and "12.3K tokens" in str(app.hint.content)
            app.command("/sidebar")
            await pilot.resize_terminal(100, 30)
            await pilot.pause()
            assert not sidebar.display
            await pilot.resize_terminal(140, 32)
            await pilot.pause()
            assert sidebar.display
            sidebar.turns.highlighted = 0
            sidebar.turns.action_select()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert app.review.display and app.open_review == ("turn", "t1") and not sidebar.display

    asyncio.run(scenario())


def test_long_command_output_shows_its_tail_until_expanded() -> None:
    async def scenario():
        bench = WorkbenchFixture()
        output = "\n".join(f"line {i}" for i in range(20))
        command = {"id": "c", "kind": "command", "title": "completed", "exit_code": 1,
                   "text": f"$ python -c 'print(1)\nraise SystemExit(1)'\ncwd: .  exit: 1\n{output}"}
        bench.state.update(has_history=True, items=[command])
        app = WorkbenchApp(bench, language="en")
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.pause()
            block = app.query_one(CommandBlock)
            assert str(block.head.content) == "✗ $ python -c 'print(1)  ·  exit 1"
            body = str(block.body.content).splitlines()
            assert body[0] == "(14 earlier lines · enter to expand)" and body[1:] == [f"line {i}" for i in range(12, 20)]
            block.focus()
            await pilot.press("enter")
            assert str(block.body.content).splitlines()[:2] == ["raise SystemExit(1)'", "cwd: .  exit: 1"]
            bench.state["items"][0] = dict(command, text=command["text"] + "\nline 20")
            await app.refresh_view()
            assert app.query_one(CommandBlock) is block and block.expanded
            assert str(block.body.content).splitlines()[-1] == "line 20"
            bench.state["items"][0] = dict(command, text="…", exit_code=None)
            await app.refresh_view()
            assert str(block.head.content) == "? Command  ·  Exit code unavailable"

    asyncio.run(scenario())


def test_turn_footer_updates_in_place_and_attention_states_raise_a_notice() -> None:
    async def scenario():
        bench = WorkbenchFixture()
        bench.state.update(has_history=True, items=[
            {"id": "state:t1", "kind": "status", "turn_id": "t1", "title": "", "text": "Turn 1 · running"}])
        app = WorkbenchApp(bench, language="en")
        async with app.run_test() as pilot:
            await pilot.pause()
            footer = app.query_one(TurnFooter)
            assert not app.notice.display
            bench.state["items"][0]["text"] = "Turn 1 · failed"
            bench.state["status"] = "Model request interrupted · /retry to continue this turn"
            await app.refresh_view()
            assert app.query_one(TurnFooter) is footer and footer.has_class("-failed")
            assert str(footer.content) == "✗ " + state_label("Turn 1 · failed", False)
            assert app.notice.display and "/retry" in str(app.notice.content)

    asyncio.run(scenario())


@pytest.mark.parametrize(("language", "ask_label"), [("en", "Ask each time"), ("zh", "每次询问")])
def test_permission_buttons_move_with_arrow_keys_and_detail_stays_literal(language: str, ask_label: str) -> None:
    async def scenario():
        bench = WorkbenchFixture()
        detail = '{"argv": ["echo", "[link=x]y[/link]\\u001b"]}'
        bench.state["requests"] = [{
            "id": "r", "prompt": "Run [b]this[/b]?", "detail": detail,
            "choices": [{"id": "ask_each_time", "label": "Ask each time"}, {"id": "reject", "label": "Reject"}]}]
        app = WorkbenchApp(bench, language=language)
        async with app.run_test() as pilot:
            await pilot.pause()
            card = app.query_one(Approval)
            rendered = " ".join(str(widget.content) for widget in card.query(Static))
            assert "Run [b]this[/b]?" in rendered and "[link=x]y[/link]" in rendered
            preview = card.query_one(".approval-detail", Static).content
            assert preview.plain == detail and preview.spans
            ask, reject = list(card.actions)
            assert ask.label.plain == ask_label
            ask.focus()
            await pilot.press("right")
            assert app.focused is reject
            await pilot.press("right")
            assert app.focused is ask
            await pilot.press("left")
            assert app.focused is reject
            await pilot.press("left", "enter")
            await app.workers.wait_for_complete()
            assert bench.decisions == [("r", "ask_each_time", "")]

    asyncio.run(scenario())


def test_page_keys_scroll_the_transcript_from_the_composer_and_jump_returns_to_latest() -> None:
    async def scenario():
        bench = WorkbenchFixture()
        bench.state["items"] = [{"id": str(i), "kind": "assistant", "text": f"Line {i}"} for i in range(40)]
        app = WorkbenchApp(bench, language="en")
        async with app.run_test(size=(80, 24)) as pilot:
            await app.workers.wait_for_complete()
            await app.wait_for_refresh()
            assert app.focused is app.composer and app.log_view.is_vertical_scroll_end
            assert not app.jump_row.display
            await pilot.press("pageup")
            await app.wait_for_refresh()
            assert not app.log_view.is_vertical_scroll_end and app.jump_row.display
            assert app.focused is app.composer
            await pilot.press("ctrl+home")
            await app.wait_for_refresh()
            assert app.log_view.scroll_y == 0
            await pilot.click("#jump-latest")
            await app.wait_for_refresh()
            assert app.log_view.is_vertical_scroll_end and not app.jump_row.display

    asyncio.run(scenario())


def test_session_ages_group_by_local_day() -> None:
    now = datetime.now(timezone.utc)
    assert _relative_time(now.isoformat(), False) == ("Today", "just now")
    assert _relative_time(now.isoformat(), True) == ("今天", "刚刚")
    older = now - timedelta(days=3)
    assert _relative_time(older.isoformat(), False) == (older.astimezone().strftime("%Y-%m-%d"), "3d ago")
    assert _relative_time("not a time", False) == ("", "")



def test_untrusted_state_stays_visible_beside_a_long_project_path() -> None:
    from agent_libos.api.tui.ui_chrome import display_path

    assert display_path("/a/very/long/path/to/project", limit=12) == "…/to/project"
    assert display_path("/tmp/示例/项目", limit=8) == "…例/项目"  # wide characters count as two cells

    async def scenario():
        bench = WorkbenchFixture()
        bench.state.update(trusted=False, project="/tmp/" + "deeply-nested/" * 12 + "project")
        app = WorkbenchApp(bench, language="en")
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            label = app.trust_button.label
            plain = label.plain if hasattr(label, "plain") else str(label)
            assert plain.startswith("○ Untrusted project  …") and plain.endswith("/project")
            assert app.trust_button.region.width >= len(plain) and app.trust_button.region.right <= 80

    asyncio.run(scenario())


def test_polling_and_theme_preview_update_the_transcript_behind_dialogs() -> None:
    from agent_libos.api.tui.ui_transcript import AgentMessage

    async def scenario():
        bench = WorkbenchFixture()
        bench.state.update(has_history=True, items=[{"id": "a", "kind": "assistant", "text": "```python\nx = 1\n```"}])
        app = WorkbenchApp(bench, language="en")
        async with app.run_test(size=(140, 32)) as pilot:
            await pilot.pause()
            message = app.query_one(AgentMessage)
            before = message.code_background
            app.command("/themes")
            await pilot.pause()
            await pilot.press(*"nord")
            await pilot.pause()
            assert app.theme == "nord" and message.code_background != before
            bench.state["items"].append({"id": "b", "kind": "assistant", "text": "More"})
            bench.state["usage"] = {"tokens": 10, "calls": 1}
            await app.refresh_view()
            await pilot.pause()
            assert len(app.row_widgets) == 2 and app.sidebar.display
            await pilot.press("escape")
            await pilot.pause()
            assert app.theme != "nord" and message.code_background == before
            for theme in ("ansi-dark", "ansi-light"):
                app.command("/themes")
                await pilot.pause()
                await pilot.press(*theme)
                await pilot.pause()
                assert app.theme == theme and "x = 1" in str(message.body.content)
                await pilot.press("escape")
                await pilot.pause()
                assert message.code_background == before

    asyncio.run(scenario())

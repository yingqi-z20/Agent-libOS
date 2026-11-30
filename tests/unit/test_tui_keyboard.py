"""Keyboard regressions across composer, controls and dialogs."""
import asyncio
from unittest.mock import patch

from textual import events
from textual.containers import VerticalScroll

from agent_libos.api.tui.app import WorkbenchApp
from agent_libos.api.tui.ui_dialogs import HelpScreen
from tests.support.tui import WorkbenchFixture


def test_ctrl_c_preserves_unfocused_draft_and_requires_a_fresh_confirmation() -> None:
    async def scenario() -> None:
        app = WorkbenchApp(WorkbenchFixture(), language="en")
        async with app.run_test() as pilot:
            await pilot.pause()
            with patch.object(app, "exit") as exit_app:
                await pilot.press("ctrl+c")
                app.composer.load_text("unfinished")
                app.model_button.focus()
                await pilot.press("ctrl+c", "ctrl+c")
                assert app.composer.text == "unfinished"
                assert not exit_app.called
                app.composer.focus()
                await pilot.press("ctrl+c", "ctrl+c")
                assert app.composer.text == ""
                assert not exit_app.called
                await pilot.press("ctrl+c")
                exit_app.assert_called_once()

    asyncio.run(scenario())


def test_indented_shell_paste_shows_shell_mode_before_submission() -> None:
    async def scenario() -> None:
        bench = WorkbenchFixture()
        app = WorkbenchApp(bench, language="en")
        async with app.run_test() as pilot:
            await pilot.pause()
            app.composer.post_message(events.Paste("\n  !git status"))
            await pilot.pause()
            assert app.prompt.has_class("-shell")
            assert str(app.status_line.content).startswith("Shell")
            await pilot.press("enter")
            await app.workers.wait_for_complete()
            assert bench.sent[0][0] == "!git status"
            assert not app.prompt.has_class("-shell")

    asyncio.run(scenario())


def test_keyboard_can_read_end_of_help_in_a_short_terminal() -> None:
    async def scenario() -> None:
        app = WorkbenchApp(WorkbenchFixture(), language="en")
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            await pilot.press("f1")
            assert isinstance(app.screen, HelpScreen)
            panel = app.screen.query_one(VerticalScroll)
            assert app.focused is panel and panel.max_scroll_y > 0
            await pilot.press("pagedown")
            await pilot.wait_for_scheduled_animations()
            assert panel.scroll_y > 0
            await pilot.press("end")
            await pilot.wait_for_scheduled_animations()
            assert panel.is_vertical_scroll_end
            await pilot.press("escape")
            assert app.focused is app.composer

    asyncio.run(scenario())

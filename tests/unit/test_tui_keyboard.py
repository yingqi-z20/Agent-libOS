"""Keyboard regressions across composer, controls and dialogs."""
import asyncio
from threading import Event
from unittest.mock import patch

from textual import events
from textual.containers import VerticalScroll

from agent_libos.api.tui.app import Approval, WorkbenchApp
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


def test_project_revocation_is_delivered_during_a_pending_submission() -> None:
    async def scenario() -> None:
        bench = WorkbenchFixture()
        started, finish = Event(), Event()

        def submit(text: str, *, request_id: str) -> None:
            started.set()
            finish.wait(5)

        bench.submit = submit
        app = WorkbenchApp(bench, language="en")
        async with app.run_test() as pilot:
            try:
                await pilot.pause()
                app.composer.load_text("!git status")
                await pilot.press("enter")
                assert started.is_set()
                app.command("/permissions")
                await pilot.press("down", "enter")
                await pilot.pause()
                assert not bench.state["trusted"] and app.operation_pending
            finally:
                finish.set()
            await app.workers.wait_for_complete()
            assert not app.state["trusted"]

    asyncio.run(scenario())


def test_exit_finishes_the_revocation_confirmed_on_the_previous_ui_event() -> None:
    async def scenario() -> None:
        bench = WorkbenchFixture()
        closing = Event()
        original = bench.set_trust

        def revoke(enabled: bool) -> None:
            assert closing.wait(5)
            original(enabled)

        bench.set_trust = revoke
        bench.begin_close = closing.set
        app = WorkbenchApp(bench, language="en")
        async with app.run_test() as pilot:
            await pilot.pause()
            app.revoke_trust()
            app.exit()
        assert closing.is_set() and not bench.state["trusted"]

    asyncio.run(scenario())


def test_resolving_the_focused_card_returns_the_keyboard_to_the_composer() -> None:
    async def scenario() -> None:
        bench = WorkbenchFixture()
        choices = [{"id": choice, "label": choice} for choice in ("approve", "reject")]
        bench.state["requests"] = [dict(id=key, prompt=key, choices=choices) for key in ("first", "second")]

        def respond(request_id: str, choice: str, answer: str) -> None:
            bench.decisions.append((request_id, choice, answer))
            bench.state["requests"] = [r for r in bench.state["requests"] if r["id"] != request_id]

        bench.respond = respond
        app = WorkbenchApp(bench, language="en")
        async with app.run_test() as pilot:
            await pilot.pause()
            card = list(app.query(Approval))[1]
            next(iter(card.actions)).focus()
            await pilot.press("enter")
            await app.workers.wait_for_complete()
            assert app.focused is app.composer
            await pilot.press("enter", "a")
            assert bench.decisions == [("second", "approve", "")] and app.composer.text == "a"

    asyncio.run(scenario())


def test_restart_preserves_existing_draft_and_double_slash_submits_prose() -> None:
    async def scenario() -> None:
        bench = WorkbenchFixture()
        app = WorkbenchApp(bench, language="en")
        async with app.run_test() as pilot:
            await pilot.pause()
            app.composer.load_text("the unfinished task")
            app.command("/restart")
            assert app.composer.text == "/restart the unfinished task"
            app.composer.action_undo()
            assert app.composer.text == "the unfinished task"
            app.composer.clear()
            await pilot.press("/", "/", *"file", "enter")
            await app.workers.wait_for_complete()
            assert bench.sent[0][0] == "//file"

    asyncio.run(scenario())


def test_uncertain_send_keeps_its_receipt_across_other_session_submissions() -> None:
    async def scenario() -> None:
        bench = WorkbenchFixture()
        attempts = []
        applied_commands = set()

        def submit(text: str, *, request_id: str) -> None:
            attempts.append(request_id)
            if text.startswith("!"):
                applied_commands.add(request_id)
            if len(attempts) == 1:
                raise OSError("missing acknowledgement")

        bench.submit = submit
        app = WorkbenchApp(bench, language="en")
        async with app.run_test() as pilot:
            await pilot.pause()
            app.composer.load_text("!git status")
            await pilot.press("enter")
            await app.workers.wait_for_complete()
            bench.select_session("two")
            await app.refresh_view()
            app.composer.load_text("another request")
            await pilot.press("enter")
            await app.workers.wait_for_complete()
            bench.select_session("one")
            await app.refresh_view()
            assert app.composer.text == "!git status"
            await pilot.press("enter")
            await app.workers.wait_for_complete()
            assert len(applied_commands) == 1
            app.composer.load_text("!git status")
            await pilot.press("enter")
            await app.workers.wait_for_complete()
            assert attempts[0] == attempts[2] and len(set(attempts)) == 3
            assert len(applied_commands) == 2

    asyncio.run(scenario())

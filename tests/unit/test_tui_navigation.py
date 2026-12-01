"""Navigate the workbench through history containing both turns and command receipts."""
import asyncio
from dataclasses import replace
from pathlib import Path

import pytest

from agent_libos import Runtime
from agent_libos.api.tui.app import WorkbenchApp
from agent_libos.api.tui.controller import Workbench
from agent_libos.api.tui.history import History
from agent_libos.config import DEFAULT_CONFIG
from agent_libos.substrate import LocalResourceProviderSubstrate


@pytest.mark.parametrize("count", [0, 1, 3, 4, 6, 8])
def test_first_and_newer_boundaries_partition_mixed_history(tmp_path: Path, count: int) -> None:
    history = History(tmp_path, "local")
    try:
        session = history.new_session("default")
        ids = [f"entry-{index}" for index in range(count)]
        for index, key in enumerate(ids):
            if index % 2:
                history.begin_command(session.id, key, ["git", "status"], ".")
            else:
                history.start_turn(session.id, key, "default")
        seen = []
        before = history.page_end(session.id, 3)
        while True:
            page = history.page(session.id, 3, before)
            seen.extend(row.id for row in page.entries)
            if before is None:
                break
            before = history.page_end(session.id, 3, before)
        assert seen == ids
    finally:
        history.close()


def test_edges_and_jump_button_navigate_the_whole_session(tmp_path: Path) -> None:
    size = 12
    config = replace(DEFAULT_CONFIG, gui=replace(DEFAULT_CONFIG.gui, tui_history_page_size=size))
    runtime = Runtime.open("local", substrate=LocalResourceProviderSubstrate(tmp_path), config=config)
    history = History(tmp_path, "local", config=config)
    bench = Workbench(runtime, history)
    try:
        bench.set_trust(True)
        session = history.active_session()
        ids = [f"turn-{i}" for i in range(2 * size + 1)]
        for key in ids:
            history.start_turn(session.id, key, "default")
            history.finish(key, "not_started")
        app = WorkbenchApp(bench, language="en")

        async def scenario():
            async with app.run_test(size=(80, 24)) as pilot:
                async def settle():
                    await app.workers.wait_for_complete()
                    await app.wait_for_refresh()

                def visible_ids():
                    return [turn["id"] for turn in app.state["turns"]]

                await settle()
                assert visible_ids() == ids[-size:]
                await pilot.press("ctrl+home")
                await settle()
                assert visible_ids() == ids[:1]
                assert app.log_view.max_scroll_y == 0 and app.jump_row.display
                await pilot.click("#newer")
                await settle()
                assert visible_ids() == ids[1:1 + size]
                assert app.log_view.scroll_y == 0 and app.jump_row.display
                await pilot.press("ctrl+end")
                await settle()
                assert visible_ids() == ids[-size:]
                assert app.log_view.is_vertical_scroll_end and not app.jump_row.display
                await pilot.press("ctrl+home")
                await settle()
                await pilot.click("#jump-latest")
                await settle()
                assert visible_ids() == ids[-size:]
                assert app.log_view.is_vertical_scroll_end and not app.jump_row.display
                await pilot.press("ctrl+home")
                await settle()
                app.composer.focus()
                app.composer.load_text("!git status")
                await pilot.press("enter")
                await settle()
                assert app.composer.text == "" and not app.state["has_newer"]
                assert app.state["items"][-1]["kind"] == "command"
                assert app.log_view.is_vertical_scroll_end

        asyncio.run(scenario())
    finally:
        bench.close()
        history.close()
        runtime.close()


def test_newer_returns_to_visited_live_page_after_history_grows(tmp_path: Path) -> None:
    config = replace(DEFAULT_CONFIG, gui=replace(DEFAULT_CONFIG.gui, tui_history_page_size=2))
    runtime = Runtime.open("local", substrate=LocalResourceProviderSubstrate(tmp_path), config=config)
    history = History(tmp_path, "local", config=config)
    bench = Workbench(runtime, history)
    try:
        session = history.active_session()
        for key in "abcde":
            history.start_turn(session.id, key, "default")
            history.finish(key, "not_started")
        bench.page_history("older")
        bench.page_history("older")
        history.start_turn(session.id, "f", "default")
        history.finish("f", "not_started")
        bench.page_history("newer")
        assert [turn["id"] for turn in bench.snapshot()["turns"]] == ["b", "c"]
        bench.page_history("newer")
        live = bench.snapshot()
        assert not live["has_newer"]
        assert [turn["id"] for turn in live["turns"]] == ["e", "f"]
    finally:
        bench.close()
        history.close()
        runtime.close()

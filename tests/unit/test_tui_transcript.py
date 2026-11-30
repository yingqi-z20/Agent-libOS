import asyncio
from threading import Event

from textual.app import App

from agent_libos.api.tui.app import WorkbenchApp
from agent_libos.api.tui.presentation import terminal_text
from agent_libos.api.tui.ui_markdown import assistant_markdown
from agent_libos.api.tui.ui_transcript import Activity, activity_title
from tests.support.tui import WorkbenchFixture


def test_activity_summary_counts_unknown_and_failed_separately() -> None:
    steps = [{"title": "tool.run_shell_command", "text": state}
             for state in ("succeeded", "failed", "unknown", "outcome_unknown")]
    assert activity_title(steps, chinese=False).plain == "4 commands  ·  1 failed  ·  2 unknown"
    assert activity_title(steps, chinese=True).plain == "4 条命令  ·  1 个失败  ·  2 个结果未知"


def test_activity_spinner_animates_on_first_mount_and_stops_on_completion() -> None:
    async def scenario() -> None:
        app = App()
        step = {"id": "read", "title": "tool.read_text_file", "text": "running"}
        async with app.run_test() as pilot:
            activity = Activity([step], chinese=False)
            await app.screen.mount(activity)
            await pilot.pause(0.2)
            assert activity.frame > 0
            activity.update_steps([dict(step, text="succeeded")], chinese=False)
            assert activity.spinner is None

    asyncio.run(scenario())


def test_code_tabs_and_zero_based_lists_preserve_their_layout() -> None:
    assert terminal_text("a\tb\x1b") == "a\tb\\x1b"
    assert terminal_text("a\tb", multiline=False) == r"a\tb"
    assert assistant_markdown("0. zero\n1. one").plain == "0. zero\n1. one"
    assert "\tf()" in assistant_markdown("```go\n\tf()\n```").plain


def test_approved_tool_detail_refreshes_only_its_open_placeholder() -> None:
    async def scenario() -> None:
        bench = WorkbenchFixture()
        bench.state["items"] = [
            dict(id=key, kind="tool", title="tool.edit_text_file", turn_id="turn", text="completed", has_detail=True)
            for key in ("first", "second")
        ]
        reads = []
        def detail(key):
            reads.append(key)
            approved = bench.state["items"][0].get("detail_release")
            return "succeeded\nreceipt" if approved and key == "first" else "Protected tool result"
        bench.tool_detail = detail
        app = WorkbenchApp(bench, language="en")
        async with app.run_test() as pilot:
            await pilot.pause()
            activity = app.query_one(Activity)
            activity.collapsed = False
            await pilot.pause()
            await app.refresh_view()
            assert reads == ["first", "second"]
            bench.state["items"][0]["detail_release"] = "approved-release"
            await app.refresh_view()
            await app.workers.wait_for_complete()
            assert reads == ["first", "second", "first"]
            assert "receipt" in activity.results["first"].plain

    asyncio.run(scenario())


def test_detail_refresh_waits_for_the_current_read_before_using_its_release() -> None:
    async def scenario() -> None:
        bench = WorkbenchFixture()
        step = dict(id="step", kind="tool", title="tool.edit_text_file", turn_id="turn",
                    text="completed", has_detail=True)
        bench.state["items"] = [step]
        started, finish = Event(), Event()
        reads = []

        def detail(key):
            reads.append(key)
            if len(reads) == 1:
                started.set()
                assert finish.wait(5)
                return "Protected tool result"
            return "succeeded\nreceipt"

        bench.tool_detail = detail
        app = WorkbenchApp(bench, language="en")
        async with app.run_test() as pilot:
            await pilot.pause()
            activity = app.query_one(Activity)
            activity.collapsed = False
            try:
                assert await asyncio.to_thread(started.wait, 3)
                step["detail_release"] = "approved"
                await app.refresh_view()
                await asyncio.sleep(0)
                assert reads == ["step"]
            finally:
                finish.set()
            await app.workers.wait_for_complete()
            assert reads == ["step", "step"] and "receipt" in activity.results["step"].plain

    asyncio.run(scenario())

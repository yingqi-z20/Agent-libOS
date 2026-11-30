import asyncio

from textual.app import App

from agent_libos.api.tui.ui_transcript import Activity, activity_title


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

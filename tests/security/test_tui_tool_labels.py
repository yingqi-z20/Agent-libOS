from agent_libos.api.tui.ui_transcript import activity_title, step_line


def test_git_tool_names_stay_single_line_in_activity_transcript() -> None:
    step = {"title": "tool.git_check_refs\nnext\u202e", "text": "running"}
    safe_label = r"Git check refs\nnext\u202e"
    for chinese in (False, True):
        assert safe_label in activity_title([step], chinese).plain
        assert safe_label in step_line(dict(step, text="denied"), chinese).plain

"""Localized workbench state, tool names, status glyphs and safe user-facing error text."""
from __future__ import annotations

import re

from agent_libos.utils.public_errors import public_error_envelope

from .errors import WorkbenchInputError
from .presentation import terminal_text


# Host-authored states and phrases. Unknown values are shown literally.
_STATUS = {
    "ready": ("Ready", "就绪"), "created": ("Created", "已创建"), "prepared": ("Preparing", "准备中"),
    "runnable": ("Queued", "等待运行"), "running": ("Running", "运行中"), "active": ("Active", "进行中"),
    "queued": ("Queued", "排队中"), "pending": ("Pending", "等待中"), "waiting_event": ("Waiting", "等待事件"),
    "waiting_tool": ("Waiting for a tool", "等待工具"), "waiting_human": ("Waiting for your decision", "等待你的决定"),
    "waiting_message": ("Waiting for a message", "等待消息"), "waiting_process": ("Waiting for a process", "等待进程"),
    "waiting_approval": ("Waiting for approval", "等待审批"),
    "awaiting_input": ("Waiting for your next message", "等待下一条消息"),
    "waiting_output": ("Waiting to show output", "等待输出"), "paused": ("Paused", "已暂停"),
    "suspended": ("Suspended", "已挂起"), "exited": ("Completed", "已完成"), "completed": ("Completed", "已完成"),
    "succeeded": ("Succeeded", "成功"), "failed": ("Failed", "失败"), "killed": ("Stopped", "已终止"),
    "cancelled": ("Cancelled", "已取消"), "rejected": ("Rejected", "已拒绝"), "denied": ("Denied", "已拒绝"),
    "unavailable": ("Unavailable", "不可用"), "outcome_unknown": ("Outcome unknown", "结果未知"),
    "unknown": ("Unknown", "未知"), "interrupted": ("Interrupted", "已中断"), "waiting": ("Waiting", "等待中"),
    "terminal": ("Ended", "已结束"), "waiting_presentation": ("Waiting for display approval", "等待展示授权"),
    "output_withheld": ("Output withheld", "输出受保护"), "not_started": ("Not started", "未开始"),
    "dispatched": ("Dispatched", "已派发"), "timeout": ("Timed out", "已超时"),
    "result_unavailable": ("Result unavailable", "结果不可用"), "publishing": ("Publishing output", "正在发布输出"),
    "Input wait changed · /restart <new task>": (
        "Input wait changed · /restart <new task>", "原进程的等待状态已改变 · /restart <新任务>"),
    "Model request interrupted · /retry to continue this turn": (
        "Model request interrupted · /retry to continue this turn", "模型请求中断 · 输入 /retry 继续本轮"),
    "Tool result unavailable": ("Tool result unavailable", "工具结果已清理或不可用"),
    "Protected tool result": ("Protected tool result", "工具结果受保护"),
    "Model request": ("Model request", "模型请求"), "Quantum budget reached": ("Quantum budget reached", "已达执行预算"),
    "Earlier input is unavailable": ("Earlier input is unavailable", "先前的输入不可用"),
    "Protected input": ("Protected input", "输入受保护"),
    "Protected or unavailable output": ("Protected or unavailable output", "输出受保护或不可用"),
}
_WAITS = {
    "message": ("Waiting for a message", "等待消息"), "human": ("Waiting for your decision", "等待你的决定"),
    "child": ("Waiting for a child process", "等待子进程"), "tool": ("Waiting for a tool", "等待工具"),
    "paused": ("Paused", "已暂停"), "host_resume": ("Waiting for the Host to resume", "等待宿主恢复"),
    "stale_execution": ("Reconciling an interrupted step", "正在核对中断的步骤"),
}
# Friendly names for the coding image's tools; other names are humanized.
_TOOLS = {
    "read_text_file": ("Read", "读取"), "read_file_lines": ("Read lines", "读取行"),
    "glob_files": ("Glob", "匹配文件"), "grep_files": ("Grep", "搜索内容"), "read_directory": ("List", "列目录"),
    "edit_text_file": ("Edit", "编辑"), "write_text_file": ("Write", "写入"), "delete_file": ("Delete", "删除"),
    "delete_directory": ("Delete directory", "删除目录"), "write_directory": ("Create directory", "创建目录"),
    "run_shell_command": ("Shell", "命令"), "exec_process": ("Exec", "执行"), "parse_pytest_log": ("Pytest log", "测试日志"),
    "human_output": ("Reply", "回复"), "ask_human": ("Question", "提问"), "process_exit": ("Finish", "结束"),
    "request_permission": ("Permission", "权限请求"), "discover_skills": ("Find skills", "查找技能"),
    "activate_skill": ("Load skill", "加载技能"), "unload_skill": ("Unload skill", "卸载技能"),
    "read_process_messages": ("Read messages", "读取消息"), "receive_process_messages": ("Read messages", "读取消息"),
    "send_process_message": ("Send message", "发送消息"), "compact_process_context": ("Compact context", "压缩上下文"),
    "create_checkpoint": ("Checkpoint", "检查点"), "restore_checkpoint": ("Restore checkpoint", "恢复检查点"),
    "spawn_child_process": ("Subagent", "子进程"), "fork_child_process": ("Fork subagent", "派生子进程"),
    "wait_child_process": ("Wait for subagent", "等待子进程"), "get_working_directory": ("Working directory", "工作目录"),
    "set_working_directory": ("Change directory", "切换目录"), "sleep": ("Wait", "等待"),
}
# One glyph per outcome family. Running steps animate in the widgets.
_GLYPHS = {
    "done": ("✓", "success"), "failed": ("✗", "error"), "stopped": ("■", "muted"),
    "attention": ("◆", "warning"), "unknown": ("?", "warning"), "running": ("•", "accent"),
}
_FAMILY = {
    **dict.fromkeys(("succeeded", "completed", "exited", "awaiting_input", "ready"), "done"),
    **dict.fromkeys(("failed", "denied", "rejected", "timeout"), "failed"),
    **dict.fromkeys(("killed", "cancelled", "interrupted", "terminal", "not_started"), "stopped"),
    **dict.fromkeys(("waiting_human", "waiting_approval", "waiting_output", "waiting_presentation",
                     "output_withheld", "paused", "suspended"), "attention"),
    **dict.fromkeys(("unknown", "outcome_unknown", "unavailable", "result_unavailable"), "unknown"),
}
SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


def _phrase(value: str, chinese: bool) -> str | None:
    if value in _STATUS:
        return _STATUS[value][chinese]
    wait = re.fullmatch(r"[a-z_]+ · waiting for ([a-z_]+)", value)
    if wait and wait[1] in _WAITS:
        return _WAITS[wait[1]][chinese]
    turn = re.fullmatch(r"Turn (\d+) · (.+)", value)
    if turn:
        state = state_label(turn[2], chinese)
        return f"第 {turn[1]} 轮 · {state}" if chinese else f"Turn {turn[1]} · {state}"
    budget = re.fullmatch(r"Budget exhausted \((\d+) calls, (\d+) tokens\) · /restart <new task>", value)
    if budget and chinese:
        return f"预算已耗尽（{budget[1]} 次调用，{budget[2]} token） · /restart <新任务>"
    attention = re.fullmatch(r"Run needs attention \((\w+)\)", value)
    if attention and chinese:
        return f"运行需要处理（{attention[1]}）"
    return None


def state_label(value: str, chinese: bool) -> str:
    """Translate a Host-authored state; any other value stays literal."""
    phrase = _phrase(value, chinese)
    return terminal_text(value if phrase is None else phrase, multiline=False)


def status_family(value: str) -> str:
    """Classify a state for its glyph: running, done, failed, stopped, attention or unknown."""
    state = value.split(" · ", 1)[1] if value.startswith("Turn ") and " · " in value else value
    if state.startswith("Budget exhausted"):
        return "stopped"
    if state.startswith(("Model request interrupted", "Input wait changed", "Run needs attention",
                         "Quantum budget reached")) or state.endswith("waiting for human"):
        return "attention"
    return _FAMILY.get(state.split(" · ", 1)[0], "running")


def status_glyph(value: str) -> tuple[str, str]:
    """Return a glyph and its semantic color variable name for a state."""
    return _GLYPHS[status_family(value)]


def tool_label(name: str, chinese: bool) -> str:
    """Name a tool step for people; Host and model-provided names stay literal text."""
    if name in _STATUS:
        return _STATUS[name][chinese]
    bare = name.removeprefix("tool.")
    if bare in _TOOLS:
        return _TOOLS[bare][chinese]
    if bare.startswith("git_"):
        return terminal_text("Git " + bare[4:].replace("_", " "), multiline=False)
    if re.fullmatch(r"[a-z][a-z0-9_]*", bare):
        return terminal_text(bare.replace("_", " ").capitalize(), multiline=False)
    return terminal_text(name, multiline=False)


def compact_number(value: int) -> str:
    """Format token and call counts compactly, for example 34.5K."""
    for limit, suffix in ((1_000_000_000, "B"), (1_000_000, "M"), (1_000, "K")):
        if value >= limit:
            return f"{value / limit:.1f}".rstrip("0").rstrip(".") + suffix
    return str(value)


def problem_text(exc: Exception) -> str:
    if type(exc) is WorkbenchInputError:
        return terminal_text(str(exc))
    return public_error_envelope(exc, code="tui_operation_failed")["message"]

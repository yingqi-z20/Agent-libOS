"""Localized workbench state and safe user-facing error text."""
from __future__ import annotations

import re

from agent_libos.utils.public_errors import public_error_envelope

from .errors import WorkbenchInputError
from .presentation import terminal_text


_STATUS_ZH = {
    "ready": "就绪", "created": "已创建", "prepared": "准备中", "runnable": "等待运行",
    "running": "运行中", "active": "进行中", "queued": "排队中", "pending": "等待中",
    "waiting_event": "等待事件", "waiting_tool": "等待工具", "waiting_human": "等待你的决定",
    "waiting_message": "等待消息", "waiting_process": "等待进程", "waiting_approval": "等待审批",
    "Input wait changed · /restart <new task>": "原进程的等待状态已改变 · /restart <新任务>",
    "awaiting_input": "等待下一条消息",
    "Model request interrupted · /retry to continue this turn": "模型请求中断 · 输入 /retry 继续本轮",
    "waiting_output": "等待输出", "paused": "已暂停", "suspended": "已挂起",
    "exited": "已完成", "completed": "已完成", "succeeded": "成功", "failed": "失败",
    "killed": "已终止", "cancelled": "已取消", "rejected": "已拒绝", "denied": "已拒绝",
    "unavailable": "不可用", "outcome_unknown": "结果未知", "unknown": "未知",
    "interrupted": "已中断", "waiting": "等待中", "terminal": "已结束",
    "waiting_presentation": "等待展示授权", "output_withheld": "输出受保护",
    "not_started": "未开始", "dispatched": "已派发",
    "timeout": "已超时", "result_unavailable": "结果不可用",
    "Tool result unavailable": "工具结果已清理或不可用", "Protected tool result": "工具结果受保护",
    "Model request": "模型请求", "Quantum budget reached": "已达执行预算",
    "Earlier input is unavailable": "先前的输入不可用",
}


def state_label(value: str, chinese: bool) -> str:
    if chinese:
        turn = re.fullmatch(r"Turn (\d+) · (.+)", value)
        if turn:
            return f"第 {turn[1]} 轮 · {state_label(turn[2], True)}"
        budget = re.fullmatch(r"Budget exhausted \((\d+) calls, (\d+) tokens\) · /restart <new task>", value)
        if budget:
            return f"预算已耗尽（{budget[1]} 次调用，{budget[2]} token） · /restart <新任务>"
        value = _STATUS_ZH.get(value, value)
    return terminal_text(value, multiline=False)


def problem_text(exc: Exception) -> str:
    if type(exc) is WorkbenchInputError:
        return terminal_text(str(exc))
    return public_error_envelope(exc, code="tui_operation_failed")["message"]

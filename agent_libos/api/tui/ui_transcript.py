"""Transcript rows: messages, grouped steps, command receipts and turn footers.

Every row renders literal, terminal-safe text. Widgets never enable markup.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from typing import Any

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.timer import Timer
from textual.widgets import Button, Collapsible, Static

from .presentation import terminal_text
from .ui_labels import SPINNER, state_label, status_family, status_glyph, tool_label
from .ui_markdown import assistant_markdown
from .ui_review import colored_patch


_CATEGORY = {
    **dict.fromkeys(("run_shell_command", "exec_process"), "command"),
    **dict.fromkeys(("edit_text_file", "write_text_file", "delete_file", "delete_directory", "write_directory"), "edit"),
    **dict.fromkeys(("read_text_file", "read_file_lines", "read_directory"), "read"),
    **dict.fromkeys(("grep_files", "glob_files"), "search"),
}
_ICONS = {"command": "$", "edit": "←", "read": "→", "search": "✱", "model": "◇", "tool": "•"}
_COUNTS = {
    "command": (("command", "commands"), "条命令"), "edit": (("edit", "edits"), "次编辑"),
    "model": (("model call", "model calls"), "次模型请求"), "read": (("read", "reads"), "次读取"),
    "search": (("search", "searches"), "次搜索"), "tool": (("tool", "tools"), "个工具"),
}
_RUNNING = {
    "command": ("Running command…", "正在运行命令…"), "edit": ("Editing…", "正在编辑…"),
    "model": ("Thinking…", "正在思考…"), "read": ("Reading…", "正在读取…"),
    "search": ("Searching…", "正在搜索…"),
}
_STYLE = {"success": "green", "error": "red", "warning": "yellow", "accent": "bold", "muted": "dim"}
_COMMAND_TAIL = 8


def step_category(step: dict[str, Any]) -> str:
    title = step.get("title") or ""
    if title == "Model request":
        return "model"
    return _CATEGORY.get(title.removeprefix("tool."), "tool")


def glyph_text(state: str, frame: int = 0) -> Text:
    """A one-cell status glyph; running states take the current spinner frame."""
    family = status_family(state)
    if family == "running":
        return Text(SPINNER[frame % len(SPINNER)], style="bold")
    glyph, color = status_glyph(state)
    return Text(glyph, style=_STYLE[color])


def _running_label(step: dict[str, Any], chinese: bool) -> str:
    label = _RUNNING.get(step_category(step))
    if label is not None:
        return label[chinese]
    name = tool_label(step.get("title") or "Tool", chinese)
    return f"正在运行 {name}…" if chinese else f"Running {name}…"


def activity_title(steps: list[dict[str, Any]], chinese: bool, frame: int = 0) -> Text:
    """Summarize a run of steps the way a reader scans it: counts, then what is running."""
    finished = Counter()
    failed = 0
    unknown = 0
    running = None
    for step in steps:
        family = status_family(step.get("text") or "")
        if family == "running":
            running = step
            continue
        finished[step_category(step)] += 1
        failed += family == "failed"
        unknown += family == "unknown"
    parts = []
    for key, ((one, many), zh) in _COUNTS.items():
        if count := finished[key]:
            parts.append(f"{count} {zh}" if chinese else f"{count} {one if count == 1 else many}")
    counts = ("，" if chinese else ", ").join(parts)
    title = Text()
    if running is not None:
        title.append_text(glyph_text("running", frame))
        title.append(" " + _running_label(running, chinese))
        if counts:
            title.append("  ·  " + counts, style="dim")
    else:
        title.append(counts or ("无步骤" if chinese else "No steps"))
    if failed:
        title.append(f"  ·  {failed} 个失败" if chinese else f"  ·  {failed} failed", style="red")
    if unknown:
        title.append(f"  ·  {unknown} 个结果未知" if chinese else f"  ·  {unknown} unknown", style="yellow")
    return title


def step_line(step: dict[str, Any], chinese: bool, frame: int = 0) -> Text:
    """One expanded step: icon, friendly name and a state only when it is not plain success."""
    state = step.get("text") or ""
    family = status_family(state)
    line = Text("  ")
    if family == "running":
        line.append_text(glyph_text(state, frame))
    elif family in {"failed", "unknown", "attention", "stopped"}:
        line.append_text(glyph_text(state))
    else:
        line.append(_ICONS[step_category(step)], style="dim")
    line.append(" " + tool_label(step.get("title") or "Tool", chinese))
    if family != "done":
        line.append("  ·  " + state_label(state, chinese), style="dim")
    return line


def detail_text(status: str, body: str, chinese: bool) -> Text:
    """Indent a step's released receipt; edit diffs keep their +/- colors."""
    text = Text()
    if status:
        text.append("    " + state_label(status, chinese), style="dim")
    if body:
        for line in colored_patch(body).split("\n", allow_blank=True):
            text.append("\n    ")
            text.append_text(line)
    text.rstrip()
    return text


class Activity(Collapsible):
    """Keep the same fold and keyboard focus as model/tool activity arrives."""

    DEFAULT_CSS = """
    Activity { margin: 1 0 0 0; padding: 0; border: none; height: auto; background: transparent; }
    Activity:focus-within { background-tint: $foreground 4%; }
    Activity > CollapsibleTitle { color: $text-muted; padding: 0 1; }
    Activity > Contents { padding: 0 0 0 1; }
    """

    def __init__(self, steps: list[dict[str, Any]], chinese: bool) -> None:
        self.detail = Static("", markup=False)
        self.results: dict[str, Text] = {}
        self._placeholders: dict[str, tuple[bool, str | None]] = {}
        self._detail_lock = asyncio.Lock()
        self._fold_revision = 0
        self.steps = steps
        self.chinese = chinese
        self.frame = 0
        self.spinner: Timer | None = None
        super().__init__(self.detail, classes="activity", collapsed_symbol="+", expanded_symbol="−")
        self.update_steps(steps, chinese)

    @property
    def running(self) -> bool:
        return any(status_family(step.get("text") or "") == "running" for step in self.steps)

    def on_mount(self) -> None:
        self.animate_spinner()

    def on_unmount(self) -> None:
        if self.spinner is not None:
            self.spinner.stop()
            self.spinner = None

    def animate_spinner(self) -> None:
        if self.running and self.spinner is None:
            self.spinner = self.set_interval(0.1, self.spin)
        elif not self.running and self.spinner is not None:
            self.spinner.stop()
            self.spinner = None

    def spin(self) -> None:
        self.frame += 1
        self.title = activity_title(self.steps, self.chinese, self.frame)
        if not self.collapsed:
            self.render_detail()

    def render_detail(self) -> None:
        text = Text()
        for index, step in enumerate(self.steps):
            if index:
                text.append("\n")
            text.append_text(step_line(step, self.chinese, self.frame))
            if step["id"] in self.results:
                text.append("\n")
                text.append_text(self.results[step["id"]])
        self.detail.update(text)

    def update_steps(self, steps: list[dict[str, Any]], chinese: bool) -> None:
        self.steps = steps
        self.chinese = chinese
        self.title = activity_title(steps, chinese, self.frame)
        self.render_detail()
        if self.is_mounted:
            self.animate_spinner()
            if not self.collapsed:
                self.run_worker(self.load_details(), group="details")

    async def load_details(self) -> None:
        async with self._detail_lock:
            if not self.collapsed and self.is_mounted:
                await self._read_details()

    async def _read_details(self) -> None:
        fold_revision = self._fold_revision
        for step in self.steps:
            if not step.get("has_detail"):
                continue
            key = step["id"]
            available = bool(step.get("detail_ready"))
            release = step.get("detail_release")
            previous = self._placeholders.get(key)
            if key in self.results and not (
                previous and ((available and not previous[0]) or (release and release != previous[1]))
            ):
                continue
            try:
                value = await self.app.call(self.app.controller.tool_detail, key)
            except Exception:
                # Project trust or the underlying result may have changed since the snapshot.
                value = "Tool result unavailable"
            if self.collapsed or not self.is_mounted or fold_revision != self._fold_revision:
                return
            if value in {"Tool result unavailable", "Protected tool result"}:
                self._placeholders[key] = (available, release)
            else:
                self._placeholders.pop(key, None)
            status, _, body = value.partition("\n")
            self.results[key] = detail_text(status, body, self.chinese)
        self.render_detail()

    async def on_collapsible_expanded(self, event: Collapsible.Expanded) -> None:
        if event.collapsible is self:
            await self.load_details()

    def on_collapsible_collapsed(self, event: Collapsible.Collapsed) -> None:
        if event.collapsible is self:
            self._fold_revision += 1
            self.results.clear()
            self._placeholders.clear()
            self.render_detail()


class TurnDiff(Button):
    def __init__(self, turn_id: str, label: str) -> None:
        super().__init__(label, compact=True, classes="turn-diff")
        self.turn_id = turn_id


class UserMessage(Vertical):
    """The person's input: an accent bar on a raised surface, like the composer."""

    DEFAULT_CSS = """
    UserMessage { height: auto; margin: 1 0 0 0; padding: 0 1; border-left: heavy $accent; background: $surface; }
    UserMessage > Horizontal { height: auto; }
    UserMessage .user-text { width: 1fr; }
    UserMessage TurnDiff.turn-diff { width: auto; min-width: 0; margin: 0 0 0 1; background: $surface;
        color: $text-muted; text-style: none; }
    UserMessage TurnDiff.turn-diff:hover, UserMessage TurnDiff.turn-diff:focus { color: $text; background: $panel; }
    """

    def __init__(self, text: str, turn_diff: TurnDiff | None) -> None:
        super().__init__(classes="entry user")
        self.text = text
        self.turn_diff = turn_diff

    def compose(self) -> ComposeResult:
        with Horizontal():
            yield Static(terminal_text(self.text), classes="user-text", markup=False)
            if self.turn_diff is not None:
                yield self.turn_diff


class AgentMessage(Vertical):
    """Released assistant output, rendered as inert Markdown."""

    DEFAULT_CSS = """
    AgentMessage { height: auto; margin: 1 0 0 0; padding: 0 1 0 3; }
    """

    def __init__(self, text: str, code_background: str | None) -> None:
        super().__init__(classes="entry assistant")
        self.text = text
        self.code_background = code_background
        self.body = Static(assistant_markdown(text, code_background=code_background), markup=False)

    def compose(self) -> ComposeResult:
        yield self.body

    def recolor(self, code_background: str | None) -> None:
        """Code panels take the theme's surface color, so a theme change re-renders them."""
        if code_background != self.code_background:
            self.code_background = code_background
            self.body.update(assistant_markdown(self.text, code_background=code_background))


class TurnFooter(Static):
    """A muted line closing a turn, or a notice about input that is unavailable."""

    DEFAULT_CSS = """
    TurnFooter { height: auto; margin: 1 0 0 0; padding: 0 1 0 3; color: $text-muted; }
    TurnFooter.-attention { color: $warning; }
    TurnFooter.-failed { color: $error; }
    """

    def __init__(self, state: str, chinese: bool) -> None:
        super().__init__("", markup=False, classes="entry status")
        self.set_state(state, chinese)

    def set_state(self, state: str, chinese: bool) -> None:
        family = status_family(state)
        text = Text()
        text.append_text(glyph_text(state) if family != "running" else Text("•", style="bold"))
        text.append(" " + state_label(state, chinese))
        self.update(text)
        self.set_class(family == "attention", "-attention")
        self.set_class(family in {"failed", "unknown"}, "-failed")


class CommandBlock(Vertical):
    """A direct `!` command: `$ argv` first, the tail of long output until expanded."""

    can_focus = True
    DEFAULT_CSS = """
    CommandBlock { height: auto; margin: 1 0 0 0; padding: 0 1; border-left: heavy $panel; }
    CommandBlock:focus { border-left: heavy $accent; background-tint: $foreground 4%; }
    CommandBlock .command-head { height: auto; }
    CommandBlock .command-body { height: auto; color: $text-muted; }
    """

    def __init__(self, item: dict[str, Any], chinese: bool) -> None:
        super().__init__(classes="entry command")
        self.item = item
        self.chinese = chinese
        self.expanded = False
        self.head = Static("", classes="command-head", markup=False)
        self.body = Static("", classes="command-body", markup=False)
        self.render_block()

    def compose(self) -> ComposeResult:
        yield self.head
        yield self.body

    @property
    def collapsed(self) -> bool:
        return not self.expanded

    def render_block(self) -> None:
        status = self.item.get("title") or ""
        lines = terminal_text(self.item.get("text") or "").split("\n")
        command = lines[0] if lines and lines[0].startswith("$ ") else ""
        output = lines[1:] if command else []
        exit_code = self.item.get("exit_code")
        missing_code = exit_code is None and status == "completed"
        state = "result_unavailable" if missing_code else status
        if exit_code is not None:
            state = "succeeded" if exit_code == 0 else "failed"
        head = Text()
        head.append_text(glyph_text(state))
        head.append(" " + (command or (("命令" if self.chinese else "Command"))))
        if exit_code not in (None, 0):
            head.append(f"  ·  exit {exit_code}", style="red")
        elif missing_code:
            head.append("  ·  " + ("退出码不可用" if self.chinese else "Exit code unavailable"), style="dim")
        elif not command or status_family(status) != "done":
            head.append("  ·  " + state_label(status, self.chinese), style="dim")
        self.head.update(head)
        hidden = len(output) - _COMMAND_TAIL
        if not self.expanded and hidden > 2:
            note = f"（前 {hidden} 行已折叠 · Enter 展开）" if self.chinese else f"({hidden} earlier lines · enter to expand)"
            shown = [note, *output[-_COMMAND_TAIL:]]
        else:
            shown = output
        self.body.update(Text("\n".join(shown)))
        self.body.display = bool(shown)

    def update_item(self, item: dict[str, Any]) -> None:
        """Keep the reader's fold while the same command's receipt changes."""
        self.item = item
        self.render_block()

    def toggle(self) -> None:
        self.expanded = not self.expanded
        self.render_block()

    def on_click(self, event: events.Click) -> None:
        self.toggle()

    def on_key(self, event: events.Key) -> None:
        if event.key in {"enter", "space"}:
            event.stop()
            self.toggle()

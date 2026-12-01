"""Workbench chrome: the home wordmark and the session sidebar."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from rich.cells import cell_len
from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import OptionList, Static
from textual.widgets.option_list import Option

from .presentation import terminal_text
from .ui_labels import compact_number, state_label
from .ui_transcript import glyph_text


_LETTERS = {
    "a": ("▄▀█", "█▀█"), "g": ("█▀▀", "█▄█"), "e": ("█▀▀", "██▄"), "n": ("█▄ █", "█ ▀█"), "t": ("▀█▀", " █ "),
    "l": ("█  ", "█▄▄"), "i": ("█", "█"), "b": ("█▄▄", "█▄█"), "o": ("█▀█", "█▄█"), "s": ("█▀", "▄█"),
}


def wordmark() -> Text:
    """Two-row block lettering: a muted "agent" and a bold "libOS"."""
    rows = []
    for row in range(2):
        line = Text()
        for word, style in (("agent", "dim"), ("libos", "bold")):
            if line:
                line.append("   ")
            line.append(" ".join(_LETTERS[letter][row] for letter in word), style=style)
        rows.append(line)
    return Text("\n").join(rows)


def display_path(path: str, limit: int | None = None) -> str:
    """Abbreviate the home directory the way shells do; a limit keeps the path's end."""
    try:
        relative = Path(path).relative_to(Path.home())
        shown = "~" if str(relative) == "." else f"~/{relative}"
    except ValueError:
        shown = path
    shown = terminal_text(shown, multiline=False)
    if limit is not None and cell_len(shown) > limit:
        while shown and cell_len(shown) > limit - 1:
            shown = shown[1:]
        shown = "…" + shown
    return shown


class Sidebar(VerticalScroll):
    """Session context beside the transcript on wide terminals."""

    class OpenTurn(Message):
        def __init__(self, turn_id: str) -> None:
            super().__init__()
            self.turn_id = turn_id

    WIDTH = 42  # The CSS width below; the footer budgets space before layout runs.
    DEFAULT_CSS = """
    Sidebar { width: 42; height: 1fr; padding: 1 2; background: $surface; border-left: none; }
    Sidebar .sidebar-title { text-style: bold; height: auto; margin-bottom: 1; }
    Sidebar .sidebar-heading { text-style: bold; color: $text-muted; height: 1; margin-top: 1; }
    Sidebar .sidebar-text { height: auto; }
    Sidebar #sidebar-turns { height: auto; max-height: 12; border: none; padding: 0; background: $surface; }
    Sidebar .sidebar-footer { color: $text-muted; height: auto; margin-top: 1; }
    """

    def __init__(self, translate: Callable[[str, str], str], chinese: bool) -> None:
        super().__init__(id="sidebar")
        self.t = translate
        self.chinese = chinese
        self.heading = Static("", classes="sidebar-title", markup=False)
        self.context = Static("", classes="sidebar-text", markup=False)
        self.turns = OptionList(id="sidebar-turns", markup=False, compact=True)
        self.project = Static("", classes="sidebar-text", markup=False)
        self.footer = Static("", classes="sidebar-footer", markup=False)
        self.turn_ids: list[str] = []

    def compose(self) -> ComposeResult:
        yield self.heading
        yield Static(self.t("Usage", "用量"), classes="sidebar-heading", markup=False)
        yield self.context
        yield Static(self.t("Turns", "轮次"), classes="sidebar-heading", markup=False)
        yield self.turns
        yield Static(self.t("Project", "项目"), classes="sidebar-heading", markup=False)
        yield self.project
        yield self.footer

    def update_state(self, state: dict[str, Any], title: str, model: str, version: str) -> None:
        self.heading.update(Text(title))
        usage = state.get("usage") or {}
        context = Text(model)
        if usage.get("tokens") or usage.get("calls"):
            tokens, calls = compact_number(int(usage.get("tokens", 0))), int(usage.get("calls", 0))
            context.append("\n" + (f"{tokens} token · {calls} 次调用" if self.chinese
                                   else f"{tokens} tokens · {calls} {'call' if calls == 1 else 'calls'}"),
                           style="dim")
        else:
            context.append("\n" + self.t("No model calls yet", "尚无模型调用"), style="dim")
        self.context.update(context)
        turns = state.get("turns") or []
        ids = [turn["id"] for turn in turns]
        prompts = []
        for turn in turns:
            line = Text()
            line.append_text(glyph_text(turn["title"]))
            line.append(" " + state_label(turn["title"], self.chinese))
            # One row per turn: the list does not wrap long states.
            line.truncate(self.WIDTH - 5, overflow="ellipsis")
            prompts.append(Option(line))
        highlighted = self.turns.highlighted
        if ids != self.turn_ids or self.turns.option_count != len(prompts):
            self.turns.set_options(prompts)
        else:
            for index, prompt in enumerate(prompts):
                self.turns.replace_option_prompt_at_index(index, prompt.prompt)
        self.turns.highlighted = highlighted if highlighted is not None and highlighted < len(prompts) else None
        self.turn_ids = ids
        self.turns.display = bool(prompts)
        project = Text(display_path(state["project"]))
        trusted = state.get("trusted")
        project.append("\n")
        project.append("● " if trusted else "○ ", style="green" if trusted else "yellow")
        project.append(self.t("Trusted", "已信任") if trusted else self.t("Untrusted project", "项目未获信任"),
                       style="dim" if trusted else "yellow")
        self.project.update(project)
        self.footer.update(Text(f"Agent libOS {version}", style="dim"))

    @on(OptionList.OptionSelected, "#sidebar-turns")
    def open_turn(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        if 0 <= event.option_index < len(self.turn_ids):
            self.post_message(self.OpenTurn(self.turn_ids[event.option_index]))


class Home(Vertical):
    """The empty-session wordmark above the composer."""

    DEFAULT_CSS = """
    Home { height: auto; width: 100%; align-horizontal: center; margin-bottom: 1; }
    Home > Static { width: auto; height: auto; }
    """

    def compose(self) -> ComposeResult:
        yield Static(wordmark(), id="wordmark")

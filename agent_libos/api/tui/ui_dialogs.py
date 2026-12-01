"""Searchable keyboard dialogs for workbench commands, choices, help and the leader key."""
from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from rich.table import Table
from rich.text import Text
from textual import events, on, work
from textual.app import ComposeResult
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option

from .presentation import terminal_text
from .ui_labels import problem_text


@dataclass(frozen=True)
class Choice:
    key: str
    label: str
    hint: str = ""
    group: str = ""
    current: bool = False


def match_score(query: str, choice: Choice) -> int | None:
    """Rank a choice for a query: prefix, word start, substring, then in-order letters."""
    haystack = f"{choice.label} {choice.key if choice.key.startswith('/') else ''} {choice.group}".casefold()
    total = 0
    for term in query.casefold().split():
        index = haystack.find(term)
        if index == 0:
            total += 300
        elif index > 0:
            total += 200 if not haystack[index - 1].isalnum() else 100
        else:
            position = 0
            for character in term:
                position = haystack.find(character, position) + 1
                if not position:
                    return None
            total += 10
    return total


def choice_prompt(choice: Choice) -> Table:
    """Render a label with its right-aligned hint; both are literal text."""
    row = Table.grid(expand=True, padding=(0, 1))
    row.add_column(ratio=1, no_wrap=True, overflow="ellipsis")
    row.add_column(justify="right", no_wrap=True, style="dim")
    label = Text("● " if choice.current else "  ", style="bold")
    label.append(terminal_text(choice.label, multiline=False))
    row.add_row(label, Text(terminal_text(choice.hint, multiline=False)))
    return row


class Filter(Input):
    async def _on_key(self, event: events.Key) -> None:
        if event.key in {"down", "up", "pagedown", "pageup"}:
            event.prevent_default()
            event.stop()
            options = self.screen.query_one(OptionList)
            {"down": options.action_cursor_down, "up": options.action_cursor_up,
             "pagedown": options.action_page_down, "pageup": options.action_page_up}[event.key]()


class Picker(ModalScreen[str | None]):
    """Filter choices locally, loading protected session titles only on demand."""

    BINDINGS = [("escape", "dismiss(None)", "Close")]
    DEFAULT_CSS = """
    Picker { align: center middle; background: $background 60%; }
    Picker > Vertical { width: 72; max-width: 96%; height: auto; max-height: 90%;
        border: round $panel; background: $surface; padding: 0 1; }
    Picker.-large > Vertical { width: 100; }
    Picker #picker-title { text-style: bold; padding: 1 1 0 1; height: auto; }
    Picker #picker-detail { height: auto; color: $text-muted; padding: 0 1; }
    Picker #picker-query { height: 1; border: none; background: $panel; margin: 1 0 1 0; padding: 0 1; }
    Picker #picker-query:focus { border: none; }
    Picker OptionList { height: auto; max-height: 16; border: none; padding: 0; background: $surface;
        scrollbar-size-vertical: 1; }
    Picker #picker-empty { height: auto; color: $text-muted; padding: 0 1; }
    Picker #picker-keys { height: auto; color: $text-muted; padding: 0 1 1 1; }
    """

    def __init__(
        self,
        title: str,
        choices: Sequence[Choice],
        *,
        placeholder: str,
        detail: str = "",
        load: Callable[[], Awaitable[list[Choice]]] | None = None,
        on_highlight: Callable[[str], None] | None = None,
        keys: str = "",
        empty: str = "No results found",
        large: bool = False,
    ) -> None:
        super().__init__(classes="-large" if large else "")
        self.heading = title
        self.choices = choices
        self.placeholder = placeholder
        self.detail = detail
        self.load = load
        self.on_highlight = on_highlight
        self.keys = keys
        self.empty = empty
        self.matches: list[Choice] = []
        self.rows: list[Choice | None] = []

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(self.heading, id="picker-title", markup=False)
            yield Static(self.detail, id="picker-detail", markup=False)
            yield Filter(placeholder=self.placeholder, id="picker-query")
            yield OptionList(id="picker-options", markup=False)
            yield Static(self.empty, id="picker-empty", markup=False)
            yield Static(self.keys, id="picker-keys", markup=False)

    def on_mount(self) -> None:
        self.query_one("#picker-detail").display = bool(self.detail)
        self.query_one("#picker-keys").display = bool(self.keys)
        self.query_one(Filter).focus()
        self.update_matches("")
        if self.load is not None:
            self.load_choices()

    @work
    async def load_choices(self) -> None:
        assert self.load is not None
        try:
            choices = await self.load()
        except Exception as exc:
            if self.is_attached:
                detail = self.query_one("#picker-detail", Static)
                detail.update(problem_text(exc))
                detail.display = True
            return
        if self.is_attached:
            self.choices = choices
            self.update_matches(self.query_one(Filter).value)

    @on(Input.Changed)
    def query_changed(self, event: Input.Changed) -> None:
        self.update_matches(event.value)

    def update_matches(self, query: str) -> None:
        if query.strip():
            ranked = [(score, index, c) for index, c in enumerate(self.choices)
                      if (score := match_score(query, c)) is not None]
            unique: dict[str, Choice] = {}
            for _, _, choice in sorted(ranked, key=lambda row: (-row[0], row[1])):
                unique.setdefault(choice.key, choice)
            self.show_matches(list(unique.values()), grouped=False)
        else:
            self.show_matches(list(self.choices), grouped=True)

    def show_matches(self, matches: list[Choice], *, grouped: bool = False) -> None:
        self.matches = matches
        options = self.query_one(OptionList)
        options.clear_options()
        rows: list[Choice | None] = []
        prompts: list[Option] = []
        group = ""
        for item in matches:
            if grouped and item.group and item.group != group:
                group = item.group
                prompts.append(Option(Text(terminal_text(group, multiline=False), style="bold dim"), disabled=True))
                rows.append(None)
            prompts.append(Option(choice_prompt(item)))
            rows.append(item)
        self.rows = rows
        options.add_options(prompts)
        self.query_one("#picker-empty").display = not matches
        current = next((i for i, row in enumerate(rows) if row is not None and row.current), None)
        first = next((i for i, row in enumerate(rows) if row is not None), None)
        if first is not None:
            options.highlighted = current if current is not None and not self.query_one(Filter).value else first

    def selected(self, index: int | None) -> Choice | None:
        return self.rows[index] if index is not None and 0 <= index < len(self.rows) else None

    @on(OptionList.OptionHighlighted)
    def preview(self, event: OptionList.OptionHighlighted) -> None:
        choice = self.selected(event.option_index)
        if choice is not None and self.on_highlight is not None:
            self.on_highlight(choice.key)

    @on(Input.Submitted)
    def pick_highlight(self, event: Input.Submitted) -> None:
        if choice := self.selected(self.query_one(OptionList).highlighted):
            self.dismiss(choice.key)

    @on(OptionList.OptionSelected)
    def pick_option(self, event: OptionList.OptionSelected) -> None:
        if choice := self.selected(event.option_index):
            self.dismiss(choice.key)


class HelpScreen(ModalScreen[None]):
    """A keyboard reference grouped by where each key applies."""

    AUTO_FOCUS = "VerticalScroll"
    BINDINGS = [("escape", "dismiss(None)", "Close"), ("enter", "dismiss(None)", "Close"), ("q", "dismiss(None)", "Close")]
    DEFAULT_CSS = """
    HelpScreen { align: center middle; background: $background 60%; }
    HelpScreen > VerticalScroll { width: 84; max-width: 96%; height: auto; max-height: 92%;
        border: round $panel; background: $surface; padding: 1 2;
        scrollbar-size-vertical: 1; }
    HelpScreen #help-title { text-style: bold; height: auto; margin-bottom: 1; }
    HelpScreen #help-body { height: auto; }
    HelpScreen #help-keys { height: auto; color: $text-muted; margin-top: 1; }
    """

    def __init__(self, title: str, sections: Sequence[tuple[str, Sequence[tuple[str, str]]]], footer: str) -> None:
        super().__init__()
        self.heading = title
        self.sections = sections
        self.footer = footer

    def compose(self) -> ComposeResult:
        body = Table.grid(padding=(0, 2))
        body.add_column(style="bold", no_wrap=True, min_width=16)
        body.add_column()
        for index, (section, rows) in enumerate(self.sections):
            if index:
                body.add_row("", "")
            body.add_row(Text.assemble((section, "bold underline")), "")
            for key, description in rows:
                body.add_row(Text(key), Text(description))
        with VerticalScroll():
            yield Static(self.heading, id="help-title", markup=False)
            yield Static(body, id="help-body")
            yield Static(self.footer, id="help-keys", markup=False)


class LeaderScreen(ModalScreen[str | None]):
    """After the leader key, the next key picks an action; anything else cancels."""

    DEFAULT_CSS = """
    LeaderScreen { align: center bottom; background: transparent; }
    LeaderScreen > Static { width: auto; max-width: 96%; height: auto; margin: 0 0 4 0;
        border: round $accent; background: $surface; padding: 0 2; }
    """

    def __init__(self, title: str, keys: Sequence[tuple[str, str, str]], timeout: float = 2.0) -> None:
        super().__init__()
        self.heading = title
        self.keys = keys
        self.timeout = timeout
        self.timer: Timer | None = None

    def compose(self) -> ComposeResult:
        grid = Table.grid(padding=(0, 2))
        columns = 3
        for _ in range(columns):
            grid.add_column(no_wrap=True)
        cells = []
        for key, _, description in self.keys:
            cell = Text(key, style="bold")
            cell.append("  " + description, style="dim")
            cells.append(cell)
        for start in range(0, len(cells), columns):
            row = cells[start:start + columns]
            grid.add_row(*row, *[""] * (columns - len(row)))
        yield Static(_stack(Text(self.heading, style="bold"), grid))

    def on_mount(self) -> None:
        self.timer = self.set_timer(self.timeout, self.expire)

    def expire(self) -> None:
        # Timers await an awaitable result; a screen must not await its own dismissal.
        self.dismiss(None)

    def on_key(self, event: events.Key) -> None:
        event.stop()
        event.prevent_default()
        if self.timer is not None:
            self.timer.stop()
        command = next((command for key, command, _ in self.keys if key == (event.character or event.key)), None)
        self.dismiss(command)


def _stack(header: Text, body: Table) -> Table:
    stack = Table.grid()
    stack.add_column()
    stack.add_row(header)
    stack.add_row(body)
    return stack

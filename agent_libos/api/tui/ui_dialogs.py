"""Searchable keyboard pickers and narrow-terminal review."""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from rich.text import Text
from textual import events, on, work
from textual.app import ComposeResult
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Input, OptionList, Static

from agent_libos.models.exceptions import HumanApprovalRequired

from .presentation import terminal_text
from .ui_labels import problem_text


@dataclass(frozen=True)
class Choice:
    key: str
    label: str


class Filter(Input):
    async def _on_key(self, event: events.Key) -> None:
        if event.key in {"down", "up"}:
            event.prevent_default()
            event.stop()
            options = self.screen.query_one(OptionList)
            if event.key == "down":
                options.action_cursor_down()
            else:
                options.action_cursor_up()


class Picker(ModalScreen[str | None]):
    """A command / session / file picker. File queries are resolved on demand."""

    BINDINGS = [("escape", "dismiss(None)", "Close")]
    DEFAULT_CSS = """
    Picker { align: center middle; }
    Picker > Vertical { width: 70; max-width: 96%; height: auto; max-height: 90%;
        border: round $accent; background: $surface; padding: 0 1; }
    Picker #picker-title { text-style: bold; padding: 1 0 0 0; height: auto; }
    Picker #picker-detail { height: auto; color: $text-muted; }
    Picker OptionList { height: auto; max-height: 12; }
    """

    def __init__(
        self,
        title: str,
        choices: Sequence[Choice],
        *,
        placeholder: str,
        detail: str = "",
        on_approval: Callable[[Exception], None],
        search: Callable[[str], Awaitable[list[Choice]]] | None = None,
        load: Callable[[], Awaitable[list[Choice]]] | None = None,
    ) -> None:
        super().__init__()
        self.heading = title
        self.choices = choices
        self.placeholder = placeholder
        self.detail = detail
        self.on_approval = on_approval
        self.search = search
        self.load = load
        self.matches: list[Choice] = []
        self.query_number = 0

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(self.heading, id="picker-title", markup=False)
            yield Static(self.detail, id="picker-detail", markup=False)
            yield Filter(placeholder=self.placeholder, id="picker-query")
            yield OptionList(id="picker-options", markup=False)

    def on_mount(self) -> None:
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
                self.query_one("#picker-detail", Static).update(problem_text(exc))
            return
        if self.is_attached:
            self.choices = choices
            self.update_matches(self.query_one(Filter).value)

    @on(Input.Changed)
    def query_changed(self, event: Input.Changed) -> None:
        self.update_matches(event.value)

    def update_matches(self, query: str) -> None:
        self.query_number += 1
        self.matches = []
        self.query_one(OptionList).clear_options()
        if self.search is not None:
            self.run_search(query, self.query_number)
        else:
            terms = query.casefold().split()
            self.show_matches([c for c in self.choices if all(
                term in f"{c.key} {c.label}".casefold() for term in terms
            )])

    @work(exclusive=True)
    async def run_search(self, query: str, serial: int) -> None:
        # Coalesce interleaved keystrokes before dispatching protected reads.
        await asyncio.sleep(0.12)
        assert self.search is not None
        try:
            choices = await self.search(query)
        except Exception as exc:
            if serial == self.query_number and self.is_attached:
                if isinstance(exc, HumanApprovalRequired):
                    self.dismiss(None)
                    self.on_approval(exc)
                else:
                    self.query_one("#picker-detail", Static).update(problem_text(exc))
            return
        if serial == self.query_number and self.is_attached:
            self.show_matches(choices)

    def show_matches(self, matches: list[Choice]) -> None:
        self.matches = matches
        options = self.query_one(OptionList)
        options.add_options(Text(terminal_text(item.label, multiline=False)) for item in matches)
        if matches:
            options.highlighted = 0

    @on(Input.Submitted)
    def pick_highlight(self, event: Input.Submitted) -> None:
        index = self.query_one(OptionList).highlighted
        if index is not None and index < len(self.matches):
            self.dismiss(self.matches[index].key)

    @on(OptionList.OptionSelected)
    def pick_option(self, event: OptionList.OptionSelected) -> None:
        if event.option_index < len(self.matches):
            self.dismiss(self.matches[event.option_index].key)


class ReviewScreen(ModalScreen[None]):
    BINDINGS = [("escape", "dismiss(None)", "Close"), ("q", "dismiss(None)", "Close")]
    DEFAULT_CSS = """
    ReviewScreen { background: $surface; }
    ReviewScreen > Static { height: 1; color: $accent; text-style: bold; }
    ReviewScreen VerticalScroll { height: 1fr; border: solid $panel; }
    """

    def __init__(self, title: str, patch: Text) -> None:
        super().__init__()
        self.heading = title
        self.patch = patch

    def compose(self) -> ComposeResult:
        yield Static(self.heading, markup=False)
        with VerticalScroll():
            yield Static(self.patch)

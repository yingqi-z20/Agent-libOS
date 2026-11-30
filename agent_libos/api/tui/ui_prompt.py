"""The workbench composer, its inline choices and process-local input history."""
from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from rich.text import Text
from textual import events, on, work
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.message import Message
from textual.widgets import OptionList, Static, TextArea

from agent_libos.models.exceptions import HumanApprovalRequired

from .errors import WorkbenchInputError
from .presentation import terminal_text
from .ui_dialogs import Choice
from .ui_labels import problem_text
from .workspace import accepts_mention_after, mention_for_path


COMMANDS = {
    "/new": ("New session", "新建会话"),
    "/sessions": ("Switch session", "切换会话"),
    "/models": ("Choose model", "选择模型"),
    "/diff": ("Review changes", "审阅改动"),
    "/permissions": ("Project permissions", "项目权限"),
    "/stop": ("Stop current turn", "停止本轮"),
    "/retry": ("Retry interrupted model request", "重试中断的模型请求"),
    "/restart": ("Restart with a new task", "用新任务重启进程"),
    "/quit": ("Quit", "退出"),
    "/help": ("Show commands", "查看命令"),
}


@dataclass(frozen=True)
class EditorDraft:
    text: str = ""
    history_index: int | None = None
    scratch: str = ""


class Composer(TextArea):
    class Send(Message):
        pass

    def __init__(self, prompt: PromptBox, placeholder: str) -> None:
        super().__init__(id="composer", placeholder=placeholder)
        self.prompt = prompt

    async def _on_key(self, event: events.Key) -> None:
        if self.prompt.edit_key(event):
            event.prevent_default()
            event.stop()

    async def _on_paste(self, event: events.Paste) -> None:
        event.prevent_default()
        event.stop()
        self.prompt.dismiss_choices()
        text = event.text.replace("\r\n", "\n").replace("\r", "\n")
        safe_text = "\t".join(terminal_text(part) for part in text.split("\t"))
        self.replace(safe_text, *self.selection, maintain_selection_offset=False)


class PromptBox(Vertical):
    DEFAULT_CSS = """
    PromptBox { height: auto; }
    PromptBox #suggestions { height: auto; max-height: 6; margin: 0 1; padding: 0 1;
        border: none; background: $surface; }
    PromptBox #completion-note { height: auto; padding: 0 2; color: $text-muted; }
    """

    def __init__(
        self, translate: Callable[[str, str], str], history_limit: int,
        search: Callable[[str], Awaitable[list[str]]], command: Callable[[str], None],
        on_approval: Callable[[Exception], None],
    ) -> None:
        super().__init__(id="prompt")
        self.t, self.search, self.command, self.on_approval = translate, search, command, on_approval
        self.history_limit = history_limit
        self.commands = [Choice(key, f"{key}   {translate(*labels)}") for key, labels in COMMANDS.items()]
        self.session = ""
        self.trusted = False
        self.drafts: dict[str, EditorDraft] = {}
        self.sent: dict[str, deque[str]] = {}
        self.history_index: int | None = None
        self.scratch = ""
        self.editor = Composer(self, translate("Message   ·   / commands   @ file   ! shell",
                                              "输入消息   ·   / 命令   @ 文件   ! 终端"))
        self.options = OptionList(id="suggestions", markup=False, compact=True)
        self.note = Static("", id="completion-note", markup=False)
        self.anchor: tuple[int, int] | None = None
        self.trigger = ""
        self.query_text: str | None = None
        self.generation = 0
        self.matches: list[Choice] = []

    def compose(self) -> ComposeResult:
        self.options.display = self.note.display = False
        yield self.note
        yield self.options
        yield self.editor

    def on_unmount(self) -> None:
        self.dismiss_choices()
        self.drafts.clear()
        self.sent.clear()
        self.scratch = ""
        self.editor.load_text("")

    def bind_session(self, session: str, trusted: bool) -> None:
        if self.session != session:
            self.dismiss_choices()
            if self.session:
                self.drafts[self.session] = EditorDraft(self.editor.text, self.history_index, self.scratch)
                draft = self.drafts.pop(session, EditorDraft())
                self.set_text(draft.text)
                self.history_index, self.scratch = draft.history_index, draft.scratch
            self.session = session
        if self.trusted and not trusted:
            self.dismiss_choices()
        self.trusted = trusted

    def remember(self, session: str, text: str) -> None:
        self.sent.setdefault(session, deque(maxlen=self.history_limit)).append(text)
        if self.session == session:
            self.history_index = None
            self.scratch = ""

    def set_text(self, value: str) -> None:
        self.editor.load_text(value)
        self.editor.move_cursor(self.editor.document.end)

    def recall(self, direction: int) -> bool:
        entries = self.sent.get(self.session)
        if not entries or not self.editor.selection.is_empty:
            return False
        wrapped = self.editor.wrapped_document
        row = wrapped.location_to_offset(self.editor.cursor_location).y
        boundary = 0 if direction < 0 else wrapped.height - 1
        if row != boundary or (direction > 0 and self.history_index is None):
            return False
        if self.history_index is None:
            self.scratch = self.editor.text
            self.history_index = len(entries)
        index = max(0, self.history_index + direction)
        self.history_index = index if index < len(entries) else None
        self.set_text(entries[index] if self.history_index is not None else self.scratch)
        return True

    def dismiss_choices(self) -> None:
        self.generation += 1
        self.anchor = None
        self.trigger = ""
        self.query_text = None
        self.matches = []
        self.options.clear_options()
        self.options.display = self.note.display = False
        self.note.update("")

    def edit_key(self, event: events.Key) -> bool:
        key = event.key
        editor = self.editor
        if self.anchor is not None:
            self.update_query()
        if self.anchor is not None:
            if key == "escape":
                self.dismiss_choices()
                return True
            if key in {"tab", "enter"}:
                self.accept(self.options.highlighted, execute=key == "enter")
                return True
            if self.matches and key in {"up", "down"}:
                if key == "up":
                    self.options.action_cursor_up()
                else:
                    self.options.action_cursor_down()
                return True
        if key in {"up", "down"}:
            if self.recall(-1 if key == "up" else 1):
                self.dismiss_choices()
                return True
        if key in {"ctrl+j", "shift+enter", "alt+enter"}:
            self.dismiss_choices()
            editor.replace("\n", *editor.selection, maintain_selection_offset=False)
            return True
        if key == "enter":
            editor.post_message(Composer.Send())
            return True
        if event.character in {"@", "/"}:
            start = min(editor.selection)
            prefix = editor.document.get_text_range((0, 0), start)
            trigger = event.character
            if (trigger == "/" and not prefix.strip()) or (
                trigger == "@" and not prefix.lstrip().startswith("!") and accepts_mention_after(prefix)
            ):
                self.dismiss_choices()
                editor.replace(trigger, *editor.selection, maintain_selection_offset=False)
                self.anchor, self.trigger = start, trigger
                self.update_query()
                return True
        return False

    def current_query(self) -> str | None:
        editor = self.editor
        if self.anchor is None or not editor.selection.is_empty:
            return None
        row, col = editor.cursor_location
        start, left = self.anchor
        if row != start or col <= left:
            return None
        line = editor.document[row]
        token = line[left:col]
        if not token.startswith(self.trigger):
            return None
        query = token[1:]
        if self.trigger == "/" and (any(c.isspace() for c in query) or line[col:].strip()):
            return None
        if self.trigger == "@" and "#" in query:
            return None  # A line range belongs to the literal reference.
        return query

    @on(TextArea.Changed)
    @on(TextArea.SelectionChanged)
    def update_query(self) -> None:
        if self.anchor is None:
            return
        query = self.current_query()
        if query is None:
            self.dismiss_choices()
            return
        if self.query_text == query:
            return
        self.query_text = query
        self.generation += 1
        if self.trigger == "/":
            term = query.casefold()
            self.show_choices([c for c in self.commands if term in c.label.casefold()])
        elif self.trusted:
            self.show_choices([], self.t("Searching files…", "正在搜索文件…"))
            self.search_files(query, self.generation)
        else:
            self.show_choices([], self.t("Trust the project in /permissions to search files.",
                                         "在 /permissions 中信任项目即可搜索文件。"))

    @work(exclusive=True, group="completion")
    async def search_files(self, query: str, generation: int) -> None:
        def current() -> bool:
            return (self.is_attached and self.trusted and generation == self.generation
                    and self.current_query() == query)

        await asyncio.sleep(0.12)
        if not current():
            return
        try:
            paths = await self.search(query)
        except Exception as exc:
            if current():
                if isinstance(exc, HumanApprovalRequired):
                    self.dismiss_choices()
                    self.on_approval(exc)
                else:
                    self.show_choices([], problem_text(exc))
            return
        if current():
            self.show_choices([Choice(path, path) for path in paths])

    def show_choices(self, choices: list[Choice], note: str = "") -> None:
        self.matches = choices
        self.options.set_options(Text(terminal_text(item.label, multiline=False)) for item in choices)
        self.options.display = bool(choices)
        self.note.display = True
        if choices:
            self.options.highlighted = 0
            self.note.update(self.t("↑↓ choose    Tab complete    Enter select    Esc close",
                                    "↑↓ 选择    Tab 补全    Enter 确认    Esc 收起"))
        else:
            self.note.update(note or self.t("No matches  ·  Esc to close", "无匹配项  ·  Esc 收起"))

    def accept(self, index: int | None, *, execute: bool) -> None:
        if (self.anchor is None or self.current_query() != self.query_text
                or index is None or not 0 <= index < len(self.matches)):
            self.dismiss_choices()
            return
        start, trigger = self.anchor, self.trigger
        key = self.matches[index].key
        self.dismiss_choices()
        try:
            replacement = mention_for_path(key) if trigger == "@" else key
        except WorkbenchInputError as exc:
            self.app.notify(problem_text(exc), severity="error", markup=False)
            return
        if key == "/restart":
            replacement += " "
        self.editor.replace(replacement, start, self.editor.cursor_location, maintain_selection_offset=False)
        self.editor.focus()
        if trigger == "/" and execute:
            self.command(key)

    @on(OptionList.OptionSelected, "#suggestions")
    def click_choice(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        index = event.option_index
        if index < self.options.option_count and self.options.get_option_at_index(index) is event.option:
            self.accept(index, execute=True)

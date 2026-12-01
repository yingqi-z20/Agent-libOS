"""Keyboard-first, project-scoped terminal workbench."""
from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
import json
import locale
import time
from typing import Any, TYPE_CHECKING
from uuid import uuid4

from rich.cells import cell_len
from rich.syntax import Syntax
from rich.text import Text
from textual import events, on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Button, Input, Static

from agent_libos.models.exceptions import HumanApprovalRequired

from .errors import SubmissionNotStarted
from .presentation import terminal_text
from .ui_chrome import Home, Sidebar, display_path
from .ui_dialogs import Choice, HelpScreen, LeaderScreen, Picker
from .ui_labels import SPINNER, compact_number, problem_text, state_label, status_family
from .ui_prompt import COMMANDS, Composer, PromptBox, palette_choices
from .ui_review import DiffReview, ReviewDocument
from .ui_transcript import (
    Activity, AgentMessage, CommandBlock, TurnDiff, TurnFooter, UserMessage, glyph_text,
)

if TYPE_CHECKING:
    from .controller import Workbench
    from .workspace import FileChoices

__all__ = ["Activity", "Approval", "TurnDiff", "WorkbenchApp", "conversation_rows"]

# The leader key (ctrl+x) followed by one of these keys runs a command.
LEADER_KEYS = (
    ("n", "/new"), ("l", "/sessions"), ("d", "/diff"), ("m", "/models"), ("s", "/stop"), ("r", "/retry"),
    ("p", "/permissions"), ("t", "/themes"), ("b", "/sidebar"), ("h", "/help"), ("q", "/quit"),
)
_INTERRUPT_WINDOW_S = 5.0
_QUIT_WINDOW_S = 2.0
_SIDEBAR_MIN_WIDTH = 121


def conversation_rows(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Coalesce adjacent runtime steps while preserving the order of human messages."""
    rows: list[dict[str, Any]] = []
    for item in items:
        if item["kind"] != "tool":
            rows.append(item)
            continue
        previous = rows[-1] if rows else None
        if previous and previous["kind"] == "activity" and previous["turn_id"] == item.get("turn_id"):
            previous["steps"].append(item)
        else:
            rows.append({"id": item["id"], "kind": "activity", "turn_id": item.get("turn_id"), "steps": [item]})
    return rows


def _detail_text(detail: str) -> Text:
    """Highlight a JSON-only operation preview; any other detail stays plain."""
    try:
        json.loads(detail)
    except ValueError:
        return Text(detail)
    highlighted = Syntax(detail, "json", theme="ansi_dark", word_wrap=True).highlight(detail)
    highlighted.rstrip_end(len(detail))
    return highlighted


class Approval(Vertical):
    """A decision always carries the exact projected request the user saw."""

    DEFAULT_CSS = """
    Approval { height: auto; margin: 1 0 0 0; padding: 0 1; border-left: heavy $warning; background: $surface; }
    Approval:focus-within { border-left: heavy $accent; }
    Approval .approval-title { color: $warning; text-style: bold; height: auto; }
    Approval .approval-detail { color: $text-muted; height: auto; }
    Approval Input { margin: 1 0 0 0; }
    Approval .actions { height: auto; min-height: 1; margin: 1 0 0 0; }
    Approval .actions Button { width: auto; min-width: 6; margin: 0 1 0 0; }
    Approval .approval-keys { color: $text-muted; height: auto; }
    """

    class Decision(Message):
        def __init__(self, request_id: str, choice: str, answer: str) -> None:
            super().__init__()
            self.request_id, self.choice, self.answer = request_id, choice, answer

    def __init__(self, request: dict[str, Any], translate: Callable[[str, str], str]) -> None:
        super().__init__(classes="approval")
        self.request = request
        self.translate = translate
        self.actions: dict[Button, str] = {}

    def compose(self) -> ComposeResult:
        question = self.request.get("allow_answer")
        title = self.translate("Question", "需要你回答") if question else self.translate("Permission required", "需要你的决定")
        yield Static("△ " + title, classes="approval-title role", markup=False)
        yield Static(terminal_text(self.request["prompt"]), markup=False)
        if self.request.get("detail"):
            yield Static(_detail_text(terminal_text(self.request["detail"])), classes="approval-detail", markup=False)
        if question:
            yield Input(placeholder=self.translate("Your answer", "你的回答"))
        labels = {
            "approve": self.translate("Approve", "批准"),
            "reject": self.translate("Reject", "拒绝"),
            "answer": self.translate("Send answer", "提交回答"),
            "ask_each_time": self.translate("Ask each time", "每次询问"),
            "always_allow": self.translate("Always allow", "总是允许"),
            "always_deny": self.translate("Always deny", "总是拒绝"),
        }
        with Horizontal(classes="actions"):
            for choice in self.request["choices"]:
                label = labels.get(choice["id"], choice["label"])
                button = Button(Text(terminal_text(label, multiline=False)), compact=True)
                self.actions[button] = choice["id"]
                yield button
        yield Static(self.translate("tab focus   ←→ select   enter confirm", "Tab 聚焦   ←→ 选择   Enter 确认"),
                     classes="approval-keys", markup=False)

    def on_key(self, event: events.Key) -> None:
        focused = self.app.focused
        if event.key in {"left", "right"} and isinstance(focused, Button) and focused in self.actions:
            event.stop()
            buttons = list(self.actions)
            step = 1 if event.key == "right" else -1
            buttons[(buttons.index(focused) + step) % len(buttons)].focus()

    @on(Input.Submitted)
    def submit_answer(self, event: Input.Submitted) -> None:
        if event.value.strip() and "answer" in self.actions.values():
            event.stop()
            self.post_message(self.Decision(self.request["id"], "answer", event.value))

    @on(Button.Pressed)
    def decide(self, event: Button.Pressed) -> None:
        event.stop()
        choice = self.actions[event.button]
        answer_input = self.query(Input).first() if self.request.get("allow_answer") else None
        answer = answer_input.value if answer_input is not None else ""
        if choice == "answer" and not answer.strip():
            assert answer_input is not None
            answer_input.focus()
            return
        self.post_message(self.Decision(self.request["id"], choice, answer))


def _relative_time(created_at: str, chinese: bool) -> tuple[str, str]:
    """Group sessions by local day and describe their age briefly."""
    try:
        moment = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return "", ""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    now = datetime.now(timezone.utc)
    local = moment.astimezone()
    today = now.astimezone().date()
    days = (today - local.date()).days
    group = ("今天" if chinese else "Today") if days == 0 else (
        ("昨天" if chinese else "Yesterday") if days == 1 else local.strftime("%Y-%m-%d"))
    seconds = max(0, int((now - moment).total_seconds()))
    for size, en, zh in ((86400, "d", "天"), (3600, "h", "小时"), (60, "m", "分钟")):
        if seconds >= size:
            count = seconds // size
            return group, (f"{count} {zh}前" if chinese else f"{count}{en} ago")
    return group, ("刚刚" if chinese else "just now")


class WorkbenchApp(App[None]):
    TITLE = "Agent libOS"
    ENABLE_COMMAND_PALETTE = False
    BINDINGS = [
        Binding("ctrl+p", "commands", "Commands", priority=True),
        Binding("ctrl+o", "sessions", "Sessions", priority=True),
        Binding("ctrl+q", "quit", "Quit", priority=True),
        Binding("ctrl+x", "leader", "More", priority=True, show=False),
        Binding("pageup", "scroll_transcript(-1)", show=False, priority=True),
        Binding("pagedown", "scroll_transcript(1)", show=False, priority=True),
        Binding("ctrl+home", "transcript_edge('home')", show=False, priority=True),
        Binding("ctrl+end", "transcript_edge('end')", show=False, priority=True),
        Binding("f1", "help", "Help", show=False),
        Binding("escape", "escape", "Close review", show=False),
    ]
    CSS = """
    Screen { background: $background; }
    #main { height: 1fr; }
    #chat { width: 1fr; padding: 0 2; }
    #history-nav { height: 1; }
    #history-nav Button { width: auto; min-width: 9; margin-right: 1; }
    #timeline { height: 1fr; scrollbar-size-vertical: 1; scrollbar-background: $background;
        scrollbar-background-hover: $background; scrollbar-background-active: $background;
        scrollbar-color: $panel; scrollbar-color-hover: $accent 60%; scrollbar-color-active: $accent; }
    #entries, #approvals { height: auto; }
    #entries { padding-bottom: 1; }
    #jump-row { height: 1; align-horizontal: right; }
    #jump-latest { width: auto; min-width: 0; color: $accent; background: $background; text-style: none; }
    #input-stack { height: auto; }
    #home { display: none; }
    #chat.home { align: center middle; }
    #chat.home #timeline, #chat.home #history-nav, #chat.home #jump-row { display: none; }
    #chat.home #home { display: block; }
    #chat.home #input-stack { max-width: 75; }
    #decision-dock { height: auto; max-height: 32vh; margin-bottom: 1; scrollbar-size-vertical: 1; }
    #notice { height: auto; padding: 0 1; color: $warning; }
    #status-bar { height: 1; padding-left: 2; }
    #status { width: 1fr; height: 1; }
    #open-models { width: auto; min-width: 8; }
    #footer { height: 1; }
    #activity { width: auto; height: 1; padding-right: 2; }
    #permissions { width: auto; min-width: 0; height: 1; background: $background; color: $text-muted;
        text-style: none; }
    #permissions:hover, #permissions:focus { color: $text; background: $surface; }
    #permissions.-untrusted { color: $warning; }
    #hint { width: 1fr; height: 1; color: $text-muted; text-align: right; }
    .review-only #chat, .review-only #sidebar { display: none; }
    .review-only #review { width: 1fr; border: none; }
    .entry { height: auto; margin: 1 0 0 0; padding: 0 1; }
    .role { color: $accent; text-style: bold; }
    """

    def __init__(self, controller: Workbench, language: str | None = None) -> None:
        super().__init__()
        self.controller = controller
        self.chinese = (language or locale.getlocale()[0] or "en").lower().startswith("zh")
        self.backend_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="libos-tui")
        self.state: dict[str, Any] = {}
        self.send_intents: dict[str, tuple[str, str]] = {}
        self.view_lock = asyncio.Lock()
        self.layout_revision = 0
        self.last_rows: list[dict[str, Any]] = []
        self.last_requests: list[dict[str, Any]] = []
        self.row_widgets: list[Widget] = []
        self.operation_pending = False
        self._revocation: Future[None] | None = None
        self.poll_error = ""
        self.review_epoch = 0
        self.open_review: tuple[str, str | None] | None = None
        self.default_screen_ready = False
        self.sidebar_enabled = True
        self.busy_since: float | None = None
        self.interrupt_armed_at: float | None = None
        self.quit_armed_at: float | None = None
        self.frame = 0
        self.applied_theme: str | None = None
        self.version = _version()

    def t(self, english: str, chinese: str) -> str:
        return chinese if self.chinese else english

    def compose(self) -> ComposeResult:
        with Horizontal(id="main"):
            self.chat = Vertical(id="chat")
            with self.chat:
                yield Home(id="home")
                self.history_nav = Horizontal(id="history-nav")
                with self.history_nav:
                    self.older = Button(self.t("← Older", "← 更早"), id="older", compact=True)
                    self.newer = Button(self.t("Newer →", "更新 →"), id="newer", compact=True)
                    yield self.older
                    yield self.newer
                self.log_view = VerticalScroll(id="timeline")
                with self.log_view:
                    self.entries = Vertical(id="entries")
                    yield self.entries
                self.jump_row = Horizontal(id="jump-row")
                with self.jump_row:
                    yield Button(self.t("Jump to latest ↓", "回到最新 ↓"), id="jump-latest", compact=True)
                with Vertical(id="input-stack"):
                    self.decision_dock = VerticalScroll(id="decision-dock")
                    with self.decision_dock:
                        self.approvals = Vertical(id="approvals")
                        yield self.approvals
                    self.notice = Static("", id="notice", markup=False)
                    yield self.notice
                    self.prompt = PromptBox(self.t, self.controller.config.gui.tui_input_history_limit,
                                            self.search_files, self.command, self.show_problem)
                    self.composer = self.prompt.editor
                    yield self.prompt
                    with Horizontal(id="status-bar"):
                        self.status_line = Static("", id="status", markup=False)
                        yield self.status_line
                        self.model_button = Button("/models", id="open-models", compact=True)
                        yield self.model_button
                    with Horizontal(id="footer"):
                        self.activity = Static("", id="activity", markup=False)
                        yield self.activity
                        self.trust_button = Button("", id="permissions", compact=True)
                        yield self.trust_button
                        self.hint = Static("", id="hint", markup=False)
                        yield self.hint
            self.sidebar = Sidebar(self.t, self.chinese)
            yield self.sidebar
            self.review = DiffReview(self.t)
            yield self.review

    async def search_files(self, query: str) -> FileChoices:
        return await self.call(self.controller.file_choices, query)

    def on_mount(self) -> None:
        theme = getattr(self.controller.config.gui, "tui_theme", None)
        if theme in self.available_themes:
            self.theme = theme
        self.history_nav.display = False
        self.decision_dock.display = False
        self.model_button.display = False
        self.jump_row.display = False
        self.notice.display = False
        self.activity.display = False
        self.sidebar.display = False
        self.chat.add_class("home")
        self.review.display = False
        self.composer.focus()
        self.default_screen_ready = True
        self.theme_changed_signal.subscribe(self, self.recolor)
        self.watch(self.log_view, "scroll_y", self.update_jump, init=False)
        self.set_composer_height(self.size.height)
        self.update_footer()
        self.poll()
        self.set_interval(self.controller.config.gui.tui_poll_interval_s, self.poll)
        self.set_interval(0.1, self.tick)

    def on_unmount(self) -> None:
        self.send_intents.clear()
        self.controller.begin_close()
        try:
            if self._revocation is not None:
                self._revocation.result()
        finally:
            self.backend_pool.shutdown(wait=True, cancel_futures=True)

    async def call(self, method: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        if self._revocation is not None:
            await asyncio.shield(asyncio.wrap_future(self._revocation))
        return await asyncio.get_running_loop().run_in_executor(
            self.backend_pool, partial(method, *args, **kwargs)
        )

    def poll(self) -> None:
        if self.is_running and not self.view_lock.locked():
            self.run_worker(self.refresh_view(), name="snapshot")

    async def refresh_view(self) -> None:
        async with self.view_lock:
            try:
                new_state = await self.call(self.controller.snapshot)
            except Exception as exc:
                if self.is_running:
                    self.poll_error = problem_text(exc)
                    self.update_notice()
                return
            if not self.is_running:
                return
            if self._revocation is not None and new_state["trusted"]:
                # A snapshot already dispatched before the operator revoked trust.
                return
            self.poll_error = ""
            old_id = self.state.get("session_id")
            changed = old_id != new_state["session_id"]
            if changed or (self.state.get("trusted") and not new_state["trusted"]):
                self.action_close_diff()
            self.prompt.bind_session(new_state["session_id"], new_state["trusted"])
            self.update_activity_clock(new_state, changed)
            self.state = new_state
            theme = new_state.get("theme")
            if theme and theme != self.applied_theme and theme in self.available_themes:
                self.applied_theme = theme
                self.theme = theme
            has_history = new_state.get("has_history", bool(new_state["items"] or new_state["turns"]))
            self.chat.set_class(not (has_history or new_state["requests"]), "home")
            has_older, has_newer = new_state.get("has_older", False), new_state.get("has_newer", False)
            self.history_nav.display = has_older or has_newer
            self.older.disabled, self.newer.disabled = not has_older, not has_newer
            self.update_jump()
            self.update_status()
            self.update_notice()
            self.update_footer()
            self.apply_layout(self.size.width)
            rows = conversation_rows(new_state["items"])
            requests = new_state["requests"]
            if changed or rows != self.last_rows or requests != self.last_requests:
                await self.update_log(rows, requests, changed)

    # -- Chrome -----------------------------------------------------------------------------

    def update_activity_clock(self, state: dict[str, Any], changed_session: bool) -> None:
        busy = bool(state.get("busy"))
        if (changed_session or not busy or not self.state.get("busy")
                or self.state.get("active_turn_id") != state.get("active_turn_id")):
            self.busy_since = time.monotonic() if busy else None
            self.interrupt_armed_at = None

    def current_model(self) -> dict[str, Any]:
        return next((m for m in self.state.get("models", []) if m["id"] == self.state.get("model")), {})

    def model_text(self) -> str:
        model = self.current_model()
        return terminal_text(model.get("label") or self.state.get("model") or "", multiline=False)

    def session_title(self) -> str:
        title = self.state.get("title")
        if isinstance(title, str) and title.strip():
            return terminal_text(title, multiline=False)
        return self.t("New session", "新会话")

    def update_status(self) -> None:
        """The row under the composer names the agent and model, or the shell for `!` input."""
        line = Text()
        if self.prompt.has_class("-shell"):
            line.append(self.t("Shell", "终端"), style="bold yellow")
            line.append("  " + self.t("runs one command under the project's shell policy",
                                      "按项目的命令策略运行一条命令"), style="dim")
        else:
            line.append(self.t("Coding", "编码"), style="bold")
            line.append("  " + self.model_text(), style="dim")
        env = self.current_model().get("missing_env")
        self.model_button.display = bool(env)
        if env:
            line.append("  ·  " + self.t("Missing ", "缺少 ") + terminal_text(env, multiline=False), style="yellow")
        self.status_line.update(line)

    def update_notice(self) -> None:
        """Surface only states that need the reader: retries, budget stops and failures."""
        if self.poll_error:
            self.notice.update(Text("✗ " + self.poll_error))
            self.notice.display = True
            return
        status = self.state.get("status", "")
        family = status_family(status) if status else "done"
        if family in {"attention", "stopped", "failed", "unknown"} and status not in {"killed", "cancelled"}:
            text = Text()
            text.append_text(glyph_text(status))
            text.append(" " + state_label(status, self.chinese))
            self.notice.update(text)
            self.notice.display = True
        else:
            self.notice.display = False

    def chat_width(self, width: int) -> int:
        """The conversation column's content width for a terminal width, before layout runs."""
        if self.open_review is not None:
            width = 0 if width < 100 else width - int(width * 0.45)
        elif self.sidebar.display:
            width -= Sidebar.WIDTH
        return max(0, width - 4)

    def update_footer(self, width: int | None = None) -> None:
        """Left: what is running, or the project. Right: usage and the key to everything."""
        width = self.chat_width(self.size.width if width is None else width)
        working = bool(self.state.get("busy"))
        self.activity.display = working
        self.trust_button.display = not working
        if working:
            elapsed = int(time.monotonic() - (self.busy_since or time.monotonic()))
            text = Text(SPINNER[self.frame % len(SPINNER)] + " ", style="bold")
            text.append(self.t("Working", "运行中"))
            text.append(f"  {elapsed // 60}m {elapsed % 60:02d}s" if elapsed >= 60 else f"  {elapsed}s", style="dim")
            if self.interrupt_armed():
                text.append("  " + self.t("esc again to interrupt", "再按 esc 中断"), style="bold yellow")
            else:
                text.append("  " + self.t("esc interrupt", "esc 中断"), style="dim")
            self.activity.update(text)
        elif self.state:
            # Trust comes first so a long project path cannot push it out of view.
            trusted = self.state.get("trusted")
            label = Text()
            if not trusted:
                label.append("○ " + self.t("Untrusted project", "项目未获信任") + "  ")
            label.append(display_path(self.state["project"], limit=max(12, width // 3)))
            self.trust_button.label = label
            self.trust_button.set_class(not trusted, "-untrusted")
        # Right side, by priority: the palette key, usage, then the leader key; whatever fits.
        if self.chat.has_class("home"):
            width = min(width, 75)
        shown = self.activity.content if working else self.trust_button.label
        room = width - cell_len(getattr(shown, "plain", str(shown))) - 4
        usage = self.state.get("usage") or {}
        candidates = [(1, "ctrl+p " + self.t("commands", "命令"))]
        if usage.get("tokens") and not self.sidebar.display:
            candidates.append((0, compact_number(int(usage["tokens"])) + (" token" if self.chinese else " tokens")))
        candidates.append((2, "ctrl+x " + self.t("more", "更多")))
        pieces = []
        for position, text in candidates:
            if cell_len(text) + 3 <= room:
                pieces.append((position, text))
                room -= cell_len(text) + 3
        self.hint.update(Text("   ".join(text for _, text in sorted(pieces))))

    def tick(self) -> None:
        if self.state.get("busy"):
            self.frame += 1
            self.update_footer()

    def set_composer_height(self, height: int) -> None:
        self.composer.styles.max_height = max(6, height // 3)

    def apply_layout(self, width: int) -> None:
        if not self.default_screen_ready:
            return
        review_only = self.open_review is not None and width < 100
        self.screen_stack[0].set_class(review_only, "review-only")
        home = self.chat.has_class("home")
        show = (self.sidebar_enabled and width >= _SIDEBAR_MIN_WIDTH and self.open_review is None
                and not home and bool(self.state))
        if show:
            self.sidebar.update_state(self.state, self.session_title(), self.model_text(), self.version)
        if self.sidebar.display != show:
            self.sidebar.display = show
            self.update_footer(width)

    def set_review_layout(self, width: int) -> None:
        self.apply_layout(width)

    def on_resize(self, event: events.Resize) -> None:
        if self.default_screen_ready:
            self.set_composer_height(event.size.height)
            self.apply_layout(event.size.width)
            self.update_footer(event.size.width)

    def update_jump(self, _value: float | None = None) -> None:
        view = self.log_view
        self.jump_row.display = not self.chat.has_class("home") and (
            self.state.get("has_newer", False) or (view.max_scroll_y > 0 and not view.is_vertical_scroll_end)
        )

    def code_background(self) -> str | None:
        return self.get_css_variables().get("surface")

    def recolor(self, _theme: Any = None) -> None:
        for message in self.entries.query(AgentMessage):
            message.recolor(self.code_background())

    # -- Transcript ---------------------------------------------------------------------------

    async def update_log(self, rows: list[dict[str, Any]], requests: list[dict[str, Any]], changed: bool) -> None:
        self.layout_revision += 1
        previous_y = self.log_view.scroll_y
        follow = changed or self.log_view.is_vertical_scroll_end
        # The compositor's screen coordinates may still describe the frame before
        # the reader scrolled. Row positions within the transcript are independent of that frame.
        anchor = None
        if not follow:
            top = previous_y - self.entries.virtual_region.y
            for widget in self.row_widgets:
                region = widget.virtual_region_with_margin
                if region.y <= top < region.bottom:
                    anchor = (widget, widget.virtual_region.y)
                    break
        if changed or requests != self.last_requests:
            await self.update_approvals(requests, changed)
        if changed or rows != self.last_rows:
            await self.update_rows(rows, changed)
        self.last_rows, self.last_requests = rows, requests
        self.call_after_refresh(self.finish_scroll, self.layout_revision, previous_y, follow, anchor)

    async def update_approvals(self, requests: list[dict[str, Any]], changed_session: bool) -> None:
        wanted = {request["id"]: request for request in requests}
        retained = {}
        for widget in list(self.approvals.query(Approval)):
            key = widget.request["id"]
            if not changed_session and wanted.get(key) == widget.request:
                retained[key] = widget
            else:
                if self.focused is not None and widget in self.focused.ancestors_with_self:
                    self.composer.focus()
                await widget.remove()
        ordered = [retained.get(key) or Approval(request, self.t) for key, request in wanted.items()]
        new = [widget for widget in ordered if not widget.is_mounted]
        if new:
            await self.approvals.mount(*new)
        for index, widget in enumerate(ordered):
            self.approvals.move_child(widget, before=index)
        self.decision_dock.display = bool(requests)

    @staticmethod
    def row_keys(rows: list[dict[str, Any]]) -> Iterator[tuple[str, str, str | None]]:
        seen = set()
        for row in rows:
            turn = row.get("turn_id") if row["kind"] == "user" else None
            yield row["kind"], row["id"], turn if turn not in seen else None
            seen.add(turn)

    async def update_rows(self, rows: list[dict[str, Any]], changed_session: bool) -> None:
        available = defaultdict(deque)
        if not changed_session:
            for key, row, widget in zip(self.row_keys(self.last_rows), self.last_rows, self.row_widgets):
                available[key].append((row, widget))
        ordered = []
        for key, item in zip(self.row_keys(rows), rows):
            previous, widget = available[key].popleft() if available[key] else (None, None)
            if widget is None or previous != item:
                if isinstance(widget, Activity):
                    widget.update_steps(item["steps"], self.chinese)
                elif isinstance(widget, CommandBlock):
                    widget.update_item(item)
                elif isinstance(widget, TurnFooter):
                    widget.set_state(item["text"], self.chinese)
                else:
                    widget = self.row(item, key[2])
            ordered.append(widget)
        retained = set(ordered)
        obsolete = [widget for widget in self.row_widgets if widget not in retained]
        if obsolete:
            await self.entries.remove_children(obsolete)
        new = [widget for widget in ordered if not widget.is_mounted]
        if new:
            await self.entries.mount(*new)
        for index, widget in enumerate(ordered):
            if self.entries.children[index] is not widget:
                self.entries.move_child(widget, before=index)
        self.row_widgets = ordered

    def finish_scroll(self, revision: int, previous_y: float, follow: bool,
                      anchor: tuple[Widget, int] | None) -> None:
        # Respect scrolling performed by the reader while Textual measured the new rows.
        if revision != self.layout_revision or self.log_view.scroll_y != min(previous_y, self.log_view.max_scroll_y):
            return
        if follow:
            self.log_view.scroll_end(animate=False, immediate=True)
        elif anchor and anchor[0].is_mounted:
            self.log_view.scroll_relative(y=anchor[0].virtual_region.y - anchor[1], animate=False, immediate=True)
        self.update_jump()

    def row(self, item: dict[str, Any], turn_id: str | None = None) -> Widget:
        kind = item["kind"]
        if kind == "activity":
            return Activity(item["steps"], self.chinese)
        if kind == "user":
            button = TurnDiff(turn_id, self.t("Turn diff", "本轮改动")) if turn_id else None
            return UserMessage(item["text"], button)
        if kind == "assistant":
            return AgentMessage(item["text"], self.code_background())
        if kind == "command":
            return CommandBlock(item, self.chinese)
        if kind == "status":
            return TurnFooter(item["text"], self.chinese)
        labels = {"error": self.t("Error", "错误")}
        heading = labels.get(kind, terminal_text(kind, multiline=False))
        return Vertical(Static(heading, classes="role", markup=False),
                        Static(terminal_text(item["text"]), markup=False), classes="entry")

    def show_problem(self, exc: Exception) -> None:
        if isinstance(exc, HumanApprovalRequired):
            self.notify(self.t("Review the approval above the composer.", "请查看输入框上方的审批卡。"))
            self.poll()
        else:
            self.notify(problem_text(exc), severity="error", markup=False)

    # -- Sending ------------------------------------------------------------------------------

    @on(Composer.Send)
    async def send(self) -> None:
        draft = self.composer.text
        text = draft.strip()
        if not text or self._operation_blocked():
            return
        if not self.state:
            # A paste and Enter can arrive while the first project snapshot
            # is loading. Keep the submission bound to the original draft.
            await self.refresh_view()
            if not self.state or self.composer.text != draft or self._operation_blocked():
                return
        if (text.startswith("/") and not text.startswith("//")
                and (text == "/restart" or text.split(maxsplit=1)[0] != "/restart")):
            self.command(text)
        else:
            session_id = self.state["session_id"]
            self.ensure_trust(lambda: self.send_draft(session_id, draft))

    @on(Composer.Changed)
    def composer_changed(self) -> None:
        self.quit_armed_at = None
        if self.state:
            self.update_status()

    def ensure_trust(self, callback: Callable[[], Any]) -> None:
        if self.state.get("trusted"):
            callback()
        else:
            self.permissions(callback)

    def send_draft(self, session: str, original: str) -> None:
        if self.state["session_id"] != session or self.composer.text != original or self._operation_blocked():
            return
        self.operation_pending = True
        text = original.strip()
        intent = self.send_intents.get(session)
        if intent is None or intent[0] != text:
            intent = self.send_intents[session] = (text, str(uuid4()))
        self.deliver(session, original, intent[1])

    @work
    async def deliver(self, session: str, original: str, request_id: str) -> None:
        try:
            await self.call(self.controller.submit, original.strip(), request_id=request_id)
            self.prompt.remember(session, original)
            if session == self.state["session_id"] and self.composer.text == original:
                self.composer.clear()
            self.send_intents.pop(session, None)
            if session == self.state["session_id"] and self.state.get("has_newer"):
                await self.call(self.controller.page_history, "latest")
            await self.refresh_view()
            self.call_after_refresh(self.log_view.scroll_end, animate=False, immediate=True)
        except SubmissionNotStarted as exc:
            self.send_intents.pop(session, None)
            self.show_problem(exc.reason)
        except Exception as exc:
            self.show_problem(exc)
        finally:
            self.operation_pending = False

    # -- Dialogs ------------------------------------------------------------------------------

    def permissions(self, after_trust: Callable[[], Any] | None = None) -> None:
        if not self.state:
            return
        trusted = self.state["trusted"]
        scope = terminal_text(self.state["project"], multiline=False)
        detail = self.t(
            "Project files: read and write. Local Git: read and diff. Deletion and commands use separate policies.",
            "项目文件可读写，本地 Git 可读取和查看差异。删除与命令分别由运行时策略控制。",
        )
        action = self.t("Revoke project trust", "撤销项目信任") if trusted else self.t("Trust this project", "信任此项目")
        choices = [Choice("cancel", self.t("Go back", "返回")), Choice("change", action)]
        def selected(key: str | None) -> None:
            if key == "change":
                if trusted:
                    self.action_close_diff()
                    self.revoke_trust()
                else:
                    self.mutate(self.controller.set_trust, True, after=after_trust)
        self.pick(self.t("Project permissions", "项目权限"), choices, selected, detail=scope + "\n" + detail)

    def pick(self, title: str, choices: list[Choice], callback: Callable[[str | None], Any], **kwargs: Any) -> None:
        self.prompt.dismiss_choices()
        kwargs.setdefault("keys", self.t("↑↓ select   enter confirm   esc close", "↑↓ 选择   Enter 确认   Esc 关闭"))
        kwargs.setdefault("empty", self.t("No results found", "没有匹配项"))
        self.push_screen(Picker(title, choices, placeholder=self.t("Search…", "搜索…"), **kwargs), callback)

    def revoke_trust(self) -> None:
        if self._revocation is not None:
            return
        self.notify(self.t("Revoking project trust…", "正在撤销项目信任…"))
        self._revocation = self.backend_pool.submit(self.controller.set_trust, False)
        self.observe_revocation(self._revocation)

    @work
    async def observe_revocation(self, pending: Future[None]) -> None:
        try:
            await asyncio.shield(asyncio.wrap_future(pending))
            await self.refresh_view()
        except Exception as exc:
            self.show_problem(exc)
        finally:
            if pending.done():
                self._revocation = None

    def _operation_blocked(self) -> bool:
        if self.operation_pending or self._revocation is not None:
            self.notify(self.t("Another action is in progress. Try again when it finishes.", "操作进行中，请在结束后重试。"))
            return True
        return False

    @work
    async def mutate(self, method: Callable[..., Any], *args: Any, after: Callable[[], Any] | None = None) -> None:
        if self._operation_blocked():
            return
        self.operation_pending = True
        try:
            await self.call(method, *args)
            await self.refresh_view()
        except Exception as exc:
            self.show_problem(exc)
            return
        finally:
            self.operation_pending = False
        if after is not None:
            after()

    @on(Approval.Decision)
    def decide(self, event: Approval.Decision) -> None:
        self.mutate(self.controller.respond, event.request_id, event.choice, event.answer)

    def action_commands(self) -> None:
        if len(self.screen_stack) > 1 or not self.state:
            return
        self.pick(self.t("Commands", "命令"), palette_choices(self.t),
                  lambda cmd: self.command(cmd) if cmd else None)

    def action_sessions(self) -> None:
        if len(self.screen_stack) > 1 or not self.state:
            return
        current = self.state["session_id"]

        async def load() -> list[Choice]:
            sessions = await self.call(self.controller.session_choices)
            choices = []
            for s in sessions:
                group, age = _relative_time(s.get("created_at", ""), self.chinese)
                choices.append(Choice(s["id"], s["title"], age, group, s["id"] == current))
            return choices

        self.pick(self.t("Sessions", "会话"), [],
                  lambda key: self.mutate(self.controller.select_session, key) if key else None, load=load)

    @on(Button.Pressed, "#open-models")
    def models(self) -> None:
        choices = []
        for model in self.state["models"]:
            label = model.get("label") or model["id"]
            if env := model.get("missing_env"):
                label += "  ·  " + self.t("Missing ", "缺少 ") + env
            choices.append(Choice(model["id"], label, current=model["id"] == self.state.get("model")))
        self.pick(self.t("Model", "模型"), choices,
                  lambda key: self.mutate(self.controller.select_model, key) if key else None)

    def themes(self) -> None:
        original = self.theme
        choices = [Choice(name, name, current=name == original) for name in sorted(self.available_themes)]

        def preview(name: str) -> None:
            if name in self.available_themes:
                self.theme = name

        def chosen(name: str | None) -> None:
            if not name:
                self.theme = original
                return
            self.theme = name
            self.applied_theme = name
            if hasattr(self.controller, "set_theme"):
                self.mutate(self.controller.set_theme, name)

        self.pick(self.t("Theme", "主题"), choices, chosen, on_highlight=preview)

    def action_help(self) -> None:
        if len(self.screen_stack) > 1:
            return
        t = self.t
        leader = [(f"ctrl+x {key}", t(COMMANDS[name].english, COMMANDS[name].chinese)) for key, name in LEADER_KEYS]
        sections = [
            (t("Anywhere", "全局"), [
                ("ctrl+p", t("Command palette", "命令面板")), ("ctrl+o", t("Switch session", "切换会话")),
                ("ctrl+x", t("Leader key: press a letter next", "前导键：随后按一个字母")),
                ("f1", t("This reference", "本帮助")), ("ctrl+q, ctrl+c ×2", t("Quit", "退出")),
            ]),
            (t("Composer", "输入框"), [
                ("enter", t("Send, or steer the running turn", "发送，或补充正在运行的一轮")),
                ("ctrl+j, shift+enter", t("New line", "换行")),
                ("↑ ↓", t("Recall sent inputs from the first or last line", "在首行或末行浏览已发送输入")),
                ("/  @  !", t("Commands, file ranges, a shell command", "命令、文件片段、终端命令")),
                ("ctrl+c", t("Clear the input", "清空输入")),
            ]),
            (t("Transcript", "对话"), [
                ("pageup pagedown", t("Scroll half a page", "滚动半页")),
                ("ctrl+home ctrl+end", t("First or latest", "跳到开头或最新")),
                ("esc esc", t("Interrupt the running turn", "中断正在运行的一轮")),
                ("tab", t("Move to approvals, steps and commands", "在审批卡、步骤和命令间移动")),
                ("enter", t("Expand the focused step or command", "展开聚焦的步骤或命令")),
            ]),
            (t("Review", "审阅"), [
                ("↑ ↓, enter", t("Choose a file, read its patch", "选择文件，阅读补丁")),
                ("shift+tab, esc", t("Back to the list, close", "返回列表，关闭")),
            ]),
            (t("Leader", "前导键"), leader),
        ]
        self.push_screen(HelpScreen(t("Keyboard shortcuts", "快捷键"), sections,
                                    t("↑↓ scroll   PgUp/PgDn page   Esc close", "↑↓ 滚动   PgUp/PgDn 翻页   Esc 关闭")))

    def action_leader(self) -> None:
        if len(self.screen_stack) > 1 or not self.state:
            return
        if self.focused is self.composer and not self.composer.selection.is_empty:
            # With text selected, ctrl+x keeps its editing meaning.
            self.composer.action_cut()
            return
        self.prompt.dismiss_choices()
        keys = [(key, name, self.t(COMMANDS[name].english, COMMANDS[name].chinese)) for key, name in LEADER_KEYS]
        self.push_screen(LeaderScreen("ctrl+x", keys), lambda name: self.command(name) if name else None)

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action in {"scroll_transcript", "transcript_edge", "leader"}:
            if len(self.screen_stack) > 1 or not self.default_screen_ready:
                return False
            if action != "leader" and (self.open_review is not None and (
                    self.screen.has_class("review-only") or self.review in getattr(self.focused, "ancestors_with_self", []))):
                return False
        return True

    def action_scroll_transcript(self, direction: int) -> None:
        self.log_view.scroll_relative(y=direction * max(1, self.log_view.size.height // 2), animate=False)

    def action_transcript_edge(self, edge: str) -> None:
        if edge == "home":
            if self.state.get("has_older"):
                self.move_to_page("first")
            else:
                self.log_view.scroll_home(animate=False)
        elif self.state.get("has_newer"):
            self.move_to_page("latest")
        else:
            self.log_view.scroll_end(animate=False)

    def move_to_page(self, direction: str) -> None:
        scroll = self.log_view.scroll_end if direction in {"older", "latest"} else self.log_view.scroll_home
        self.mutate(self.controller.page_history, direction,
                    after=lambda: self.call_after_refresh(scroll, animate=False, immediate=True))

    def interrupt_armed(self) -> bool:
        return (self.interrupt_armed_at is not None
                and time.monotonic() - self.interrupt_armed_at < _INTERRUPT_WINDOW_S)

    def action_escape(self) -> None:
        if self.open_review is not None:
            self.action_close_diff()
        elif self.state.get("busy") and (turn_id := self.state.get("active_turn_id")):
            if self.interrupt_armed():
                self.interrupt_armed_at = None
                self.stop_turn(turn_id)
            else:
                self.interrupt_armed_at = time.monotonic()
            self.update_footer()
        elif self.focused is not self.composer:
            self.composer.focus()

    def action_help_quit(self) -> None:
        if not self.default_screen_ready or self.composer.text:
            return
        now = time.monotonic()
        if self.quit_armed_at is not None and now - self.quit_armed_at < _QUIT_WINDOW_S:
            self.exit()
            return
        self.quit_armed_at = now
        self.notify(self.t("Press ctrl+c again to quit", "再按一次 ctrl+c 退出"), timeout=_QUIT_WINDOW_S)

    def command(self, text: str) -> None:
        parts = text.split(maxsplit=1)
        name = parts[0]
        if name == "/restart":
            self.prompt.prepare_restart()
            return
        if name not in COMMANDS and name != "/":
            self.notify(self.t("Unknown command. Use // for a literal slash or Ctrl+P for commands.",
                               "未知命令。以 // 开头可发送字面斜杠，按 Ctrl+P 查看命令。"))
            return
        if self.composer.text.strip() == text:
            self.composer.clear()
        if name == "/new":
            self.mutate(self.controller.new_session)
        elif name == "/sessions":
            self.action_sessions()
        elif name == "/models":
            self.models()
        elif name == "/diff":
            self.ensure_trust(lambda: self.choose_diff(parts[1] if len(parts) > 1 else ""))
        elif name == "/permissions":
            self.permissions()
        elif name == "/stop":
            if turn_id := self.state.get("active_turn_id"):
                self.stop_turn(turn_id)
        elif name == "/retry":
            self.mutate(self.controller.retry)
        elif name == "/themes":
            self.themes()
        elif name == "/sidebar":
            self.sidebar_enabled = not self.sidebar_enabled
            self.apply_layout(self.size.width)
            if self.size.width < _SIDEBAR_MIN_WIDTH:
                self.notify(self.t("The sidebar needs a terminal wider than 120 columns.",
                                   "终端宽度超过 120 列时才显示侧栏。"))
        elif name == "/help":
            self.action_help()
        elif name == "/quit":
            self.exit()
        else:
            self.action_commands()

    @work
    async def stop_turn(self, turn_id: str) -> None:
        try:
            await self.call(self.controller.stop, turn_id)
            await self.refresh_view()
        except Exception as exc:
            self.show_problem(exc)

    # -- Review -------------------------------------------------------------------------------

    def choose_diff(self, key: str = "") -> None:
        choices = [Choice("workspace", self.t("Current workspace", "当前工作区"))]
        choices.extend(Choice(t["id"], state_label(t["title"], self.chinese)) for t in self.state["turns"])
        if key and key not in {c.key for c in choices}:
            self.notify(self.t("Unknown turn", "轮次不存在"))
        elif key or len(choices) == 1:
            self.load_diff(key or "workspace")
        else:
            self.pick(self.t("Review changes", "审阅改动"), choices, lambda k: self.load_diff(k) if k else None)

    def load_diff(self, key: str) -> None:
        self.review_epoch += 1
        self.read_diff(key, self.review_epoch)

    @work
    async def read_diff(self, key: str, serial: int) -> None:
        is_worktree = key == "workspace"
        scope, turn = ("workspace", None) if is_worktree else ("turn", key)
        try:
            data = await self.call(self.controller.diff, scope, turn)
        except Exception as exc:
            if serial == self.review_epoch:
                self.action_close_diff()
                self.show_problem(exc)
            return
        if serial != self.review_epoch or not self.state["trusted"]:
            return
        scope_key = (scope, turn)
        self.review.show_document(ReviewDocument.parse(data, is_worktree), workspace=is_worktree,
                                  keep_selection=self.open_review == scope_key)
        self.open_review = scope_key
        self.review.display = True
        self.prompt.dismiss_choices()
        self.apply_layout(self.size.width)
        self.review.choices.focus()

    def action_close_diff(self) -> None:
        self.review_epoch += 1
        was_open = self.open_review is not None
        self.open_review = None
        if self.default_screen_ready:
            self.review.display = False
            self.review.clear_document()
            self.apply_layout(self.size.width)
            if was_open and len(self.screen_stack) == 1:
                self.composer.focus()

    # -- Mouse --------------------------------------------------------------------------------

    @on(Button.Pressed, "#older")
    @on(Button.Pressed, "#newer")
    def change_page(self, event: Button.Pressed) -> None:
        direction = event.button.id
        if direction in {"older", "newer"}:
            self.move_to_page(direction)

    @on(Button.Pressed, ".turn-diff")
    def click_turn(self, event: Button.Pressed) -> None:
        assert isinstance(event.button, TurnDiff)
        self.load_diff(event.button.turn_id)

    @on(Sidebar.OpenTurn)
    def sidebar_turn(self, event: Sidebar.OpenTurn) -> None:
        self.ensure_trust(lambda: self.load_diff(event.turn_id))

    @on(Button.Pressed, "#jump-latest")
    def jump_latest(self) -> None:
        self.action_transcript_edge("end")

    @on(Button.Pressed, "#permissions")
    def click_permissions(self) -> None:
        self.permissions()

    @on(Button.Pressed, "#refresh-review")
    def refresh_workspace_diff(self) -> None:
        if self.open_review == ("workspace", None):
            self.load_diff("workspace")

    @on(Button.Pressed, "#review-close")
    def close_review(self) -> None:
        self.action_close_diff()


def _version() -> str:
    from agent_libos import __version__

    return __version__

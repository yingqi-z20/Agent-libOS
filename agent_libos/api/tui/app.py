"""Keyboard-first, project-scoped terminal workbench."""
from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import locale
from pathlib import Path
from typing import Any, TYPE_CHECKING
from uuid import uuid4

from rich.text import Text
from textual import events, on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import Button, Collapsible, Input, Static

from agent_libos.models.exceptions import HumanApprovalRequired

from .errors import SubmissionNotStarted
from .presentation import terminal_text
from .ui_dialogs import Choice, Picker
from .ui_markdown import assistant_markdown
from .ui_prompt import COMMANDS, Composer, PromptBox
from .ui_review import DiffReview, ReviewDocument
from .ui_labels import problem_text, state_label

if TYPE_CHECKING:
    from .controller import Workbench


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


class Activity(Collapsible):
    """Keep the same fold and keyboard focus as model/tool activity arrives."""

    def __init__(self, steps: list[dict[str, Any]], chinese: bool) -> None:
        self.detail = Static("", markup=False)
        self.results: dict[str, str] = {}
        self.steps = steps
        self.chinese = chinese
        super().__init__(self.detail, classes="activity")
        self.update_steps(steps, chinese)

    def update_steps(self, steps: list[dict[str, Any]], chinese: bool) -> None:
        self.steps = steps
        self.chinese = chinese
        count = len(steps)
        summary = f"{count} 个步骤" if chinese else f"{count} {'step' if count == 1 else 'steps'}"
        labels = [f"{state_label(step.get('title') or 'Tool', chinese)}  ·  {state_label(step['text'], chinese)}"
                  for step in steps]
        self.title = Text(f"{summary}   {labels[-1]}")
        self.detail.update("\n".join(label + ("\n" + self.results[step["id"]] if step["id"] in self.results else "")
                                     for label, step in zip(labels, steps)))
        if self.is_mounted and not self.collapsed:
            self.run_worker(self.load_details(), group="details", exclusive=True)

    async def load_details(self) -> None:
        for step in self.steps:
            if step.get("has_detail") and step["id"] not in self.results:
                try:
                    value = await self.app.call(self.app.controller.tool_detail, step["id"])
                except Exception:
                    # Project trust or the underlying result may have changed since the snapshot.
                    value = "Tool result unavailable"
                if self.collapsed or not self.is_mounted:
                    return
                status, separator, body = value.partition("\n")
                self.results[step["id"]] = state_label(status, self.chinese) + separator + terminal_text(body)
        labels = []
        for step in self.steps:
            labels.append(f"{state_label(step.get('title') or 'Tool', self.chinese)}  ·  {state_label(step['text'], self.chinese)}")
            if step["id"] in self.results:
                labels.append(self.results[step["id"]])
        self.detail.update("\n".join(labels))

    async def on_collapsible_expanded(self, event: Collapsible.Expanded) -> None:
        if event.collapsible is self:
            await self.load_details()

    def on_collapsible_collapsed(self, event: Collapsible.Collapsed) -> None:
        if event.collapsible is self:
            self.results.clear()
            self.detail.update("")


class TurnDiff(Button):
    def __init__(self, turn_id: str, label: str) -> None:
        super().__init__(label, compact=True, classes="turn-diff")
        self.turn_id = turn_id


class Approval(Vertical):
    """A decision always carries the exact projected request the user saw."""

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
        yield Static(self.translate("Your decision", "等待你的决定"), classes="role")
        yield Static(terminal_text(self.request["prompt"]), markup=False)
        if self.request.get("detail"):
            yield Static(terminal_text(self.request["detail"]), markup=False)
        if self.request.get("allow_answer"):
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


class WorkbenchApp(App[None]):
    TITLE = "Agent libOS"
    ENABLE_COMMAND_PALETTE = False
    BINDINGS = [
        Binding("ctrl+p", "commands", "Commands", priority=True),
        Binding("ctrl+o", "sessions", "Sessions", priority=True),
        Binding("ctrl+q", "quit", "Quit", priority=True),
        Binding("escape", "close_diff", "Close review", show=False),
    ]
    CSS = """
    Screen { background: $background; }
    #bar { height: 3; padding: 0 1; align-vertical: middle; background: $surface; }
    #entries, #approvals { height: auto; }
    #brand { width: auto; color: $accent; text-style: bold; padding-right: 2; }
    #project { width: 1fr; color: $text-muted; height: 1; }
    #bar Button, .actions Button { width: auto; min-width: 6; margin: 0 1 0 0; }
    #main { height: 1fr; }
    #chat { width: 1fr; }
    #history-nav { height: 1; padding: 0 2; }
    #history-nav Button { width: auto; min-width: 9; margin-right: 1; }
    #timeline { height: 1fr; padding: 0 2; }
    #input-stack { height: auto; }
    #welcome { display: none; height: 2; padding: 0 2; text-style: bold; }
    #chat.home { align: center middle; }
    #chat.home #timeline { display: none; }
    #chat.home #welcome { display: block; }
    #chat.home #input-stack { max-width: 80; }
    #decision-dock { height: auto; max-height: 32vh; padding: 0 1; }
    #status-bar { height: auto; padding-right: 1; align-vertical: middle; }
    #status { max-height: 2; width: 1fr; }
    #open-models { width: auto; min-width: 8; }
    .review-only #chat, .review-only #bar { display: none; }
    .review-only #review { width: 1fr; border: none; }
    .activity { margin: 0; padding: 0 1; border: none; height: auto; }
    .activity CollapsibleTitle { color: $text-muted; padding: 0; }
    .entry, .approval { height: auto; margin: 1 0 0 0; padding: 0 1; }
    .turn-heading { height: 1; }
    .turn-heading .role { width: 1fr; }
    .turn-diff { width: auto; min-width: 7; }
    .role { color: $accent; text-style: bold; }
    .approval { border: round $warning; }
    .actions { height: auto; min-height: 1; }
    #composer { height: 5; margin: 0 1; border: tall $panel; padding: 0 1; }
    #composer:focus { border: tall $accent; }
    #status, #hint { height: auto; padding: 0 2; color: $text-muted; }
    #hint { max-height: 2; }
    """
    def __init__(self, controller: Workbench, language: str | None = None) -> None:
        super().__init__()
        self.controller = controller
        self.chinese = (language or locale.getlocale()[0] or "en").lower().startswith("zh")
        self.backend_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="libos-tui")
        self.state: dict[str, Any] = {}
        self.send_intent: tuple[str, str, str] | None = None
        self.view_lock = asyncio.Lock()
        self.layout_revision = 0
        self.last_rows: list[dict[str, Any]] = []
        self.last_requests: list[dict[str, Any]] = []
        self.row_widgets: list[Vertical | Collapsible] = []
        self.operation_pending = False
        self.poll_error = ""
        self.review_epoch = 0
        self.open_review: tuple[str, str | None] | None = None
        self.default_screen_ready = False

    def t(self, english: str, chinese: str) -> str:
        return chinese if self.chinese else english

    def compose(self) -> ComposeResult:
        with Horizontal(id="bar"):
            yield Static("Agent libOS", id="brand")
            self.project_label = Static("", id="project", markup=False)
            yield self.project_label
            self.trust_button = Button(self.t("Permissions", "权限"), id="permissions", compact=True)
            yield self.trust_button
            yield Button(self.t("Sessions", "会话"), id="sessions", compact=True)
            yield Button(self.t("Diff", "改动"), id="diff", compact=True)
        with Horizontal(id="main"):
            with Vertical(id="chat"):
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
                with Vertical(id="input-stack"):
                    yield Static(self.t("What would you like to change?", "你想改点什么？"), id="welcome")
                    self.decision_dock = VerticalScroll(id="decision-dock")
                    with self.decision_dock:
                        self.approvals = Vertical(id="approvals")
                        yield self.approvals
                    with Horizontal(id="status-bar"):
                        self.status_line = Static("", id="status", markup=False)
                        yield self.status_line
                        self.model_button = Button("/models", id="open-models", compact=True)
                        yield self.model_button
                    self.prompt = PromptBox(self.t, self.controller.config.gui.tui_input_history_limit,
                                            self.search_files, self.command, self.show_problem)
                    self.composer = self.prompt.editor
                    yield self.prompt
                    yield Static(self.t(
                        "Enter send  Ctrl+J newline  Ctrl+P commands  Ctrl+O sessions  Ctrl+Q quit",
                        "Enter 发送  Ctrl+J 换行  Ctrl+P 命令  Ctrl+O 会话  Ctrl+Q 退出",
                    ), id="hint")
            self.review = DiffReview(self.t)
            yield self.review

    async def search_files(self, query: str) -> list[str]:
        return await self.call(self.controller.files, query)

    def on_mount(self) -> None:
        self.history_nav.display = False
        self.decision_dock.display = False
        self.model_button.display = False
        self.query_one("#chat").add_class("home")
        self.review.display = False
        self.composer.focus()
        self.default_screen_ready = True
        self.poll()
        self.set_interval(self.controller.config.gui.tui_poll_interval_s, self.poll)

    def on_unmount(self) -> None:
        self.send_intent = None
        self.backend_pool.shutdown(wait=True, cancel_futures=True)

    async def call(self, method: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return await asyncio.get_running_loop().run_in_executor(
            self.backend_pool, partial(method, *args, **kwargs)
        )

    def poll(self) -> None:
        if not self.view_lock.locked():
            self.run_worker(self.refresh_view(), name="snapshot")

    async def refresh_view(self) -> None:
        async with self.view_lock:
            try:
                new_state = await self.call(self.controller.snapshot)
            except Exception as exc:
                self.poll_error = problem_text(exc)
                self.status_line.update(self.poll_error)
                return
            self.poll_error = ""
            old_id = self.state.get("session_id")
            changed = old_id != new_state["session_id"]
            if changed or (self.state.get("trusted") and not new_state["trusted"]):
                self.action_close_diff()
            self.prompt.bind_session(new_state["session_id"], new_state["trusted"])
            self.state = new_state
            path = Path(new_state["project"])
            self.project_label.update(terminal_text(path.name or str(path), multiline=False))
            self.project_label.tooltip = Text(terminal_text(str(path), multiline=False))
            self.trust_button.label = self.t("Access", "权限") if new_state["trusted"] else self.t("Trust project", "信任项目")
            trust = self.t("Trusted", "已信任") if new_state["trusted"] else self.t("Untrusted project", "项目未获信任")
            status = [trust, terminal_text(new_state["model"], multiline=False),
                      state_label(new_state["status"], self.chinese)]
            model = next((m for m in new_state["models"] if m["id"] == new_state["model"]), {})
            env = model.get("missing_env")
            self.model_button.display = bool(env)
            if env:
                status.append(self.t("Missing ", "缺少 ") + terminal_text(env, multiline=False))
            self.status_line.update("  ·  ".join(status))
            has_history = new_state.get("has_history", bool(new_state["items"] or new_state["turns"]))
            self.screen_stack[0].query_one("#chat").set_class(not (has_history or new_state["requests"]), "home")
            has_older, has_newer = new_state.get("has_older", False), new_state.get("has_newer", False)
            self.history_nav.display = has_older or has_newer
            self.older.disabled, self.newer.disabled = not has_older, not has_newer
            rows = conversation_rows(new_state["items"])
            requests = new_state["requests"]
            if changed or rows != self.last_rows or requests != self.last_requests:
                await self.update_log(rows, requests, changed)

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
        self.decision_dock.display = bool(requests)
        wanted = {request["id"]: request for request in requests}
        retained = {}
        for widget in list(self.approvals.query(Approval)):
            key = widget.request["id"]
            if not changed_session and wanted.get(key) == widget.request:
                retained[key] = widget
            else:
                await widget.remove()
        ordered = [retained.get(key) or Approval(request, self.t) for key, request in wanted.items()]
        new = [widget for widget in ordered if not widget.is_mounted]
        if new:
            await self.approvals.mount(*new)
        for index, widget in enumerate(ordered):
            self.approvals.move_child(widget, before=index)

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
                else:
                    replacement = self.row(item, key[2])
                    if isinstance(widget, Collapsible) and isinstance(replacement, Collapsible):
                        replacement.collapsed = widget.collapsed
                    widget = replacement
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
                      anchor: tuple[Vertical | Collapsible, int] | None) -> None:
        # Respect scrolling performed by the reader while Textual measured the new rows.
        if revision != self.layout_revision or self.log_view.scroll_y != min(previous_y, self.log_view.max_scroll_y):
            return
        if follow:
            self.log_view.scroll_end(animate=False, immediate=True)
        elif anchor and anchor[0].is_mounted:
            self.log_view.scroll_relative(y=anchor[0].virtual_region.y - anchor[1], animate=False, immediate=True)

    def row(self, item: dict[str, Any], turn_id: str | None = None) -> Vertical | Collapsible:
        kind = item["kind"]
        if kind == "activity":
            return Activity(item["steps"], self.chinese)
        labels = {
            "user": self.t("You", "你"), "assistant": "Agent",
            "command": self.t("Command", "命令"),
            "error": self.t("Error", "错误"), "status": self.t("Status", "状态"),
        }
        heading = labels.get(kind, terminal_text(kind, multiline=False))
        if kind == "assistant":
            content = assistant_markdown(item["text"])
        elif kind == "status":
            content = state_label(item["text"], self.chinese)
        else:
            content = terminal_text(item["text"])
        body = Static(content, markup=False)
        if kind == "command":
            if item.get("title"):
                heading += "   " + state_label(item["title"], self.chinese)
            return Collapsible(body, title=Text(heading), classes="entry")
        role = Static(heading, classes="role", markup=False)
        if turn_id:
            return Vertical(Horizontal(role, TurnDiff(turn_id, self.t("Turn diff", "本轮改动")),
                                       classes="turn-heading"), body, classes="entry")
        return Vertical(role, body, classes="entry")

    def show_problem(self, exc: Exception) -> None:
        if isinstance(exc, HumanApprovalRequired):
            self.notify(self.t("Review the approval above the composer.", "请查看输入框上方的审批卡。"))
            self.poll()
        else:
            self.notify(problem_text(exc), severity="error", markup=False)

    @on(Composer.Send)
    async def send(self) -> None:
        draft = self.composer.text
        text = draft.strip()
        if not text or self.operation_pending:
            return
        if not self.state:
            # A paste and Enter can arrive while the first project snapshot
            # is loading. Keep the submission bound to the original draft.
            await self.refresh_view()
            if not self.state or self.composer.text != draft or self.operation_pending:
                return
        if text.startswith("/") and (text == "/restart" or text.split(maxsplit=1)[0] != "/restart"):
            self.command(text)
        else:
            session_id = self.state["session_id"]
            self.ensure_trust(lambda: self.send_draft(session_id, draft))

    def ensure_trust(self, callback: Callable[[], Any]) -> None:
        if self.state.get("trusted"):
            callback()
        else:
            self.permissions(callback)

    def send_draft(self, session: str, original: str) -> None:
        if self.operation_pending or self.state["session_id"] != session or self.composer.text != original:
            return
        self.operation_pending = True
        text = original.strip()
        if not self.send_intent or self.send_intent[:2] != (session, text):
            self.send_intent = (session, text, str(uuid4()))
        self.deliver(session, original, self.send_intent[2])

    @work
    async def deliver(self, session: str, original: str, request_id: str) -> None:
        try:
            await self.call(self.controller.submit, original.strip(), request_id=request_id)
            self.prompt.remember(session, original)
            if session == self.state["session_id"] and self.composer.text == original:
                self.composer.clear()
            self.send_intent = None
            await self.refresh_view()
        except SubmissionNotStarted as exc:
            self.send_intent = None
            self.show_problem(exc.reason)
        except Exception as exc:
            self.show_problem(exc)
        finally:
            self.operation_pending = False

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
                self.mutate(self.controller.set_trust, not trusted, after=after_trust if not trusted else None)
        self.pick(self.t("Project permissions", "项目权限"), choices, selected, detail=scope + "\n" + detail)

    def pick(self, title: str, choices: list[Choice], callback: Callable[[str | None], Any], **kwargs: Any) -> None:
        self.prompt.dismiss_choices()
        self.push_screen(Picker(title, choices, placeholder=self.t("Filter…", "搜索…"),
                                **kwargs), callback)

    @work
    async def mutate(self, method: Callable[..., Any], *args: Any, after: Callable[[], Any] | None = None) -> None:
        if self.operation_pending:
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
        self.pick(self.t("Commands", "命令"), self.prompt.commands, lambda cmd: self.command(cmd) if cmd else None)

    def action_sessions(self) -> None:
        if len(self.screen_stack) > 1 or not self.state:
            return
        async def load() -> list[Choice]:
            sessions = await self.call(self.controller.session_choices)
            return [Choice(s["id"], s["title"]) for s in sessions]

        self.pick(self.t("Sessions", "会话"), [],
                  lambda key: self.mutate(self.controller.select_session, key) if key else None, load=load)

    @on(Button.Pressed, "#open-models")
    def models(self) -> None:
        choices = []
        for model in self.state["models"]:
            label = model.get("label") or model["id"]
            if env := model.get("missing_env"):
                label += "  ·  " + self.t("Missing ", "缺少 ") + env
            choices.append(Choice(model["id"], label))
        self.pick(self.t("Model", "模型"), choices,
                  lambda key: self.mutate(self.controller.select_model, key) if key else None)

    def command(self, text: str) -> None:
        parts = text.split(maxsplit=1)
        name = parts[0]
        if name == "/restart":
            self.composer.load_text("/restart ")
            self.composer.move_cursor(self.composer.document.end)
            self.composer.focus()
            return
        if name not in COMMANDS and name != "/":
            self.notify(self.t("Unknown command. Press Ctrl+P for commands.", "未知命令。按 Ctrl+P 查看命令。"))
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
            self.stop_turn()
        elif name == "/retry":
            self.mutate(self.controller.retry)
        elif name == "/quit":
            self.exit()
        else:
            self.action_commands()

    @work
    async def stop_turn(self) -> None:
        try:
            await self.call(self.controller.stop)
            await self.refresh_view()
        except Exception as exc:
            self.show_problem(exc)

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
        self.set_review_layout(self.size.width)
        self.review.choices.focus()

    def set_review_layout(self, width: int) -> None:
        self.screen_stack[0].set_class(self.open_review is not None and width < 100, "review-only")

    def on_resize(self, event: events.Resize) -> None:
        if self.default_screen_ready:
            self.set_review_layout(event.size.width)

    def action_close_diff(self) -> None:
        self.review_epoch += 1
        was_open = self.open_review is not None
        self.open_review = None
        if self.default_screen_ready:
            self.review.display = False
            self.review.clear_document()
            self.set_review_layout(self.size.width)
            if was_open and len(self.screen_stack) == 1:
                self.composer.focus()

    @on(Button.Pressed, "#older")
    @on(Button.Pressed, "#newer")
    def change_page(self, event: Button.Pressed) -> None:
        direction = event.button.id
        if direction in {"older", "newer"}:
            scroll = self.log_view.scroll_end if direction == "older" else self.log_view.scroll_home
            self.mutate(self.controller.page_history, direction,
                        after=lambda: self.call_after_refresh(scroll, animate=False, immediate=True))

    @on(Button.Pressed, ".turn-diff")
    def click_turn(self, event: Button.Pressed) -> None:
        assert isinstance(event.button, TurnDiff)
        self.load_diff(event.button.turn_id)

    @on(Button.Pressed, "#permissions")
    def click_permissions(self) -> None:
        self.permissions()

    @on(Button.Pressed, "#sessions")
    def click_sessions(self) -> None:
        self.action_sessions()

    @on(Button.Pressed, "#diff")
    def click_diff(self) -> None:
        if self.state:
            self.command("/diff")

    @on(Button.Pressed, "#refresh-review")
    def refresh_workspace_diff(self) -> None:
        if self.open_review == ("workspace", None):
            self.load_diff("workspace")

    @on(Button.Pressed, "#review-close")
    def close_review(self) -> None:
        self.action_close_diff()

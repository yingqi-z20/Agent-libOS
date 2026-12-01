"""Fixtures and keyboard helpers for Textual interaction tests."""
import asyncio
from copy import deepcopy
from typing import Any

from textual.message import Message
from textual.pilot import Pilot
from textual.widgets import Button
from textual.worker import Worker

from agent_libos.api.tui.workspace import FileChoices
from agent_libos.config import DEFAULT_CONFIG


async def press_button_and_wait(pilot: Pilot, button: Button, worker_name: str) -> None:
    """Press Enter and wait for the worker dispatched by that button."""
    app = pilot.app
    started = asyncio.get_running_loop().create_future()

    def observe(message: Message) -> None:
        if isinstance(message, Worker.StateChanged) and message.worker.name == worker_name and not started.done():
            started.set_result(message.worker)

    app.message_signal.subscribe(app, observe, immediate=True)
    try:
        app.screen.set_focus(button)
        assert app.focused is button
        await pilot.press("enter")
        worker = await asyncio.wait_for(started, timeout=30)
        await worker.wait()
    finally:
        app.message_signal.unsubscribe(app)


class WorkbenchFixture:
    config = DEFAULT_CONFIG

    def __init__(self) -> None:
        self.state: dict[str, Any] = {
            "project": "/tmp/示例", "trusted": True, "model": "local", "status": "ready",
            "session_id": "one", "sessions": [{"id": "one", "title": "First"}],
            "models": [{"id": "local", "label": "Local", "missing_env": "TEST_KEY"}],
            "items": [], "requests": [], "turns": [],
        }
        self.sent: list[tuple[str, str]] = []
        self.decisions: list[tuple[str, str, str]] = []

    def snapshot(self) -> dict[str, Any]:
        return deepcopy(self.state)

    def begin_close(self) -> None:
        pass

    def submit(self, text: str, *, request_id: str) -> None:
        self.sent.append((text, request_id))
        self.state["items"].append({"id": "u", "kind": "user", "text": text})
        self.state["items"].append({"id": "t", "kind": "tool", "title": "read_file", "text": "file read"})

    def set_trust(self, enabled: bool) -> None:
        self.state["trusted"] = enabled

    def file_choices(self, query: str) -> FileChoices:
        paths = [p for p in ["src/parser.py", "src/中文 file.py"] if query in p]
        return {"paths": paths, "truncated": False}

    def diff(self, scope: str, turn_id: str | None = None) -> str:
        return f"{scope} {turn_id}\n+new\n-old"

    def respond(self, request_id: str, choice: str, answer: str) -> None:
        self.decisions.append((request_id, choice, answer))
        self.state["requests"] = []

    def session_choices(self) -> list[dict[str, str]]:
        return self.state["sessions"]

    def select_session(self, session_id: str) -> None:
        self.state["session_id"] = session_id

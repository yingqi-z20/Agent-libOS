"""A local workbench controller for Textual interaction tests."""
from copy import deepcopy
from typing import Any

from agent_libos.config import DEFAULT_CONFIG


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

    def files(self, query: str) -> list[str]:
        return [p for p in ["src/parser.py", "src/中文 file.py"] if query in p]

    def diff(self, scope: str, turn_id: str | None = None) -> str:
        return f"{scope} {turn_id}\n+new\n-old"

    def respond(self, request_id: str, choice: str, answer: str) -> None:
        self.decisions.append((request_id, choice, answer))
        self.state["requests"] = []

    def session_choices(self) -> list[dict[str, str]]:
        return self.state["sessions"]

    def select_session(self, session_id: str) -> None:
        self.state["session_id"] = session_id

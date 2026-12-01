"""Navigate only the patch bytes released by the workbench for this review."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import re

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, OptionList, Static

from .presentation import terminal_text


_TURN_HEADER = re.compile(
    r"^\[(?:added|deleted|modified)(?:, contents (?:unavailable|truncated))?\] (.+)$"
    r"|^\[(?:binary changed|baseline unavailable|final state unavailable|recorded file operation, baseline unavailable)\] (.+)$"
)
_GIT_PAIR = re.compile(r'("(?:[^"\\]|\\.)*"|\S+) ("(?:[^"\\]|\\.)*"|\S+)$')
_GIT_ESCAPES = {ord(k): v for k, v in zip('"\\abtnvfr', b'"\\\a\b\t\n\v\f\r')}


def _git_name(value: str) -> str:
    if value.startswith('"') and value.endswith('"'):
        def unescape(match: re.Match[bytes]) -> bytes:
            escape = match[1]
            byte = int(escape, 8) if len(escape) == 3 else _GIT_ESCAPES[escape[0]]
            return bytes([byte])

        value = re.sub(rb'\\([0-3][0-7]{2}|["\\abtnvfr])', unescape,
                       value[1:-1].encode("utf-8", "backslashreplace")).decode("utf-8", "backslashreplace")
    return terminal_text(value, multiline=False)


def _git_destination(header: str) -> str:
    if pair := _GIT_PAIR.fullmatch(header):
        return _git_name(pair[2]).removeprefix("b/")
    # Git leaves spaces unquoted. Identical sides are still unambiguous.
    if same := re.fullmatch(r"a/(.+) b/\1", header):
        return terminal_text(same[1], multiline=False)
    return ""


@dataclass(frozen=True)
class PatchFile:
    group: str
    path: str
    start: int
    end: int


@dataclass(frozen=True)
class ReviewDocument:
    text: str
    files: tuple[PatchFile, ...]

    @classmethod
    def parse(cls, text: str, workspace: bool) -> ReviewDocument:
        group = "" if workspace else "Turn"
        files = []
        path = ""
        start = offset = 0
        in_git_header = False

        def finish() -> None:
            if path:
                files.append(PatchFile(group, path, start, offset))

        for line in text.split("\n"):
            if group == "Untracked":
                finish()
                start = offset
                path = "" if line in {"", "[none]", "[status truncated]", "[diff truncated]"} else terminal_text(line, multiline=False)
            elif workspace and (group, line) in {("", "Staged"), ("Staged", "Unstaged"), ("Unstaged", "Untracked")}:
                finish()
                group, path, in_git_header = line, "", False
            elif group in {"Staged", "Unstaged"}:
                if line.startswith("diff --git "):
                    finish()
                    path = _git_destination(line.removeprefix("diff --git "))
                    start, in_git_header = offset, True
                elif line.startswith("@@"):
                    in_git_header = False
                elif in_git_header and line.startswith(("rename to ", "copy to ")):
                    path = _git_name(line.split(" ", 2)[2])
                elif in_git_header and line.startswith(("--- ", "+++ ")):
                    name = _git_name(line[4:].removesuffix("\t"))
                    if name != "/dev/null":
                        path = name.removeprefix("a/") if line.startswith("--- ") else name.removeprefix("b/")
            elif group == "Turn":
                if line == "[unable to compare fully]":
                    finish()
                    group, path = "", ""
                elif match := _TURN_HEADER.fullmatch(line):
                    finish()
                    start, path = offset, terminal_text(match[1] or match[2], multiline=False)
            offset += len(line) + 1
        offset = len(text)
        finish()
        return cls(text, tuple(files))


def colored_patch(text: str) -> Text:
    """Color unified-diff lines of untrusted patch text without interpreting markup."""
    patch = Text()
    for line in terminal_text(text).splitlines(keepends=True):
        if line.startswith(("+++ ", "--- ", "diff --git ")):
            style = "bold"
        else:
            style = "cyan" if line.startswith("@@") else {"+": "green", "-": "red"}.get(line[:1], "")
        patch.append(line, style)
    return patch


class DiffReview(Vertical):
    DEFAULT_CSS = """
    DiffReview { width: 45%; border-left: solid $panel; padding: 0 1; }
    DiffReview #review-bar { height: 1; }
    DiffReview #review-label { width: 1fr; text-style: bold; }
    DiffReview Button { min-width: 3; width: auto; }
    DiffReview #review-files { height: auto; max-height: 30%; padding: 0; border: none; }
    DiffReview #review-body { height: 1fr; }
    DiffReview .review-keys { height: auto; color: $text-muted; }
    """

    def __init__(self, translate: Callable[[str, str], str]) -> None:
        super().__init__(id="review")
        self.t = translate
        self.title = Static("", id="review-label", markup=False)
        self.refresh_button = Button(self.t("Refresh", "刷新"), id="refresh-review", compact=True)
        self.choices = OptionList(id="review-files", markup=False, compact=True)
        self.patch = Static("", markup=False)
        self.body = VerticalScroll(id="review-body")
        self.document: ReviewDocument | None = None
        self.selected: PatchFile | None = None

    def compose(self) -> ComposeResult:
        with Horizontal(id="review-bar"):
            yield self.title
            yield self.refresh_button
            yield Button("×", id="review-close", compact=True)
        yield self.choices
        with self.body:
            yield self.patch
        yield Static(self.t("↑↓ files   Enter read   Esc close", "↑↓ 文件   Enter 阅读   Esc 关闭"), classes="review-keys")

    def show_document(self, document: ReviewDocument, *, workspace: bool, keep_selection: bool) -> None:
        prior = self.selected if keep_selection else None
        self.document = document
        self.title.update(self.t("Workspace changes", "工作区改动") if workspace else self.t("Turn changes", "本轮改动"))
        self.refresh_button.display = workspace
        groups = {"Staged": self.t("Staged", "已暂存"), "Unstaged": self.t("Unstaged", "未暂存"),
                  "Untracked": self.t("Untracked", "未跟踪"), "Turn": self.t("Turn", "本轮")}
        choices = [Text(self.t("Full patch", "完整补丁"))]
        choices.extend(Text(f"{groups[file.group]}  ·  {file.path}") for file in document.files)
        self.choices.set_options(choices)
        index = next((i for i, f in enumerate(document.files, 1)
                      if prior and (f.group, f.path) == (prior.group, prior.path)), 0)
        self.choices.highlighted = index
        self.show_file(index)

    def clear_document(self) -> None:
        self.selected = self.document = None
        self.choices.clear_options()
        self.patch.update("")

    def show_file(self, index: int) -> None:
        if self.document is None or not 0 <= index <= len(self.document.files):
            return
        self.selected = self.document.files[index - 1] if index else None
        text = self.document.text
        if self.selected:
            text = text[self.selected.start:self.selected.end]
        self.patch.update(colored_patch(text))
        self.body.scroll_home(animate=False)

    @on(OptionList.OptionHighlighted)
    def highlight_file(self) -> None:
        index = self.choices.highlighted
        if self.document is not None and index is not None:
            selected = self.document.files[index - 1] if index else None
            if selected != self.selected:
                self.show_file(index)

    @on(OptionList.OptionSelected)
    def read_file(self) -> None:
        self.body.focus()

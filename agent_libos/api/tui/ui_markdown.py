"""Render released assistant Markdown to inert, terminal-safe Rich text."""
from __future__ import annotations

from markdown_it import MarkdownIt
from markdown_it.token import Token
from rich.syntax import Syntax
from rich.text import Text

from .presentation import terminal_text


_MARKDOWN = MarkdownIt("commonmark", {"html": False})
_INLINE_STYLES = {"strong_open": "bold", "em_open": "italic", "link_open": "underline"}


def _inline(tokens: list[Token]) -> Text:
    text = Text()
    spans: list[tuple[str, int]] = []
    links: list[str] = []
    for token in tokens:
        kind = token.type
        if kind in _INLINE_STYLES:
            spans.append((_INLINE_STYLES[kind], len(text)))
            if kind == "link_open":
                links.append(terminal_text(token.attrGet("href") or "", multiline=False))
        elif kind in {"strong_close", "em_close", "link_close"}:
            style, start = spans.pop()
            text.stylize(style, start)
            if kind == "link_close":
                url = links.pop()
                if url and text.plain[start:] != url:
                    text.append(f" ({url})")
        elif kind == "image":
            text.append(_inline(token.children or []))
            text.append(" (" + terminal_text(token.attrGet("src") or "", multiline=False) + ")")
        elif kind in {"softbreak", "hardbreak"}:
            text.append("\n")
        else:
            text.append(terminal_text(token.content), style="bold cyan" if kind == "code_inline" else "")
    return text


def _code_block(code: str, language: str, background: str | None) -> Text:
    """Highlight a fence without changing its contents or physical line widths."""
    if language:
        # Keep literal tabs through tokenization. The final widget expands
        # them at layout time while copying retains the underlying code.
        body = Syntax(code, language, theme="ansi_dark", word_wrap=True, tab_size=0).highlight(code)
    else:
        body = Text(code)
    if background and background != "transparent":
        body.stylize(f"on {background}")
    return body


def _quote(output: Text, start: int) -> None:
    """Prefix every line of a finished blockquote with a muted bar, keeping its trailing breaks."""
    if start == len(output):
        output.append("▎", style="dim")
        output.append("\n\n")
        return
    segment = output[start:]
    trailing = len(segment.plain) - len(segment.plain.rstrip("\n"))
    output.right_crop(len(output) - start)
    for index, line in enumerate(segment[:len(segment) - trailing].split("\n", allow_blank=True)):
        if index:
            output.append("\n")
        output.append("▎ ", style="dim")
        line.stylize("italic")
        output.append_text(line)
    output.append("\n" * trailing)


def _fence(output: Text, token: Token, background: str | None) -> None:
    code = terminal_text(token.content)
    language = token.info.split(maxsplit=1)[0] if token.info.strip() else ""
    if language:
        output.append(terminal_text(language, multiline=False) + "\n", style="dim")
    output.append_text(_code_block(code, language, background))
    output.append("\n")


def assistant_markdown(source: str, *, code_background: str | None = None) -> Text:
    blocks = _MARKDOWN.parse(terminal_text(source))
    output = Text()
    lists: list[int | None] = []
    quotes: list[int] = []
    for token in blocks:
        kind = token.type
        if kind in {"ordered_list_open", "bullet_list_open"}:
            lists.append(int(token.attrs.get("start", 1)) if kind == "ordered_list_open" else None)
        elif kind in {"ordered_list_close", "bullet_list_close"}:
            lists.pop()
        elif kind == "list_item_open":
            number = lists[-1]
            output.append("  " * (len(lists) - 1) + ("• " if number is None else f"{number}. "))
            if number is not None:
                lists[-1] = number + 1
        elif kind == "inline":
            content = _inline(token.children or [])
            output.append_text(content)
        elif kind == "heading_open":
            heading_start = len(output)
        elif kind == "heading_close":
            output.stylize("bold cyan", heading_start)
            output.append("\n\n")
        elif kind == "paragraph_close":
            output.append("\n" if lists else "\n\n")
        elif kind == "blockquote_open":
            quotes.append(len(output))
        elif kind == "blockquote_close":
            _quote(output, quotes.pop())
        elif kind in {"fence", "code_block"}:
            _fence(output, token, code_background)
        elif kind == "hr":
            output.append("───\n")
    output.rstrip_end(len(output.plain.rstrip("\n")))
    return output

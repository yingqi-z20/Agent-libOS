"""Encode untrusted terminal content while preserving intentional layout."""

import unicodedata
from typing import Any

_TERMINAL_NAMED_CONTROL_ESCAPES = {
    "\a": r"\a",
    "\b": r"\b",
    "\t": r"\t",
    "\n": r"\n",
    "\v": r"\v",
    "\f": r"\f",
    "\r": r"\r",
}
_TERMINAL_NONPRINTING_CATEGORIES = frozenset(
    {"Cc", "Cf", "Cs", "Zl", "Zp"}
)


def terminal_safe_text(value: Any, *, multiline: bool = False) -> str:
    """Encode one untrusted terminal field without altering Host layout.

    Callers apply this helper only to dynamic fragments.  Newlines inserted by
    the Host's presentation templates therefore remain real layout, while C0,
    DEL/C1, Unicode line separators, every Unicode format control, and lone
    surrogate code points from a request become visible ASCII escape
    sequences.  Escaping ESC and the C1 CSI/OSC bytes prevents ANSI/ECMA-48
    control sequence injection; encoding all ``Cf`` characters covers bidi
    controls and visually hidden format characters; encoding ``Cs`` prevents
    an invalid UTF-8 surrogate from crashing the provider boundary.
    """

    raw = value if isinstance(value, str) else str(value)
    encoded: list[str] = []
    for character in raw:
        if multiline and character == "\n":
            encoded.append(character)
            continue
        named = _TERMINAL_NAMED_CONTROL_ESCAPES.get(character)
        if named is not None:
            encoded.append(named)
            continue
        codepoint = ord(character)
        category = unicodedata.category(character)
        if category == "Cc" and codepoint <= 0xFF:
            encoded.append(f"\\x{codepoint:02x}")
        elif category in _TERMINAL_NONPRINTING_CATEGORIES and codepoint <= 0xFFFF:
            encoded.append(f"\\u{codepoint:04x}")
        elif category in _TERMINAL_NONPRINTING_CATEGORIES:
            encoded.append(f"\\U{codepoint:08x}")
        else:
            encoded.append(character)
    return "".join(encoded)

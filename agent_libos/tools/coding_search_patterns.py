"""Compile workspace search patterns within a page's resource limits."""

from __future__ import annotations

from io import StringIO
import re
import time
from typing import Iterator

import regex
from pathspec import GitIgnoreSpec
from pathspec.pattern import RegexMatchResult
from pathspec.patterns.gitignore.spec import GitIgnoreSpecPattern
from pydantic_core import SchemaValidator, core_schema

from agent_libos.config.defaults import ToolDefaults


def grep_expression(pattern: str, *, literal: bool, case_sensitive: bool) -> SchemaValidator:
    """Use Pydantic's size-limited, non-backtracking Rust regex engine."""
    expression = re.escape(pattern) if literal else pattern
    if not case_sensitive:
        expression = f"(?i:{expression})"
    return SchemaValidator(core_schema.str_schema(pattern=expression, regex_engine="rust-regex", strict=True))


class _TimedIgnorePattern(GitIgnoreSpecPattern):
    """Keep pathspec's Git grammar and match priority, including its directory capture."""

    def __init__(self, line: str, deadline: float) -> None:
        expression, include = self.pattern_to_regex(line)
        compiled = regex.compile(expression, regex.VERSION0, cache_pattern=False) if expression else None
        super().__init__(compiled, include)
        self.deadline = deadline

    def match_file(self, file: str) -> RegexMatchResult | None:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        match = self.regex.search(file, timeout=remaining, concurrent=True)
        return RegexMatchResult(match) if match is not None else None


class IgnoreRuleLimit(ValueError):
    pass


class IgnorePageExhausted(IgnoreRuleLimit):
    pass


class IgnoreRuleBudget:
    def __init__(self, limits: ToolDefaults) -> None:
        self.limits = limits
        self.chars_left = limits.coding_ignore_max_chars
        self.rules_left = limits.coding_ignore_max_rules

    def compile(self, text: str, deadline: float) -> GitIgnoreSpec:
        def lines() -> Iterator[str]:
            chars = rules = 0
            for raw in StringIO(text.removeprefix("\ufeff"), newline="\n"):
                if time.monotonic() >= deadline:
                    raise TimeoutError
                line = raw.removesuffix("\n").removesuffix("\r")
                if not line or line.startswith("#") or line.isspace():
                    continue
                chars += len(line)
                rules += 1
                if (len(line) > self.limits.coding_ignore_rule_max_chars or chars > self.limits.coding_ignore_max_chars
                        or rules > self.limits.coding_ignore_max_rules):
                    raise IgnoreRuleLimit("ignore rules exceed the Host pattern budget")
                if len(line) > self.chars_left or self.rules_left <= 0:
                    raise IgnorePageExhausted("ignore rules exceed this page's remaining pattern budget")
                self.chars_left -= len(line)
                self.rules_left -= 1
                yield line

        # The simple backend calls match_file on our timed patterns. Optional
        # native pathspec backends compile their own matcher outside this budget.
        return GitIgnoreSpec.from_lines(
            lines(), pattern_factory=lambda line: _TimedIgnorePattern(line, deadline), backend="simple"
        )

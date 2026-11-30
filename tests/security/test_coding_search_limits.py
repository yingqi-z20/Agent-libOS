from dataclasses import replace
from types import SimpleNamespace
import time

import pytest
from pydantic_core import SchemaError

from agent_libos import Runtime
from agent_libos.config import DEFAULT_CONFIG
from agent_libos.models import EventType
from agent_libos.substrate import LocalResourceProviderSubstrate
from agent_libos.tools import coding_search_patterns
from agent_libos.tools.builtin.coding import GlobArgs, GrepArgs
from agent_libos.tools.coding_search_patterns import IgnoreRuleBudget, IgnoreRuleLimit
from agent_libos.tools.coding_workspace import SourceError, WorkspaceSearch


def test_ignore_rules_keep_bom_lf_and_git_pattern_priority():
    rules = IgnoreRuleBudget(DEFAULT_CONFIG.tools).compile(
        "\ufeff*.tmp\r\n!keep.tmp\npart\u2028two\nfolder/\n", time.monotonic() + 10
    )
    assert rules.match_file("old.tmp")
    assert not rules.match_file("keep.tmp")
    assert rules.match_file("nested/part\u2028two")
    assert not rules.match_file("nested/two")
    assert rules.match_file("folder/source.py")
    assert not rules.match_file("folder")


def test_ignore_matcher_observes_the_page_deadline(monkeypatch):
    clock = SimpleNamespace(monotonic=lambda: 1.0)
    monkeypatch.setattr(coding_search_patterns, "time", clock)
    rules = IgnoreRuleBudget(DEFAULT_CONFIG.tools).compile("*.tmp\n", deadline=2)
    assert rules.match_file("old.tmp")
    clock.monotonic = lambda: 2.0
    with pytest.raises(TimeoutError):
        rules.check_file("new.txt")


@pytest.mark.parametrize("limits, first, second", [
    ({"coding_ignore_rule_max_chars": 3}, "", "long"),
    ({"coding_ignore_max_chars": 3}, "abc", "x"),
    ({"coding_ignore_max_rules": 1}, "a", "b"),
])
def test_ignore_compilation_respects_the_page_pattern_budget(limits, first, second):
    budget = IgnoreRuleBudget(replace(DEFAULT_CONFIG.tools, **limits))
    deadline = time.monotonic() + 10
    budget.compile(first, deadline)
    with pytest.raises(IgnoreRuleLimit):
        budget.compile(second, deadline)


def test_grep_uses_the_bounded_engine_and_refuses_unsupported_syntax(tmp_path):
    (tmp_path / "sample.txt").write_text("Value: AA42\n", encoding="utf-8")
    runtime = Runtime.open(":memory:", substrate=LocalResourceProviderSubstrate(tmp_path), module_manifests=())
    try:
        pid = runtime.process.spawn(goal="Find a value")
        runtime.filesystem.grant_workspace(pid, ["read"], issued_by="host")
        with pytest.raises(SourceError, match="unsupported"):
            WorkspaceSearch(runtime, pid, ".", GrepArgs(pattern="(?=name)", literal=False), grep=True)
        assert not any(event.type == EventType.EXTERNAL_READ for event in runtime.events.list())
        args = GrepArgs(pattern=r"value: [a-z]{2}\d{2}", literal=False, case_sensitive=False)
        found = WorkspaceSearch(runtime, pid, ".", args, grep=True).run()
        assert [entry["path"] for entry in found["matches"]] == ["sample.txt"]
    finally:
        runtime.shutdown()


def test_grep_compilation_limit_has_no_unbounded_fallback(tmp_path, monkeypatch):
    def reject_compilation(schema):
        assert schema["regex_engine"] == "rust-regex"
        raise SchemaError("compiled expression exceeds the test budget")

    monkeypatch.setattr(coding_search_patterns, "SchemaValidator", reject_compilation)
    runtime = Runtime.open(":memory:", substrate=LocalResourceProviderSubstrate(tmp_path), module_manifests=())
    try:
        pid = runtime.process.spawn(goal="Find text")
        with pytest.raises(SourceError, match="oversized"):
            WorkspaceSearch(runtime, pid, ".", GrepArgs(pattern="safe", literal=False), grep=True)
        assert not any(event.type == EventType.EXTERNAL_READ for event in runtime.events.list())
    finally:
        runtime.shutdown()


def test_search_with_subtree_authority_skips_unavailable_ancestor_rules(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg/answer.py").write_text("answer", encoding="utf-8")
    (tmp_path / ".gitignore").write_text("irrelevant\n", encoding="utf-8")
    runtime = Runtime.open(":memory:", substrate=LocalResourceProviderSubstrate(tmp_path), module_manifests=())
    try:
        pid = runtime.process.spawn(goal="Read only pkg")
        runtime.filesystem.grant_directory(pid, "pkg", ["read"], issued_by="host")
        args = GrepArgs(path="pkg", pattern="answer")
        found = WorkspaceSearch(runtime, pid, ".", args, grep=True).run()
        assert [entry["path"] for entry in found["matches"]] == ["pkg/answer.py"]
        assert found["incomplete"] and any("ancestor" in reason for reason in found["reasons"])
        assert not runtime.human.pending()
        assert not any(event.payload.get("path") == ".gitignore" for event in runtime.events.list()
                       if event.type == EventType.EXTERNAL_READ)
    finally:
        runtime.shutdown()


def test_symlinked_ignore_does_not_hide_authorized_files_or_read_link_target(tmp_path):
    (tmp_path / "rules").write_text("*.py\n", encoding="utf-8")
    try:
        (tmp_path / ".gitignore").symlink_to("rules")
    except OSError:
        pytest.skip("symlink creation is unavailable")
    (tmp_path / "sample.py").write_text("value", encoding="utf-8")
    runtime = Runtime.open(":memory:", substrate=LocalResourceProviderSubstrate(tmp_path), module_manifests=())
    try:
        pid = runtime.process.spawn(goal="Find Python source")
        runtime.filesystem.grant_workspace(pid, ["read"], issued_by="host")
        found = WorkspaceSearch(runtime, pid, ".", GlobArgs(pattern="*.py"), grep=False).run()
        assert found["matches"] == [{"path": "sample.py"}]
        assert not any(event.payload.get("path") == "rules" for event in runtime.events.list()
                       if event.type == EventType.EXTERNAL_READ)
    finally:
        runtime.shutdown()

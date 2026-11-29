from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from agent_libos import Runtime
from agent_libos.models import EventType, ObjectMetadata, ObjectType, ResourceBudget
from agent_libos.models.exceptions import CapabilityDenied, ValidationError
from agent_libos.skills import get_builtin_skill_catalog
from agent_libos.substrate import LocalResourceProviderSubstrate
from agent_libos.tools.builtin.coding import GlobArgs, GrepArgs
from agent_libos.tools.coding_workspace import SourceError, WorkspaceSearch, edit_source, read_source


@pytest.fixture
def work(tmp_path: Path):
    root = tmp_path / "src"
    root.mkdir()
    runtime = Runtime.open(":memory:", substrate=LocalResourceProviderSubstrate(root), module_manifests=())
    try:
        pid = runtime.process.spawn(image="coding-agent:v0", goal="Repair source")
        cap = runtime.filesystem.grant_workspace(pid, ["read", "write"], issued_by="host")
        yield root, runtime, pid, cap
    finally:
        runtime.shutdown()


def test_nested_ignores_paging_and_non_git_workspace(work):
    root, runtime, pid, _ = work
    (root / ".gitignore").write_text("*.tmp\ncache/\n", encoding="utf-8")
    sub = root / "pkg"
    sub.mkdir()
    (sub / ".gitignore").write_text("!keep.tmp\nprivate.py\n", encoding="utf-8")
    (sub / "cache").mkdir()
    (sub / "cache/ignored.py").write_text("needle")
    for name in ("keep.tmp", "other.tmp", "private.py", "visible.py"):
        (sub / name).write_text("needle\nsecond needle\n", encoding="utf-8")
    files = WorkspaceSearch(runtime, pid, ".", GlobArgs(path="pkg", pattern="**/*.tmp"), grep=False).run()
    assert files["matches"] == [{"path": "pkg/keep.tmp"}]
    args = GrepArgs(pattern="n.edle", literal=False, path="pkg", limit=1, include="*.py")
    lines = []
    while True:
        result = WorkspaceSearch(runtime, pid, ".", args, grep=True).run()
        lines.extend((match["path"], match["line"]) for match in result["matches"])
        if not result["cursor"]:
            assert not result["incomplete"]
            break
        args = GrepArgs(**{**args.model_dump(), "cursor": result["cursor"]})
    assert lines == [("pkg/visible.py", 1), ("pkg/visible.py", 2)]
    nested = WorkspaceSearch(runtime, pid, "pkg", GrepArgs(pattern="needle", include="*.py"), grep=True).run()
    path = nested["matches"][0]["path"]
    assert path == "visible.py"
    assert read_source(runtime.filesystem, pid, path, "pkg", 100).text.startswith("needle")
    no_hit = WorkspaceSearch(runtime, pid, ".", GrepArgs(path="pkg", pattern="absent"), grep=True).run()
    assert no_hit == {"matches": [], "cursor": None, "incomplete": False, "reasons": []}


def test_file_globs_match_the_filename_instead_of_propagating_directory_matches(work):
    root, runtime, pid, _ = work
    directory = root / "pkg" / "data.py"
    directory.mkdir(parents=True)
    for name in ("README.md", "module.py"):
        (directory / name).write_text("needle", encoding="utf-8")
    (root / "pkg" / "!top.py").write_text("needle", encoding="utf-8")

    def found(args, *, grep=False):
        result = WorkspaceSearch(runtime, pid, "pkg", args, grep=grep).run()
        assert not result["incomplete"]
        return [match["path"] for match in result["matches"]]

    expected = ["!top.py", "data.py/module.py"]
    assert found(GlobArgs(pattern="**/*.py")) == expected
    assert found(GrepArgs(pattern="needle", include="*.py"), grep=True) == expected
    assert found(GlobArgs(pattern="!top.py")) == ["!top.py"]
    assert found(GlobArgs(pattern="data.py/**")) == ["data.py/README.md", "data.py/module.py"]


def test_automatic_guidance_respects_remaining_read_budget(work):
    root, runtime, _, _ = work
    pid = runtime.process.spawn(image="coding-agent:v0", goal="Read guidance",
                                resource_budget=ResourceBudget(max_external_read_bytes=64))
    runtime.filesystem.grant_workspace(pid, ["read"], issued_by="host")
    assert not runtime.coding_guidance.root(pid)  # AGENTS.md is absent.
    assert runtime.process.get(pid).resource_usage.external_read_bytes == 0

    (root / "pkg").mkdir()
    content = "Use project tests."
    (root / "pkg/AGENTS.md").write_text(content, encoding="utf-8")
    earlier_read = b"x" * (64 - len(content))
    (root / "earlier.txt").write_bytes(earlier_read)
    runtime.filesystem.read_bytes(pid, "earlier.txt", max_bytes=len(earlier_read))
    assert runtime.coding_guidance.target(pid, "pkg/test.py", cwd=".")
    assert runtime.process.get(pid).resource_usage.external_read_bytes == 64
    assert not runtime.coding_guidance.target(pid, "another/test.py", cwd=".")
    assert not runtime.store.list_audit(actor=pid, action="resource.preflight_denied")


def test_automatic_guidance_preserves_the_requested_finite_read(work):
    root, runtime, pid, grant = work
    runtime.capability.revoke(grant.cap_id, require_authority=False)
    lease = runtime.capability.set_permission_policy(
        pid, runtime.filesystem.workspace_resource(), ["read"], "allow_once", issued_by="host")
    (root / "AGENTS.md").write_text("Use the project tests.", encoding="utf-8")
    (root / "task.txt").write_text("actual task", encoding="utf-8")
    assert not runtime.coding_guidance.root(pid)
    assert runtime.capability.inspect(lease.cap_id)["uses_remaining"] == 1
    assert not runtime.store.list_audit(actor=pid, action="primitive.filesystem.read_bytes")
    assert not any(event.type == EventType.EXTERNAL_READ for event in runtime.events.list())

    assert runtime.filesystem.read_bytes(pid, "task.txt").content == b"actual task"
    assert runtime.capability.inspect(lease.cap_id)["uses_remaining"] == 0
    assert runtime.store.list_audit(actor=pid, action="primitive.filesystem.read_bytes")
    assert any(event.type == EventType.EXTERNAL_READ for event in runtime.events.list())


def test_edit_version_checks_and_preserves_other_bytes(work, monkeypatch):
    root, runtime, pid, _ = work
    target = root / "源.py"
    source = "\ufeff# 中文\r\nvalue=1\r\n# dirty".encode()
    target.write_bytes(source)
    saved = read_source(runtime.filesystem, pid, target.name, ".", runtime.config.tools.filesystem_read_hard_limit_bytes)
    rows, next_line = saved.window(1, 2)
    assert rows[1] == "value=1\r\n" and next_line == 3
    edited = edit_source(runtime, pid, ".", target.name, saved.sha256, "value=1", "value=2")
    assert target.read_bytes() == source.replace(b"value=1", b"value=2")
    assert "-value=1" in edited["diff"] and "+value=2" in edited["diff"]
    with pytest.raises(SourceError, match="version changed"):
        edit_source(runtime, pid, ".", target.name, saved.sha256, "value=2", "value=3")
    with pytest.raises(SourceError, match="exactly once"):
        edit_source(runtime, pid, ".", target.name, edited["content_sha256"], "#", "##")
    provider = runtime.filesystem.provider
    write = provider.write_text_compare_and_swap
    def racing_write(*args, **kwargs):
        target.write_text("External editor", encoding="utf-8")
        return write(*args, **kwargs)
    monkeypatch.setattr(provider, "write_text_compare_and_swap", racing_write)
    with pytest.raises((ValidationError, CapabilityDenied)):
        edit_source(runtime, pid, ".", target.name, edited["content_sha256"], "value=2", "value=5")
    assert target.read_text() == "External editor"


def test_search_and_edit_check_revoked_and_outside_authority(work):
    root, runtime, pid, cap = work
    (root / "a").write_text("match\nmatch")
    (root.parent / "outside").write_text("PRIVATE OUTSIDE")
    args = GrepArgs(pattern="match", limit=1)
    page = WorkspaceSearch(runtime, pid, ".", args, grep=True).run()
    assert page["matches"][0]["line"] == 1
    with pytest.raises((ValidationError, CapabilityDenied)):
        read_source(runtime.filesystem, pid, "../outside", ".", 1000)
    with pytest.raises((ValidationError, CapabilityDenied)):
        read_source(runtime.filesystem, pid, ".git/config", ".", 1000)
    runtime.capability.revoke(cap.cap_id, require_authority=False)
    args = GrepArgs(pattern="match", limit=1, cursor=page["cursor"])
    result = WorkspaceSearch(runtime, pid, ".", args, grep=True).run()
    assert result["matches"] == [] and result["incomplete"]
    with pytest.raises(CapabilityDenied):
        edit_source(runtime, pid, ".", "a", hashlib.sha256(b"match\nmatch").hexdigest(), "match\n", "")
    assert (root / "a").read_text() == "match\nmatch"


def test_search_retains_source_labels_and_explains_partial_results(work):
    root, runtime, pid, _ = work
    (root / "secret.py").write_bytes(b"unique-sensitive-text")
    (root / "binary.py").write_bytes(b"header\x00binary")
    (root / "large.py").write_bytes(b"x" * (runtime.config.tools.filesystem_read_hard_limit_bytes + 1))
    source = runtime.memory.create_object(pid, ObjectType.EVIDENCE, {},
                                          metadata=ObjectMetadata(sensitivity="secret"))
    runtime.data_flow.bind_written_file_digest(
        pid=pid, normalized_path="secret.py", content_sha256=hashlib.sha256(b"unique-sensitive-text").hexdigest(),
        context=runtime.data_flow.context_from_source_oids(pid, [source.oid]),
    )
    skill = get_builtin_skill_catalog().get("agent-libos-coding-workspace")
    assert runtime.tools.call(pid, "activate_skill", {"skill_id": skill.skill_id, "expected_package_sha256": skill.package_sha256}).ok
    observed = runtime.tools.call(pid, "grep_files", {"pattern": "unique", "include": "*.py"})
    assert observed.ok, observed.error
    obj = runtime.memory.get_object(pid, observed.result_handle)
    assert obj.metadata.sensitivity == "secret"
    value = obj.payload["result"]
    assert value["incomplete"] and value["matches"][0]["path"] == "secret.py"
    assert set(value["reasons"]) == {"binary files skipped", "file exceeds the Host read limit"}


@pytest.mark.timeout(5)
def test_regex_search_stops_at_its_deadline(work):
    import time

    root, runtime, pid, _ = work
    (root / "long.txt").write_text("a" * 30000 + "!")
    args = GrepArgs(pattern=r"^(a+)+$", literal=False, include="*.txt")
    search = WorkspaceSearch(runtime, pid, ".", args, grep=True)
    search.deadline = time.monotonic() + 0.2
    result = search.run()
    assert result["matches"] == [] and result["incomplete"]
    assert "search deadline reached" in result["reasons"]


def test_partial_directory_listing_still_applies_its_ignore_file(work, monkeypatch):
    from dataclasses import replace

    root, runtime, pid, _ = work
    (root / ".gitignore").write_text("hidden.py\n")
    (root / "hidden.py").write_text("hidden")
    (root / "shown.py").write_text("shown")
    read_directory = runtime.filesystem.read_directory

    def partial_listing(*args, **kwargs):
        listing = read_directory(*args, **kwargs)
        return replace(listing, entries=[entry for entry in listing.entries if entry.name != ".gitignore"],
                       truncated=True)

    monkeypatch.setattr(runtime.filesystem, "read_directory", partial_listing)
    result = WorkspaceSearch(runtime, pid, ".", GlobArgs(pattern="*.py"), grep=False).run()
    assert result["matches"] == [{"path": "shown.py"}]
    assert result["incomplete"] and "directory scan limit" in result["reasons"]

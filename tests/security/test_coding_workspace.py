from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from agent_libos import Runtime
from agent_libos.models import EventType, ObjectMetadata, ObjectType, ResourceBudget, SinkTrustRule
from agent_libos.models.exceptions import CapabilityDenied, ValidationError
from agent_libos.skills import get_builtin_skill_catalog
from agent_libos.substrate import LocalResourceProviderSubstrate
from agent_libos.tools.base import ToolContext
from agent_libos.tools.builtin.coding import GlobArgs, GrepArgs, ReadFileLinesTool, ReadLinesArgs
from agent_libos.tools.coding_workspace import SourceError, WorkspaceSearch, edit_source, read_source


@pytest.fixture
def work(tmp_path: Path):
    root = tmp_path / "src"
    root.mkdir()
    runtime = Runtime.open(":memory:", substrate=LocalResourceProviderSubstrate(root), module_manifests=())
    try:
        pid = runtime.process.spawn(image=runtime.config.runtime.coding_image_id, goal="Repair source")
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
    assert found(GlobArgs(pattern="./**/*.py")) == expected
    assert found(GrepArgs(pattern="needle", include="./*.py"), grep=True) == ["!top.py"]


def test_explicitly_ignored_root_and_malformed_sibling_report_partial_coverage(work):
    root, runtime, pid, _ = work
    (root / ".gitignore").write_text("generated/\n")
    (root / "generated").mkdir()
    (root / "vendor").mkdir()
    (root / "vendor/.gitignore").write_text("[z-a]\n")
    (root / "app.py").write_text("needle")
    excluded = WorkspaceSearch(runtime, pid, ".", GlobArgs(pattern="*", path="generated"), grep=False).run()
    assert excluded == {"matches": [], "incomplete": True, "cursor": None, "reasons": ["search root is ignored"]}
    result = WorkspaceSearch(runtime, pid, ".", GrepArgs(pattern="needle", include="*.py"), grep=True).run()
    assert [hit["path"] for hit in result["matches"]] == ["app.py"]
    assert result["incomplete"] and result["reasons"]


def test_compound_search_skips_ask_policy_without_enqueuing_an_approval(work):
    root, runtime, pid, grant = work
    (root / "app.py").write_text("test")
    runtime.capability.revoke(grant.cap_id, require_authority=False)
    resource = runtime.filesystem.workspace_resource()
    runtime.capability.set_permission_policy(pid, resource, ["read"], "ask_each_time", issued_by="host")
    result = WorkspaceSearch(runtime, pid, ".", GlobArgs(pattern="**/*.py"), grep=False).run()
    assert result["matches"] == [] and result["incomplete"]
    assert not runtime.human.pending()
    assert not runtime.store.list_audit(actor=pid, action="primitive.filesystem.read_directory")
    assert any(row.decision["allowed"] is False for row in
               runtime.store.list_audit(actor=pid, action="capability.authorize"))
    assert not any(event.type == EventType.EXTERNAL_READ for event in runtime.events.list())


def test_compound_search_leaves_one_time_approval_for_single_path_read(work):
    root, runtime, pid, grant = work
    (root / "app.py").write_text("ok")
    runtime.capability.revoke(grant.cap_id, require_authority=False)
    lease = runtime.capability.set_permission_policy(
        pid, runtime.filesystem.workspace_resource(), ["read"], "allow_once", issued_by="host")
    result = WorkspaceSearch(runtime, pid, ".", GrepArgs(pattern="ok"), grep=True).run()
    assert result["incomplete"] and result["matches"] == []
    assert runtime.capability.inspect(lease.cap_id)["uses_remaining"] == 1
    assert not any(event.type == EventType.EXTERNAL_READ for event in runtime.events.list())
    assert runtime.filesystem.read_bytes(pid, "app.py").content == b"ok"
    assert runtime.capability.inspect(lease.cap_id)["uses_remaining"] == 0


def test_search_and_versioned_edits_fit_remaining_budget(work):
    root, runtime, _, _ = work
    path = root / "app.py"
    path.write_bytes(b"one\ntwo\n")
    pid = runtime.process.spawn(image="coding-agent:v0", goal="Read small files",
                                resource_budget=ResourceBudget(max_external_read_bytes=64 * 1024))
    runtime.filesystem.grant_workspace(pid, ["read", "write"], issued_by="host")
    result = WorkspaceSearch(runtime, pid, ".", GrepArgs(pattern="one", limit=1), grep=True).run()
    assert [hit["path"] for hit in result["matches"]] == ["app.py"]
    ctx = ToolContext(runtime=runtime, pid=pid, call_id="read", trace_id="test")
    observed = ReadFileLinesTool().run(ReadLinesArgs(path="app.py", count=1), ctx)
    assert observed["lines"][0]["text"] == "one\n"
    edit_source(runtime, pid, ".", "app.py", observed["content_sha256"], "one", "three")
    assert path.read_bytes() == b"three\ntwo\n"
    assert not runtime.store.list_audit(actor=pid, action="resource.preflight_denied")

    small = runtime.process.spawn(goal="Read one byte", resource_budget=ResourceBudget(max_external_read_bytes=1))
    runtime.filesystem.grant_workspace(small, ["read", "write"], issued_by="host")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(SourceError, match="remaining external read budget"):
        edit_source(runtime, small, ".", "app.py", digest, "three", "four")
    assert path.read_bytes() == b"three\ntwo\n"
    partial = WorkspaceSearch(runtime, small, ".", GlobArgs(pattern="*"), grep=False).run()
    assert partial["incomplete"] and "external read budget" in partial["reasons"]

    for n in range(5):
        (root / f"module-{n}.py").touch()
    limited = runtime.process.spawn(goal="Bounded listing", resource_budget=ResourceBudget(max_external_read_bytes=2048))
    runtime.filesystem.grant_workspace(limited, ["read"], issued_by="host")
    partial = WorkspaceSearch(runtime, limited, ".", GlobArgs(pattern="*.py"), grep=False).run()
    assert 0 < len(partial["matches"]) <= 3
    assert partial["incomplete"] and "external read budget" in partial["reasons"]


def test_lf_numbering_and_diff_cover_the_exact_merged_line(work):
    root, runtime, pid, _ = work
    path = root / "notes"
    before = "a\fb\r\nleft old\nright\nend\n"
    path.write_bytes(before.encode())
    source = read_source(runtime.filesystem, pid, path.name, ".", 1000)
    assert source.window(2, 1)[0] == ["left old\n"]
    result = WorkspaceSearch(runtime, pid, ".", GrepArgs(pattern="old"), grep=True).run()
    assert result["matches"][0]["line"] == 2
    edited = edit_source(runtime, pid, ".", path.name, source.sha256, " old\n", "")
    assert edited["diff"].split("@@\n")[1] == "-left old\n-right\n+leftright\n"
    with pytest.raises(SourceError, match="UTF-8"):
        edit_source(runtime, pid, ".", path.name, edited["content_sha256"], "end", chr(0xD800))
    assert path.read_bytes() == before.replace(" old\n", "").encode()


@pytest.mark.parametrize("ending", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_line_paging_preserves_preview_when_only_the_page_budget_is_short(work, ending):
    root, runtime, pid, _ = work
    path = root / "many"
    row = "x" * 398 + ending
    path.write_bytes(row.encode("ascii") * 81)
    ctx = ToolContext(runtime=runtime, pid=pid, call_id="rows", trace_id="test")
    tool = ReadFileLinesTool()
    page = tool.run(ReadLinesArgs(path=path.name, count=81), ctx)
    assert page["next_line"] == 81
    assert all(line["text"] == row and not line["truncated"] for line in page["lines"])
    final = tool.run(ReadLinesArgs(path=path.name, start_line=page["next_line"]), ctx)
    assert final["lines"] == [{"line": 81, "text": row, "truncated": False}]
    assert final["next_line"] is None


def test_automatic_guidance_respects_remaining_read_budget(work):
    root, runtime, _, _ = work
    pid = runtime.process.spawn(image=runtime.config.runtime.coding_image_id, goal="Read guidance",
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


def test_optional_guidance_rechecks_sink_and_manifest_before_read(work):
    root, runtime, pid, _ = work
    (root / "AGENTS.md").write_bytes(b"Use checks.")
    sink = f"llm:{runtime.config.llm.default_profile_id}"
    runtime.capability.grant(pid, runtime.config.data_flow.registry_resource, ["admin"], issued_by="host")

    def trust(max_sensitivity):
        runtime.register_sink_trust(
            SinkTrustRule(pattern=sink, trust_level="trusted", max_sensitivity=max_sensitivity, tenants=("demo",),
                          identity_sha256=runtime.llms.profile_identity_sha256(runtime.config.llm.default_profile_id)),
            actor=pid, replace=True,
        )

    def label(path, **metadata):
        source = runtime.memory.create_object(pid, ObjectType.EVIDENCE, {}, metadata=ObjectMetadata(**metadata))
        runtime.data_flow.bind_written_file_digest(
            pid=pid, normalized_path=path, content_sha256=hashlib.sha256(b"Use checks.").hexdigest(),
            context=runtime.data_flow.context_from_source_oids(pid, [source.oid]),
        )

    trust("normal")
    label("AGENTS.md", sensitivity="secret")
    for _ in range(2):
        assert not runtime.coding_guidance.root(pid)
    assert runtime.process.get(pid).resource_usage.external_read_bytes == 0
    assert not runtime.store.list_audit(actor=pid, action="primitive.filesystem.read_bytes")

    trust("secret")
    assert runtime.coding_guidance.root(pid)
    assert not runtime.coding_guidance.root(pid)
    (root / "pkg").mkdir()
    (root / "pkg/AGENTS.md").write_bytes(b"Use checks.")
    label("pkg/AGENTS.md", sensitivity="secret", tenant="demo")
    assert not runtime.coding_guidance.target(pid, "pkg/task.py", cwd=".")
    assert runtime.process.get(pid).resource_usage.external_read_bytes == len(b"Use checks.")


def test_guidance_skips_unaffordable_content_and_retries_with_room(work):
    root, runtime, _, _ = work
    pid = runtime.process.spawn(image=runtime.config.runtime.coding_image_id, goal="Read the guide",
                                resource_budget=ResourceBudget(max_external_read_bytes=8))
    runtime.filesystem.grant_workspace(pid, ["read"], issued_by="host")
    (root / "AGENTS.md").write_bytes(b"Use the build.")
    assert not runtime.coding_guidance.root(pid)
    assert runtime.process.get(pid).resource_usage.external_read_bytes == 0
    assert runtime.store.list_audit(actor=pid, action="primitive.filesystem.read_bytes.rejected")
    proc = runtime.process.get(pid)
    runtime.store.patch_process(pid, {"resource_budget": ResourceBudget(max_external_read_bytes=32)},
                                expected_revision=proc.revision)
    assert runtime.coding_guidance.root(pid)
    assert runtime.process.get(pid).resource_usage.external_read_bytes == len(b"Use the build.")


@pytest.mark.parametrize("replacement", ["exec", "restore"])
def test_replaced_view_reloads_scoped_guidance_once(work, replacement):
    root, runtime, pid, _ = work
    pkg = root / "pkg"
    pkg.mkdir()
    (pkg / "AGENTS.md").write_text("Check the build.")
    checkpoint = runtime.checkpoint.create(pid, "Before scoped guidance", require_capability=False)
    assert runtime.coding_guidance.target(pid, "pkg/file.py", cwd=".")
    if replacement == "exec":
        runtime.exec_process(pid, runtime.config.runtime.coding_image_id, goal="Continue",
                             preserve_memory=False, preserve_capabilities=True)
    else:
        runtime.checkpoint.restore(pid, checkpoint, require_capability=False)
    assert runtime.coding_guidance.target(pid, "pkg/file.py", cwd=".")
    assert not runtime.coding_guidance.target(pid, "pkg/file.py", cwd=".")


@pytest.mark.parametrize("tool", ["write_text_file", "write_object_to_file"])
def test_first_scoped_write_waits_for_guidance_before_writing(work, tool):
    from tests.support.fakes import RecordingActionClient

    root, runtime, pid, _ = work
    (root / "pkg").mkdir()
    (root / "pkg/AGENTS.md").write_text("Check the build.")
    args = {"path": "pkg/draft.txt", "content": "draft", "expected_content_sha256": "missing"}
    if tool == "write_object_to_file":
        (root / "source.txt").write_text("draft")
        assert runtime.tools.call(pid, "create_object_from_file", {"name": "draft", "path": "source.txt"}).ok
        args = {"name": "draft", "path": "pkg/draft.txt"}
    first = runtime.tools.call(pid, tool, args)
    assert not first.ok and "validation_error" in first.error
    roots = runtime.process.get(pid).memory_view.roots
    objects = (runtime.memory.get_object(pid, handle) for handle in roots)
    guide, = (obj for obj in objects if obj.provenance.created_from_action == "coding.project_guidance")
    assert not (root / "pkg/draft.txt").exists()
    # A reference to a version or a summary of its contents cannot acknowledge
    # a complete excerpt omitted by context selection or compaction.
    runtime.coding_guidance.record_model_delivery(pid, [guide.oid], [
        {"role": "user", "content": f'{guide.payload["sha256"]} mentions "Check the build."'},
    ])
    assert not runtime.tools.call(pid, tool, args).ok
    runtime.llm.client = model = RecordingActionClient([{"action": "discover_skills", "query": "coding"}])
    assert runtime.run_process_once(pid)["ok"]
    assert "Check the build." in model.user_prompts[0]
    second = runtime.tools.call(pid, tool, args)
    assert second.ok, second.error
    assert (root / "pkg/draft.txt").read_text() == "draft"


def test_guidance_uses_stored_spelling_when_rebuilding_view_index(work):
    root, runtime, pid, _ = work
    (root / "agents.md").write_text("Build.")
    if not (root / "AGENTS.md").is_file():
        pytest.skip("workspace has case-sensitive filenames")
    assert runtime.coding_guidance.root(pid)
    assert not runtime.coding_guidance.root(pid)
    assert runtime.process.get(pid).resource_usage.external_read_bytes == len(b"Build.")


def test_independent_processes_can_read_scoped_guidance_concurrently(work, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    root, runtime, first, _ = work
    second = runtime.process.spawn(image=runtime.config.runtime.coding_image_id, goal="Check right")
    runtime.filesystem.grant_workspace(second, ["read"], issued_by="host")
    for name in ("left", "right"):
        (root / name).mkdir()
        (root / name / "AGENTS.md").write_text("Use checks.")
    (root / "AGENTS.md").mkdir()  # A directory cannot provide guidance.
    both_reading = Barrier(2)
    read_bytes = runtime.filesystem.read_bytes

    def read_together(pid, path, **options):
        if path in {"left/AGENTS.md", "right/AGENTS.md"}:
            both_reading.wait(timeout=10)
        return read_bytes(pid, path, **options)

    monkeypatch.setattr(runtime.filesystem, "read_bytes", read_together)
    with ThreadPoolExecutor(max_workers=2) as pool:
        left = pool.submit(runtime.coding_guidance.target, first, "left/task.py", cwd=".")
        right = pool.submit(runtime.coding_guidance.target, second, "right/task.py", cwd=".")
        assert left.result() and right.result()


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


def test_regex_search_stops_at_its_deadline(work, monkeypatch):
    root, runtime, pid, _ = work
    (root / "source.txt").write_text("first line\nsecond line")
    args = GrepArgs(pattern="second.*", literal=False, include="*.txt")
    search = WorkspaceSearch(runtime, pid, ".", args, grep=True)
    read_text = search._read_search_text

    def read_at_deadline(*args):
        text = read_text(*args)
        search.deadline = 0.0
        return text

    monkeypatch.setattr(search, "_read_search_text", read_at_deadline)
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


def test_new_human_turn_refreshes_published_and_previously_missing_guidance(work):
    from tests.support.fakes import RecordingActionClient

    root, runtime, pid, _ = work
    (root / "pkg/new").mkdir(parents=True)
    guide = root / "pkg/AGENTS.md"
    guide.write_text("Use the previous check.", encoding="utf-8")
    model = RecordingActionClient([{"action": "discover_skills", "text": "coding"}] * 2)
    runtime.llm.client = model
    assert runtime.coding_guidance.target(pid, "pkg/new/unit.py", cwd=".")
    runtime.run_next_process_once()
    assert "Use the previous check." in model.user_prompts[0]

    guide.write_text("Use the current check.", encoding="utf-8")
    (root / "pkg/new/AGENTS.md").write_text("Run the nested suite.", encoding="utf-8")
    runtime.human.send_process_message(pid, "Continue the work", channel="tui")
    runtime.run_next_process_once()
    assert "Use the current check." in model.user_prompts[-1]
    assert "Run the nested suite." in model.user_prompts[-1]
    assert "Use the previous check." not in model.user_prompts[-1]
    sources = [runtime.memory.get_object(pid, handle) for handle in runtime.process.get(pid).memory_view.roots]
    assert sorted(obj.payload["path"] for obj in sources
                  if obj.provenance.created_from_action == "coding.project_guidance") == ["pkg/AGENTS.md", "pkg/new/AGENTS.md"]


def test_nonfile_guidance_is_probed_once_and_retried_after_new_input(work):
    root, runtime, pid, _ = work
    path = root / "AGENTS.md"
    path.mkdir()
    for _ in range(3):
        assert not runtime.coding_guidance.root(pid)
    rejected = runtime.store.list_audit(actor=pid, action="primitive.filesystem.read_bytes.rejected")
    assert len(rejected) == 1
    path.rmdir()
    path.write_text("Run the standard suite.", encoding="utf-8")
    runtime.human.send_process_message(pid, "Check again", human="named-cli-human", channel="cli")
    assert runtime.coding_guidance.root(pid)
    assert not runtime.coding_guidance.root(pid)


def test_optional_guidance_io_failure_preserves_the_targeted_read_and_retries_next_turn(work, monkeypatch):
    root, runtime, pid, _ = work
    (root / "pkg").mkdir()
    guide = root / "pkg/AGENTS.md"
    guide.write_text("Use the current test target.")
    (root / "pkg/input.txt").write_text("requested text")
    provider = runtime.filesystem.provider
    read = provider.read_bytes
    attempts = []

    def read_with_unavailable_guide(target, **options):
        if target.relative == "pkg/AGENTS.md":
            attempts.append(target.relative)
            raise OSError("Guide observation failed")
        return read(target, **options)

    with monkeypatch.context() as fault:
        fault.setattr(provider, "read_bytes", read_with_unavailable_guide)
        for _ in range(2):
            result = runtime.tools.call(pid, "read_text_file", {"path": "pkg/input.txt"})
            assert result.ok and result.payload["content"] == "requested text"
        assert attempts == ["pkg/AGENTS.md"]
    runtime.human.send_process_message(pid, "Continue", channel="tui")
    assert runtime.coding_guidance.root(pid)


def test_conditional_guidance_is_skipped_without_spending_release_or_read_budget(work):
    root, runtime, pid, _ = work
    text = "Run the restricted suite."
    (root / "AGENTS.md").write_text(text, encoding="utf-8")
    source = runtime.memory.create_object(pid, ObjectType.EVIDENCE, {}, metadata=ObjectMetadata(sensitivity="secret"))
    runtime.data_flow.bind_written_file_digest(
        pid=pid, normalized_path="AGENTS.md", content_sha256=hashlib.sha256(text.encode()).hexdigest(),
        context=runtime.data_flow.context_from_source_oids(pid, [source.oid]),
    )
    runtime.capability.grant(pid, runtime.config.data_flow.registry_resource, ["admin"], issued_by="host")
    profile = runtime.config.llm.default_profile_id
    runtime.register_sink_trust(SinkTrustRule(
        pattern=f"llm:{profile}", trust_level="conditional", max_sensitivity="secret",
        identity_sha256=runtime.llms.profile_identity_sha256(profile),
    ), actor=pid, replace=True)
    for _ in range(2):
        assert not runtime.coding_guidance.root(pid)
    assert not runtime.store.list_audit(actor=pid, action="primitive.filesystem.read_bytes")
    assert not runtime.store.list_human_requests(pid=pid)
    assert runtime.process.get(pid).resource_usage.external_read_bytes == 0

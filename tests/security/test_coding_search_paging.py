import hashlib
from pathlib import Path

import pytest

from agent_libos import Runtime
from agent_libos.models import DataFlowContext, ObjectMetadata, ObjectType
from agent_libos.models.exceptions import CapabilityDenied
from agent_libos.substrate import LocalResourceProviderSubstrate
from agent_libos.tools.builtin.coding import GlobArgs, GrepArgs
from agent_libos.tools.coding_workspace import WorkspaceSearch


@pytest.fixture
def workspace(tmp_path: Path):
    runtime = Runtime.open(":memory:", substrate=LocalResourceProviderSubstrate(tmp_path), module_manifests=())
    try:
        pid = runtime.process.spawn(goal="Search files")
        cap = runtime.filesystem.grant_workspace(pid, ["read"], issued_by="host")
        yield tmp_path, runtime, pid, cap
    finally:
        runtime.shutdown()


def _pages(runtime, pid, args, *, entries=2, byte_limit=None):
    seen = set()
    matches = []
    while True:
        search = WorkspaceSearch(runtime, pid, ".", args, grep=isinstance(args, GrepArgs))
        search.entries_left = entries
        if byte_limit is not None:
            search.remaining_bytes = byte_limit
        result = search.run()
        matches.extend(result["matches"])
        if not result["cursor"]:
            assert not result["incomplete"], result
            return matches
        cursor = tuple(sorted(result["cursor"].items()))
        assert cursor not in seen
        seen.add(cursor)
        assert len(seen) < 60
        args = type(args)(**{**args.model_dump(), "cursor": result["cursor"]})


def test_directory_budget_resumes_past_nonmatches_flat_and_nested(workspace):
    root, runtime, pid, _ = workspace
    (root / "empty").mkdir()
    (root / "nested/deeper").mkdir(parents=True)
    files = ["z.txt", "x.py", "v.txt", "t.py", "nested/p.py", "nested/n.txt",
             "nested/deeper/d.txt", "nested/deeper/c.py", "b.txt", "a.py"]
    for path in files:
        (root / path).write_text("visible\n")
    hits = _pages(runtime, pid, GlobArgs(pattern="*.py"), entries=2)
    assert [hit["path"] for hit in hits] == ["a.py", "nested/deeper/c.py", "nested/p.py", "t.py", "x.py"]


def test_page_cursor_rechecks_nested_ignore_and_permissions(workspace):
    root, runtime, pid, cap = workspace
    (root / "inner").mkdir()
    (root / "inner/data.txt").write_text("match\nmatch\n")
    args = GrepArgs(pattern="match", limit=1)
    page = WorkspaceSearch(runtime, pid, ".", args, grep=True).run()
    resume = GrepArgs(**{**args.model_dump(), "cursor": page["cursor"]})
    (root / ".gitignore").write_text("inner/\n")
    filtered = WorkspaceSearch(runtime, pid, ".", resume, grep=True).run()
    assert filtered["matches"] == []
    (root / ".gitignore").unlink()
    runtime.capability.revoke(cap.cap_id, require_authority=False)
    denied = WorkspaceSearch(runtime, pid, ".", resume, grep=True).run()
    assert denied["incomplete"] and denied["matches"] == []


def test_byte_budget_resumes_after_scanned_file_without_a_match(workspace):
    root, runtime, pid, _ = workspace
    for name, text in (("a", "foo"), ("b", "bar"), ("c", "yes")):
        (root / name).write_text(text)
    matches = _pages(runtime, pid, GrepArgs(pattern="yes"), entries=10, byte_limit=4)
    assert [(hit["path"], hit["line"]) for hit in matches] == [("c", 1)]


def test_file_that_cannot_fit_beside_ignore_rules_does_not_hide_later_siblings(workspace):
    root, runtime, pid, _ = workspace
    (root / ".gitignore").write_text("#ok\n")
    (root / "a.txt").write_text("abcdef")
    (root / "z.txt").write_text("yes")
    args = GrepArgs(pattern="yes", include="*.txt")
    first = WorkspaceSearch(runtime, pid, ".", args, grep=True)
    first.remaining_bytes = 8
    cursor = first.run()["cursor"]
    page = GrepArgs(**{**args.model_dump(), "cursor": cursor})
    second = WorkspaceSearch(runtime, pid, ".", page, grep=True)
    second.remaining_bytes = 8
    result = second.run()
    assert result["cursor"] is None and result["incomplete"]
    assert [hit["path"] for hit in result["matches"]] == ["z.txt"]


def test_deadline_resumes_after_an_observed_nonmatching_line(workspace):
    root, runtime, pid, _ = workspace
    (root / "source").write_text("no\nyes\n")
    args = GrepArgs(pattern="yes")
    search = WorkspaceSearch(runtime, pid, ".", args, grep=True)
    expression = search.expression

    class PausingMatcher:
        def isinstance_python(self, value):
            search.deadline = 0
            return expression.isinstance_python(value)

    search.expression = PausingMatcher()
    first = search.run()
    assert first["matches"] == [] and first["cursor"]["line"] == 1
    resumed = GrepArgs(**{**args.model_dump(), "cursor": first["cursor"]})
    assert [hit["line"] for hit in _pages(runtime, pid, resumed)] == [2]


def test_resumed_search_observes_current_labels_of_ancestor_directories(workspace):
    root, runtime, pid, _ = workspace
    (root / "outer/inner").mkdir(parents=True)
    (root / "outer/inner/source").write_text("yes\nyes\n")
    args = GrepArgs(pattern="yes", limit=1)
    first = WorkspaceSearch(runtime, pid, ".", args, grep=True).run()
    assert first["matches"][0]["line"] == 1
    source = runtime.memory.create_object(pid, ObjectType.EVIDENCE, {}, metadata=ObjectMetadata(sensitivity="secret"))
    runtime.data_flow.bind_written_file_digest(
        pid=pid, normalized_path="outer", content_sha256=hashlib.sha256(b"directory metadata").hexdigest(),
        context=runtime.data_flow.context_from_source_oids(pid, [source.oid]),
    )
    page = GrepArgs(**{**args.model_dump(), "cursor": first["cursor"]})
    with runtime.data_flow.activate(DataFlowContext()):
        result = WorkspaceSearch(runtime, pid, ".", page, grep=True).run()
        assert [hit["line"] for hit in result["matches"]] == [2]
        assert runtime.data_flow.current_context().labels.sensitivity.value == "secret"


def test_ordered_directory_pages_have_the_same_authority_and_settlement_as_listings(workspace):
    root, runtime, pid, cap = workspace
    for name in ("c", "a", "b"):
        (root / name).touch()
    first = runtime.filesystem.read_directory(pid, ".", limit=1, start_name="")
    assert first.has_more_entries and [entry.name for entry in first.entries] == ["a"]
    following = runtime.filesystem.read_directory(pid, ".", limit=1, start_name="a")
    assert [entry.name for entry in following.entries] == ["b"]
    observed = runtime.store.list_audit(actor=pid, action="primitive.filesystem.read_directory")
    assert len(observed) == 2
    expired = runtime.filesystem.read_directory(pid, ".", limit=1, start_name="", deadline=0)
    assert expired.scan_timed_out and expired.truncated and expired.entries == []
    runtime.capability.revoke(cap.cap_id, require_authority=False)
    with pytest.raises(CapabilityDenied):
        runtime.filesystem.read_directory(pid, ".", limit=1, start_name="b")


def test_legacy_provider_listing_remains_authoritative_for_paged_search(workspace, monkeypatch):
    root, runtime, pid, _ = workspace
    for name in ("private.txt", "public.txt"):
        (root / name).touch()
    provider = runtime.filesystem.provider
    original = provider.list_directory

    def filtered(path, *, limit=None):
        return [entry for entry in original(path, limit=limit) if entry.name == "public.txt"]

    monkeypatch.setattr(provider, "list_directory", filtered)
    assert not runtime.filesystem.supports_directory_paging
    hits = _pages(runtime, pid, GlobArgs(pattern="*.txt"))
    assert [hit["path"] for hit in hits] == ["public.txt"]

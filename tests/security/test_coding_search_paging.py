import hashlib
from dataclasses import replace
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


@pytest.mark.parametrize("args", [GlobArgs(pattern="*.py", limit=1), GrepArgs(pattern="match", limit=1)])
def test_dense_results_do_not_read_the_rest_of_the_directory_for_each_page(workspace, monkeypatch, args):
    root, runtime, pid, _ = workspace
    for index in range(50):
        (root / f"file{index:02}.py").write_text("match\n")
    provider = runtime.filesystem.provider
    read_page = provider.list_directory_page
    observed = []

    def counted_page(*args, **kwargs):
        page = read_page(*args, **kwargs)
        observed.append(len(page))
        return page

    monkeypatch.setattr(provider, "list_directory_page", counted_page)
    for index in range(3):
        result = WorkspaceSearch(runtime, pid, ".", args, grep=isinstance(args, GrepArgs)).run()
        assert [hit["path"] for hit in result["matches"]] == [f"file{index:02}.py"]
        args = type(args)(**{**args.model_dump(), "cursor": result["cursor"]})
    # Includes the provider's lookahead and grep's inclusive line cursor.
    assert max(observed) <= 3
    assert sum(observed) <= 12


def test_sparse_match_continues_across_windows_with_the_same_ignore_rules(workspace):
    root, runtime, pid, _ = workspace
    (root / ".gitignore").write_text("ignored*.py\n")
    for index in range(20):
        (root / f"ignored{index}.py").touch()
    (root / "z.py").touch()
    result = WorkspaceSearch(runtime, pid, ".", GlobArgs(pattern="*.py", limit=2), grep=False).run()
    assert result == {"matches": [{"path": "z.py"}], "cursor": None, "incomplete": False, "reasons": []}


@pytest.mark.parametrize("args", [GlobArgs(pattern="*.py", limit=1), GrepArgs(pattern="match", limit=1)],
                         ids=["glob", "grep"])
def test_paged_search_distinguishes_absent_and_unreadable_ignore_files(workspace, args):
    root, runtime, pid, _ = workspace
    for name in ("a.py", "b.py"):
        (root / name).write_text("match\n")
    resource = runtime.filesystem.resource_for(".gitignore")
    runtime.capability.issue_trusted(pid, resource, ["read"], issued_by="host", effect="deny")

    def search(page):
        return WorkspaceSearch(runtime, pid, ".", page, grep=isinstance(page, GrepArgs)).run()

    first = search(args)
    assert [hit["path"] for hit in first["matches"]] == ["a.py"]
    resume = type(args)(**{**args.model_dump(), "cursor": first["cursor"]})
    assert [hit["path"] for hit in search(resume)["matches"]] == ["b.py"]
    (root / ".gitignore").write_text("b.py\n")
    for page in (args, resume):
        result = search(page)
        assert result["matches"] == [] and "unavailable directory or ignore rules" in result["reasons"]
    assert not runtime.store.list_audit(actor=pid, target=resource, action="primitive.filesystem.read_bytes")


def test_search_advances_past_a_window_of_only_non_utf8_names(workspace, monkeypatch):
    root, runtime, pid, _ = workspace
    for name in ("a", "b", "c.py"):
        (root / name).touch()
    provider = runtime.filesystem.provider
    read_page = provider.list_directory_page

    def with_invalid_names(path, **options):
        return [replace(entry, name=entry.name + "\udcff", path=entry.path + "\udcff")
                if entry.name in {"a", "b"} else entry for entry in read_page(path, **options)]

    monkeypatch.setattr(provider, "list_directory_page", with_invalid_names)
    result = WorkspaceSearch(runtime, pid, ".", GlobArgs(pattern="*.py", limit=1), grep=False).run()
    assert result["matches"] == [{"path": "c.py"}]
    assert "non-UTF-8 file names skipped" in result["reasons"]


def test_permission_errors_skip_unreadable_files_and_directories_but_keep_sibling_matches(workspace, monkeypatch):
    root, runtime, pid, _ = workspace
    for name in ("a.txt", "b.txt", "z.txt"):
        (root / name).write_text("match\n")
    (root / "c").mkdir()
    (root / "c/unreadable.txt").write_text("match\n")
    provider = runtime.filesystem.provider
    read_bytes = provider.read_bytes
    read_page = provider.list_directory_page

    def read_file(path, **options):
        if path.relative == "b.txt":
            raise PermissionError("file permission denied")
        return read_bytes(path, **options)

    def read_directory(path, **options):
        if path.relative == "c":
            raise PermissionError("directory permission denied")
        return read_page(path, **options)

    monkeypatch.setattr(provider, "read_bytes", read_file)
    monkeypatch.setattr(provider, "list_directory_page", read_directory)
    result = WorkspaceSearch(runtime, pid, ".", GrepArgs(pattern="match"), grep=True).run()
    assert [hit["path"] for hit in result["matches"]] == ["a.txt", "z.txt"]
    assert result["incomplete"] and result["cursor"] is None
    assert set(result["reasons"]) == {"access restricted or file disappeared", "unavailable directory or ignore rules"}


def test_resuming_an_unreadable_directory_still_searches_later_siblings(workspace, monkeypatch):
    root, runtime, pid, _ = workspace
    (root / "a").mkdir()
    (root / "a/file").write_text("match\nmatch\n")
    (root / "b").write_text("match\n")
    args = GrepArgs(pattern="match", limit=1)
    first = WorkspaceSearch(runtime, pid, ".", args, grep=True).run()
    assert first["cursor"]["path"] == "a/file"
    provider = runtime.filesystem.provider
    read_page = provider.list_directory_page

    def read_directory(path, **options):
        if path.is_root and options["start"] == "a" and options["inclusive"]:
            raise PermissionError("resumed edge unavailable")
        return read_page(path, **options)

    monkeypatch.setattr(provider, "list_directory_page", read_directory)
    resumed = GrepArgs(pattern="match", limit=2, cursor=first["cursor"])
    result = WorkspaceSearch(runtime, pid, ".", resumed, grep=True).run()
    assert [hit["path"] for hit in result["matches"]] == ["b"]
    assert result["cursor"] is None and result["incomplete"]


def test_ordered_windows_report_unrepresentable_names_even_when_subsequent_windows_finish(workspace, monkeypatch):
    root, runtime, pid, _ = workspace
    for name in ("a", "b", "c", "d.py"):
        (root / name).touch()
    provider = runtime.filesystem.provider
    read_page = provider.list_directory_page

    def read_directory(path, **options):
        entries = read_page(path, **options)
        if options["start"] == "":
            entries[0] = replace(entries[0], name="a\udcff", path="a\udcff")
        return entries

    monkeypatch.setattr(provider, "list_directory_page", read_directory)
    result = WorkspaceSearch(runtime, pid, ".", GlobArgs(pattern="*.py", limit=2), grep=False).run()
    assert [hit["path"] for hit in result["matches"]] == ["d.py"]
    assert result["cursor"] is None and result["incomplete"]
    assert "non-UTF-8 file names skipped" in result["reasons"]

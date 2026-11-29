from __future__ import annotations

import hashlib
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from agent_libos import Runtime
from agent_libos.api.tui.workspace import (
    capture_snapshot, mention_for_path, resolve_mentions, search_files, turn_diff, workspace_diff,
)
from agent_libos.models.exceptions import CapabilityDenied, GitError, ValidationError
from agent_libos.substrate import LocalResourceProviderSubstrate


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "work"
    root.mkdir()
    runtime = Runtime.open(":memory:", substrate=LocalResourceProviderSubstrate(root), module_manifests=())
    pid = runtime.process.spawn(goal="Observe project")
    runtime.filesystem.grant_workspace(pid, ["read"], issued_by="host")
    runtime.capability.issue_trusted(pid, "git:workspace", ["read", "diff"], issued_by="host")
    try:
        yield root, runtime, pid
    finally:
        runtime.shutdown()


def test_file_picker_and_range_use_workspace_primitive_and_exact_content(project):
    root, runtime, pid = project
    file = root / "a name.py"
    file.write_bytes("甲\n乙\n丙\n".encode())
    matches = search_files(runtime, pid, "name")
    assert matches.paths == ("a name.py",)
    item, = resolve_mentions(runtime, pid, "解释 " + mention_for_path(matches.paths[0]) + "#2-3")
    assert (item.path, item.start_line, item.end_line, item.content) == ("a name.py", 2, 3, "乙\n丙\n")
    assert item.sha256 == hashlib.sha256(file.read_bytes()).hexdigest()
    with pytest.raises(ValidationError):
        resolve_mentions(runtime, pid, "@../other")
    with pytest.raises(ValidationError):
        resolve_mentions(runtime, pid, '@"a name.py"#2-6')
    denied = runtime.process.spawn(goal="No access")
    with pytest.raises(CapabilityDenied):
        resolve_mentions(runtime, denied, '@"a name.py"')


@pytest.mark.skipif(not shutil.which("git"), reason="requires git")
def test_dirty_staged_untracked_and_committed_changes_are_separate(project):
    root, runtime, pid = project
    def git(*args: str):
        return subprocess.check_output(["git", "-C", str(root), *args])
    git("init", "-q")
    git("config", "user.name", "Agent libOS")
    git("config", "user.email", "example@example.test")
    git("config", "core.autocrlf", "false")
    (root / "clean").write_bytes(b"original\n")
    (root / "dirty").write_bytes(b"base\n")
    git("add", ".")
    git("commit", "-qm", "init")
    (root / "dirty").write_bytes(b"staged change\n")
    git("add", "dirty")
    (root / "dirty").write_bytes(b"unstaged change\n")
    (root / "scratch").write_bytes(b"initial scratch\n")
    workspace = workspace_diff(runtime, pid)
    assert "Staged\n" in workspace.text and "Unstaged\n" in workspace.text
    assert "+staged change" in workspace.text and "+unstaged change" in workspace.text
    assert "Untracked\nscratch" in workspace.text
    before = capture_snapshot(runtime, pid)
    (root / "clean").write_bytes(b"edited\n")
    (root / "scratch").write_bytes(b"replaced\n")
    (root / "added").write_bytes(b"new file\n")
    git("add", "clean")
    git("commit", "-qm", "code changed")
    after = capture_snapshot(runtime, pid, baseline=before)
    delta = turn_diff(before, after)
    assert "-original\n+edited" in delta.text
    assert "-initial scratch\n+replaced" in delta.text
    assert "+new file" in delta.text
    assert "dirty" not in delta.text
    assert "unstaged change" not in delta.text


def test_plain_directory_turn_diff_and_binary(project):
    root, runtime, pid = project
    (root / "binary").write_bytes(b"\x00initial")
    before = capture_snapshot(runtime, pid)
    (root / "binary").write_bytes(b"\x00changed")
    (root / "empty").touch()
    result = turn_diff(before, capture_snapshot(runtime, pid, baseline=before))
    assert "[binary changed] binary" in result.text
    assert "[added] empty" in result.text
    assert "Git unavailable" in workspace_diff(runtime, pid).text


@pytest.mark.skipif(not shutil.which("git"), reason="requires git")
def test_concurrent_edit_during_capture_marks_ambiguous_boundary(project, monkeypatch: pytest.MonkeyPatch):
    root, runtime, pid = project
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    path = root / "changed.txt"
    path.write_bytes(b"baseline\n")
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "-c", "user.name=host", "-c", "user.email=host@example.test",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "baseline"], cwd=root, check=True)
    before = capture_snapshot(runtime, pid)
    path.write_bytes(b"first observed\n")
    original = runtime.filesystem.read_bytes

    def read_then_edit(*args, **kwargs):
        res = original(*args, **kwargs)
        path.write_bytes(b"external edit during snapshot\n")
        return res

    monkeypatch.setattr(runtime.filesystem, "read_bytes", read_then_edit)
    after = capture_snapshot(runtime, pid, baseline=before)
    assert "workspace changed during snapshot" in turn_diff(before, after).text


@pytest.mark.skipif(not shutil.which("git"), reason="requires git")
def test_turn_preimages_use_bounded_git_calls_and_match_file_eol(project, monkeypatch):
    root, runtime, pid = project

    def git(*args):
        subprocess.run(["git", "-c", "user.name=Host", "-c", "user.email=host@example.test",
                        "-c", "commit.gpgsign=false", *args], cwd=root, check=True, capture_output=True)

    git("init", "-q")
    git("config", "core.autocrlf", "false")
    (root / ".gitattributes").write_text("*.txt eol=crlf\n", encoding="ascii")
    files = [root / f"path {i}.txt" for i in range(12)]
    for path in files:
        path.write_bytes(b"one\r\ntwo\r\nthree\r\n")
    raw = root / "data.raw"
    raw.write_bytes(b"keep\n")
    git("add", ".")
    git("commit", "-qm", "baseline")
    before = capture_snapshot(runtime, pid)

    invokes = []
    original = runtime.git.provider._invoke
    def observe(argv, **kwargs):
        invokes.append(tuple(argv))
        return original(argv, **kwargs)
    monkeypatch.setattr(runtime.git.provider, "_invoke", observe)

    files[0].write_bytes(b"one\r\nchanged\r\nthree\r\n")
    one = capture_snapshot(runtime, pid, baseline=before)
    first_count = len(invokes)
    assert "-two\n+changed\n" in turn_diff(before, one).text
    invokes.clear()
    for path in files:
        path.write_bytes(b"one\r\nchanged\r\nthree\r\n")
    raw.write_bytes(b"keep\r\n")
    after = capture_snapshot(runtime, pid, baseline=before)
    diff = turn_diff(before, after).text
    assert diff.count("-two\n+changed\n") == len(files)
    assert "-one" not in diff and "+three" not in diff
    assert "-keep\n+keep\r\n" in diff
    assert sum("cat-file" in argv and "--batch" in argv for argv in invokes) == 1
    assert len(invokes) == first_count

    # The other direction compares previously dirty CRLF bytes with a clean
    # final blob after committing. This commit only advances the index/HEAD.
    git("add", ".")
    git("commit", "-qm", "record the working tree")
    committed = capture_snapshot(runtime, pid, baseline=after)
    assert turn_diff(after, committed).text == "[no changes]"


@pytest.mark.skipif(not shutil.which("git"), reason="requires git")
def test_commit_batch_keeps_directory_metadata_and_aggregate_limit(project, monkeypatch):
    root, runtime, pid = project
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    folder = root / "dir"
    folder.mkdir()
    (folder / "a").write_bytes(b"12345")
    (folder / "b").write_bytes(b"abcdef")
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "-c", "user.name=Host", "-c", "user.email=host@example.test",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "baseline"], cwd=root, check=True)
    oid = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root).decode().strip()
    entries = runtime.git.read_commit_files(pid, oid, ["dir/a", "dir/b", "dir", "absent"],
                                            max_bytes=8, total_bytes=10)
    assert entries["dir"].mode == "040000" and entries["dir"].content is None
    assert entries["dir/a"].content == b"12345"
    assert entries["dir/b"].size_bytes == 6 and entries["dir/b"].content is None
    assert "absent" not in entries

    original_run = runtime.git.provider.run

    def incomplete_listing(argv, **kwargs):
        result = original_run(argv, **kwargs)
        if argv[0] == "ls-tree":
            # Simulate a provider cropping a whole row at a NUL boundary.
            first_row = result.stdout.split(b"\0", 1)[0] + b"\0"
            return replace(result, stdout=first_row)
        return result

    monkeypatch.setattr(runtime.git.provider, "run", incomplete_listing)
    with pytest.raises(GitError, match="incomplete Git snapshot listing"):
        runtime.git.read_commit_files(pid, oid, ["dir/a", "dir/b"], max_bytes=8, total_bytes=10)



@pytest.mark.skipif(not shutil.which("git"), reason="requires git")
def test_autocrlf_with_explicit_literal_exception(project):
    root, runtime, pid = project
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "core.autocrlf", "true"], cwd=root, check=True)
    (root / ".gitattributes").write_bytes(b"*.raw -text\n")
    (root / "converted").write_bytes(b"one\r\ntwo\r\n")
    (root / "literal.raw").write_bytes(b"one\r\ntwo\r\n")
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    assert runtime.git.worktree_crlf_paths(pid, ["converted", "literal.raw"]) == {"converted"}

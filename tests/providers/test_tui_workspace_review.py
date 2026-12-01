from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_libos import Runtime
from agent_libos.api.tui.history import Turn
from agent_libos.api.tui.turn_evidence import TurnEvidence
from agent_libos.api.tui.workspace import (
    capture_snapshot, mention_for_path, resolve_mentions, search_files, turn_diff, workspace_diff,
)
from agent_libos.models.exceptions import CapabilityDenied, GitError, ValidationError
from agent_libos.substrate import LocalResourceProviderSubstrate
from agent_libos.utils.ids import utc_now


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


def test_only_prose_references_attach_files_and_sentence_punctuation_is_optional(project):
    root, runtime, pid = project
    (root / "main.py").write_bytes(b"one\ntwo\n")
    (root / "bang!").write_text("exact", encoding="utf-8")
    text = (
        "Explain `@dataclass` and ``a ` @other`` or \\@literal.\n"
        "````python\n@dataclass\n```\n@still_code\n````\n"
        "~~~python\n@property\n~~~\n"
        "Look at @main.py?! @main.py: @main.py. and @main.py#2!\n"
        f"And {mention_for_path('bang!')}."
    )
    attachments = resolve_mentions(runtime, pid, text)
    assert [(item.path, item.content) for item in attachments] == [
        ("main.py", "one\ntwo\n"), ("main.py", "two\n"), ("bang!", "exact"),
    ]
    assert all(mention_for_path("name" + mark) == f'@"name{mark}"' for mark in ".?!:")
    assert resolve_mentions(runtime, pid, "```python\n@unclosed") == []


@pytest.mark.skipif(not shutil.which("git"), reason="requires git")
def test_turn_receipts_identify_ignored_file_without_reading_its_contents(project, monkeypatch):
    root, runtime, pid = project
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    (root / ".gitignore").write_text("*.local\n")
    subprocess.run(["git", "add", ".gitignore"], cwd=root, check=True)
    subprocess.run(["git", "-c", "user.name=Host", "-c", "user.email=host@example.test",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "init"], cwd=root, check=True)
    runtime.filesystem.grant_workspace(pid, ["write", "delete"], issued_by="host")
    runtime.filesystem.write_text(pid, "previous.local", "previous turn")
    turn = Turn("turn", "session", "profile", "agent", pid, "running", utc_now())
    before = capture_snapshot(runtime, pid)
    runtime.filesystem.write_text(pid, "project.local", "private file body")
    runtime.filesystem.delete_file(pid, "previous.local")
    other = runtime.process.spawn(goal="unrelated")
    runtime.filesystem.grant_workspace(other, ["write"], issued_by="host")
    runtime.filesystem.write_text(other, "other.local", "unrelated")
    cutoff = utc_now()
    runtime.filesystem.write_text(pid, "later.local", "later turn")
    monkeypatch.setattr(runtime.filesystem, "read_bytes", lambda *a, **kw: pytest.fail("ignored bytes read"))
    after = capture_snapshot(runtime, pid, baseline=before)
    patch = TurnEvidence(runtime, None).patch(turn, [pid], before, after, through=cutoff)
    assert patch.text.splitlines() == [
        "[recorded file operation, baseline unavailable] previous.local",
        "[recorded file operation, baseline unavailable] project.local",
    ]
    events = runtime.uow.evidence.list_file_mutation_events([pid], since=turn.created_at, through=cutoff, limit=1)
    event, = events
    secret = {**event.payload["data_labels"], "sensitivity": "secret"}
    labeled = replace(event, payload={**event.payload, "data_labels": secret})
    assert turn_diff(before, after, write_events=[labeled]).flow.labels.sensitivity.value == "secret"
    unlabeled = replace(event, payload={"path": "hidden.local"})
    assert turn_diff(before, after, write_events=[unlabeled]).text == "[partial file operation receipts]\n"


@pytest.mark.skipif(not shutil.which("git"), reason="requires git")
@pytest.mark.parametrize("ident", ["ident", "ident=set"])
def test_turn_compares_literal_worktree_when_committing_dirty_ident_file(project, ident):
    root, runtime, pid = project
    def git(*args):
        subprocess.run(["git", "-c", "user.name=Host", "-c", "user.email=host@example.test",
                        "-c", "commit.gpgsign=false", *args], cwd=root, check=True, capture_output=True)
    git("init", "-q")
    (root / ".gitattributes").write_text(f"*.txt {ident}\n")
    file = root / "sample.txt"
    file.write_bytes(b"$Id$\nfirst\n" if ident == "ident" else b"$Id: literal $\nfirst\n")
    git("add", ".")
    git("commit", "-qm", "initial")
    file.unlink()
    git("checkout", "--", "sample.txt")
    assert b"$Id:" in file.read_bytes()
    file.write_bytes(file.read_bytes() + b"already present\n")
    before = capture_snapshot(runtime, pid)
    git("add", "sample.txt")
    git("commit", "-qm", "existing edit")
    assert turn_diff(before, capture_snapshot(runtime, pid, baseline=before)).text == "[no changes]"
    # Real edits from this interval are visible even when the final tree is clean.
    file.write_bytes(file.read_bytes() + b"new line\n")
    git("add", "sample.txt")
    git("commit", "-qm", "new edit")
    text = turn_diff(before, capture_snapshot(runtime, pid, baseline=before)).text
    assert "+new line\n" in text and "-$Id" not in text


@pytest.mark.skipif(not shutil.which("git"), reason="requires git")
@pytest.mark.parametrize("ident", ["ident", "ident=set"])
def test_clean_ident_file_shows_ordinary_edits_in_turn_diff(project, ident):
    root, runtime, pid = project
    def git(*args):
        subprocess.run(["git", "-c", "user.name=Host", "-c", "user.email=host@example.test",
                        "-c", "commit.gpgsign=false", *args], cwd=root, check=True, capture_output=True)
    git("init", "-q")
    (root / ".gitattributes").write_text(f"*.txt {ident}\n")
    file = root / "sample.txt"
    keyword = b"$Id$" if ident == "ident" else b"$Id: literal $"
    file.write_bytes(keyword + b" header\n")
    git("add", ".")
    git("commit", "-qm", "initial")
    file.unlink()
    git("checkout", "--", "sample.txt")
    original = file.read_bytes()
    assert b"$Id:" in original
    before = capture_snapshot(runtime, pid)
    file.write_bytes(original.replace(b"header", b"edited header") + b"real change\n")
    patch = turn_diff(before, capture_snapshot(runtime, pid, baseline=before)).text
    assert "+real change\n" in patch and f"+{keyword.decode()} edited header\n" in patch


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


def test_truncated_plain_file_is_separate_from_confirmed_changes(project):
    root, runtime, pid = project
    data = b"prefix" * runtime.config.tools.filesystem_read_max_bytes
    (root / "large").write_bytes(data)
    before = capture_snapshot(runtime, pid)
    (root / "large").write_bytes(data + b"changed suffix")
    (root / "a-small").write_bytes(b"added\n")
    delta = turn_diff(before, capture_snapshot(runtime, pid, baseline=before)).text
    assert "[added] a-small" in delta
    assert delta.endswith("[unable to compare fully]\nlarge\n")


@pytest.mark.parametrize("exact_limit", [False, True], ids=["short-complete-file", "complete-at-limit"])
def test_complete_and_truncated_lengths_confirm_growth_and_shrinkage(project, exact_limit):
    root, runtime, pid = project
    limit = runtime.config.tools.filesystem_read_max_bytes
    path = root / "log"
    complete = b"x" * (limit if exact_limit else 1)
    path.write_bytes(complete)
    before = capture_snapshot(runtime, pid)
    path.write_bytes(b"x" * (limit + 1))
    larger = capture_snapshot(runtime, pid, baseline=before)
    expected = "[modified, contents truncated] log\n"
    assert turn_diff(before, larger).text == expected
    path.write_bytes(complete)
    assert turn_diff(larger, capture_snapshot(runtime, pid, baseline=larger)).text == expected


def test_shorter_capture_of_unchanged_file_keeps_length_uncertain(project, monkeypatch):
    root, runtime, pid = project
    monkeypatch.setattr(runtime, "config", replace(runtime.config, git=replace(runtime.config.git, patch_max_bytes=128)))
    (root / "log").write_bytes(b"x" * 80)
    before = capture_snapshot(runtime, pid)
    # The new file leaves 48 bytes for the same 80-byte log.
    (root / "a").write_bytes(b"\0" * 80)
    after = capture_snapshot(runtime, pid, baseline=before)
    assert turn_diff(before, after).text.endswith("[unable to compare fully]\nlog\n")


@pytest.mark.skipif(not shutil.which("git"), reason="requires git")
@pytest.mark.parametrize("tracked", [True, False], ids=["submodule", "untracked-repository"])
def test_equal_git_tokens_leave_dirty_nested_repository_uncertain(project, monkeypatch, tracked):
    root, runtime, pid = project
    nested = root / "nested"
    nested.mkdir()

    def git(cwd, *args):
        subprocess.run(["git", "-c", "user.name=Host", "-c", "user.email=host@example.test",
                        "-c", "commit.gpgsign=false", *args], cwd=cwd, check=True, capture_output=True)

    git(nested, "init", "-q")
    path = nested / "module.txt"
    path.write_bytes(b"baseline\n")
    git(nested, "add", "module.txt")
    git(nested, "commit", "-qm", "module")
    git(root, "init", "-q")
    if tracked:
        git(root, "add", "nested")
    git(root, "commit", "--allow-empty", "-qm", "baseline")
    # An unchanged regular file consumes the entire file-content budget.
    # Its bytes are still covered by the Git token.
    monkeypatch.setattr(runtime, "config", replace(runtime.config, git=replace(runtime.config.git, patch_max_bytes=128)))
    (root / "large").write_bytes(b"x" * 200)
    path.write_bytes(b"first edit\n")
    before = capture_snapshot(runtime, pid)
    path.write_bytes(b"second edit\n")
    after = capture_snapshot(runtime, pid, baseline=before)
    assert before.token is not None and before.token == after.token
    listed_path = "nested" if tracked else "nested/"
    assert turn_diff(before, after).text == f"[unable to compare fully]\n{listed_path}\n"


@pytest.mark.skipif(not shutil.which("git"), reason="requires git")
def test_commit_path_comparison_keeps_small_files_when_patch_exceeds_limit(project, monkeypatch):
    root, runtime, pid = project

    def git(*args):
        subprocess.run(["git", "-c", "user.name=Host", "-c", "user.email=host@example.test",
                        "-c", "commit.gpgsign=false", *args], cwd=root, check=True)

    git("init", "-q")
    git("commit", "-qm", "initial", "--allow-empty")
    before = capture_snapshot(runtime, pid)
    monkeypatch.setattr(runtime.git, "config", replace(
        runtime.config, git=replace(runtime.config.git, patch_hard_limit_bytes=1024, patch_max_bytes=512),
    ))
    (root / "large").write_bytes(b"many rows\n" * runtime.config.tools.filesystem_read_max_bytes)
    (root / "small").write_bytes(b"added\n")
    git("add", ".")
    git("commit", "-qm", "mixed files")
    delta = turn_diff(before, capture_snapshot(runtime, pid, baseline=before)).text
    assert "[added, contents unavailable] large" in delta
    assert "[added] small" in delta and "+added" in delta
    monkeypatch.setattr(runtime.git, "config", replace(
        runtime.git.config, git=replace(runtime.git.config.git, status_entry_limit=1, status_entry_hard_limit=1),
    ))
    with pytest.raises(GitError, match="entry hard limit"):
        runtime.git.changed_commit_paths(pid, before.head, runtime.git.status(pid).head_oid)


@pytest.mark.skipif(os.name != "posix" or not shutil.which("git"), reason="requires POSIX file modes and Git")
@pytest.mark.parametrize("tracks_mode", [True, False])
def test_untracked_file_mode_is_observed_before_and_after_commit(project, tracks_mode):
    root, runtime, pid = project

    def git(*args):
        subprocess.run(["git", "-c", "user.name=Host", "-c", "user.email=host@example.test",
                        "-c", "commit.gpgsign=false", *args], cwd=root, check=True)

    git("init", "-q")
    git("config", "core.fileMode", str(tracks_mode).lower())
    git("commit", "-qm", "initial", "--allow-empty")
    large = root / "zzz-large"
    large.write_bytes(b"x" * (runtime.config.tools.filesystem_read_max_bytes + 1))
    script = root / "script"
    script.write_bytes(b"code\n")
    script.chmod(0o644)
    before = capture_snapshot(runtime, pid)
    assert turn_diff(before, capture_snapshot(runtime, pid, baseline=before)).text == "[no changes]"
    script.chmod(0o755)
    executable = capture_snapshot(runtime, pid, baseline=before)
    assert ("mode 100644 -> 100755" in turn_diff(before, executable).text) == tracks_mode
    # Remove the unrelated incomplete snapshot before checking the
    # clean-commit boundary for the script alone.
    large.unlink()
    executable = capture_snapshot(runtime, pid)
    git("add", "script")
    git("commit", "-qm", "add executable")
    committed = capture_snapshot(runtime, pid, baseline=executable)
    assert turn_diff(executable, committed).text == "[no changes]"
    git("config", "core.fileMode", str(not tracks_mode).lower())
    assert runtime.git.worktree_tracks_file_mode(pid) is (not tracks_mode)


def test_custom_provider_without_mode_preserves_read_and_uncertainty(project, monkeypatch):
    root, runtime, pid = project
    (root / "sample").write_bytes(b"content")
    provider_state = runtime.filesystem.provider.state

    def legacy_state(path):
        current = provider_state(path)
        return SimpleNamespace(exists=current.exists, kind=current.kind,
                               modified_at=current.modified_at, size_bytes=current.size_bytes)

    monkeypatch.setattr(runtime.filesystem.provider, "state", legacy_state)
    assert runtime.filesystem.read_bytes(pid, "sample", max_bytes=32).owner_executable is None
    before = capture_snapshot(runtime, pid)
    after = capture_snapshot(runtime, pid, baseline=before)
    assert turn_diff(before, after).text == "[unable to compare fully]\nsample\n"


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


def test_attachment_uses_remaining_budget_for_a_complete_snapshot(project):
    root, runtime, _ = project
    pid = runtime.process.spawn(image=runtime.config.runtime.coding_image_id, goal="attach files",
                                resource_budget={"max_external_read_bytes": 8192})
    runtime.filesystem.grant_workspace(pid, ["read"], issued_by="host")
    (root / "small").write_bytes(b"x")
    (root / "other").write_bytes(b"y")
    (root / "AGENTS.md").write_bytes(b"z" * 8191)
    (root / "large").write_bytes(b"x" * 8192)
    first, second = resolve_mentions(runtime, pid, "@small @other")
    assert (first.content, second.content) == ("x", "y")
    with pytest.raises(ValidationError, match="remaining external read budget"):
        resolve_mentions(runtime, pid, "@large#1")


def test_unrepresentable_directory_entry_keeps_snapshot_partial(project, monkeypatch):
    from agent_libos.substrate.base import DirectoryEntrySnapshot

    root, runtime, pid = project
    (root / "ordinary").write_text("base", encoding="utf-8")
    provider = runtime.filesystem.provider
    list_directory = provider.list_directory

    def list_with_unrepresentable(target, **options):
        normal = list_directory(target, **options)
        return [*normal, DirectoryEntrySnapshot("unrepresentable\udcff", "unrepresentable\udcff", "file", 3, "")]

    monkeypatch.setattr(provider, "list_directory", list_with_unrepresentable)
    before = capture_snapshot(runtime, pid)
    assert before.partial and set(before.files) == {"ordinary"}
    (root / "ordinary").write_text("change", encoding="utf-8")
    patch = turn_diff(before, capture_snapshot(runtime, pid, baseline=before)).text
    assert "[partial workspace snapshot]" in patch and "+change" in patch


def _review_git(root, *args):
    subprocess.run(["git", "-c", "user.name=Host", "-c", "user.email=host@example.test",
                    "-c", "commit.gpgsign=false", *args], cwd=root, check=True, capture_output=True)


@pytest.mark.skipif(not shutil.which("git"), reason="requires git")
@pytest.mark.parametrize("tracks_mode", [False, True])
def test_committed_file_with_unknown_execute_bit_respects_git_filemode(project, monkeypatch, tracks_mode):
    root, runtime, pid = project
    _review_git(root, "init", "-q")
    _review_git(root, "config", "core.fileMode", str(tracks_mode).lower())
    _review_git(root, "commit", "--allow-empty", "-qm", "baseline")
    (root / "sample").write_bytes(b"unchanged\n")
    read_bytes = runtime.filesystem.read_bytes

    def read_without_mode(*args, **kwargs):
        return replace(read_bytes(*args, **kwargs), owner_executable=None)

    monkeypatch.setattr(runtime.filesystem, "read_bytes", read_without_mode)
    before = capture_snapshot(runtime, pid)
    _review_git(root, "add", "sample")
    _review_git(root, "commit", "-qm", "record sample")
    delta = turn_diff(before, capture_snapshot(runtime, pid, baseline=before))
    assert delta.text == ("[unable to compare fully]\nsample\n" if tracks_mode else "[no changes]")


@pytest.mark.skipif(not shutil.which("git"), reason="requires git")
def test_adding_and_removing_nested_repository_preserves_neighboring_diff(project):
    root, runtime, pid = project
    _review_git(root, "init", "-q")
    _review_git(root, "commit", "--allow-empty", "-qm", "initial")
    normal = root / "normal.txt"
    normal.write_text("before\n", encoding="utf-8")
    before = capture_snapshot(runtime, pid)
    normal.write_text("middle\n", encoding="utf-8")
    nested = root / "nested"
    nested.mkdir()
    _review_git(nested, "init", "-q")
    _review_git(nested, "commit", "--allow-empty", "-qm", "nested")
    middle = capture_snapshot(runtime, pid, baseline=before)
    added = turn_diff(before, middle).text
    assert "+middle" in added and "[untracked nested repository appeared] nested/" in added
    nested.rename(root.parent / "retired")
    normal.write_text("after\n", encoding="utf-8")
    after = capture_snapshot(runtime, pid, baseline=middle)
    removed = turn_diff(middle, after).text
    assert "+after" in removed and "[untracked nested repository no longer reported] nested/" in removed


@pytest.mark.skipif(not shutil.which("git"), reason="requires git")
@pytest.mark.parametrize("changed", [False, True])
@pytest.mark.parametrize("policy", ["text", "text=auto"])
def test_turn_committing_encoded_file_compares_git_equivalent_text(project, changed, policy):
    root, runtime, pid = project
    _review_git(root, "init", "-q")
    (root / ".gitattributes").write_text(f"*.ps1 {policy} working-tree-encoding=UTF-16LE\n", encoding="ascii")
    _review_git(root, "add", ".gitattributes")
    _review_git(root, "commit", "-qm", "attributes")
    script = root / "script.ps1"
    script.write_bytes("original\r\n".encode("utf-16-le"))
    before = capture_snapshot(runtime, pid)
    if changed:
        script.write_bytes("replacement\r\n".encode("utf-16-le"))
    _review_git(root, "add", "script.ps1")
    _review_git(root, "commit", "-qm", "script")
    delta = turn_diff(before, capture_snapshot(runtime, pid, baseline=before)).text
    if changed:
        assert "-original\n" in delta and "+replacement\n" in delta
    else:
        assert delta == "[no changes]"


@pytest.mark.skipif(not shutil.which("git"), reason="requires git")
def test_auto_crlf_for_current_text_replacing_binary_index(project):
    root, runtime, pid = project
    _review_git(root, "init", "-q")
    (root / ".gitattributes").write_text("sample text=auto\n", encoding="ascii")
    file = root / "sample"
    file.write_bytes(b"binary\x00data\n")
    _review_git(root, "add", ".")
    _review_git(root, "commit", "-qm", "baseline")
    file.write_bytes(b"regular\r\ntext\r\n")
    before = capture_snapshot(runtime, pid)
    _review_git(root, "add", "sample")
    _review_git(root, "commit", "-qm", "current text")
    assert turn_diff(before, capture_snapshot(runtime, pid, baseline=before)).text == "[no changes]"

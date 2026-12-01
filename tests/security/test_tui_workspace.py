from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path

import pytest

from agent_libos import Runtime
from agent_libos.api.tui.workspace import capture_snapshot, resolve_mentions, search_files
from agent_libos.models import DataFlowContext, DataLabels, ObjectMetadata, ObjectType
from agent_libos.models.exceptions import CapabilityDenied
from agent_libos.substrate import LocalResourceProviderSubstrate


def test_nested_markdown_fences_only_attach_files_in_surrounding_prose(tmp_path: Path) -> None:
    (tmp_path / "actual.py").write_text("selected", encoding="utf-8")
    runtime = Runtime.open(":memory:", substrate=LocalResourceProviderSubstrate(tmp_path), module_manifests=())
    try:
        pid = runtime.process.spawn(goal="inspect a quoted example")
        runtime.filesystem.grant_workspace(pid, ["read"], issued_by="host")
        message = (
            "> ~~~python\r\n> @dataclass\r\n> ~~~\r\n"
            "1. Outer item\n\n   - ````python\n     @nested\n\n     ```\n     @still_code\n     ````\n\n"
            "> > ~~~\n> > @literal\n"
            "See @actual.py"
        )
        assert [item.path for item in resolve_mentions(runtime, pid, message)] == ["actual.py"]
    finally:
        runtime.shutdown()


@pytest.mark.skipif(not shutil.which("git"), reason="requires git")
def test_git_preimage_requires_read_and_preserves_lineage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "project"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    (root / "file").write_bytes(b"retained bytes\n")
    subprocess.run(["git", "add", "file"], cwd=root, check=True)
    subprocess.run(["git", "-c", "user.name=host", "-c", "user.email=host@example.test",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "baseline"], cwd=root, check=True)
    oid = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root).decode().strip()
    runtime = Runtime.open(":memory:", substrate=LocalResourceProviderSubstrate(root), module_manifests=())
    try:
        observer = runtime.process.spawn(goal="view project")
        runtime.capability.issue_trusted(observer, "git:workspace", ["diff"], issued_by="host")
        with pytest.raises(CapabilityDenied):
            runtime.git.read_commit_file(observer, oid, "file", max_bytes=128)
        with pytest.raises(CapabilityDenied):
            runtime.git.read_commit_files(observer, oid, ["file"], max_bytes=128, total_bytes=128)
        with pytest.raises(CapabilityDenied):
            runtime.git.worktree_crlf_paths(observer, ["file"])
        with pytest.raises(CapabilityDenied):
            runtime.git.worktree_encodings(observer, ["file"])
        with pytest.raises(CapabilityDenied):
            runtime.git.worktree_ident_paths(observer, ["file"])
        with pytest.raises(CapabilityDenied):
            runtime.git.worktree_tracks_file_mode(observer)
        readonly = runtime.process.spawn(goal="read without diff authority")
        runtime.capability.issue_trusted(readonly, "git:workspace", ["read"], issued_by="host")
        with pytest.raises(CapabilityDenied):
            runtime.git.changed_commit_paths(readonly, oid, oid)
        with runtime.data_flow.activate(DataFlowContext(labels=DataLabels(sensitivity="secret"))):
            assert runtime.git.changed_commit_paths(observer, oid, oid) == []
            assert runtime.data_flow.current_context().labels.sensitivity.value == "secret"
        runtime.capability.issue_trusted(observer, "git:workspace", ["read"], issued_by="host")
        with runtime.data_flow.activate(DataFlowContext(labels=DataLabels(sensitivity="secret"))):
            entry = runtime.git.read_commit_file(observer, oid, "file", max_bytes=128)
            assert entry and entry.mode == "100644" and entry.content == b"retained bytes\n"
            assert runtime.data_flow.current_context().labels.sensitivity.value == "secret"
        (root / ".gitattributes").write_bytes(b"file text eol=crlf\n")
        source = runtime.memory.create_object(
            observer, ObjectType.EVIDENCE, {"kind": "attributes"}, metadata=ObjectMetadata(sensitivity="secret"),
        )
        runtime.data_flow.bind_written_file_digest(
            pid=observer, normalized_path=".gitattributes",
            content_sha256=hashlib.sha256((root / ".gitattributes").read_bytes()).hexdigest(),
            context=runtime.data_flow.context_from_source_oids(observer, [source.oid]),
        )
        with runtime.data_flow.activate(DataFlowContext()):
            runtime.git.worktree_crlf_paths(observer, ["file"])
            assert runtime.data_flow.current_context().labels.sensitivity.value == "secret"
        with runtime.data_flow.activate(DataFlowContext()):
            assert runtime.git.worktree_encodings(observer, ["file"]) == {}
            assert runtime.data_flow.current_context().labels.sensitivity.value == "secret"
        records = runtime.audit.trace()
        assert any(r.action == "primitive.git.diff" and r.decision.get("paths_only") for r in records)
        assert any(r.actor == readonly and r.target == "git:workspace"
                   and r.decision.get("allowed") is False for r in records)
        assert any(r.action == "primitive.git.worktree_crlf_paths" and r.actor == observer for r in records)
        assert any(r.action == "primitive.git.worktree_encodings" and r.actor == observer for r in records)
        assert any(r.action == "primitive.git.read_commit_file" and r.actor == observer for r in records)
        assert any(r.target == "git:workspace" and r.decision.get("allowed") is False for r in records)
        original_run = runtime.git._run
        def change_index_after_attribute_read(args, **kwargs):
            result = original_run(args, **kwargs)
            if args[0] == "check-attr":
                subprocess.run(["git", "add", ".gitattributes"], cwd=root, check=True)
            return result
        monkeypatch.setattr(runtime.git, "_run", change_index_after_attribute_read)
        with pytest.raises(CapabilityDenied, match="carrier changed during read"):
            runtime.git.worktree_encodings(observer, ["file"])
    finally:
        runtime.shutdown()


def test_file_names_attachments_and_snapshot_propagate_file_labels(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    path = root / "sample.txt"
    path.write_bytes(b"sensitive\n")
    runtime = Runtime.open(":memory:", substrate=LocalResourceProviderSubstrate(root), module_manifests=())
    try:
        pid = runtime.process.spawn(goal="inspect")
        runtime.filesystem.grant_workspace(pid, ["read"], issued_by="host")
        runtime.capability.issue_trusted(pid, "git:workspace", ["read", "diff"], issued_by="host")
        source = runtime.memory.create_object(
            pid, ObjectType.EVIDENCE, {"origin": "classified"}, metadata=ObjectMetadata(sensitivity="secret")
        )
        runtime.data_flow.bind_written_file_digest(
            pid=pid, normalized_path="sample.txt", content_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            context=runtime.data_flow.context_from_source_oids(pid, [source.oid]),
        )
        assert search_files(runtime, pid, "sample").flow.labels.sensitivity.value == "secret"
        item, = resolve_mentions(runtime, pid, "看看@sample.txt#1.")
        assert item.flow.labels.sensitivity.value == "secret"
        assert capture_snapshot(runtime, pid).flow.labels.sensitivity.value == "secret"
        assert runtime.data_flow.current_context().labels.sensitivity.value == "normal"
    finally:
        runtime.shutdown()

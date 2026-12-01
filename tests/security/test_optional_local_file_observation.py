import os
from pathlib import Path

import pytest

from agent_libos import Runtime
from agent_libos.models import EventType, ResourceBudget
from agent_libos.models.exceptions import CapabilityDenied, NotFound
from agent_libos.substrate import FilesystemPathRejected, LocalResourceProviderSubstrate


@pytest.fixture
def workspace(tmp_path: Path):
    substrate = LocalResourceProviderSubstrate(tmp_path)
    runtime = Runtime.open(":memory:", substrate=substrate, module_manifests=())
    try:
        (tmp_path / "note.txt").write_text("fixture", encoding="utf-8")
        pid = runtime.process.spawn(goal="Read fixture")
        resource = runtime.filesystem.resource_for_path("note.txt")
        cap = runtime.capability.grant_once(pid, resource, ["read"], issued_by="host")
        yield runtime, pid, resource, cap
    finally:
        runtime.shutdown()


@pytest.mark.parametrize("operation", ["read_bytes", "read_text"])
@pytest.mark.parametrize("reason", ["rejected_metadata", "missing_at_open"])
def test_read_settles_known_metadata_rejections(workspace, monkeypatch, operation, reason):
    runtime, pid, resource, cap = workspace
    provider = runtime.filesystem.provider
    if reason == "rejected_metadata" and os.name == "nt":
        def reject_path(*args, **kwargs):
            raise FilesystemPathRejected("metadata rejected")

        monkeypatch.setattr(provider, "state", reject_path)
        expected_error = CapabilityDenied
    elif reason == "rejected_metadata":
        monkeypatch.setattr(provider, "_is_reparse_path", lambda path: path.name == "note.txt")
        expected_error = CapabilityDenied
    else:
        def missing_at_open(*args, **kwargs):
            raise FileNotFoundError("file no longer present")

        monkeypatch.setattr(provider, "_open_existing_file", missing_at_open)
        expected_error = NotFound

    with pytest.raises(expected_error):
        getattr(runtime.filesystem, operation)(pid, "note.txt", max_bytes=16)
    effect, = runtime.store.list_external_effects(pid=pid)
    assert effect.transaction_state == "committed"
    assert effect.information_flow and not effect.state_mutation
    assert effect.provider_metadata["outcome"] == "rejected_after_state_observation"
    assert runtime.process.get(pid).resource_usage.external_read_bytes == 0
    assert runtime.capability.inspect(cap.cap_id)["uses_remaining"] == 0
    assert runtime.store.list_audit(actor=pid, action=f"primitive.filesystem.{operation}.rejected")
    assert any(event.type == EventType.EXTERNAL_READ for event in runtime.events.list(target=resource))


def test_read_keeps_uncertified_provider_failure_unknown(workspace, monkeypatch):
    runtime, pid, _, _ = workspace

    def provider_failure(*args, **kwargs):
        raise FileNotFoundError("provider outcome unspecified")

    monkeypatch.setattr(runtime.filesystem.provider, "read_bytes", provider_failure)
    with pytest.raises(FileNotFoundError):
        runtime.filesystem.read_bytes(pid, "note.txt", max_bytes=16)
    effect, = runtime.store.list_external_effects(pid=pid)
    assert effect.transaction_state == "unknown"
    assert runtime.process.get(pid).resource_usage.external_read_bytes == 16


def test_guidance_reviews_only_authorized_writes_and_preserves_the_grant(workspace):
    from tests.support.fakes import RecordingActionClient

    runtime, _, _, _ = workspace
    root = runtime.workspace_root
    (root / "pkg").mkdir()
    (root / "pkg/AGENTS.md").write_text("Use project tests.", encoding="utf-8")
    pid = runtime.process.spawn(image=runtime.config.runtime.coding_image_id, goal="Write note")
    runtime.filesystem.grant_workspace(pid, ["read"], issued_by="host")
    args = {"path": "pkg/out.txt", "content": "reviewed", "expected_content_sha256": "missing"}

    denied = runtime.tools.call(pid, "write_text_file", args)
    assert not denied.ok and "permission_denied" in denied.error
    assert not runtime.store.list_audit(actor=pid, action="primitive.filesystem.read_bytes")
    resource = runtime.filesystem.resource_for_path("pkg/out.txt")
    grant = runtime.capability.grant_once(pid, resource, ["write"], issued_by="host")
    deferred = runtime.tools.call(pid, "write_text_file", args)
    assert not deferred.ok and "ReviewNewProjectGuidanceBeforeWriting" in deferred.error
    assert runtime.capability.inspect(grant.cap_id)["uses_remaining"] == 1
    assert not (root / "pkg/out.txt").exists()
    runtime.llm.client = model = RecordingActionClient([{"action": "discover_skills", "query": "coding"}])
    assert runtime.run_process_once(pid)["ok"]
    assert "Use project tests." in model.user_prompts[0]
    assert runtime.tools.call(pid, "write_text_file", args).ok
    assert runtime.capability.inspect(grant.cap_id)["uses_remaining"] == 0


def test_targeted_read_uses_available_budget_before_optional_guidance(workspace):
    runtime, _, _, _ = workspace
    root = runtime.workspace_root
    (root / "pkg").mkdir()
    (root / "pkg/AGENTS.md").write_text("Project guidance.", encoding="utf-8")
    (root / "pkg/data.txt").write_bytes(b"x" * 30)
    pid = runtime.process.spawn(
        image=runtime.config.runtime.coding_image_id, goal="Read data",
        resource_budget=ResourceBudget(max_external_read_bytes=32),
    )
    runtime.filesystem.grant_workspace(pid, ["read"], issued_by="host")
    result = runtime.tools.call(pid, "read_text_file", {"path": "pkg/data.txt", "max_bytes": 30})
    assert result.ok, result.error
    assert result.payload["content"] == "x" * 30
    assert runtime.process.get(pid).resource_usage.external_read_bytes == 30

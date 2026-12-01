from __future__ import annotations

import pytest

from agent_libos.models import AuditRecord
from agent_libos.tools.coding_feedback import _is_workspace_edit, command_status


@pytest.mark.parametrize(("outcome", "payload", "expected"), [
    ("succeeded", {"result": {"returncode": 0}}, "succeeded"),
    ("succeeded", {"result": {"returncode": 1}}, "failed"),
    ("denied", None, "denied"),
    ("failed", {"error": {"code": "timeout"}}, "timeout"),
    ("unknown", {"error": {"code": "timeout"}}, "timeout"),
    ("unknown", None, "unknown"),
    ("succeeded", None, "result_unavailable"),
])
def test_command_feedback_distinguishes_execution_and_tool_outcomes(outcome, payload, expected):
    assert command_status(outcome, payload) == expected


@pytest.mark.parametrize(("operation", "details", "expected"), [
    ("restore", {"worktree": True}, True),
    ("restore", {"worktree": False}, False),
    ("reset", {"mode": "hard"}, True),
    ("reset", {"mode": "mixed"}, False),
    ("stash", {"action": "pop"}, True),
    ("stash", {"action": "drop"}, False),
    ("clean", {"candidate_count": 1, "after_state_token": "before"}, True),
    ("clean", {"candidate_count": 0}, False),
    ("switch", {}, True),
    ("integrate", {}, True),
    ("worktree", {}, True),
    ("apply_patch", {}, True),
    ("pull", {}, True),
    ("merge_pull_request", {}, True),
    ("stage", {}, False),
    ("commit", {}, False),
    ("switch", {"changed_paths": 0}, False),
    ("apply_patch", {"after_state_token": "before", "changed_paths": 1}, True),
])
def test_git_edit_timing_uses_committed_worktree_operations(operation, details, expected):
    record = AuditRecord(
        record_id="audit", timestamp="timestamp", actor="pid", target="git:workspace",
        action=f"primitive.git.{operation}", input_refs=[], output_refs=[], capability_refs=[],
        decision={"before_state_token": "before", "after_state_token": "after", "changed_paths": 1, **details},
        correlation_id=None,
    )
    assert _is_workspace_edit(record) is expected

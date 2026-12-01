"""Read the immutable, authorized tool result used for a coding receipt."""

from __future__ import annotations

from typing import Any

from agent_libos.models import AuditRecord, DataFlowContext, ObjectRight, ObjectType
from agent_libos.models.exceptions import CapabilityDenied, NotFound, ValidationError


_WORKTREE_OPERATIONS = {"switch", "integrate", "worktree", "apply_patch", "pull", "merge_pull_request"}


def command_status(outcome: str, payload: dict | None) -> str:
    error = (payload or {}).get("error")
    if isinstance(error, dict) and error.get("code") == "timeout":
        return "timeout"
    if outcome in {"denied", "unknown", "interrupted"}:
        return outcome
    if payload is None:
        return "result_unavailable"
    code = (payload.get("result") or {}).get("returncode")
    if isinstance(code, int):
        return "succeeded" if code == 0 else "failed"
    return "result_unavailable" if outcome == "succeeded" else outcome


def result_snapshot(runtime: Any, pid: str, oid: str, tool: str) -> tuple[dict, DataFlowContext] | None:
    try:
        handle = runtime.memory.handle_for_oid(pid, oid, required_rights={ObjectRight.READ.value})
        obj = runtime.memory.get_object(pid, handle)
        if obj.type != ObjectType.TOOL_RESULT or not isinstance(obj.payload, dict) or obj.payload.get("tool_name") != tool:
            return None
        payload = obj.payload
        source = runtime.data_flow.context_from_object_snapshot(obj)
        original = (payload.get("metadata") or {}).get("data_flow_context")
        if original is not None:
            source = DataFlowContext.aggregate((source, DataFlowContext.from_dict(original)))
        return payload, source
    except (CapabilityDenied, NotFound, ValidationError):
        return None


def _edit_timing(start: str, end: str | None, latest_edit: str) -> str:
    if not latest_edit:
        return "before_any_edit"
    if start > latest_edit:
        return "after_latest_edit"
    if end and end > latest_edit:
        return "overlaps_latest_edit"
    return "before_latest_edit"


def _is_workspace_edit(record: AuditRecord) -> bool:
    # Committed primitive receipts also cover file writes made by extensions
    # and writes that settled before their enclosing tool failed.
    decision = record.decision or {}
    if record.action == "primitive.filesystem.write_text":
        return True
    if record.action == "primitive.filesystem.write_directory":
        return decision.get("created") is True
    if record.action in {"primitive.filesystem.delete_file", "primitive.filesystem.delete_directory"}:
        return decision.get("deleted") is True
    if not record.action.startswith("primitive.git.") or not decision.get("after_state_token"):
        return False

    operation = record.action.removeprefix("primitive.git.")
    if operation == "clean":
        # Removing ignored files need not change the repository state token.
        return bool(decision.get("candidate_count"))
    if decision.get("changed_paths") == 0:
        return False
    if operation == "restore":
        return decision.get("worktree") is True
    if operation == "reset":
        return decision.get("mode") == "hard"
    if operation == "stash":
        return decision.get("action") in {"push", "apply", "pop"}
    return operation in _WORKTREE_OPERATIONS


def _uncertain_git_write(record: AuditRecord) -> bool:
    if record.action not in {
        "primitive.git.mutate.failed", "primitive.git.fetch.failed", "primitive.git.pull_request.failed",
    }:
        return False
    decision = record.decision or {}
    if decision.get("effect_outcome") != "unknown":
        return False
    phase = str(decision.get("phase", "")).removesuffix("_phase_evidence")
    # After a successful provider call, a settlement failure only names the
    # SDK phase, so the original mutation cannot be ruled out.
    return phase in _WORKTREE_OPERATIONS or phase in {
        "restore", "reset", "stash", "clean", "caller_failed_after_provider", "protocol_incomplete", "capability_commit",
    }


def _latest_actor_changes(runtime: Any, pid: str) -> tuple[str, str, str]:
    page_size = runtime.config.runtime.operation_recovery_page_size
    cursor = None
    last_shell = ""
    last_unknown_git = ""
    while True:
        records = runtime.uow.evidence.list_audit(actor=pid, limit=page_size, before_record_id=cursor)
        # Limited audit pages arrive oldest first. Walk back to the first
        # applicable completion without loading the process's entire history.
        for record in reversed(records):
            if _is_workspace_edit(record):
                return record.timestamp, last_shell, last_unknown_git
            if not last_unknown_git and _uncertain_git_write(record):
                last_unknown_git = record.timestamp
            if not last_shell and record.action.startswith("primitive.shell."):
                if record.action == "primitive.shell.run" or (record.decision or {}).get("effect_outcome") == "unknown":
                    last_shell = record.timestamp
        if len(records) < page_size:
            return "", last_shell, last_unknown_git
        cursor = records[0].record_id


def _latest_workspace_changes(runtime: Any, pid: str) -> tuple[str, str, str]:
    """Children share the Runtime workspace even after they finish."""
    latest = ""
    own_shell = other_possible_change = ""
    pending = [pid]
    seen: set[str] = set()
    while pending:
        actor = pending.pop()
        if actor in seen:
            continue
        seen.add(actor)
        edit, shell, unknown_git = _latest_actor_changes(runtime, actor)
        latest = max(latest, edit)
        other_possible_change = max(other_possible_change, unknown_git)
        if actor == pid:
            own_shell = shell
        else:
            other_possible_change = max(other_possible_change, shell)
        pending.extend(p.pid for p in runtime.uow.processes.list_child_processes(actor))
    return latest, own_shell, other_possible_change


def coding_verification(runtime: Any, pid: str) -> list[dict]:
    """Project actual terminal command operations, including commands that never ran."""
    from agent_libos.models import DataFlowOutcome, DataSink

    evidence = runtime.uow.evidence
    commands = evidence.list_operations(
        pid=pid, state="terminal", name="tool.run_shell_command", limit=runtime.config.tools.message_read_limit,
    )
    if not commands:
        return []
    latest_edit, own_shell, other_possible_change = _latest_workspace_changes(runtime, pid)
    links = evidence.list_operation_evidence(operation_ids=[op.operation_id for op in commands], evidence_types=["tool_call"])
    oids = {link.operation_id: link.metadata.get("result_oid") for link in links if link.role == "result"}
    profile = runtime.process.get(pid).llm_profile_id or runtime.config.llm.default_profile_id
    sink = DataSink(f"llm:{profile}", runtime.llms.profile_identity_sha256(profile))
    remaining = runtime.config.tools.message_body_max_chars
    projected = []
    # Give recent commands first claim on the display budget; return them chronologically.
    for op in commands:
        timing = _edit_timing(op.started_at, op.completed_at, latest_edit)
        # A shell can write outside the instrumented filesystem primitives. Its
        # own provider receipt precedes the completion of the enclosing tool.
        if timing not in {"before_latest_edit", "overlaps_latest_edit"} and (
            own_shell > (op.completed_at or op.started_at) or other_possible_change > op.started_at
        ):
            timing = "workspace_change_unknown"
        record = {"receipt_id": op.operation_id, "timing": timing, "status": command_status(op.outcome.value, None)}
        oid = oids.get(op.operation_id)
        observed = result_snapshot(runtime, pid, oid, "run_shell_command") if oid else None
        if observed:
            payload, flow = observed
            if runtime.data_flow.classify_egress_snapshot(sink=sink, context=flow) != DataFlowOutcome.DENY:
                runtime.data_flow.observe_ingress(flow)
                record["status"] = command_status(op.outcome.value, payload)
                if op.outcome.value == "unknown":
                    record["outcome_unknown"] = True
                data = payload.get("result") or {}
                if "returncode" in data:
                    record.update(exit_code=data["returncode"], stdout_truncated=data["stdout_truncated"],
                                  stderr_truncated=data["stderr_truncated"])
                    size = sum(len(arg) for arg in data["argv"]) + len(data.get("cwd", ""))
                    if size <= remaining:
                        record.update(argv=data["argv"], cwd=data.get("cwd"))
                        remaining -= size
                    else:
                        record["argv_truncated"] = True
        projected.append(record)
    return list(reversed(projected))

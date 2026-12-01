"""Host-side controls for a CLI attached to a root coding process."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import fields, replace
from threading import RLock
from typing import Any, TYPE_CHECKING

from agent_libos.llm.interactive import budget_stopped, budget_summary, coding_root, waiting_for_input
from agent_libos.models import (
    AgentProcess, CapabilityEffect, HostResumeProcessWait, ProcessStatus, ResourceBudget, TaskAuthorityManifest,
)
from agent_libos.models.exceptions import ProcessError, ValidationError
from agent_libos.storage.tui_history import index_fingerprint

if TYPE_CHECKING:
    from agent_libos import Runtime
    from agent_libos.runtime.process_manager import ProcessManager

_TERMINAL = {ProcessStatus.EXITED, ProcessStatus.FAILED, ProcessStatus.KILLED}
# Serialize selection and publication by concurrent CLI controllers.
_CLI_RESTART_LOCK = RLock()
# ProcessManager publishes a staged root in its first transition from CREATED.
_STAGED_GENERATION = 1
MODEL_RETRY_NOTICE = "Model request interrupted · /retry to continue this turn"


def can_retry_model(runtime: Runtime, process: AgentProcess) -> bool:
    wait = process.wait_state
    if (process.status != ProcessStatus.PAUSED or not isinstance(wait, HostResumeProcessWait)
            or not coding_root(process, runtime.config.runtime.coding_image_id)):
        return False
    # A historical retryable error on this PID cannot authorize a later pause
    # for a rejected data release or a Human operation with an unknown outcome.
    evidence = runtime.uow.evidence
    signals = evidence.list_audit(actor="runtime", target=f"process:{process.pid}", action="process.signal", limit=1)
    if not signals or signals[0].decision.get("signal") != "pause":
        return False
    payload = signals[0].decision.get("payload") or {}
    correlation = payload.get("correlation_id")
    if not correlation or payload.get("reason_oid") != wait.reason_oid:
        return False
    errors = evidence.list_audit(actor=process.pid, action="llm.action_retryable_failure", limit=1)
    return bool(errors and errors[0].correlation_id == correlation and errors[0].decision.get("retryable") is True)


def retry_model(runtime: Runtime, pid: str) -> bool:
    process = runtime.process.get(pid)
    if not can_retry_model(runtime, process):
        return False
    try:
        runtime.process.resume(pid, expected_state_generation=process.state_generation)
    except ProcessError:
        return False
    return True


def budget_notice(runtime: Runtime, pid: str) -> str | None:
    process = runtime.process.get(pid)
    if coding_root(process, runtime.config.runtime.coding_image_id) and budget_stopped(process):
        return f"{pid} · {budget_summary(process)}"
    return None


def coding_process_tree(list_children: Callable[[str], Iterable[AgentProcess]], root: str) -> list[str]:
    pids = [root]
    for pid in pids:
        pids.extend(child.pid for child in list_children(pid))
    return pids


def cancel_coding_tree(processes: ProcessManager, root: str, reason: str) -> None:
    for pid in reversed(coding_process_tree(processes.list_children, root)):
        cancel_coding_process(processes, pid, reason)
    # A descendant may have published a child during the first traversal.
    # Each parent is terminal before this pass enumerates its children. Both
    # spawn and fork fence final publication on their parent's live state.
    pending = [root]
    for pid in pending:
        cancel_coding_process(processes, pid, reason)
        pending.extend(child.pid for child in processes.list_children(pid))


def _needs_stop(processes: ProcessManager, pid: str) -> bool:
    return processes.get(pid).status not in _TERMINAL or processes.terminal_cleanup_state(pid)["state"] != "completed"


def cancel_coding_process(processes: ProcessManager, pid: str, reason: str) -> None:
    """Cancel a live process or complete an earlier terminal cleanup."""
    if not _needs_stop(processes, pid):
        return
    try:
        processes.cancel(pid, reason)
    except ProcessError:
        # Another controller can finish a descendant between inspection and
        # cancellation. Propagate errors while work or terminal cleanup remains.
        if _needs_stop(processes, pid):
            raise


def stop_coding(runtime: Runtime, process: AgentProcess, human: str, channel: str) -> bool:
    if not coding_root(process, runtime.config.runtime.coding_image_id):
        return False
    if waiting_for_input(process, human, channel) and not any(
        _needs_stop(runtime.process, pid)
        for pid in coding_process_tree(runtime.process.list_children, process.pid)[1:]
    ):
        return False
    # Retire each parent before enumerating its children. A failed child
    # finalizer must not leave the selected root or its siblings runnable.
    pending = [process.pid]
    failures = []
    stopped = False
    for pid in pending:
        if _needs_stop(runtime.process, pid):
            stopped = True
            try:
                cancel_coding_process(runtime.process, pid, "Stopped from interactive CLI")
            except ProcessError as exc:
                failures.append(exc)
        pending.extend(child.pid for child in runtime.process.list_children(pid))
    if failures:
        raise failures[0]
    return stopped


def _cli_restart_successor(runtime: Runtime, previous_pid: str, task_id: str) -> str | None:
    for candidate in reversed(runtime.process.list()):
        if candidate.parent_pid or candidate.pid == previous_pid:
            continue
        contract = runtime.authority_manifests.get_for_process(candidate.pid)
        if not contract or contract.issued_by != "cli.interactive" or contract.metadata.get("previous_pid") != previous_pid:
            continue
        staged_task = contract.metadata.get("restart_task")
        # A superseded candidate went directly from its initial pause to
        # KILLED. A terminal successor that advanced must still deduplicate
        # a retry if it finished before the CLI received its acknowledgement.
        cancelled_before_resume = candidate.status == ProcessStatus.KILLED and candidate.state_generation == _STAGED_GENERATION + 1
        if staged_task == task_id and not cancelled_before_resume:
            return candidate.pid
        if staged_task and candidate.status == ProcessStatus.PAUSED and candidate.state_generation == _STAGED_GENERATION:
            cancel_coding_tree(runtime.process, candidate.pid, "Superseded interactive restart")
        elif staged_task and candidate.status not in _TERMINAL:
            raise ValidationError(f"A restart already advanced. Attach to its process: {candidate.pid}")
    return None


def restart_coding(runtime: Runtime, pid: str, task: str, human: str, channel: str) -> str:
    with _CLI_RESTART_LOCK:
        return _restart_coding(runtime, pid, task, human, channel)


def _restart_coding(runtime: Runtime, pid: str, task: str, human: str, channel: str) -> str:
    if not isinstance(task, str) or not task.strip():
        raise ValidationError("Use /restart <new task>.")
    process = runtime.process.get(pid)
    if not coding_root(process, runtime.config.runtime.coding_image_id):
        raise ValidationError("/restart requires an interactive root coding process")
    parked = waiting_for_input(process, human, channel)
    if not parked and process.status not in _TERMINAL:
        raise ValidationError("Stop the active turn with /stop before restarting")
    original = runtime.authority_manifests.get_for_process(pid)
    if original is None:
        raise ValidationError("Original launch authority unavailable")
    task_id = index_fingerprint(pid, task)
    successor = _cli_restart_successor(runtime, pid, task_id)
    if successor:
        return _finish_cli_restart(runtime, pid, successor)
    approved = _renewable_launch_grants(runtime, original)
    manifest: dict[str, Any] = {
        "issued_by": "cli.interactive", "metadata": {
            "previous_pid": pid, "session_root": original.metadata.get("session_root", pid), "restart_task": task_id,
        },
        "authorized_capabilities": approved, "approval_policy": original.approval_policy,
        "data_flow_policy": original.data_flow_policy,
    }
    if original.expires_at is not None:
        manifest["expires_at"] = original.expires_at
    if original.permitted_effects is not None:
        manifest["permitted_effects"] = original.permitted_effects
    successor = runtime.process.spawn(
        image=process.image_id, goal=task, resource_budget=_restart_budget(runtime, process.resource_budget),
        working_directory=process.working_directory, llm_profile_id=process.llm_profile_id, authority_manifest=manifest,
        _publish_paused=True,
    )
    return _finish_cli_restart(runtime, pid, successor)


def _finish_cli_restart(runtime: Runtime, previous: str, successor: str) -> str:
    process = runtime.process.get(successor)
    # The publication commits the initial PAUSED generation atomically. Once
    # another generation has taken over, an acknowledgement retry just attaches.
    if process.status == ProcessStatus.PAUSED and process.state_generation == _STAGED_GENERATION:
        cancel_coding_tree(runtime.process, previous, "Explicit interactive restart")
        runtime.process.resume(successor, expected_state_generation=process.state_generation)
    return successor


def _restart_budget(runtime: Runtime, previous: ResourceBudget) -> ResourceBudget:
    limits = {}
    for field in fields(previous):
        ceiling = getattr(runtime.config.process, field.name)
        prior = getattr(previous, field.name)
        if ceiling is not None and (prior is None or ceiling < prior):
            limits[field.name] = ceiling
    return replace(previous, **limits)


def _renewable_launch_grants(runtime: Runtime, manifest: TaskAuthorityManifest) -> list[dict[str, Any]]:
    """Recompile unspent Host launch grants with their exact constraints and expiry."""
    caps = runtime.capability.capabilities_for(manifest.pid)
    if any(c.active and c.effect != CapabilityEffect.ALLOW for c in caps):
        # A narrower denial/ask may overlap a broader launch grant. Only a
        # fresh Host grant can establish authority for this new principal.
        return []
    issuer = f"authority_manifest:{manifest.manifest_id}"
    live = [c for c in caps if c.issued_by == issuer and c.active and c.uses_remaining is None]
    def matches(cap, spec) -> bool:
        return (cap.resource == spec["resource"] and cap.rights == set(spec["rights"])
                and cap.constraints == spec.get("constraints", {}) and cap.expires_at == spec.get("expires_at")
                and cap.revocable == spec["revocable"] and cap.delegable == spec["delegable"]
                and cap.max_delegation_depth == spec.get("max_delegation_depth"))
    return [spec for spec in runtime.authority_manifests.bounded_capability_specs(manifest)
            if "uses_remaining" not in spec and any(matches(c, spec) for c in live)]

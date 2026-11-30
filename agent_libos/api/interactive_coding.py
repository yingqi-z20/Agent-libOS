"""Host-side controls for a CLI attached to a root coding process."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import fields, replace
from typing import Any, TYPE_CHECKING

from agent_libos.llm.interactive import budget_stopped, budget_summary, coding_root, waiting_for_input
from agent_libos.models import (
    AgentProcess, CapabilityEffect, HostResumeProcessWait, ProcessSignal, ProcessStatus, ResourceBudget, TaskAuthorityManifest,
)
from agent_libos.models.exceptions import ProcessError, ValidationError
from agent_libos.utils.ids import new_id

if TYPE_CHECKING:
    from agent_libos import Runtime
    from agent_libos.runtime.process_manager import ProcessManager

_TERMINAL = {ProcessStatus.EXITED, ProcessStatus.FAILED, ProcessStatus.KILLED}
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
        _cancel_if_live(processes, pid, reason)
    # A descendant may have published a child during the first traversal.
    # Each parent is terminal before this pass enumerates its children. Both
    # spawn and fork fence final publication on their parent's live state.
    pending = [root]
    for pid in pending:
        _cancel_if_live(processes, pid, reason)
        pending.extend(child.pid for child in processes.list_children(pid))


def _cancel_if_live(processes: ProcessManager, pid: str, reason: str) -> None:
    if processes.get(pid).status in _TERMINAL and processes.terminal_cleanup_state(pid)["state"] == "completed":
        return
    try:
        processes.cancel(pid, reason)
    except ProcessError:
        # Another controller can finish a descendant between inspection and
        # cancellation. Propagate errors while work or terminal cleanup remains.
        if processes.get(pid).status not in _TERMINAL or processes.terminal_cleanup_state(pid)["state"] != "completed":
            raise


def stage_coding_restart(processes: ProcessManager, **launch: Any) -> tuple[str, int]:
    """Hold a fresh root outside the scheduler until its predecessor has retired."""
    successor, _ = processes.spawn_claimed(owner_id=new_id("coding_restart"), **launch)
    try:
        # The launch claim and then the pause each exclude ordinary quanta.
        processes.signal(successor, ProcessSignal.PAUSE)
        return successor, processes.get(successor).state_generation
    except BaseException:
        cancel_coding_tree(processes, successor, "Restart staging failed")
        raise


def stop_coding(runtime: Runtime, process: AgentProcess, human: str, channel: str) -> bool:
    if not coding_root(process, runtime.config.runtime.coding_image_id) or process.status in _TERMINAL:
        return False
    if waiting_for_input(process, human, channel):
        return False
    cancel_coding_tree(runtime.process, process.pid, "Stopped from interactive CLI")
    return True


def restart_coding(runtime: Runtime, pid: str, task: str, human: str, channel: str) -> str:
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
    approved = _renewable_launch_grants(runtime, original)
    manifest: dict[str, Any] = {
        "issued_by": "cli.interactive", "metadata": {
            "previous_pid": pid, "session_root": original.metadata.get("session_root", pid),
        },
        "authorized_capabilities": approved, "approval_policy": original.approval_policy,
        "data_flow_policy": original.data_flow_policy,
    }
    if original.expires_at is not None:
        manifest["expires_at"] = original.expires_at
    if original.permitted_effects is not None:
        manifest["permitted_effects"] = original.permitted_effects
    return runtime.process.spawn(
        image=process.image_id, goal=task, resource_budget=_restart_budget(runtime, process.resource_budget),
        working_directory=process.working_directory, llm_profile_id=process.llm_profile_id, authority_manifest=manifest,
        _before_publish=lambda: cancel_coding_tree(runtime.process, pid, "Explicit interactive restart"),
    )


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

from __future__ import annotations

from dataclasses import replace
from contextlib import closing

import pytest

from agent_libos import Runtime
from agent_libos.api.tui.history import History
from agent_libos.api.tui.operations import ProjectOperations, parse_command
from agent_libos.api.tui.presentation import TuiPresentation
from agent_libos.config import DEFAULT_CONFIG
from agent_libos.models import EventType, ProcessStatus
from agent_libos.models.exceptions import CapabilityDenied, ProcessTerminalCleanupRequired, ValidationError
from agent_libos.substrate import LocalResourceProviderSubstrate
from tests.support.checkpoints import ClassifiedShellProvider


class RecordingShell(ClassifiedShellProvider):
    def __init__(self):
        self.calls = []
        self.fail_after_dispatch = False

    def run(self, argv, **kwargs):
        self.calls.append(argv)
        if self.fail_after_dispatch:
            raise OSError("result lost")
        return replace(super().run(argv, **kwargs), stdout="reviewed output", stderr="diagnostics")


@pytest.fixture
def workbench(tmp_path):
    substrate = LocalResourceProviderSubstrate(tmp_path)
    shell = RecordingShell()
    substrate.shell = shell
    substrate.human.output_sink = lambda _: None
    runtime = Runtime.open("local", substrate=substrate)
    history = History(tmp_path, "local")
    session = history.new_session(runtime.config.llm.default_profile_id)
    presentation = TuiPresentation(runtime)
    operations = ProjectOperations(runtime, history, presentation)
    try:
        yield runtime, history, operations, session.id, presentation, shell
    finally:
        operations.close()
        history.close()
        runtime.close()


def test_project_trust_authority_and_revocation(workbench):
    rt, history, ops, session, _, shell = workbench
    with pytest.raises(CapabilityDenied):
        ops.execute("git status", session, "no-trust")
    assert shell.calls == [] and ops.existing_actor_pid is None
    ops.set_trusted(True)
    actor = ops.actor_pid
    assert rt.capability.check(actor, rt.filesystem.resource_for("a"), "read")
    assert not rt.capability.check(actor, rt.filesystem.resource_for("a"), "write")
    pid = rt.process.spawn(authority_manifest=ops.manifest({}))
    history.register_actor(pid)
    assert rt.capability.check(pid, rt.filesystem.resource_for("a"), "write")
    assert not rt.capability.check(pid, rt.filesystem.resource_for("a"), "delete")
    assert all(not cap.delegable for cap in rt.capability.capabilities_for(pid))
    ops.set_trusted(False)
    assert not rt.capability.check(pid, rt.filesystem.resource_for("a"), "write")
    assert not rt.capability.check(actor, rt.filesystem.resource_for("a"), "read")
    assert any(row.action == "capability.revoke" for row in rt.audit.trace())


@pytest.mark.parametrize("path", ["live", "recovered", "failed_cleanup"])
def test_project_revocation_retires_descendants_of_terminal_turn(workbench, monkeypatch, path):
    rt, history, ops, _, presentation, _ = workbench
    ops.set_trusted(True)
    root = rt.process.spawn(authority_manifest=ops.manifest({}))
    child = rt.process.spawn_child(root, "delegate")
    grandchild = rt.process.spawn_child(child, "nested delegate")
    other_root = rt.process.spawn(goal="independent session")
    resource = rt.filesystem.resource_for("review.txt")
    grants = [rt.capability.grant(pid, resource, ["read"]) for pid in (child, grandchild)]
    rt.process.cancel(root, "Host ended the coding turn")

    if path == "recovered":
        # Simulate shutdown after committing the user's decision, before cleanup.
        history.set_trusted(False)
        with closing(ProjectOperations(rt, history, presentation)):
            pass
    elif path == "failed_cleanup":
        finalize = rt.process._finalize_terminal_process

        def unavailable(process, **kwargs):
            if process.pid == child:
                raise RuntimeError("injected cleanup failure")
            return finalize(process, **kwargs)

        with monkeypatch.context() as fault:
            fault.setattr(rt.process, "_finalize_terminal_process", unavailable)
            with pytest.raises(ProcessTerminalCleanupRequired):
                ops.set_trusted(False)
    else:
        ops.set_trusted(False)

    for grant in grants:
        assert rt.process.get(grant.subject).status == ProcessStatus.KILLED
        with pytest.raises(CapabilityDenied):
            rt.capability.require(grant.subject, resource, "read")
        assert any(event.type == EventType.PROCESS_SIGNAL and event.payload["signal"] == "cancel"
                   for event in rt.events.list(target=grant.subject))
        assert any(row.action == "capability.revoke" and grant.cap_id in row.capability_refs
                   for row in rt.audit.trace(actor="tui.host"))
    assert rt.process.get(other_root).status == ProcessStatus.RUNNABLE
    if path == "failed_cleanup":
        assert rt.process.terminal_cleanup_state(child)["state"] == "failed"
        ops.set_trusted(False)
        assert rt.process.terminal_cleanup_state(child)["state"] == "completed"


def test_approved_command_publishes_gated_output_once(workbench):
    rt, history, ops, session, presentation, shell = workbench
    ops.set_trusted(True)
    pending = ops.execute("pytest -q", session, "cmd")
    assert pending.status == "waiting_approval" and pending.request_id
    assert shell.calls == []
    assert ops.resume_command("cmd") == pending
    view = presentation.view(pending.request_id)
    assert view["approval_preview"] and view["preview_sha256"]
    presentation.respond(view, approved=True)
    result = ops.resume_command("cmd")
    assert result.status == "completed"
    assert result.exit_code == 0
    assert "reviewed output" in result.text and "diagnostics" in result.text
    assert ops.execute("pytest -q", session, "cmd") == result
    with pytest.raises(ValidationError, match="different intent"):
        ops.execute("git status", session, "cmd")
    assert shell.calls == [["pytest", "-q"]]
    assert history.get_command("cmd").output_request_id
    assert any(row.action == "primitive.shell.run" for row in rt.audit.trace())


@pytest.mark.parametrize(("limit", "legacy_receipt", "expected_code"), [
    (44, None, 17),
    (len("cwd: .  exit: 17"), None, 17),
    (3, None, None),
    (128, "$ pytest 'first\nsecond'\ncwd: .  exit: 17\nold output", 17),
    (128, "$ pytest 'first\ncwd: .  exit: 17\n[… truncated …]", None),
    (128, "$ pytest\ncwd: .  exit: 1\n[… truncated …]", None),
], ids=["long-argv", "header-only", "tiny", "multiline", "quoted-header", "partial-number"])
def test_command_exit_code_requires_a_complete_released_header(
    workbench, monkeypatch, limit, legacy_receipt, expected_code,
):
    rt, history, ops, session, presentation, shell = workbench
    ops.set_trusted(True)
    tools = replace(rt.config.tools, human_output_max_chars=limit)
    monkeypatch.setattr(ops, "_config", replace(rt.config, tools=tools))
    run = shell.run
    monkeypatch.setattr(shell, "run", lambda *args, **kwargs: replace(run(*args, **kwargs), returncode=17))
    if legacy_receipt is not None:
        monkeypatch.setattr(ops, "_output_text", lambda _argv, _result: legacy_receipt)
    pending = ops.execute("pytest " + "a" * 128, session, "bounded")
    presentation.respond(presentation.view(pending.request_id), approved=True)
    result = ops.resume_command("bounded")
    assert result.status == "completed" and result.exit_code == expected_code
    request = presentation.view(history.get_command("bounded").output_request_id)
    assert result.text == request["payload"]["message"] and len(result.text) <= limit
    if legacy_receipt is None and expected_code is not None:
        assert "cwd: .  exit: 17" in result.text
    if limit == 3:
        assert "17" not in result.text


def test_only_an_explicit_workspace_query_renews_a_stopped_helper(workbench):
    rt, _, ops, _, _, _ = workbench
    ops.set_trusted(True)
    first = ops.actor_pid
    rt.process.cancel(first, "review ended")
    before = len(rt.process.list())
    assert ops.existing_actor_pid is None
    with pytest.raises(CapabilityDenied, match="Workspace helper stopped"):
        _ = ops.actor_pid
    assert len(rt.process.list()) == before
    fresh = ops.workspace_actor(renew=True)
    assert fresh != first and ops.actor_pid == fresh
    assert rt.process.get(fresh).resource_budget == rt.process.get(first).resource_budget
    assert not rt.capability.check(first, rt.filesystem.resource_for("a"), "read")
    assert rt.capability.check(fresh, rt.filesystem.resource_for("a"), "read")
    ops.set_trusted(False)
    with pytest.raises(CapabilityDenied):
        ops.workspace_actor(renew=True)


@pytest.mark.parametrize("limit", ["max_external_read_bytes", "max_subprocess_wall_seconds",
                                  "max_subprocess_cpu_seconds", "max_subprocess_memory_bytes"])
def test_automatic_workspace_snapshots_preserve_capped_helper_budgets(tmp_path, monkeypatch, limit):
    from agent_libos.api.tui.controller import Workbench
    from agent_libos.api.tui.workspace import LabeledText
    from agent_libos.models import DataFlowContext

    config = replace(DEFAULT_CONFIG, process=replace(DEFAULT_CONFIG.process, **{limit: 8192}))
    substrate = LocalResourceProviderSubstrate(tmp_path)
    substrate.human.output_sink = lambda _text: None
    with closing(Runtime.open("local", config=config, substrate=substrate)) as rt, closing(
        History(tmp_path, "local", config=config)
    ) as history, closing(Workbench(rt, history)) as bench:
        bench.set_trust(True)
        monkeypatch.setattr(bench, "_schedule", lambda _turn: None)
        monkeypatch.setattr(bench, "_snapshot_workspace", lambda *a, **kw: pytest.fail("automatic snapshot"))
        turn_id = bench.submit("inspect a project")
        bench.stop()
        assert "finite workspace helper budget" in bench.diff("turn", turn_id)
        pid = bench.operations.actor_pid
        monkeypatch.setattr(bench, "_git_diff", lambda actor: LabeledText(actor, DataFlowContext()))
        assert bench.diff("workspace") == pid
        usage = rt.process.get(pid).resource_usage
        assert usage.external_read_bytes == 0 and usage.subprocess_wall_seconds == 0


def test_host_helpers_do_not_run_agent_quanta(workbench):
    rt, history, ops, session, presentation, shell = workbench
    ops.set_trusted(True)
    workspace = ops.actor_pid
    pending = ops.execute("pytest -q", session, "cmd")
    command = history.get_command("cmd").pid
    presentation.respond(presentation.view(pending.request_id), approved=True)

    turn = rt.process.spawn(goal="coding task", authority_manifest=ops.manifest({}))
    assert rt.scheduler.runnable_pids() == [turn]
    for pid in (workspace, command):
        assert rt.run_process_once(pid)["skipped"]
        assert rt.run_process_until_idle(pid, max_quanta=1) == []
        assert not rt.store.list_llm_calls(pid=pid)
        assert not any(row.action == "scheduler.run_quantum" for row in rt.audit.trace(target=f"process:{pid}"))
    assert not shell.calls
    assert ops.resume_command("cmd").status == "completed"
    assert shell.calls == [["pytest", "-q"]]


def test_rejected_command_and_unknown_dispatch_are_not_retried(workbench):
    rt, _, ops, session, presentation, shell = workbench
    ops.set_trusted(True)
    pending = ops.execute("pytest", session, "deny")
    presentation.respond(presentation.view(pending.request_id), approved=False)
    assert ops.resume_command("deny").status == "denied" and not shell.calls
    shell.fail_after_dispatch = True
    result = ops.execute("git status", session, "lost")
    assert result.status == "unknown"
    assert ops.execute("git status", session, "lost").status == "unknown"
    assert len(shell.calls) == 1
    assert any(row.action == "primitive.shell.failed" for row in rt.audit.trace())


def test_parse_command_quotes_and_operators():
    assert parse_command('!tool "two words" "|"') == ["tool", "two words", "|"]
    assert parse_command(r'!python scripts\check.py "\\server\share name\file"') == [
        "python", r"scripts\check.py", r"\\server\share name\file",
    ]
    assert parse_command(r'!tool "C:\Program Files\"') == ["tool", "C:\\Program Files\\"]
    for text in ("!a|b", "!a && b", "!a > file", "!a\nb", '!a "b', "!"):
        with pytest.raises(ValidationError):
            parse_command(text)


def test_reopen_reconciles_approval_and_committed_command_without_reexecution(workbench, monkeypatch):
    rt, history, ops, session, presentation, shell = workbench
    ops.set_trusted(True)
    pending = ops.execute("pytest -q", session, "await")
    assert pending.request_id
    reopened = ProjectOperations(rt, history, presentation)
    presentation.respond(presentation.view(pending.request_id), approved=True)
    assert reopened.resume_command("await").status == "completed"
    assert shell.calls == [["pytest", "-q"]]

    update = history.update_command

    def crash(command_id, **kwargs):
        if kwargs["status"] == "publishing":
            raise OSError("stopped before saving shell receipt")
        return update(command_id, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(history, "update_command", crash)
        with pytest.raises(OSError, match="stopped before saving shell receipt"):
            reopened.execute("git status", session, "interrupted")
    after_crash = ProjectOperations(rt, history, presentation)
    assert after_crash.execute("git status", session, "interrupted").status == "output_withheld"
    assert len(shell.calls) == 2
    after_crash.close()


def test_shell_output_in_labeled_workspace_requires_human_clearance(workbench):
    from agent_libos.models import DataFlowContext, DataLabels

    rt, history, ops, session, _, shell = workbench
    ops.set_trusted(True)
    rt.data_flow.bind_written_file(
        pid=ops.actor_pid, normalized_path="secret.txt", content=b"classified",
        context=DataFlowContext(labels=DataLabels(sensitivity="secret")),
    )
    result = ops.execute("git status", session, "sensitive")
    assert result.status == "output_withheld" and not result.text and result.exit_code is None
    assert history.get_command("sensitive").output_request_id is None
    assert len(shell.calls) == 1


@pytest.mark.parametrize(("approved", "status"), [(True, "not_started"), (False, "denied")])
def test_reopen_resolves_settled_shell_approval_without_dispatch(workbench, approved, status):
    rt, history, ops, session, presentation, shell = workbench
    ops.set_trusted(True)
    pending = ops.execute("pytest -q", session, "decision")
    presentation.respond(presentation.view(pending.request_id), approved=approved)
    reopened = ProjectOperations(rt, history, presentation)
    assert reopened.resume_command("decision").status == status
    assert not shell.calls

"""Host-scoped project permissions and interactive, replay-fenced shell commands."""

from __future__ import annotations

import hashlib
import re
import shlex
from dataclasses import dataclass
from threading import RLock
from typing import TYPE_CHECKING, Any

from agent_libos.api.interactive_coding import cancel_coding_process
from agent_libos.api.tui.errors import WorkbenchInputError
from agent_libos.models.authority_manifest import TaskAuthorityManifest
from agent_libos.models.data_flow import DataFlowContext
from agent_libos.models.exceptions import CapabilityDenied, HumanApprovalRequired, NotFound, ProcessError, ValidationError
from agent_libos.models.human import HumanRequestStatus

if TYPE_CHECKING:
    from agent_libos import Runtime
    from agent_libos.api.tui.history import Command, History
    from agent_libos.api.tui.presentation import TuiPresentation
    from agent_libos.substrate import CommandResult as ShellResult


@dataclass(frozen=True)
class CommandResult:
    command_id: str
    status: str
    text: str = ""
    request_id: str | None = None
    exit_code: int | None = None
    cwd: str = "."


# shlex.join keeps literal newlines inside quoted arguments. Only a newline
# outside those quotes separates the command from the Host-authored exit field.
_RECEIPT_EXIT = re.compile(r"""^(?:\$ (?:[^'"\n]|'[^']*'|"[^"]*")*\n)?cwd: \.  exit: (-?[0-9]+)(?:\n|$)""")


def parse_command(command: str) -> list[str]:
    """Split on unquoted whitespace. Quotes group text and backslashes are literal."""
    command = command.removeprefix("!").strip()
    unquoted = re.sub(r"""(?:'[^']*'|"[^"]*")""", "", command)
    if re.search(r"[|;&<>`\r\n]|\$\(", unquoted):
        raise WorkbenchInputError("Enter one command and quote any literal shell operators.")
    try:
        tokens = shlex.shlex(command, posix=True)
        tokens.whitespace_split = True
        tokens.commenters = ""
        tokens.escape = ""
        argv = list(tokens)
    except ValueError as exc:
        raise WorkbenchInputError("Check the command's single and double quotes.") from exc
    if not argv or not argv[0] or any("\0" in part for part in argv):
        raise WorkbenchInputError("Expected a command name and arguments.")
    return argv


def _grant(resource: str, *rights: str, **extra: Any) -> dict[str, Any]:
    return {"resource": resource, "rights": list(rights), "delegable": False, **extra}


class ProjectOperations:
    """Interactive Host commands use dedicated PIDs and never schedule an LLM."""

    def __init__(self, runtime: Runtime, history: History, presentation: TuiPresentation) -> None:
        self._processes = runtime.process
        self._list_children = runtime.uow.processes.list_child_processes
        self._capability = runtime.capability
        self._manifests = runtime.authority_manifests
        self._flow = runtime.data_flow
        self._shell = runtime.shell
        self._human = runtime.human
        self._evidence = runtime.uow.evidence
        self._config = runtime.config
        self._workspace_resource = runtime.filesystem.workspace_resource()
        self._git_resource = runtime.git.repository_resource
        self.history = history
        self.presentation = presentation
        self._lock = RLock()
        self._actor: str | None = None
        self._argv: dict[str, list[str]] = {}
        self._live_commands: set[str] = set()
        self._publications: dict[str, tuple[str, DataFlowContext]] = {}
        self._project = hashlib.sha256(str(runtime.workspace_root.resolve()).encode()).hexdigest()
        self._recover()

    @property
    def trusted(self) -> bool:
        return self.history.trusted

    def _require_trust(self) -> None:
        if not self.trusted:
            raise CapabilityDenied("Project access requires trust in the current directory.")

    def _shell_grant(self) -> dict[str, Any]:
        config = self._config.shell
        level = (config.always_deny_level if config.default_policy_level == config.always_deny_level
                 else config.allowlist_auto_else_ask_level)
        return _grant(config.policy_resource, "execute", constraints={config.policy_capability_key: level})

    def manifest(self, metadata: dict[str, Any]) -> dict[str, Any]:
        """Compile an explicit non-delegable launch contract for one coding turn."""
        self._require_trust()
        fs = self._workspace_resource
        return {
            "issued_by": "tui.host",
            "metadata": self._host_metadata("turn", metadata),
            "authorized_capabilities": [
                _grant(self._config.runtime.default_human_resource, "write"),
                _grant(fs, "read", "write"),
                _grant(self._git_resource, "read", "diff"),
                self._shell_grant(),
            ],
            "approval_policy": {"requestable_capabilities": [_grant(fs, "delete")]},
        }

    def _host_metadata(self, role: str, values: dict[str, Any]) -> dict[str, Any]:
        meta = {**values, "tui_project": self._project, "tui_role": role}
        if self.history.postgres_index:
            meta["tui_index"] = self.history.postgres_index
        return meta

    def _owns_manifest(self, manifest: TaskAuthorityManifest | None) -> bool:
        if not manifest or manifest.issued_by != "tui.host" or manifest.metadata.get("tui_project") != self._project:
            return False
        if not self.history.postgres_index:
            return True
        if "tui_index" in manifest.metadata:
            return manifest.metadata["tui_index"] == self.history.postgres_index
        return self.history.owns_legacy_actor(manifest.metadata.get("tui_session"), manifest.pid)

    def owns_turn(self, manifest: TaskAuthorityManifest | None) -> bool:
        return self._owns_manifest(manifest) and manifest.metadata.get("tui_role") == "turn"

    def owns_command(self, record: Command) -> bool:
        if not record.pid:
            return False
        manifest = self._manifests.get_for_process(record.pid)
        return bool(self._owns_manifest(manifest)
                    and manifest.metadata.get("tui_role") == "command"
                    and manifest.metadata.get("tui_session") == record.session_id
                    and manifest.metadata.get("tui_command") == record.id)

    def _spawn_helper(self, role: str, **metadata: str) -> str:
        self._require_trust()
        grants = [_grant(self._config.runtime.default_human_resource, "write")]
        effects = ["human.*"]
        if role == "workspace":
            grants.extend([
                _grant(self._workspace_resource, "read"),
                _grant(self._git_resource, "read", "diff"),
            ])
            effects.extend(["filesystem.state", "filesystem.read_bytes", "filesystem.list_directory", "git.read"])
        else:
            grants.append(self._shell_grant())
            effects.append("shell.run")
        pid = self._processes.spawn(
            goal=f"Host terminal {role}",
            authority_manifest={
                "issued_by": "tui.host",
                "metadata": self._host_metadata(role, metadata),
                "authorized_capabilities": grants,
                "permitted_effects": effects,
            },
        )
        try:
            self.history.register_actor(pid)
        except BaseException:
            self._retire(pid)
            raise
        return pid

    @property
    def existing_actor_pid(self) -> str | None:
        with self._lock:
            if self._actor and self._processes.get(self._actor).status not in self._processes.TERMINAL_STATUSES:
                return self._actor
            return None

    @property
    def actor_pid(self) -> str:
        return self.workspace_actor()

    def workspace_actor(self, *, renew: bool = False) -> str:
        """Only an explicit workspace query can replace a stopped review helper."""
        with self._lock:
            self._require_trust()
            if self._actor and self.existing_actor_pid is None:
                if not renew:
                    raise CapabilityDenied("Workspace helper stopped. Open a workspace diff to start a new one.")
                self._retire(self._actor)
                self._actor = None
            if self._actor is None:
                self._actor = self._spawn_helper("workspace")
            return self._actor

    def _retire(self, pid: str) -> None:
        try:
            cancel_coding_process(self._processes, pid, "Host terminal operation closed")
        finally:
            for cap in self._capability.capabilities_for(pid):
                if cap.active and cap.revocable and cap.effect.value == "allow":
                    self._capability.revoke(
                        cap.cap_id, revoked_by="tui.host", reason="Host terminal access closed", require_authority=False,
                    )

    def set_trusted(self, enabled: bool) -> None:
        with self._lock:
            self.history.set_trusted(enabled)
            if enabled:
                return
            self._actor = None
            self._argv.clear()
            self._publications.clear()
            try:
                self._withdraw_project_access()
            finally:
                for item in self.history.commands():
                    if item.status in {"waiting_approval", "waiting_output", "waiting_presentation"}:
                        self.history.update_command(item.id, expected_status=item.status, status="denied")

    def _withdraw_project_access(self) -> None:
        # A root can have live descendants even after the root itself exited.
        # Use Runtime manifests also for launches that never reached the index.
        pending: list[str] = []
        for process in self._processes.list():
            if process.parent_pid is not None:
                continue
            manifest = self._manifests.get_for_process(process.pid)
            if self._owns_manifest(manifest):
                pending.append(process.pid)
        failures: list[ProcessError] = []
        for pid in pending:
            try:
                self._retire(pid)
            except ProcessError as exc:
                failures.append(exc)
            # A terminal parent can no longer publish a new child. Continue
            # withdrawing existing grants even if one terminal finalizer failed.
            pending.extend(child.pid for child in self._list_children(pid))
        if failures:
            raise failures[0]

    def close(self) -> None:
        with self._lock:
            if self._actor:
                self._retire(self._actor)
                self._actor = None

    def _recover(self) -> None:
        records = self.history.commands()
        for item in records:
            if item.status in {"prepared", "running", "publishing"}:
                self._reconcile(item)
            elif item.status.startswith("waiting_"):
                self._recover_waiting(item)
        if not self.trusted:
            # An unconfirmed legacy index cannot withdraw another session's authority.
            if not self.history.postgres_index or self.history.trust_was_revoked:
                self._withdraw_project_access()
            return
        waiting = {item.pid for item in self.history.commands()
                   if item.status in {"waiting_approval", "waiting_presentation"}}
        # The launch manifest is durable even if a crash preceded the index update.
        for process in self._processes.list():
            if process.status in self._processes.TERMINAL_STATUSES:
                continue
            manifest = self._manifests.get_for_process(process.pid)
            if not self._owns_manifest(manifest):
                continue
            role = manifest.metadata.get("tui_role")
            if role in {"workspace", "command"} and process.pid not in waiting:
                self._retire(process.pid)

    def _recover_waiting(self, item: Command) -> None:
        execution = item.status == "waiting_approval"
        status = "denied" if execution else "output_withheld"
        if self.trusted and self.owns_command(item) and item.request_id:
            try:
                request = self._human.get(item.request_id)
            except NotFound:
                request = None
            if request and request.pid == item.pid and item.status != "waiting_output":
                if request.status == HumanRequestStatus.PENDING:
                    return
                if request.status == HumanRequestStatus.APPROVED:
                    if not execution and item.output_request_id:
                        self._finalize_presentation(item, item.output_request_id)
                        return
                    # Dispatch requires the durable waiting -> running transition.
                    # A settled card can no longer trigger it after an interruption.
                    status = "not_started"
        self.history.update_command(item.id, expected_status=item.status, status=status)

    def _recover_approval(self, pid: str) -> tuple[str, str | None]:
        requests = [
            row for row in self._human.list(pid=pid)
            if row.payload.get("type") == "external_operation_approval"
            and row.payload.get("context", {}).get("operation") == "shell.run"
        ]
        if len(requests) != 1:
            return "unknown", None
        request = requests[0]
        if request.status == HumanRequestStatus.PENDING:
            return "waiting_approval", request.request_id
        if request.status == HumanRequestStatus.APPROVED:
            return "not_started", request.request_id
        return "denied", request.request_id

    def _recover_publication(self, pid: str) -> tuple[str, str | None]:
        outputs = [row for row in self._human.list(pid=pid)
                   if row.payload.get("type") == "output" and row.status == HumanRequestStatus.DELIVERED]
        if len(outputs) == 1:
            return "completed", outputs[0].request_id
        return "output_withheld", None

    def _reconcile(self, record: Command) -> Command:
        """Reopen reads existing evidence and never dispatches an old command."""
        status = "failed" if record.status == "prepared" else "unknown"
        output_id = request_id = None
        if self.owns_command(record):
            effects = self._evidence.list_external_effects(pid=record.pid)
            shell = [effect for effect in effects if effect.provider == "shell" and effect.operation == "run"]
            if len(shell) == 1 and shell[0].transaction_state == "committed" and shell[0].effect_state == "finalized":
                status, output_id = self._recover_publication(record.pid)
            elif not shell and record.status == "running" and self.trusted:
                # The request on this single-command PID can survive a crash
                # between Human.query and saving the workbench receipt.
                status, request_id = self._recover_approval(record.pid)
        return self.history.update_command(
            record.id, expected_status=record.status, status=status,
            output_request_id=output_id, request_id=request_id,
        )

    def execute(self, command: str, session_id: str, command_id: str) -> CommandResult:
        argv = parse_command(command)
        with self._lock:
            self._require_trust()
            record, created = self.history.begin_command(session_id, command_id, argv, ".")
            if not created:
                return self.command_result(record)
            try:
                pid = self._spawn_helper("command", tui_session=session_id, tui_command=command_id)
            except Exception:
                self.history.update_command(record.id, expected_status="prepared", status="failed")
                raise
            record = self.history.update_command(record.id, expected_status="prepared", status="running", pid=pid)
            self._live_commands.add(record.id)
            self._argv[record.id] = argv
        return self._run(record, argv)

    def resume_command(self, command_id: str) -> CommandResult:
        with self._lock:
            record = self.history.get_command(command_id)
            if record.status not in {"waiting_approval", "waiting_output", "waiting_presentation"}:
                return self.command_result(record)
            self._require_trust()
            if not self.owns_command(record):
                raise ValidationError("Command actor binding is unavailable.")
            request = self._human.get(record.request_id)
            if request.pid != record.pid:
                raise ValidationError("Approval belongs to a different command.")
            if request.status == HumanRequestStatus.PENDING:
                return self.command_result(record)
            if request.status != HumanRequestStatus.APPROVED:
                status = "denied" if record.status == "waiting_approval" else "output_withheld"
                return self._finish(record, status)
            self._live_commands.add(record.id)
            if record.status == "waiting_presentation":
                return self._finalize_presentation(record, record.output_request_id)
            publication = self._publications.get(record.id)
            if record.status == "waiting_output":
                if publication is None:
                    return self._finish(record, "output_withheld")
                running = self.history.update_command(record.id, expected_status=record.status, status="publishing")
                return self._publish(running, *publication)
            argv = self._argv.get(record.id)
            if argv is None:
                # A regular shell approval binds the exact argv to its Host-owned
                # request. Check its fingerprint against the original client intent.
                args = request.payload.get("context", {}).get("argv")
                if not isinstance(args, list) or not all(isinstance(part, str) for part in args):
                    return self._finish(record, "failed")
                self.history.begin_command(record.session_id, record.id, args, ".")
                argv = args
            running = self.history.update_command(record.id, expected_status=record.status, status="running")
        return self._run(running, argv)

    def _run(self, record: Command, argv: list[str]) -> CommandResult:
        flow = self._flow
        result = None
        try:
            self._require_trust()
            with flow.watch_directory_labels("") as changes, flow.activate(flow.current_context()):
                before = flow.file_tree_context(".")
                result = self._shell.run(
                    record.pid, argv, cwd=".", timeout=self._config.tools.shell_timeout_s,
                )
                context = DataFlowContext.aggregate([
                    before, flow.current_context(), flow.file_tree_context("."), changes.context,
                ])
        except HumanApprovalRequired as exc:
            return self._wait(record, "waiting_approval", exc.request_id)
        except Exception as exc:
            if result is not None:
                return self._finish(record, "output_withheld")
            effects = self._evidence.list_external_effects(pid=record.pid)
            uncertain = any(effect.provider == "shell" and (effect.effect_state != "finalized" or effect.rollback_status.value == "unknown" or effect.transaction_state == "unknown")
                            for effect in effects)
            status = "denied" if isinstance(exc, CapabilityDenied) else "failed"
            return self._finish(record, "unknown" if uncertain else status)
        # Commit the shell outcome BEFORE attempting a separate Human publication.
        # A failed/delayed display must never cause another provider invocation.
        record = self.history.update_command(record.id, expected_status="running", status="publishing",
                                             exit_code=result.returncode)
        return self._publish(record, self._output_text(argv, result), context)

    def _output_text(self, argv: list[str], result: ShellResult) -> str:
        limit = self._config.tools.human_output_max_chars
        status = f"cwd: .  exit: {result.returncode}"
        if len(status) > limit:
            return "…"
        header = f"$ {shlex.join(argv)}\n{status}"
        command_truncated = len(header) > limit
        if command_truncated:
            header = f"$ {shlex.quote(argv[0])} …\n{status}"
            if len(header) > limit:
                header = f"$ …\n{status}"
            if len(header) > limit:
                return status
        chunks = [header]
        if result.stdout:
            chunks.append(result.stdout)
        if result.stderr:
            chunks.append(f"stderr:\n{result.stderr}")
        text = "\n".join(chunks)
        if command_truncated or result.stdout_truncated or result.stderr_truncated or len(text) > limit:
            suffix = "\n[… truncated …]"
            keep = max(len(header), limit - len(suffix))
            text = (text[:keep] + suffix)[:limit]
        return text

    def _publish(self, record: Command, text: str, context: DataFlowContext) -> CommandResult:
        try:
            request_id = self.presentation.publish(record.pid, text, context)
        except HumanApprovalRequired as exc:
            self._publications[record.id] = (text, context)
            return self._wait(record, "waiting_output", exc.request_id)
        except Exception:
            return self._finish(record, "output_withheld")
        return self._finalize_presentation(record, request_id)

    def _finalize_presentation(self, record: Command, request_id: str) -> CommandResult:
        view = self.presentation.view(request_id)
        payload = view.get("payload", {})
        if payload.get("release_required"):
            release_id = view.get("release_request_id")
            if release_id and self._human.get(release_id).status == HumanRequestStatus.PENDING:
                updated = self.history.update_command(record.id, expected_status=record.status,
                                                      status="waiting_presentation", request_id=release_id,
                                                      output_request_id=request_id)
                return self.command_result(updated)
            return self._finish(record, "output_withheld", output_request_id=request_id)
        return self._finish(record, "completed", output_request_id=request_id)

    def _wait(self, record: Command, status: str, request_id: str) -> CommandResult:
        updated = self.history.update_command(record.id, expected_status=record.status, status=status,
                                              request_id=request_id)
        return self.command_result(updated)

    def _finish(self, record: Command, status: str, *, output_request_id: str | None = None) -> CommandResult:
        updated = self.history.update_command(record.id, expected_status=record.status, status=status,
                                              output_request_id=output_request_id)
        self._argv.pop(record.id, None)
        self._publications.pop(record.id, None)
        self._retire(record.pid)
        return self.command_result(updated)

    def command_result(self, record: Command) -> CommandResult:
        if record.pid and not self.owns_command(record):
            return CommandResult(record.id, "unavailable")
        if record.output_request_id and not self._config.llm.persist_full_io and record.id not in self._live_commands:
            return CommandResult(record.id, "output_withheld")
        visible = ""
        request_id = record.request_id if record.status.startswith("waiting_") else None
        code = None
        if record.output_request_id and self.trusted and record.status in {"completed", "output_withheld"}:
            try:
                view = self.presentation.view(record.output_request_id)
            except (NotFound, CapabilityDenied, ValidationError):
                view = {}
            payload = view.get("payload", {})
            if (view.get("pid") == record.pid and view.get("status") == "delivered"
                    and payload.get("type") == "output" and isinstance(payload.get("message"), str)
                    and not payload.get("release_required")):
                visible = payload["message"]
                # An older or very short receipt may omit the exit field.
                # Release the stored number only when the complete field was shown.
                field = _RECEIPT_EXIT.match(visible)
                if field is not None and field[1] == str(record.exit_code):
                    code = record.exit_code
            else:
                return CommandResult(record.id, "output_withheld", cwd=".")
        return CommandResult(record.id, record.status, visible, request_id, code)

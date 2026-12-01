"""The local terminal workbench's protected Human presentation boundary."""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
import json
from typing import TYPE_CHECKING, Any

from agent_libos.human.terminal import terminal_safe_text
from agent_libos.models import (
    CapabilityRight,
    DataFlowContext,
    DataFlowOutcome,
    DataSink,
    EventType,
    ExternalEffectClassification,
    ExternalEffectRollbackClass,
    ExternalEffectRollbackStatus,
)
from agent_libos.models.exceptions import ValidationError
from agent_libos.sdk import ProtectedOperationEvidence, ProtectedOperationInvocation, ProviderPhase

if TYPE_CHECKING:
    from agent_libos import Runtime


def terminal_text(value: Any, *, multiline: bool = True) -> str:
    """Render untrusted data as literal text in a widget with markup disabled."""
    if multiline and isinstance(value, str) and "\t" in value:
        # Textual expands tabs in multiline widgets. Keep their layout available
        # to Markdown, syntax highlighting and patch rendering.
        return "\t".join(terminal_safe_text(part, multiline=True) for part in value.split("\t"))
    return terminal_safe_text(value, multiline=multiline)


def request_prompt(view: Mapping[str, Any]) -> str:
    """Format only release-checked fields and the Host's canonical operation preview."""
    payload = view["payload"]
    kind = payload.get("type")
    if payload.get("release_required"):
        return "Protected content · release required"
    if kind == "external_operation_approval":
        preview = view.get("approval_preview")
        if not isinstance(preview, dict) or not view.get("preview_sha256"):
            return "Operation details unavailable"
        return "\n".join((
            "Operation approval", _display_mapping(preview),
            f"SHA-256  {terminal_text(view['preview_sha256'], multiline=False)}",
        ))
    question = terminal_text(payload.get("question") or kind or "Approval", multiline=False)
    details = [question]
    for field in ("requested_permission", "requested_once_capability", "context"):
        mapping = payload.get(field)
        if isinstance(mapping, dict) and mapping:
            details.append(_display_mapping(mapping))
    return "\n".join(details)


def _display_mapping(value: Mapping[str, Any]) -> str:
    # JSON quotes dynamic field names and string values. Only our line layout
    # and JSON structural punctuation can introduce newlines and delimiters.
    return terminal_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


class _TerminalViewProvider:
    @staticmethod
    def present(view: dict[str, Any]) -> dict[str, Any]:
        return view

    @staticmethod
    def display(text: str) -> str:
        return text

    @staticmethod
    def classify_external_effect(
        operation: str, context: dict[str, Any], result: Any,
    ) -> ExternalEffectClassification:
        if operation != "write":
            raise ValueError("unsupported TUI presentation operation")
        return ExternalEffectClassification(
            rollback_class=ExternalEffectRollbackClass.NO_ROLLBACK_REQUIRED,
            rollback_status=ExternalEffectRollbackStatus.NOT_REQUIRED,
            state_mutation=False,
            information_flow=True,
            metadata={"channel": "tui", "request_id": context.get("request_id"), "presented": True},
        )


class TuiPresentation:
    def __init__(self, runtime: Runtime, *, display_channel: str = "tui", human: str | None = None) -> None:
        self.display_human = human or runtime.config.runtime.default_human
        self.display_channel = display_channel
        self.human = runtime.human
        self._admit = runtime.lifecycle.admit
        self.data_flow = runtime.data_flow
        self.capability = runtime.capability
        self.protected = runtime.protected_operations
        self.config = runtime.config
        self.provider = _TerminalViewProvider()

    def views(self, pid: str, *, pending_only: bool = False) -> list[dict[str, Any]]:
        return self.human.list_for_presentation(
            presentation="tui", provider=self.provider, pid=pid,
            limit=self.config.gui.snapshot_collection_max_items,
            pending_only=pending_only,
        )

    def view(self, request_id: str, *, pending_only: bool = False) -> dict[str, Any]:
        human = self.human
        return human.present_request_view(
            human.get(request_id), presentation="tui", provider=self.provider, pending_only=pending_only,
        )

    def history_output(self, pid: str, request_id: str) -> tuple[str, DataFlowContext] | None:
        return self.human.present_delivered_output(
            pid, request_id, presentation="tui", provider=self.provider,
        )

    def respond(
        self,
        view: Mapping[str, Any],
        *,
        approved: bool,
        answer: str | None = None,
        policy: str | None = None,
        decision: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Bind a local decision to the exact card the user reviewed."""
        if type(approved) is not bool or view["status"] != "pending":
            raise ValidationError("a pending Human decision is required")
        payload = view["payload"]
        if payload.get("release_required"):
            raise ValidationError("Human request is withheld from the terminal")
        selected = dict(decision or {})
        selected.update(approved=approved, source="tui")
        kind = payload.get("type")
        preview_sha256 = view.get("preview_sha256")
        if kind == "external_operation_approval" and not preview_sha256:
            raise ValidationError("canonical operation preview unavailable")
        if kind == "question":
            if approved:
                if not isinstance(answer, str) or not answer.strip():
                    raise ValidationError("a question requires an answer")
                selected["answer"] = answer
            preview_sha256 = (payload.get("context") or {}).get("_agent_libos_mcp_preview_sha256")
        if kind == "permission_request":
            selected["policy"] = policy or selected.get("policy") or "ask_each_time"
            allowed = {"ask_each_time", "always_allow" if approved else "always_deny"}
            if selected["policy"] not in allowed:
                raise ValidationError("invalid permission decision policy")
        human = self.human
        apply = human.approve_for_presentation if approved else human.reject_for_presentation
        settled = apply(
            view["request_id"], presentation="tui", decision=selected,
            expected_revision=view["revision"], preview_sha256=preview_sha256,
        )
        # The decision is acknowledged by its settled metadata. Re-presenting
        # a new revision of a completed question could require another release.
        return self.view(settled.request_id, pending_only=True)

    def publish(self, pid: str, text: str, context: DataFlowContext) -> str:
        """Publish a durable user-visible result through the existing Human primitive."""
        flow = self.data_flow
        token = flow.push(DataFlowContext.aggregate((flow.current_context(), context)))
        try:
            result = self.human.output(pid, text)
        finally:
            flow.reset(token)
        return result["request_id"]

    def snapshot_tool_display(self, pid: str, text: str, context: DataFlowContext) -> DataFlowContext | None:
        """Freeze only bytes already published to this TUI while their sources are current."""
        human = self.display_human
        sink = DataSink(f"human:{human}:{self.display_channel}", trust_identity=f"human:{human}:{self.config.runtime.terminal_channel}")
        effective = DataFlowContext.aggregate((self.data_flow.current_context(), context))
        if self.data_flow.classify_egress_snapshot(sink=sink, context=effective) != DataFlowOutcome.ALLOW:
            return None
        if self.display(pid, text, effective) != text:
            return None
        # As for a delivered Human output, the bytes are now bound to a
        # completed publication. Re-displaying them still checks current Sink
        # policy against every label captured by that original publication.
        return DataFlowContext(labels=effective.labels, materialization_id=effective.materialization_id)

    def display(self, pid: str, text: str, context: DataFlowContext) -> str:
        """Dispatch ephemeral file or patch text to the TUI without persisting its bytes."""
        with self._admit():
            human = self.display_human
            resource = f"human:{human}"
            sink = DataSink(identity=f"{resource}:{self.display_channel}", trust_identity=f"{resource}:{self.config.runtime.terminal_channel}")
            decision = self.capability.require(pid, resource, CapabilityRight.WRITE, consume=False)
            encoded = text.encode("utf-8")
            observation = {"channel": self.display_channel, "purpose": "terminal_display",
                           "bytes": len(encoded), "sha256": sha256(encoded).hexdigest()}
            invocation = ProtectedOperationInvocation(
                pid=pid, actor=pid, target=resource, decisions=(decision,),
                canonical_args=observation, observation=observation,
                data_sink=sink,
                data_flow_context=DataFlowContext.aggregate((self.data_flow.current_context(), context)),
                data_flow_payload=text, data_flow_operation=f"human.{self.display_channel}.display",
            )
            evidence = ProtectedOperationEvidence(
                event_type=EventType.HUMAN_OUTPUT, event_source=pid, event_target=resource,
                event_payload=observation, audit_action=f"human.{self.display_channel}.display", audit_actor=pid,
                audit_target=resource, audit_decision=observation,
            )
            with self.protected.start("primitive.human.write", invocation, provider=self.provider) as operation:
                result = operation.call(
                    ProviderPhase("tui_display", state_mutation=False, information_flow=True),
                    self.provider.display, text,
                )
                return operation.complete(
                    result, evidence, classification_context=observation, classification_result={"completed": True},
                )

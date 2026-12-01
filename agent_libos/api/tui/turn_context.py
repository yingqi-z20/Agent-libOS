"""Materialize bounded, labeled terminal conversation inputs for a fresh process."""

from __future__ import annotations

from collections.abc import Iterable
from itertools import islice
from typing import TYPE_CHECKING, Any

from agent_libos.models import (
    DataFlowContext, DataFlowOutcome, DataLabels, DataSink, ObjectMetadata, ObjectType,
    ProcessMessage, Provenance,
)
from agent_libos.models.exceptions import CapabilityDenied, ValidationError
from agent_libos.utils.ids import estimate_tokens

if TYPE_CHECKING:
    from agent_libos import Runtime
    from .workspace import Attachment


def user_flow(message: ProcessMessage) -> DataFlowContext:
    labels = DataFlowContext(labels=DataLabels.from_dict(message.metadata["data_labels"]))
    context = message.metadata.get("data_flow_context")
    return DataFlowContext.aggregate((labels, DataFlowContext.from_dict(context))) if context else labels


def _add_input(runtime: Runtime, pid: str, payload: dict[str, Any], flow: DataFlowContext, source: str) -> None:
    runtime.authority_manifests.assert_data_flow_labels(pid, flow.labels)
    parents, references = runtime.data_flow.provenance_sources(flow)
    handle = runtime.memory.create_object(
        pid=pid,
        object_type=ObjectType.MESSAGE,
        payload=payload,
        metadata=runtime.process.flow_metadata(
            (), source_context=flow, base=ObjectMetadata(title="Conversation context")
        ),
        provenance=Provenance(
            created_from_action="tui.context",
            parent_oids=list(parents),
            source_refs=[source, *references],
        ),
        immutable=True,
    )
    runtime.process.add_handle_to_process_view(pid, handle)


def add_attachments(runtime: Runtime, pid: str, attachments: Iterable[Attachment]) -> None:
    for attachment in attachments:
        _add_input(runtime, pid, {
            "role": "file", "path": attachment.path, "start_line": attachment.start_line,
            "end_line": attachment.end_line, "sha256": attachment.sha256, "content": attachment.content,
        }, attachment.flow, f"attachment:{attachment.sha256}")


def add_history(
    runtime: Runtime,
    pid: str,
    profile_id: str,
    latest_first: Iterable[tuple[str, str, str, DataFlowContext]],
) -> None:
    """Materialize newest complete messages within a budget, in chronological order."""
    profile = runtime.llms.profile(profile_id)
    sink = DataSink(f"llm:{profile_id}", runtime.llms.profile_identity_sha256(profile_id))
    remaining = min(
        profile.max_input_tokens_per_call or runtime.config.llm.max_input_tokens_per_call,
        runtime.config.llm_context.materialization_budget_floor_tokens,
    )
    selected = []
    for role, source, text, flow in islice(latest_first, runtime.config.llm_context.recent_event_scan_limit):
        payload = {"role": role, "source": source, "content": text}
        size = estimate_tokens(payload)
        if size > remaining:
            continue
        if runtime.data_flow.classify_egress_snapshot(sink=sink, context=flow) == DataFlowOutcome.DENY:
            continue
        selected.append((payload, flow, source))
        remaining -= size
        if not remaining:
            break
    for payload, flow, source in reversed(selected):
        try:
            _add_input(runtime, pid, payload, flow, source)
        except (CapabilityDenied, ValidationError):
            # A previous delivery cannot transfer its original authority to the next process.
            continue

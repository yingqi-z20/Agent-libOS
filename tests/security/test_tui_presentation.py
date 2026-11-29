from __future__ import annotations

import json

import pytest

from agent_libos.api.tui.presentation import TuiPresentation, request_prompt, terminal_text
from agent_libos.api.tui.turn_context import add_history
from agent_libos.models import (
    CapabilityRight,
    DataFlowContext,
    DataLabels,
    EventType,
    ObjectMetadata,
    ObjectType,
    SinkTrustLevel,
    SinkTrustRule,
)
from agent_libos.models.exceptions import CapabilityDenied, HumanApprovalRequired, ValidationError
from tests.support.runtime import workspace_runtime


@pytest.mark.parametrize("approve", [True, False])
def test_sealed_output_presents_its_current_release_card(tmp_path, monkeypatch, approve):
    from contextlib import closing

    from agent_libos.api.tui.controller import Workbench
    from tests.runtime.test_interactive_coding import _wait
    from tests.runtime.test_tui_controller import _runtime

    with _runtime(tmp_path) as (runtime, history), closing(Workbench(runtime, history)) as bench:
        bench.set_trust(True)
        monkeypatch.setattr(bench, "_schedule", lambda _turn: None)
        turn = bench.submit("Prepare a response")
        pid = history.get_turn(turn).pid
        sink = f"human:{runtime.config.runtime.default_human}:{runtime.config.runtime.terminal_channel}"
        def set_clearance(level):
            runtime.data_flow.register_sink_trust(
                SinkTrustRule(pattern=sink, trust_level=level, max_sensitivity="secret"),
                actor="test.host", replace=True, require_capability=False,
            )

        set_clearance(SinkTrustLevel.TRUSTED)
        text = "sealed response"
        bench.presentation.publish(pid, text, DataFlowContext(labels=DataLabels(sensitivity="secret")))
        _wait(runtime, pid)
        assert bench._current_turn(history.active_session().id) is None
        set_clearance(SinkTrustLevel.CONDITIONAL)
        snapshot = bench.snapshot()
        assert text not in json.dumps(snapshot)
        card, = snapshot["requests"]
        assert card["request_id"] == runtime.human.pending()[0].request_id
        assert bench.snapshot()["requests"] == [card]
        bench.respond(card["id"], "approve" if approve else "reject")
        snapshot = bench.snapshot()
        assert (text in [row["text"] for row in snapshot["items"]]) == approve
        assert not snapshot["requests"]
        target = f"human_request:{card['request_id']}"
        assert any(row.action == "human.response" for row in runtime.audit.trace(target=target))
        assert any(event.type == EventType.HUMAN_RESPONSE and event.payload.get("request_id") == card["request_id"]
                   for event in runtime.events.list(target=pid))


def test_project_output_rechecks_human_policy_and_carries_frozen_labels() -> None:
    with workspace_runtime() as (runtime, _root):
        pid = runtime.process.spawn(goal="review project output")
        human = runtime.config.runtime.default_human
        sink = f"human:{human}:{runtime.config.runtime.terminal_channel}"
        runtime.capability.grant(pid, f"human:{human}", [CapabilityRight.WRITE], issued_by="test")
        runtime.human.provider.output_sink = lambda _: None
        runtime.data_flow.register_sink_trust(
            SinkTrustRule(pattern=sink, trust_level=SinkTrustLevel.TRUSTED, max_sensitivity="secret"),
            actor="test.host", require_capability=False,
        )
        presenter = TuiPresentation(runtime)
        pending = runtime.human.query(pid, human, {"type": "output", "message": "uncommitted"}, blocking=False)
        pending_view = presenter.view(pending)
        assert "uncommitted" not in json.dumps(pending_view)
        assert presenter.history_output(pid, pending) is None
        with pytest.raises(ValidationError, match="withheld"):
            presenter.respond(pending_view, approved=True)
        with pytest.raises(HumanApprovalRequired):
            runtime.human.approve_for_presentation(
                pending, presentation="tui", decision={}, expected_revision=pending_view["revision"],
            )
        flow = DataFlowContext(labels=DataLabels(sensitivity="secret"))
        request_id = presenter.publish(pid, "secret project response", flow)
        recovered = presenter.views(pid, pending_only=True)
        assert [card["request_id"] for card in recovered] == [pending]
        assert "secret project response" not in json.dumps(recovered)
        text, labels = presenter.history_output(pid, request_id)
        assert text == "secret project response"
        assert labels.labels.sensitivity.value == "secret"
        # The successful Human delivery supplies no authority for the receiving
        # model. A normal user message still reaches the same new process.
        profile_id = runtime.config.llm.default_profile_id
        model_sink = f"llm:{profile_id}"
        runtime.data_flow.register_sink_trust(
            SinkTrustRule(
                pattern=model_sink, trust_level=SinkTrustLevel.TRUSTED, max_sensitivity="normal",
                identity_sha256=runtime.llms.profile_identity_sha256(profile_id),
            ),
            actor="test.host", replace=True, require_capability=False,
        )
        next_pid = runtime.process.spawn(goal="continue the session", llm_profile_id=profile_id)
        add_history(runtime, next_pid, profile_id, [
            ("assistant", request_id, text, labels),
            ("user", "test-user-message", "prior user question", DataFlowContext()),
        ])
        roots = runtime.process.get(next_pid).memory_view.roots
        context = [runtime.memory.get_object(next_pid, h) for h in roots]
        carried = [obj for obj in context if obj.provenance.created_from_action == "tui.context"]
        assert [obj.payload["content"] for obj in carried] == ["prior user question"]
        assert "test-user-message" in carried[0].provenance.source_refs
        effects = runtime.store.list_external_effects(pid=pid)
        assert any(
            effect.provider_metadata.get("data_flow", {}).get("sink") == f"human:{human}:tui"
            for effect in effects
        )
        runtime.data_flow.register_sink_trust(
            SinkTrustRule(pattern=sink, trust_level=SinkTrustLevel.TRUSTED, max_sensitivity="normal"),
            actor="test.host", replace=True, require_capability=False,
        )
        assert presenter.history_output(pid, request_id) is None
        assert "secret project response" not in json.dumps(presenter.view(request_id))
        with pytest.raises(CapabilityDenied):
            presenter.display(pid, "protected patch", flow)
        assert presenter.display(pid, "normal patch", DataFlowContext()) == "normal patch"

    with pytest.raises(RuntimeError, match="not accepting operations"):
        presenter.display(pid, "closed runtime patch", DataFlowContext())


def test_tui_approval_requires_current_view_and_revision() -> None:
    with workspace_runtime() as (runtime, _root):
        pid = runtime.process.spawn(goal="review scoped approval")
        human = runtime.config.runtime.default_human
        source = runtime.memory.create_object(
            pid, ObjectType.EVIDENCE, {"value": "sensitive"}, metadata=ObjectMetadata(sensitivity="secret"),
        )
        runtime.data_flow.register_sink_trust(
            SinkTrustRule(
                pattern=f"human:{human}:{runtime.config.runtime.terminal_channel}",
                trust_level=SinkTrustLevel.CONDITIONAL, max_sensitivity="secret",
            ),
            actor="test.host", require_capability=False,
        )
        rid = runtime.human.query(pid, human, {"type": "question", "question": "private?"}, source_oids=[source.oid])
        presenter = TuiPresentation(runtime)
        hidden = presenter.view(rid)
        assert "private?" not in json.dumps(hidden)
        with pytest.raises(HumanApprovalRequired):
            runtime.human.approve_for_presentation(
                rid, presentation="tui", decision={"answer": "premature"}, expected_revision=hidden["revision"],
            )
        release = presenter.view(hidden["release_request_id"])
        assert release["payload"]["context"]["sink"].endswith(":tui")
        presenter.respond(release, approved=True)
        parent = presenter.view(rid)
        assert parent["payload"]["question"] == "private?"
        with pytest.raises(ValidationError, match="revision"):
            presenter.respond(dict(parent, revision=parent["revision"] - 1), approved=True, answer="stale")
        presenter.respond(parent, approved=True, answer="yes", decision={"note": "private annotation"})
        assert runtime.human.get(rid).decision["answer"] == "yes"
        # A new presentation owns a separate release; it cannot consume or
        # inherit the TUI's decision (including its readable answer).
        recheck = runtime.human.present_request_view(
            runtime.human.get(rid), presentation="gui", provider=presenter.provider,
        )
        assert recheck["payload"]["release_required"]
        assert recheck["release_request_id"] != release["request_id"]
        assert "private?" not in json.dumps(recheck)
        assert "private annotation" not in json.dumps(recheck)


def test_public_card_encodes_untrusted_fields_and_uses_canonical_preview() -> None:
    rendered = terminal_text("文\nnext\r\x1b]52;evil\u202e")
    assert rendered == "文\nnext\\r\\x1b]52;evil\\u202e"
    assert terminal_text("fake\nHost", multiline=False) == r"fake\nHost"
    scoped = request_prompt({
        "payload": {"type": "external_operation_approval", "question": "fake", "context": {"secret": "hidden"}},
        "approval_preview": {"action_id": "shell.run", "resource_display": "reviewed"},
        "preview_sha256": "a" * 64,
    })
    assert "shell.run" in scoped and "fake" not in scoped and "hidden" not in scoped


def test_tool_card_snapshot_requires_publication_and_rechecks_current_sink():
    with workspace_runtime() as (runtime, _):
        pid = runtime.process.spawn(goal="inspect a tool result")
        human = runtime.config.runtime.default_human
        runtime.capability.grant(pid, f"human:{human}", ["write"], issued_by="test")
        sink = f"human:{human}:{runtime.config.runtime.terminal_channel}"
        presenter = TuiPresentation(runtime)
        obj = runtime.memory.create_object(pid, ObjectType.EVIDENCE, {"value": "private"},
                                           metadata=ObjectMetadata(sensitivity="secret"))
        flow = runtime.data_flow.context_from_source_oids(pid, [obj.oid])
        def set_clearance(level):
            runtime.data_flow.register_sink_trust(
                SinkTrustRule(pattern=sink, trust_level=SinkTrustLevel.TRUSTED, max_sensitivity=level),
                actor="test.host", replace=True, require_capability=False)
        set_clearance("normal")
        assert presenter.snapshot_tool_display(pid, "private", flow) is None
        set_clearance("secret")
        frozen = presenter.snapshot_tool_display(pid, "private", flow)
        assert frozen and frozen.labels == flow.labels
        set_clearance("normal")
        with pytest.raises(CapabilityDenied):
            presenter.display(pid, "private", frozen)

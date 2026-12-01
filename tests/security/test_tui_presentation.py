from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from hashlib import sha256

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


@pytest.mark.parametrize("view", ["tui_display", "cli_legacy_display", "tui_history", "gui_history", "tui_question"])
def test_prepared_display_snapshot_reopens_without_reverting_delivery(tmp_path, monkeypatch, view):
    from agent_libos import Runtime
    from agent_libos.sdk.protected_operations import ProtectedOperation

    db = tmp_path / "active.sqlite"
    snapshot = tmp_path / "prepared.sqlite"
    with closing(Runtime.open(db)) as runtime:
        human = runtime.config.runtime.default_human
        pid = runtime.process.spawn(goal="present output")
        runtime.capability.grant(pid, f"human:{human}", [CapabilityRight.WRITE], issued_by="test")
        runtime.human.provider.output_sink = lambda _: None
        presenter = TuiPresentation(runtime, display_channel="terminal" if view == "cli_legacy_display" else "tui")
        if view == "tui_question":
            request_id = runtime.human.query(pid, human, {"type": "question", "question": "Continue?"}, blocking=False)
            runtime.human.approve(request_id, {"approved": True, "answer": "yes"})
        else:
            request_id = presenter.publish(pid, "visible", DataFlowContext())
        settled = runtime.human.get(request_id)
        saved = []
        original_call = ProtectedOperation.call

        def take_snapshot(operation, phase, function, /, *args, **kwargs):
            if operation.contract.name == "primitive.human.write":
                assert not runtime.store.conn.in_transaction
                with closing(sqlite3.connect(snapshot)) as target:
                    runtime.store.conn.backup(target)
                saved.append(operation.effect_id)
            return original_call(operation, phase, function, *args, **kwargs)

        monkeypatch.setattr(ProtectedOperation, "call", take_snapshot)
        if view == "cli_legacy_display":
            start = runtime.protected_operations.start

            def legacy_display(contract, invocation, *, provider):
                original = dict(invocation.observation)
                del original["purpose"]
                return start(contract, replace(invocation, canonical_args=original, observation=original), provider=provider)

            monkeypatch.setattr(runtime.protected_operations, "start", legacy_display)
        if view.endswith("_display"):
            assert presenter.display(pid, "visible", DataFlowContext()) == "visible"
        else:
            kind = view.split("_")[0]
            assert runtime.human.present_request_view(settled, presentation=kind, provider=presenter.provider)
        assert len(saved) == 1

    with closing(Runtime.open(snapshot)) as reopened:
        assert reopened.store.get_external_effect(saved[0]) is None
        assert reopened.human.get(request_id) == settled


def test_unbound_prepared_output_is_refused():
    from types import SimpleNamespace

    with workspace_runtime() as (runtime, _):
        effect = SimpleNamespace(
            effect_id="unbound", provider_metadata={"context": {"request_kind": "output", "chars": 5}},
            canonical_args_hash=None,
        )
        with pytest.raises(ValidationError, match="missing request identity"):
            runtime.human.recover_prepared_output(effect)


@pytest.mark.parametrize("approve", [True, False])
def test_sealed_output_presents_its_current_release_card(tmp_path, monkeypatch, approve):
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
        assert not runtime.human.pending()
        # A new presentation owns a separate release; it cannot consume or
        # inherit the TUI's decision (including its readable answer).
        recheck = runtime.human.present_request_view(
            runtime.human.get(rid), presentation="gui", provider=presenter.provider,
        )
        assert recheck["payload"]["release_required"]
        assert recheck["release_request_id"] != release["request_id"]
        assert "private?" not in json.dumps(recheck)
        assert "private annotation" not in json.dumps(recheck)


def test_terminal_history_withholds_unreleased_output_without_opening_a_request(tmp_path, monkeypatch):
    from agent_libos.api.tui.controller import Workbench
    from tests.runtime.test_tui_controller import _runtime

    monkeypatch.setattr(Workbench, "_schedule", lambda *_args: None)
    with _runtime(tmp_path) as (runtime, history), closing(Workbench(runtime, history)) as bench:
        bench.set_trust(True)
        turn = bench.submit("finish reply")
        pid = history.get_turn(turn).pid
        sink = f"human:{runtime.config.runtime.default_human}:{runtime.config.runtime.terminal_channel}"
        rule = SinkTrustRule(pattern=sink, trust_level=SinkTrustLevel.TRUSTED, max_sensitivity="secret")
        runtime.data_flow.register_sink_trust(rule, actor="test.host", require_capability=False)
        bench.presentation.publish(pid, "classified reply", DataFlowContext(labels=DataLabels(sensitivity="secret")))
        bench.stop()
        runtime.data_flow.register_sink_trust(replace(rule, trust_level=SinkTrustLevel.CONDITIONAL),
                                             actor="test.host", replace=True, require_capability=False)
        for _ in range(2):
            view = bench.snapshot()
            assert "classified reply" not in json.dumps(view)
            assert not view["requests"]
            assert any(item["text"] == "Protected or unavailable output" for item in view["items"])
        assert not runtime.human.pending()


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


def test_assistant_markdown_decodes_only_to_inert_terminal_text() -> None:
    from io import StringIO
    from rich.console import Console
    from agent_libos.api.tui.ui_markdown import assistant_markdown

    source = ("# Status\n\n1. **Done** and `value` · &#x202e;\n"
              "2. [guide](https://example.invalid/doc) ![screen](file:///private/image.png)\n\n"
              "```python\nprint('[link=unused]literal[/link]')\n```\n\n"
              "Control \x1b[31m")
    result = assistant_markdown(source)
    assert "1. Done and value" in result.plain
    assert "guide (https://example.invalid/doc)" in result.plain
    assert "private/image.png" in result.plain
    assert r"\u202e" in result.plain and "\u202e" not in result.plain
    assert r"\x1b[31m" in result.plain and "[link=unused]literal[/link]" in result.plain
    assert "python\nprint" in result.plain
    buffer = StringIO()
    Console(file=buffer, force_terminal=True, color_system="standard").print(result)
    assert "\x1b]" not in buffer.getvalue()
    code = result.plain.index("print")
    assert any(code <= span.start < span.end <= len(result) for span in result.spans)


def test_assistant_markdown_code_panels_and_quotes_stay_inert() -> None:
    from io import StringIO
    from rich.console import Console
    from agent_libos.api.tui.ui_markdown import assistant_markdown

    source = ("Before\n\n>\n\n> quoted [b]markup[/b] \x1b]8;;https://example.invalid\x07link &#x202e;\n> second line\n\n"
              "```diff\n+ added \x1b[2J\n- removed \u202e &#x202e;\n```\n\nAfter")
    plain = assistant_markdown(source).plain
    panel = assistant_markdown(source, code_background="#1e1e1e")
    assert plain.startswith("Before\n\n▎\n\n▎ quoted [b]markup[/b]") and "▎ second line" in plain
    assert r"\x1b]8;;" in plain and r"\x1b[2J" in plain and "\x1b" not in plain
    assert "\u202e" not in panel.plain and panel.plain.count(r"\u202e") == 2 and "removed" in panel.plain
    assert "&#x202e;" in panel.plain  # fenced code is never entity-decoded
    assert panel.plain == plain
    buffer = StringIO()
    Console(file=buffer, force_terminal=True, color_system="truecolor").print(panel)
    assert "\x1b]" not in buffer.getvalue() and "\x1b[2J" not in buffer.getvalue()


def test_code_panel_preserves_short_lines_next_to_a_long_line() -> None:
    from agent_libos.api.tui.ui_markdown import assistant_markdown

    code = "\n".join(["x" * 2048, *["short"] * 100])
    panel = assistant_markdown(f"```\n{code}\n```", code_background="#1e1e1e")
    assert panel.plain == code
    assert any(span.style == "on #1e1e1e" for span in panel.spans)


def test_file_picker_releases_paths_and_truncation_together(tmp_path, monkeypatch):
    from agent_libos.api.tui.controller import Workbench
    from agent_libos.api.tui.workspace import FileMatches
    from tests.runtime.test_tui_controller import _runtime

    with _runtime(tmp_path) as (rt, history), closing(Workbench(rt, history)) as bench:
        bench.set_trust(True)
        matches = FileMatches(("目录/sample.txt",), True, DataFlowContext(labels=DataLabels(sensitivity="secret")))
        monkeypatch.setattr(bench, "_find_files", lambda pid, query: matches)
        human = rt.config.runtime.default_human
        sink = f"human:{human}:{rt.config.runtime.terminal_channel}"
        rule = SinkTrustRule(pattern=sink, trust_level=SinkTrustLevel.TRUSTED, max_sensitivity="normal")
        rt.data_flow.register_sink_trust(rule, actor="test.host", require_capability=False)
        with pytest.raises(CapabilityDenied):
            bench.file_choices("sample")
        rt.data_flow.register_sink_trust(replace(rule, max_sensitivity="secret"), actor="test.host",
                                         replace=True, require_capability=False)
        choices = bench.file_choices("sample")
        assert choices == {"paths": ["目录/sample.txt"], "truncated": True}
        digest = sha256(json.dumps(choices, ensure_ascii=False).encode()).hexdigest()
        assert any(row.action == "human.tui.display" and row.decision.get("sha256") == digest
                   for row in rt.audit.trace())
        assert any(event.type == EventType.HUMAN_OUTPUT and event.payload.get("sha256") == digest
                   for event in rt.events.list(target=f"human:{human}"))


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


def test_tool_detail_refresh_marker_requires_its_exact_approved_release(tmp_path, monkeypatch):
    from agent_libos.api.tui.controller import Workbench
    from tests.runtime.test_tui_controller import _runtime

    with _runtime(tmp_path) as (rt, history), closing(Workbench(rt, history)) as bench:
        bench.set_trust(True)
        monkeypatch.setattr(bench, "_schedule", lambda _turn: None)
        turn_id = bench.submit("review the result")
        pid = history.get_turn(turn_id).pid
        op = rt.operations.start(kind="tool_call", name="tool.edit_text_file", actor=pid, pid=pid)
        rt.operations.finish("succeeded", operation_id=op.operation_id)
        flow = DataFlowContext(labels=DataLabels(sensitivity="secret"))
        monkeypatch.setattr(bench._feedback, "read", lambda _session, _op: ("succeeded", "private receipt", flow))
        sink = f"human:{rt.config.runtime.default_human}:{rt.config.runtime.terminal_channel}"
        rt.data_flow.register_sink_trust(
            SinkTrustRule(pattern=sink, trust_level=SinkTrustLevel.CONDITIONAL, max_sensitivity="secret"),
            actor="test.host", require_capability=False,
        )
        assert bench.tool_detail(op.operation_id) == "Protected tool result"
        snapshot = bench.snapshot()
        assert "private receipt" not in json.dumps(snapshot)
        step = next(item for item in snapshot["items"] if item["id"] == op.operation_id)
        assert "detail_release" not in step
        card, = snapshot["requests"]
        bench.respond(card["id"], "approve")
        step = next(item for item in bench.snapshot()["items"] if item["id"] == op.operation_id)
        assert step["detail_release"] == card["request_id"]
        assert bench.tool_detail(op.operation_id) == "succeeded\nprivate receipt"
        assert "detail_release" not in next(item for item in bench.snapshot()["items"] if item["id"] == op.operation_id)

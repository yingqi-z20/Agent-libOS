"""Previously visible process context still needs clearance at the next model Sink."""

from dataclasses import replace
from contextlib import closing
from types import SimpleNamespace
import pytest

from agent_libos.api import cli
from agent_libos.api.interactive_coding import can_retry_model
from agent_libos.models import ObjectMetadata, ObjectType, ProcessStatus, SinkTrustLevel, SinkTrustRule
from agent_libos.models.exceptions import ProcessError
from tests.providers.test_interactive_coding_entrypoints import ReplyAndWait
from tests.providers.test_tui_workbench import _until, _workbench


@pytest.mark.parametrize("restrict_before_capture", [True, False])
def test_cli_history_goal_requires_current_model_clearance(tmp_path, restrict_before_capture):
    from agent_libos import Runtime
    from agent_libos.api.cli_coding_turns import CliCodingTurns
    from agent_libos.api.interactive_coding import restart_coding
    from agent_libos.models import ObjectOwnerKind
    from agent_libos.substrate import LocalResourceProviderSubstrate

    with closing(Runtime.open("local", substrate=LocalResourceProviderSubstrate(tmp_path))) as rt:
        pid = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="prior request")
        profile = rt.process.get(pid).llm_profile_id
        admin = rt.process.spawn(goal="configure model clearance", capabilities=[
            {"resource": rt.config.data_flow.registry_resource, "rights": ["admin"]}])

        def restrict():
            rt.data_flow.register_sink_trust(SinkTrustRule(
                pattern=f"llm:{profile}", trust_level=SinkTrustLevel.TRUSTED, max_sensitivity="public",
                identity_sha256=rt.llms.profile_identity_sha256(profile),
            ), actor=admin, replace=True)

        with closing(CliCodingTurns(rt, ":memory:", "owner", "human")) as journal:
            if restrict_before_capture:
                restrict()
            journal.observe(pid)
            held = rt.store.list_object_oids_owned_by(ObjectOwnerKind.RUNTIME, journal._goal_owner)
            assert len(held) == (0 if restrict_before_capture else 1)
            if not restrict_before_capture:
                restrict()
            rt.process.cancel(pid, "previous work stopped")
            fresh = restart_coding(rt, pid, "next task", "owner", "human")
            journal.observe(fresh)
            roots = rt.process.get(fresh).memory_view.roots
            assert [rt.memory.get_object(fresh, root).payload for root in roots] == [{"text": "next task"}]
            assert rt.store.list_audit(actor=admin, target=f"llm:{profile}", action="data_flow.sink_trust.register")


@pytest.mark.parametrize("limited", ["workspace", "file", "git"])
def test_cli_observation_preserves_finite_read_grants(tmp_path, limited):
    from agent_libos import Runtime
    from agent_libos.substrate import LocalResourceProviderSubstrate

    (tmp_path / "input.txt").write_bytes(b"task input")
    with closing(Runtime.open("local", substrate=LocalResourceProviderSubstrate(tmp_path))) as rt:
        workspace = rt.filesystem.workspace_resource()
        file = rt.filesystem.resource_for("input.txt")
        git = rt.git.repository_resource
        finite_resource = {"workspace": workspace, "file": file, "git": git}[limited]
        grants = [{"resource": resource, "rights": ["read"]} for resource in (workspace, git)
                  if resource != finite_resource]
        grants.append({"resource": finite_resource, "rights": ["read"], "uses_remaining": 1})
        pid = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="Read the input", capabilities=grants)
        cap, = [c for c in rt.capability.capabilities_for(pid) if c.uses_remaining is not None]
        args = SimpleNamespace(db="local", message_channel="human")
        with closing(cli._observe_cli_coding_turn(rt, args, {"pid": pid}, "owner")):
            assert rt.capability.inspect(cap.cap_id)["uses_remaining"] == 1
            assert not any(cap.cap_id in row.capability_refs for row in rt.store.list_audit(action="capability.reserve_use"))
            assert rt.filesystem.read_bytes(pid, "input.txt", cwd=".", max_bytes=20).content == b"task input"
            if limited != "git":
                assert rt.capability.inspect(cap.cap_id)["uses_remaining"] == 0


def test_retry_checks_current_host_pause_and_refuses_a_stale_failure(tmp_path, capsys):
    from agent_libos import Runtime
    from agent_libos.substrate import LocalResourceProviderSubstrate
    from tests.runtime.test_resource_budgets import TransientThenSuccessClient

    with closing(Runtime.open("local", substrate=LocalResourceProviderSubstrate(tmp_path))) as rt:
        pid = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="Check the files")
        rt.llm.client = TransientThenSuccessClient()
        rt.run_until_idle(pids=[pid])
        paused = rt.process.get(pid)
        assert can_retry_model(rt, paused)
        state = {"pid": pid}
        cli._handle_interactive_line(rt, "/retry", state, "owner", "human", [])
        assert rt.process.get(pid).status == ProcessStatus.RUNNABLE

        rt.process.pause_for_host_resume(pid, "Human operation needs manual reconciliation")
        assert not can_retry_model(rt, rt.process.get(pid))
        with pytest.raises(ProcessError, match="state changed"):
            rt.process.resume(pid, expected_state_generation=paused.state_generation)
        cli._handle_interactive_line(rt, "/retry", state, "owner", "human", [])
        assert "No interrupted model request" in capsys.readouterr().err
        assert rt.process.get(pid).status == ProcessStatus.PAUSED
        assert rt.store.list_audit(actor=pid, action="llm.action_retryable_failure")[0].decision["retryable"]
        assert len(rt.store.list_llm_calls(pid)) == 1


def test_switching_a_parked_pid_checks_secret_history_before_new_provider_call(tmp_path):
    root, state = tmp_path / "repo", tmp_path / "host"
    root.mkdir()
    state.mkdir(mode=0o700)
    with _workbench(root, state) as (bench, runtime):
        bench.set_trust(True)
        runtime.llm.client = ReplyAndWait()
        initial = bench.submit("Complete the first request.")
        _until(bench, lambda s: not s["busy"])
        assert bench.history.get_turn(initial).status == "awaiting_input"
        pid = bench.history.get_turn(initial).pid
        secret = runtime.memory.create_object(pid, ObjectType.MESSAGE, {"content": "private prior context"},
                                             metadata=ObjectMetadata(sensitivity="secret"))
        runtime.process.add_handle_to_process_view(pid, secret)
        model = ReplyAndWait()
        profile = runtime.llms.profile(runtime.config.llm.default_profile_id)
        runtime.llms.register_profile("restricted", replace(profile, model="restricted-test"))
        runtime.llms.set_test_client("restricted", model)
        runtime.data_flow.register_sink_trust(
            SinkTrustRule(pattern="llm:restricted", trust_level=SinkTrustLevel.UNTRUSTED, max_sensitivity="normal"),
            actor="test.host", require_capability=False)
        bench.select_model("restricted")
        turn = bench.submit("Continue.")
        _until(bench, lambda s: not s["busy"])
        assert bench.history.get_turn(turn).pid == pid
        assert runtime.process.get(pid).llm_profile_id == "restricted"
        assert not model.prompts
        rows = runtime.store.list_audit(actor=pid)
        assert any("data_flow" in r.action and r.decision.get("outcome") == "deny" for r in rows)

from __future__ import annotations

import asyncio
from contextlib import closing
from pathlib import Path

import pytest

from agent_libos import Runtime
from agent_libos.models import ChildProcessWait, EventType, ProcessStatus, ResourceBudget, ResourceUsage
from agent_libos.models.exceptions import ProcessRevisionConflict


class TestBoundedScheduler:
    def test_removed_pid_yields_its_remaining_budget_to_new_scope(self) -> None:
        with closing(Runtime.open(":memory:")) as runtime:
            first = runtime.process.spawn(goal="first selection")
            second = runtime.process.spawn(goal="second selection")
            scope = [first]

            def quantum(pid: str) -> str:
                if pid == first:
                    scope[:] = [second]
                else:
                    runtime.process.exit(pid)
                return pid

            results = runtime.scheduler.run_until_idle(quantum, max_quanta=2, pids=lambda: scope)
            assert sorted(results) == sorted([first, second])
            assert runtime.process.get(first).status == ProcessStatus.RUNNABLE

    def test_workbench_advances_child_spawned_and_waited_in_one_quantum(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from agent_libos.api.tui.controller import Workbench
        from agent_libos.api.tui.history import History
        from agent_libos.substrate import LocalResourceProviderSubstrate

        children: list[str] = []
        child_quanta: list[str] = []
        substrate = LocalResourceProviderSubstrate(tmp_path)
        with (closing(Runtime.open(":memory:", substrate=substrate)) as runtime,
              closing(History(tmp_path, ":memory:")) as history):
            foreign = runtime.process.spawn(goal="another session")
            runtime.scheduler.poll_interval_s = 0.001

            async def quantum(pid: str):
                if pid in children:
                    child_quanta.append(pid)
                    if len(child_quanta) == 2:
                        runtime.process.exit(pid)
                elif children:
                    runtime.process.exit(pid)
                else:
                    child = runtime.process.spawn_child(pid, "waited work")
                    children.append(child)
                    process = runtime.process.get(pid)
                    runtime.process_transitions.transition(
                        pid, ProcessStatus.WAITING_EVENT, expected_revision=process.revision,
                        expected_status=process.status, wait_state=ChildProcessWait(child_pid=child),
                    )
                    async with asyncio.timeout(10):
                        while runtime.process.get(child).status != ProcessStatus.EXITED:
                            await asyncio.sleep(runtime.scheduler.poll_interval_s)
                return {"pid": pid}

            monkeypatch.setattr(runtime, "arun_process_once", quantum)
            with closing(Workbench(runtime, history)) as workbench:
                workbench.set_trust(True)
                turn = workbench.submit("wait for the child")
                workbench._worker.submit(lambda: None).result(timeout=30)
                assert history.get_turn(turn).status == "exited"
                assert len(children) == 1
                assert child_quanta == children * 2
                assert runtime.process.get(foreign).status == ProcessStatus.RUNNABLE

    def test_bounded_run_spends_unblock_quantum_for_waited_child(self) -> None:
        runtime = Runtime.open("local")
        try:
            runtime.scheduler.poll_interval_s = 0.001
            parent = runtime.process.spawn(image="base-agent:v0", goal="parent")
            state: dict[str, str] = {}

            async def quantum(pid: str):
                if pid == parent:
                    child = state.get("child")
                    if child is None:
                        child = runtime.process.spawn_child(
                            parent,
                            goal="child",
                            resource_budget=ResourceBudget(max_tool_calls=0, max_child_processes=None),
                        )
                        state["child"] = child
                    process = runtime.process.get(parent)
                    runtime.process_transitions.transition(
                        parent,
                        ProcessStatus.WAITING_EVENT,
                        expected_revision=process.revision,
                        expected_status=process.status,
                        wait_state=ChildProcessWait(child_pid=child),
                    )
                    while runtime.process.get(child).status not in runtime.process.TERMINAL_STATUSES:
                        await asyncio.sleep(runtime.scheduler.poll_interval_s)
                    return {"pid": pid, "done": "parent"}
                runtime.process.exit(pid)
                return {"pid": pid, "done": "child"}

            results = asyncio.run(asyncio.wait_for(runtime.scheduler.arun_until_idle(quantum, max_quanta=1), timeout=1.0))

            assert {item["done"] for item in results if isinstance(item, dict) and "done" in item} == {
                "parent",
                "child",
            }
        finally:
            runtime.close()

    def test_bounded_run_cancels_unresolved_blocked_quantum(self) -> None:
        runtime = Runtime.open("local")
        try:
            runtime.scheduler.poll_interval_s = 0.001
            parent = runtime.process.spawn(image="base-agent:v0", goal="parent")
            state: dict[str, str] = {}

            async def quantum(pid: str):
                if pid == parent:
                    child = state.get("child")
                    if child is None:
                        child = runtime.process.spawn_child(
                            parent,
                            goal="child",
                            resource_budget=ResourceBudget(max_tool_calls=0, max_child_processes=None),
                        )
                        state["child"] = child
                    process = runtime.process.get(parent)
                    runtime.process_transitions.transition(
                        parent,
                        ProcessStatus.WAITING_EVENT,
                        expected_revision=process.revision,
                        expected_status=process.status,
                        wait_state=ChildProcessWait(child_pid=child),
                    )
                    while runtime.process.get(child).status not in runtime.process.TERMINAL_STATUSES:
                        await asyncio.sleep(runtime.scheduler.poll_interval_s)
                    return {"pid": pid, "done": "parent"}
                await asyncio.sleep(60)
                return {"pid": pid, "done": "child"}

            asyncio.run(asyncio.wait_for(runtime.scheduler.arun_until_idle(quantum, max_quanta=1), timeout=1.0))

            records = [record for record in runtime.audit.trace() if record.action == "scheduler.process_task_cancelled"]
            assert records
            assert runtime.process.get(parent).status != ProcessStatus.RUNNING
            child = state.get("child")
            if child is not None:
                assert runtime.process.get(child).status != ProcessStatus.RUNNING
        finally:
            runtime.close()


@pytest.mark.parametrize("sender", ["host", "parent"])
@pytest.mark.parametrize("worker_action", ["charge", "replace_lease"])
def test_cancellation_uses_latest_revision_of_observed_lease(
    monkeypatch: pytest.MonkeyPatch, sender: str, worker_action: str
) -> None:
    runtime = Runtime.open("local")
    try:
        parent = runtime.process.spawn(goal="cancel a running child")
        child = runtime.process.spawn_child(parent, goal="finish a quantum")
        lease = runtime.store.claim_execution(child, owner_id="worker")
        assert lease is not None

        # Place a worker commit between the signal's first read and its transaction.
        ownership_locked = runtime.memory.ownership_locked

        def finish_worker_step():
            monkeypatch.setattr(runtime.memory, "ownership_locked", ownership_locked)
            if worker_action == "charge":
                runtime.resources.charge(child, ResourceUsage(runtime_seconds=0.25), source="scheduler.quantum")
            else:
                assert runtime.store.complete_execution(lease)
                assert runtime.store.claim_execution(child, owner_id="next-worker") is not None
            return ownership_locked()

        monkeypatch.setattr(runtime.memory, "ownership_locked", finish_worker_step)

        def cancel() -> None:
            if sender == "host":
                runtime.process.cancel(child, "budget exhausted")
            else:
                runtime.process.signal_child(parent, child, "cancel", reason="budget exhausted")

        if worker_action == "charge":
            cancel()
            process = runtime.process.get(child)
            assert process.status == ProcessStatus.KILLED
            assert process.execution_lease_id is None
            assert process.resource_usage.runtime_seconds == 0.25
        else:
            with pytest.raises(ProcessRevisionConflict):
                cancel()
            process = runtime.process.get(child)
            assert process.status == ProcessStatus.RUNNING
            assert process.execution_owner_id == "next-worker"
            assert process.execution_lease_id != lease.lease_id

        expected_signals = ["cancel"] if worker_action == "charge" else []
        assert [
            event.payload["signal"] for event in runtime.events.list(target=child)
            if event.type == EventType.PROCESS_SIGNAL
        ] == expected_signals
        assert [
            record.decision["signal"] for record in runtime.audit.trace(target=f"process:{child}")
            if record.action in {"process.signal", "process.signal_child"}
        ] == expected_signals
    finally:
        runtime.close()

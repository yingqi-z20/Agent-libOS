from contextlib import closing
from dataclasses import replace

from agent_libos import Runtime
from agent_libos.config import DEFAULT_CONFIG
from agent_libos.models import OperationKind, OperationOutcome, OperationRecord, OperationState
from agent_libos.substrate import LocalResourceProviderSubstrate
from agent_libos.tools.coding_feedback import coding_verification
from agent_libos.utils.ids import new_id, utc_now


def test_command_receipts_survive_other_operations_and_track_child_edits(tmp_path):
    config = replace(DEFAULT_CONFIG, runtime=replace(
        DEFAULT_CONFIG.runtime, operation_recovery_page_size=2, operation_recovery_page_hard_limit=2,
    ))
    with closing(Runtime.open(":memory:", substrate=LocalResourceProviderSubstrate(tmp_path), config=config)) as rt:
        parent = rt.process.spawn(goal="check changes")
        rt.capability.grant(parent, "process:spawn", ["write"], issued_by="test")
        child = rt.process.fork(parent, goal="edit source")
        other = rt.process.spawn(goal="unrelated task")
        for actor in (parent, child, other):
            rt.filesystem.grant_workspace(actor, ["read", "write"], issued_by="host")

        def command() -> str:
            instant, op = utc_now(), new_id("op")
            rt.store.insert_operation(OperationRecord(
                operation_id=op, root_operation_id=op, parent_operation_id=None, kind=OperationKind.TOOL_CALL,
                name="tool.run_shell_command", actor=parent, pid=parent, state=OperationState.TERMINAL,
                outcome=OperationOutcome.SUCCEEDED, started_at=instant, updated_at=instant, completed_at=instant,
            ))
            return op

        rt.filesystem.write_text(parent, "source", "one")
        first = command()
        rt.filesystem.write_text(other, "other", "separate")
        assert coding_verification(rt, parent)[0]["timing"] == "after_latest_edit"
        rt.filesystem.write_text(child, "source", "two")
        rt.process.exit(child)
        for _ in range(3):
            rt.filesystem.read_text(parent, "source", max_bytes=16)
        assert [(r["receipt_id"], r["timing"]) for r in coding_verification(rt, parent)] == [
            (first, "before_latest_edit"),
        ]
        last = command()
        assert [(r["receipt_id"], r["timing"]) for r in coding_verification(rt, parent)] == [
            (first, "before_latest_edit"), (last, "after_latest_edit"),
        ]

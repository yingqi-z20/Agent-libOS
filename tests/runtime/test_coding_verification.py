from contextlib import closing
from dataclasses import replace

from agent_libos import Runtime
from agent_libos.config import DEFAULT_CONFIG
from agent_libos.models import OperationKind, OperationOutcome, OperationRecord, OperationState
from agent_libos.skills.builtin_catalog import get_builtin_skill_catalog
from agent_libos.substrate import LocalResourceProviderSubstrate
from agent_libos.tools.coding_feedback import coding_verification
from agent_libos.utils.ids import new_id, utc_now
from tests.support.checkpoints import ClassifiedShellProvider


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
        # An independently dispatched subprocess can modify source without a
        # filesystem primitive. Its exit code says nothing about those bytes.
        rt.audit.record(actor=parent, action="primitive.shell.run", target="shell:local",
                        decision={"returncode": 0})
        assert coding_verification(rt, parent)[-1]["timing"] == "workspace_change_unknown"
        checked_again = command()
        assert coding_verification(rt, parent)[-1]["receipt_id"] == checked_again
        assert coding_verification(rt, parent)[-1]["timing"] == "after_latest_edit"


def test_later_child_shell_preserves_exit_code_and_changes_verification_timing(tmp_path):
    substrate = LocalResourceProviderSubstrate(tmp_path)
    substrate.shell = ClassifiedShellProvider()
    with closing(Runtime.open(":memory:", substrate=substrate)) as rt:
        root = rt.process.spawn(image=rt.config.runtime.coding_image_id, goal="check source")
        rt.filesystem.grant_workspace(root, ["read", "write"], issued_by="host")
        rt.filesystem.write_text(root, "source", "new content")
        rt.capability.grant(root, "process:spawn", ["write"], issued_by="host")
        child = rt.process.fork(root, goal="inspect the workspace")
        for actor in (root, child):
            rt.shell.grant_policy(actor, rt.config.shell.allowlist_auto_else_ask_level, issued_by="host")
        catalog = get_builtin_skill_catalog()
        skill = catalog.get(catalog.skill_for_tool("run_shell_command"))
        assert rt.tools.call(root, "activate_skill", {
            "skill_id": skill.name, "expected_package_sha256": skill.package_sha256,
        }).ok
        args = {"argv": ["git", "status", "--short"]}
        assert rt.tools.call(root, "run_shell_command", args).ok
        first, = coding_verification(rt, root)
        assert first["timing"] == "after_latest_edit"
        rt.shell.run(child, args["argv"])
        earlier, = coding_verification(rt, root)
        assert (earlier["receipt_id"], earlier["status"], earlier["exit_code"], earlier["timing"]) == (
            first["receipt_id"], "succeeded", 0, "workspace_change_unknown",
        )
        assert rt.tools.call(root, "run_shell_command", args).ok
        rechecked = coding_verification(rt, root)[-1]
        assert rechecked["receipt_id"] != earlier["receipt_id"]
        assert rechecked["timing"] == "after_latest_edit"

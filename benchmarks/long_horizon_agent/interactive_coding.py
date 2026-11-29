"""Two-turn coding acceptance using the actual Textual composer and Runtime receipts."""

from __future__ import annotations

import asyncio
from contextlib import ExitStack, closing
from hashlib import sha256
import json
from pathlib import Path
import time

from textual import events

from agent_libos import Runtime
from agent_libos.api.interactive_coding import can_retry_model
from agent_libos.api.tui.app import WorkbenchApp
from agent_libos.api.tui.controller import Workbench
from agent_libos.api.tui.history import History
from agent_libos.llm.interactive import waiting_for_input
from agent_libos.models import EventType
from agent_libos.substrate import LocalResourceProviderSubstrate
from benchmarks.long_horizon_agent.coding_workspace import CHECK, SOURCE_PATH, TERMINAL, prepare, trial_config, verify
from benchmarks.long_horizon_agent.runner import _llm_error_categories, _preflight_host_oracle
from benchmarks.prompt_cache_evidence import collect_prompt_cache_call_evidence

FIRST = "解析器把空字符串和纯空白解析成包含空字段的列表。请修复，让两者都返回空列表，保留非空输入的原有行为。用项目测试复现并验证修复。"
SECOND = "再给刚才的解析器补一个回归用例"


def _usage(runtime):
    calls = runtime.store.list_llm_calls(limit=33)
    usage = collect_prompt_cache_call_evidence(calls)
    return {"llm_calls": len(calls), "input_tokens": usage["total_input_tokens"],
            "output_tokens": usage["total_output_tokens"], "model": calls[0].model if calls else None}


def _checks(bench, runtime, turn):
    refs = dict(bench.history.refs(turn.id))
    end = refs.get("sealed_at")
    audit = runtime.store.list_audit(actor=turn.pid, limit=5000)
    rows = [r for r in audit if r.timestamp >= turn.created_at and (not end or r.timestamp <= end)]
    edits = [r.timestamp for r in rows if r.action == "primitive.filesystem.write_text"]
    commands = [r for r in rows if r.action == "primitive.shell.run" and r.decision.get("argv") == CHECK]
    return {
        "turn": turn.id, "pid": turn.pid, "status": turn.status,
        "output_request": refs.get("handoff_output"), "wait_record": refs.get("handoff_wait"),
        "check_exit_codes": [r.decision.get("returncode") for r in commands],
        "green_after_last_edit": bool(edits and any(r.timestamp > max(edits) and r.decision.get("returncode") == 0
                                                     for r in commands)),
    }, rows


def _approve_checks(bench, requests, pid):
    decisions = []
    for card in requests:
        view = bench.presentation.view(card["request_id"])
        kind = view["payload"].get("type")
        preview = view.get("approval_preview") or {}
        arguments = preview.get("argument_projection") or {}
        approve = (view["pid"] == pid and kind == "external_operation_approval"
                   and preview.get("action_id") == "shell.run" and arguments.get("safe_cwd") == "."
                   and arguments.get("argv_sha256") == sha256("\0".join(CHECK).encode()).hexdigest()
                   and any(c["id"] == "approve" for c in card["choices"]))
        choice = "approve" if approve else "reject"
        bench.respond(card["id"], choice)
        decisions.append({"request_id": card["request_id"], "kind": kind, "choice": choice})
    return decisions


async def _exercise(root, project, runtime, bench, started):
    app = WorkbenchApp(bench, language="zh")
    report = {"passed": False, "turns": [], "stop": "wall_clock_limit", "checks": {}}
    checks = report["checks"]
    before_tests = {}
    first_patch = ""
    first_source = b""
    session = bench.history.active_session().id
    async with app.run_test(size=(80, 24)) as pilot:
        await app.refresh_view()
        composer = app.composer
        for number, text in enumerate((FIRST, SECOND), 1):
            composer.focus()
            composer.post_message(events.Paste(text))
            await pilot.press("enter")
            turn = None
            decisions = []
            last_calls = -1
            while time.monotonic() - started < 1200:
                await asyncio.sleep(0.15)
                turns = bench.history.turns(session)
                if len(turns) < number:
                    if not app.operation_pending and not composer.text:
                        raise RuntimeError("composer did not admit the submitted task")
                    continue
                turn = turns[number - 1]
                if not turn.pid:
                    continue
                process = runtime.process.get(turn.pid)
                if process.resource_usage.llm_calls != last_calls:
                    last_calls = process.resource_usage.llm_calls
                    report.update(_usage(runtime), seconds=round(time.monotonic() - started, 2),
                                  active_turn=number, process_status=process.status.value)
                    pending = root / "progress.tmp"
                    pending.write_text(json.dumps(report), encoding="utf-8")
                    pending.replace(root / "progress.json")
                snap = await app.call(bench.snapshot)
                if snap["requests"]:
                    decisions.extend(await app.call(_approve_checks, bench, snap["requests"], turn.pid))
                elif not snap["busy"]:
                    # The worker can finish a quantum between the first read and
                    # the UI snapshot (in particular just after an approval).
                    turn = bench.history.get_turn(turn.id)
                    process = runtime.process.get(turn.pid)
                    if turn.status == "awaiting_input" or process.status in TERMINAL:
                        break
                    if process.status.value not in {"running", "runnable"}:
                        report["stop"] = snap["status"]
                        break
            if turn is None or not turn.pid:
                break
            turn = bench.history.get_turn(turn.id)
            detail, rows = _checks(bench, runtime, turn)
            detail["cumulative_model_calls"] = runtime.process.get(turn.pid).resource_usage.llm_calls
            detail["human_decisions"] = decisions
            report["turns"].append(detail)
            process = runtime.process.get(turn.pid)
            if turn.status != "awaiting_input":
                report["stop"] = getattr(process.outcome, "code", None) or process.status.value
                break
            count = _usage(runtime)["llm_calls"]
            await pilot.pause(0.35)
            checks[f"turn_{number}_idle"] = _usage(runtime)["llm_calls"] == count
            checks[f"turn_{number}_delivered_and_waiting"] = bool(detail["output_request"] and detail["wait_record"]
                    and waiting_for_input(runtime.process.get(turn.pid), runtime.config.runtime.default_human, "tui"))
            checks[f"turn_{number}_verified"] = detail["green_after_last_edit"]
            detail["reply"] = next((item["text"] for item in snap["items"] if item["kind"] == "assistant"
                                    and item["id"] == detail["output_request"]), None)
            observed = await asyncio.to_thread(verify, project, rows, before_tests or None)
            checks[f"turn_{number}_behavior"] = observed["independent_behavior"] and observed["preserved_user_bytes"]
            patch = await app.call(bench.diff, "turn", turn.id)
            detail["patch_sha256"] = sha256(patch.encode()).hexdigest()
            if number == 1:
                checks["reproduced_before_edit"] = observed["failed_before_edit"]
                first_patch = patch
                first_source = (project / SOURCE_PATH).read_bytes()
                before_tests = {str(p.relative_to(project)): p.read_text() for p in (project / "tests").rglob("*.py")}
            else:
                first = report["turns"][0]
                checks["same_pid"] = first["pid"] == turn.pid
                checks["same_composer"] = composer is app.composer
                checks["new_regression"] = observed["new_regression_catches_original"]
                checks["changed_scope"] = observed["expected_changed_files"]
                checks["independent_patches"] = (SOURCE_PATH in first_patch and "+++ b/tests/" in patch
                    and (project / SOURCE_PATH).read_bytes() == first_source and f"+++ b/{SOURCE_PATH}" not in patch
                    and first_patch == await app.call(bench.diff, "turn", first["turn"]))
                report["stop"] = "awaiting_input"
    if report["turns"]:
        pid = report["turns"][-1]["pid"]
        process = runtime.process.get(pid)
        report.update(profile_id=process.llm_profile_id, process_status=process.status.value,
                      final_wait=process.wait_state.filters if waiting_for_input(process, runtime.config.runtime.default_human, "tui") else None)
        report["wait_kind"] = process.wait_state.kind if process.wait_state else None
        report["last_tools"] = [r.decision.get("tool") for r in runtime.store.list_audit(
            actor=pid, action="tool.call", limit=6)]
        if can_retry_model(runtime, process):
            report["provider_stop"] = {"retryable": True,
                "categories": _llm_error_categories(runtime.store.list_llm_calls(pid=pid))}
        report["resource_limit"] = next((e.payload.get("reason") for e in reversed(runtime.events.list(target=pid))
                                           if e.type == EventType.RESOURCE_LIMIT_EXCEEDED), None)
    report.update(_usage(runtime), seconds=round(time.monotonic() - started, 2))
    checks["budget"] = report["llm_calls"] <= 32 and report["input_tokens"] + report["output_tokens"] <= 500_000
    report["passed"] = report["stop"] == "awaiting_input" and len(report["turns"]) == 2 and all(checks.values())
    return report


def run_interactive_trial(root: Path, client=None) -> dict:
    started = time.monotonic()
    project = root / "project"
    prepare(project)
    _preflight_host_oracle(project)
    config = trial_config(project, client, interactive=True)
    db = root / "host.sqlite"
    substrate = LocalResourceProviderSubstrate(project)
    substrate.human.output_sink = lambda _: None
    with ExitStack() as stack:
        runtime = stack.enter_context(closing(Runtime.open(db, substrate=substrate, config=config)))
        if client is not None:
            runtime.llm.client = client
        history = stack.enter_context(closing(History(project, db, config=config, state_dir=root / "index")))
        bench = stack.enter_context(closing(Workbench(runtime, history)))
        bench.set_trust(True)
        return asyncio.run(_exercise(root, project, runtime, bench, started))

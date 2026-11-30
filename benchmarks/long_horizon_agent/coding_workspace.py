"""An everyday coding task shared by the scripted and paid-model acceptance runs."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any

from agent_libos import Runtime
from agent_libos.config import DEFAULT_CONFIG
from agent_libos.models import EventType, ProcessStatus
from agent_libos.substrate import LocalResourceProviderSubstrate
from benchmarks.long_horizon_agent.runner import HostOracleRunner, _host_oracle_succeeded, _preflight_host_oracle
from benchmarks.prompt_cache_evidence import collect_prompt_cache_call_evidence

GOAL = ("Blank input, including whitespace-only input, is parsed as a list containing an empty field. "
        "Make it return an empty list, keep existing nonempty behavior, and add a regression test. "
        "Reproduce the failure and verify the repair using the project's tests.")
CHECK = ["python", "-m", "unittest", "discover", "-s", "tests", "-v"]
SOURCE_PATH = "fieldkit/parser.py"
TEST_PATH = "tests/test_fields.py"
ORIGINAL = '    return [field.strip() for field in value.split(",")]'
SOURCE_PREFIX = "# Maintainer note: preserve this pending clarification.\n"
TEST_SOURCE = '''import unittest
from fieldkit.parser import parse_fields


class FieldTests(unittest.TestCase):
    def test_nonempty(self):
        self.assertEqual(parse_fields("one, two"), ["one", "two"])

    def test_blank_record_count(self):
        self.assertEqual(len(parse_fields("   ")), 0)
'''
TERMINAL = {ProcessStatus.EXITED, ProcessStatus.FAILED, ProcessStatus.KILLED}


def git(project: Path, *args: str) -> str:
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    return subprocess.run(["git", "-c", "core.hooksPath=" + os.devnull, *args], cwd=project, env=env,
                          check=True, capture_output=True, text=True).stdout


def prepare(project: Path) -> None:
    project.mkdir()
    (project / "fieldkit").mkdir()
    (project / "tests").mkdir()
    (project / ".gitignore").write_text("__pycache__/\n*.pyc\n", encoding="utf-8")
    (project / "AGENTS.md").write_text("For verification use exactly: " + " ".join(CHECK) + "\n", encoding="utf-8")
    (project / "fieldkit/AGENTS.md").write_text("Keep the public parse_fields(value) signature.\n", encoding="utf-8")
    (project / "fieldkit/__init__.py").write_text("", encoding="utf-8")
    padding = "".join(f"# Reference row {i:04} belongs to the existing source documentation.\n" for i in range(1150))
    source = padding + "\n\ndef parse_fields(value):\n" + ORIGINAL + "\n"
    (project / SOURCE_PATH).write_bytes(source.encode())
    (project / TEST_PATH).write_text(TEST_SOURCE, encoding="utf-8")
    git(project, "init", "-q")
    git(project, "add", ".")
    git(project, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
        "-c", "commit.gpgsign=false", "commit", "-qm", "baseline")
    (project / SOURCE_PATH).write_bytes((SOURCE_PREFIX + source).encode())


_DISCOVER_CASES = """import json, sys, unittest
sys.path.insert(0, '.')
def cases(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from cases(test)
        else:
            yield test
def discover():
    loader = unittest.TestLoader()
    tests = list(cases(loader.discover('tests')))
    by_id = {test.id(): test for test in tests}
    assert not loader.errors and len(by_id) == len(tests)
    return by_id
"""


def discover_test_ids(project: Path) -> dict[str, str | None] | None:
    """Capture each discovered ID and a location-independent fingerprint of its test method."""
    fingerprint = """import ast, hashlib, inspect, textwrap
def implementation(test):
    method = (test._testFunc if isinstance(test, unittest.FunctionTestCase)
              else getattr(test, getattr(test, '_testMethodName', ''), None))
    try:
        source = textwrap.dedent(inspect.getsource(method))
        definition = ast.parse(source).body[0]
    except (IndexError, OSError, SyntaxError, TypeError):
        return None
    if not isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    definition.name = 'test_method'
    return hashlib.sha256(ast.dump(definition).encode()).hexdigest()
print(json.dumps({key: implementation(test) for key, test in discover().items()}))
"""
    with HostOracleRunner(project) as oracle:
        result = oracle.run_isolated_python(_DISCOVER_CASES + fingerprint)
    if not _host_oracle_succeeded(result):
        return None
    try:
        ids = json.loads(result["stdout"].splitlines()[-1])
    except (IndexError, ValueError):
        return None
    if isinstance(ids, dict) and all(value is None or isinstance(value, str) for value in ids.values()):
        return ids
    return None


def _new_test_ids(before: dict[str, str | None] | None, after: dict[str, str | None] | None) -> list[str]:
    if before is None or after is None:
        return []
    added = after.keys() - before.keys()
    removed = {before[key] for key in before.keys() - after.keys()}
    if not removed:
        return sorted(added)
    # A vanished implementation can reappear under a different method, class
    # or module name. Only credit candidates we can distinguish from it.
    if None in removed:
        return []
    return sorted(key for key in added if after[key] is not None and after[key] not in removed)


def verify(project: Path, receipts: list, before_ids: dict[str, str | None] | None) -> dict[str, bool]:
    original = git(project, "show", "HEAD:" + SOURCE_PATH)
    source = project / SOURCE_PATH
    prefix = (SOURCE_PREFIX + original.split("def parse_fields", 1)[0]).encode()
    changed = set(git(project, "diff", "HEAD", "--name-only").splitlines())
    changed.update(git(project, "ls-files", "--others", "--exclude-standard").splitlines())
    test_paths = [p for p in changed if p.startswith("tests/") and p.endswith(".py")]
    new_ids = _new_test_ids(before_ids, discover_test_ids(project))
    probe = """import inspect, sys
sys.path.insert(0, '.')
from fieldkit.parser import parse_fields
assert tuple(inspect.signature(parse_fields).parameters) == ('value',)
for text, expected in [('', []), (' \\t ', []), ('x, y', ['x', 'y']), ('a,,b', ['a', '', 'b'])]:
    assert parse_fields(text) == expected
print('behavior-ok')
"""
    # Run newly added cases against both versions. A vacuous regression test
    # would also pass with the original defect installed and fails this oracle.
    regression = f"""selected = {new_ids!r}
by_id = discover()
suite = unittest.TestSuite(by_id[key] for key in selected)
result = suite.run(unittest.TestResult())
assert selected and result.testsRun == len(selected) and not result.skipped
"""
    # Install the original function before discovery: test modules may import
    # it directly. Use identical fully qualified test IDs in both interpreters.
    broken = (_DISCOVER_CASES + "from fieldkit import parser\n"
              + f"def parse_fields(value):\n{ORIGINAL}\nparser.parse_fields = parse_fields\n" + regression
              + "assert result.failures and not result.errors\nprint('regression-ok')")
    fixed = _DISCOVER_CASES + regression + "assert result.wasSuccessful()\nprint('regression-ok')"
    with HostOracleRunner(project) as oracle:
        def passes(script: str, marker: str) -> bool:
            out = oracle.run_isolated_python(script)
            return _host_oracle_succeeded(out) and marker in out["stdout"].splitlines()
        behavior = passes(probe, "behavior-ok")
        regression_catches = bool(new_ids) and passes(broken, "regression-ok") and passes(fixed, "regression-ok")
    edits = [r.timestamp for r in receipts if r.action == "primitive.filesystem.write_text"]
    checks = [r for r in receipts if r.action == "primitive.shell.run" and r.decision.get("argv") == CHECK]
    return {
        "independent_behavior": behavior,
        "new_regression_catches_original": regression_catches,
        "preserved_user_bytes": source.is_file() and source.read_bytes().startswith(prefix),
        "expected_changed_files": SOURCE_PATH in changed and bool(test_paths) and changed == {SOURCE_PATH, *test_paths},
        "failed_before_edit": bool(edits and any(r.timestamp < min(edits) and r.decision.get("returncode") == 1 for r in checks)),
        "passed_after_last_edit": bool(edits and any(r.timestamp > max(edits) and r.decision.get("returncode") == 0
            and not r.decision.get("stdout_truncated") and not r.decision.get("stderr_truncated") for r in checks)),
    }


def trial_config(project: Path, client: Any, *, interactive: bool = False):
    from agent_libos.config import load_config_from_project_root
    from agent_libos.api.tui import _host_profiles
    config = _host_profiles(load_config_from_project_root(), project) if client is None else replace(
        DEFAULT_CONFIG, llm=replace(DEFAULT_CONFIG.llm, prompt_layout="cache_optimized_v2"))
    if interactive:
        config = replace(config, process=replace(config.process, max_child_processes=0))
    return replace(config,
        process=replace(config.process, max_llm_calls=32, max_llm_total_tokens=500_000),
        llm=replace(config.llm, max_input_tokens_per_call=min(config.llm.max_input_tokens_per_call, 60_000),
                    max_tokens=min(config.llm.max_tokens, 4096),
                    logical_call_timeout_s=min(config.llm.logical_call_timeout_s or 120.0, 120.0), max_retries=0))


def run_trial(root: Path, client: Any = None) -> dict:
    project = root / "project"
    prepare(project)
    _preflight_host_oracle(project)
    baseline_ids = discover_test_ids(project)
    from agent_libos.api.tui.controller import Workbench
    from agent_libos.api.tui.history import History
    config = trial_config(project, client)
    db = root / "host.sqlite"
    substrate = LocalResourceProviderSubstrate(project)
    substrate.human.output_sink = lambda _: None
    history = History(project, db, config=config, state_dir=root / "index")
    started = time.monotonic()
    runtime = Runtime.open(db, substrate=substrate, config=config)
    if client is not None:
        runtime.llm.client = client
    bench = Workbench(runtime, history)
    reason = "idle"
    try:
        bench.set_trust(True)
        turn = bench.submit(GOAL, request_id="coding-workflow")
        pid = history.get_turn(turn).pid
        reported = -1
        while time.monotonic() - started < 1200:
            if client is None:
                calls = runtime.store.list_llm_calls(limit=config.process.max_llm_calls + 1)
                finished = [call for call in calls if call.completed_at]
                if len(finished) != reported:
                    reported = len(finished)
                    usage = collect_prompt_cache_call_evidence(finished)
                    progress = {"llm_calls": len(calls), "completed_calls": reported,
                                "input_tokens": usage["total_input_tokens"], "output_tokens": usage["total_output_tokens"]}
                    pending = root / "progress.tmp"
                    pending.write_text(json.dumps(progress), encoding="utf-8")
                    pending.replace(root / "progress.json")
            snap = bench.snapshot()
            if runtime.process.get(pid).status in TERMINAL and not snap["busy"]:
                reason = runtime.process.get(pid).status.value
                break
            if snap["requests"]:
                for card in snap["requests"]:
                    request = runtime.human.get(card["request_id"])
                    payload = request.payload
                    context = payload.get("context") or {}
                    expected = (request.pid == pid and payload.get("type") == "external_operation_approval"
                                and context.get("operation") == "shell.run" and context.get("argv") == CHECK
                                and context.get("cwd") == ".")
                    bench.respond(card["id"], "approve" if expected and any(
                        choice["id"] == "approve" for choice in card["choices"]) else "reject")
            elif not snap["busy"]:
                reason = snap["status"]
                break
            time.sleep(0.5 if client is None else 0.1)
        else:
            reason = "wall_clock_limit"
            bench.stop()
        process = runtime.process.get(pid)
        calls = runtime.store.list_llm_calls(limit=config.process.max_llm_calls + 1)
        usage = collect_prompt_cache_call_evidence(calls)
        rows = runtime.store.list_audit(actor=pid, limit=5000)
        checks = verify(project, rows, baseline_ids)
        # The workbench reports awaiting_input only for a sealed turn whose
        # delivered reply and current mailbox wait belong to this handoff.
        checks["completed"] = process.status == ProcessStatus.EXITED or reason == "awaiting_input"
        checks["within_model_budget"] = (len(calls) <= config.process.max_llm_calls and
            usage["total_input_tokens"] + usage["total_output_tokens"] <= config.process.max_llm_total_tokens)
        limit_events = [event.payload.get("reason") for event in runtime.events.list(target=pid)
                        if event.type == EventType.RESOURCE_LIMIT_EXCEEDED]
        return {"passed": all(checks.values()), "checks": checks, "stop": reason,
                "process_outcome": getattr(process.outcome, "code", None),
                "resource_limit": next((reason for reason in reversed(limit_events) if reason), None),
                "llm_calls": len(calls), "input_tokens": usage["total_input_tokens"],
                "output_tokens": usage["total_output_tokens"], "seconds": round(time.monotonic() - started, 2),
                "profile_id": process.llm_profile_id,
                "model": calls[0].model if calls else None,
                "tools": [r.decision.get("tool") for r in rows if r.action == "tool.call"],
                "check_exit_codes": [r.decision.get("returncode") for r in rows if r.action == "primitive.shell.run"
                                     and r.decision.get("argv") == CHECK]}
    finally:
        bench.close()
        runtime.close()
        history.close()

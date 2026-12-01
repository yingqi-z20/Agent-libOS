"""Run one budgeted everyday coding task against the configured Host model."""

import argparse
import json
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import psutil

from benchmarks.long_horizon_agent.coding_workspace import run_trial


def _worker(root: Path, report_path: Path, interactive: bool) -> None:
    if interactive:
        from benchmarks.long_horizon_agent.interactive_coding import run_interactive_trial
        report = run_interactive_trial(root)
    else:
        report = run_trial(root)
    report_path.write_text(json.dumps(report), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-real-llm", action="store_true", required=True)
    parser.add_argument("--interactive", action="store_true", help="Verify two turns through the same terminal composer.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="agent-libos-coding-") as temp:
        root = Path(temp)
        result = root / "result.json"
        started = time.monotonic()
        child = multiprocessing.get_context("spawn").Process(target=_worker, args=(root, result, args.interactive))
        child.start()
        child.join(timeout=1200)
        if child.is_alive():
            for proc in reversed(psutil.Process(child.pid).children(recursive=True)):
                try:
                    proc.kill()
                except psutil.NoSuchProcess:
                    pass
            child.kill()
            child.join()
        progress = root / "progress.json"
        if result.exists():
            report = json.loads(result.read_text(encoding="utf-8"))
        else:
            report = json.loads(progress.read_text()) if progress.exists() else {}
            report.update(passed=False, seconds=round(time.monotonic() - started, 2),
                          stop="wall_clock_limit" if time.monotonic() - started >= 1200 else "worker_failed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

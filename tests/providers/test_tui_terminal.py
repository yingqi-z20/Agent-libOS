"""Exercise the source workbench using the same PTY scenario as the wheel gate."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest

from scripts.smoke_tui_terminal import check_terminal


@pytest.mark.skipif(os.name != "posix", reason="requires a POSIX pseudo-terminal")
def test_bare_interactive_cli_opens_workbench_and_restores_terminal(tmp_path: Path) -> None:
    check_terminal([sys.executable, "-m", "agent_libos"], tmp_path, source_root=Path(__file__).resolve().parents[2])

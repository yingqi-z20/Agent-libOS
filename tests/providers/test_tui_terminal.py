"""Exercise the installed terminal entry point with actual TTY file descriptors."""

from __future__ import annotations

import os
from pathlib import Path
import select
import struct
import subprocess
import sys
import time

import pytest


@pytest.mark.skipif(os.name != "posix", reason="requires a POSIX pseudo-terminal")
def test_bare_interactive_cli_opens_workbench_and_restores_terminal(tmp_path: Path) -> None:
    import fcntl
    import pty
    import termios

    project = tmp_path / "project"
    project.mkdir()
    user_dir = tmp_path / "user"
    user_dir.mkdir(mode=0o700)
    env = dict(
        os.environ,
        HOME=str(user_dir),
        XDG_STATE_HOME=str(user_dir / "state"),
        PYTHONPATH=str(Path(__file__).resolve().parents[2]),
        TERM="xterm-256color",
        LANG="en_US.UTF-8",
        LANGUAGE="en",
    )
    master, slave = pty.openpty()
    try:
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 80, 0, 0))
        initial_attributes = termios.tcgetattr(slave)
        process = subprocess.Popen(
            [sys.executable, "-m", "agent_libos"], cwd=project, env=env,
            stdin=slave, stdout=slave, stderr=slave,
        )
        try:
            output = bytearray()
            deadline = time.monotonic() + 20
            quit_sent = False
            while process.poll() is None and time.monotonic() < deadline:
                if select.select([master], [], [], 0.1)[0]:
                    output.extend(os.read(master, 65_536))
                if not quit_sent and b"Agent libOS" in output and b"\x1b[?1049h" in output:
                    os.write(master, b"\x11")  # Ctrl+Q
                    quit_sent = True
            while select.select([master], [], [], 0)[0]:
                output.extend(os.read(master, 65_536))
            assert quit_sent, bytes(output[-4000:])
            assert process.poll() == 0, bytes(output[-4000:])
            assert b"\x1b[?1049l" in output
            assert termios.tcgetattr(slave) == initial_attributes
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
    finally:
        os.close(master)
        os.close(slave)

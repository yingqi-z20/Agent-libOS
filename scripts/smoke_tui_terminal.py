"""Exercise the workbench through a POSIX PTY from an isolated project and home."""
from __future__ import annotations

import os
from pathlib import Path
import select
import struct
import subprocess
import sys
import tempfile
import time


def check_terminal(command: list[str], root: Path, *, source_root: Path | None = None) -> None:
    import fcntl
    import pty
    import termios

    project = root / "project"
    project.mkdir()
    user_dir = root / "user"
    user_dir.mkdir(mode=0o700)
    env = dict(
        os.environ,
        HOME=str(user_dir),
        XDG_STATE_HOME=str(user_dir / "state"),
        XDG_CONFIG_HOME=str(user_dir / "config"),
        PYTHONNOUSERSITE="1",
        PYTHONUTF8="1",
        TERM="xterm-256color",
        LC_ALL="C",
        LANGUAGE="en",
    )
    env.pop("PYTHONPATH", None)
    if source_root:
        env["PYTHONPATH"] = str(source_root)
    master, slave = pty.openpty()
    try:
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 80, 0, 0))
        initial_attributes = termios.tcgetattr(slave)
        process = subprocess.Popen(
            command, cwd=project, env=env,
            stdin=slave, stdout=slave, stderr=slave,
        )
        try:
            output = bytearray()
            deadline = time.monotonic() + 35
            opened = False
            quit_sent = False
            while process.poll() is None and time.monotonic() < deadline:
                if select.select([master], [], [], 0.1)[0]:
                    output.extend(os.read(master, 65_536))
                if not opened and b"Untrusted project" in output and b"\x1b[?1049h" in output:
                    os.write(master, b"\x10")  # Ctrl+P
                    opened = True
                if opened and not quit_sent and b"Switch session" in output:
                    os.write(master, b"\x11")  # Ctrl+Q
                    quit_sent = True
            while select.select([master], [], [], 0)[0]:
                output.extend(os.read(master, 65_536))
            assert opened and quit_sent, bytes(output[-4000:])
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


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: smoke_tui_terminal.py /path/to/installed/agent-libos")
    with tempfile.TemporaryDirectory() as root:
        check_terminal([str(Path(sys.argv[1]).resolve())], Path(root))
    print("Installed TUI opened the command palette and restored the terminal.")

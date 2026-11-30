"""Open host-private terminal session storage bound to a project and its Runtime."""

from __future__ import annotations

import os
import stat
from pathlib import Path

from agent_libos.config import DEFAULT_CONFIG, AgentLibOSConfig
from agent_libos.models.exceptions import ValidationError
from agent_libos.storage.factory import (
    TUI_STORE_DIRECTORY, ensure_private_tui_directory, resolve_store_target, validate_store_target_workspace_isolation,
)
from agent_libos.storage.tui_history import Command, HistoryPage, Session, TerminalSessionStore, Turn, index_fingerprint

__all__ = ["Command", "History", "HistoryPage", "Session", "Turn", "project_runtime_path"]


def _project_identity(workspace: Path) -> tuple[str, int, int]:
    root = workspace.resolve(strict=True)
    info = root.stat()
    if not stat.S_ISDIR(info.st_mode):
        raise ValidationError("TUI workspace must be a directory")
    return os.path.normcase(str(root)), info.st_dev, info.st_ino


def _check_private(path: Path, *, directory: bool) -> None:
    info = path.lstat()
    if (
        stat.S_ISLNK(info.st_mode)
        or getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        or (directory and not stat.S_ISDIR(info.st_mode))
        or (not directory and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1))
        or (os.name == "posix" and (info.st_uid != os.getuid() or info.st_mode & 0o077))
    ):
        raise ValidationError(f"TUI state requires an owner-only {'directory' if directory else 'file'}: {path}")


def _private_database(workspace: Path, filename: str, state_dir: Path | None, *, create_leaf: bool) -> Path:
    if state_dir is None:
        home = Path.home().resolve(strict=True)
        directory = home.joinpath(*TUI_STORE_DIRECTORY)
    else:
        home = None
        directory = state_dir.absolute()
    path = directory / filename
    validate_store_target_workspace_isolation(path, workspace_root=workspace)
    if home is not None:
        ensure_private_tui_directory(home)
    else:
        directory.mkdir(mode=0o700, exist_ok=True)
        _check_private(directory, directory=True)
    if create_leaf:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(fd)
    for suffix in ("", "-journal", "-wal", "-shm"):
        candidate = Path(str(path) + suffix)
        try:
            _check_private(candidate, directory=False)
        except FileNotFoundError:
            continue
    return path


def project_runtime_path(workspace: Path, *, state_dir: Path | None = None) -> Path:
    """Select the Runtime's checked, workspace-external default SQLite target."""
    key = index_fingerprint(*_project_identity(workspace))
    # Runtime.open owns its own secure database creation and writer lease.
    return _private_database(workspace, f"runtime-{key}.sqlite", state_dir, create_leaf=False)


class History(TerminalSessionStore):
    """Per-project index. User messages and Human outputs stay in their Runtime store."""

    def __init__(
        self, workspace: Path, db: str | Path | None = None, *,
        config: AgentLibOSConfig = DEFAULT_CONFIG, state_dir: Path | None = None, index_scope: str | None = None,
    ) -> None:
        self.workspace = Path(workspace).resolve(strict=True)
        project = _project_identity(self.workspace)
        target = resolve_store_target(db, config=config)
        path = None
        if target.connection_target != ":memory:":
            key = index_fingerprint(*project, target.backend, target.connection_target)
            if index_scope:
                key = index_fingerprint(key, index_scope)
            path = _private_database(self.workspace, f"history-{key}.sqlite", state_dir, create_leaf=True)
        super().__init__(path, config, project_is_current=lambda: _project_identity(self.workspace) == project)

"""Open host-private terminal session storage bound to a project and its Runtime."""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path
from typing import TYPE_CHECKING

from agent_libos.config import DEFAULT_CONFIG, AgentLibOSConfig
from agent_libos.models.exceptions import ValidationError
from agent_libos.storage.factory import (
    TUI_STORE_DIRECTORY, ensure_private_tui_directory, resolve_store_target, validate_store_target_workspace_isolation,
)
from agent_libos.storage.tui_history import (
    Command, HistoryPage, Session, TerminalSessionStore, Turn, copy_legacy_index, index_fingerprint, legacy_index_matches,
)

if TYPE_CHECKING:
    from agent_libos import Runtime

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


def _legacy_process_bindings(
    runtime: Runtime, workspace: Path, *, cli: bool,
) -> tuple[set[tuple[str, str, str, str]], set[str]]:
    processes = runtime.process.list()
    if cli:
        return set(), {process.pid for process in processes}
    bindings = set()
    project = hashlib.sha256(str(workspace).encode()).hexdigest()
    for process in processes:
        manifest = runtime.authority_manifests.get_for_process(process.pid)
        if not manifest or manifest.issued_by != "tui.host" or manifest.metadata.get("tui_project") != project:
            continue
        meta = manifest.metadata
        role = meta.get("tui_role")
        if role in {"turn", "command"} and "tui_index" not in meta:
            bindings.add((role, meta.get(f"tui_{role}"), meta.get("tui_session"), process.pid))
    return bindings, set()


def _migrate_postgres_index(
    runtime: Runtime, workspace: Path, state_dir: Path | None, path: Path, key: str, legacy_key: str, *, cli: bool,
) -> None:
    """Only matching Runtime process identities can authenticate an unbound legacy sidecar."""
    if path.exists() and path.stat().st_size:
        return
    legacy = path.with_name(f"history-{legacy_key}.sqlite")
    candidates = [legacy] if cli else sorted(path.parent.glob("history-*.sqlite"))
    candidates = [p for p in candidates if p.exists() and len(p.stem) == len("history-") + 64]
    if not candidates:
        return
    bindings, cli_pids = _legacy_process_bindings(runtime, workspace, cli=cli)
    matches = []
    for candidate in candidates:
        try:
            _private_database(workspace, candidate.name, state_dir, create_leaf=False)
            if candidate.stat().st_size and legacy_index_matches(candidate, key, bindings, cli_pids):
                matches.append(candidate)
        except ValidationError:
            if candidate == legacy:
                raise
    if len(matches) > 1:
        raise ValidationError("Multiple legacy terminal indexes match this Runtime. Preserve and reconcile them before opening.")
    if matches:
        copy_legacy_index(matches[0], path, key, retain_trust=matches[0] == legacy)


class History(TerminalSessionStore):
    """Per-project index. User messages and Human outputs stay in their Runtime store."""

    def __init__(
        self, workspace: Path, db: str | Path | None = None, *,
        config: AgentLibOSConfig = DEFAULT_CONFIG, state_dir: Path | None = None, index_scope: str | None = None,
        runtime: Runtime | None = None,
    ) -> None:
        self.workspace = Path(workspace).resolve(strict=True)
        project = _project_identity(self.workspace)
        target = resolve_store_target(db, config=config)
        path = None
        self.postgres_index: str | None = None
        if target.connection_target != ":memory:":
            key = index_fingerprint(*project, target.backend, target.connection_target)
            if index_scope:
                key = index_fingerprint(key, index_scope)
            filename = f"history-{key}.sqlite"
            if target.backend == "postgres":
                if runtime is None or not (identity := runtime.store.terminal_history_identity()):
                    raise ValidationError("PostgreSQL terminal history requires the identity of the open Runtime store")
                self.postgres_index = index_fingerprint(*project, target.backend, identity, index_scope)
                filename = f"history-pg-{self.postgres_index}.sqlite"
                path = _private_database(self.workspace, filename, state_dir, create_leaf=False)
                _migrate_postgres_index(runtime, self.workspace, state_dir, path, self.postgres_index, key,
                                        cli=index_scope is not None)
            path = _private_database(self.workspace, filename, state_dir, create_leaf=True)
        super().__init__(path, config, project_is_current=lambda: _project_identity(self.workspace) == project)

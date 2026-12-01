"""Local terminal session index, independent of the Runtime evidence database."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from agent_libos.config import AgentLibOSConfig
from agent_libos.models.data_flow import DataFlowContext
from agent_libos.models.exceptions import ValidationError
from agent_libos.storage.sqlite import existing_terminal_session_index, open_terminal_session_index
from agent_libos.utils.ids import new_id, utc_now


@dataclass(frozen=True, slots=True)
class Session:
    id: str
    profile_id: str
    created_at: str


@dataclass(frozen=True, slots=True)
class Turn:
    id: str
    session_id: str
    profile_id: str
    kind: str
    pid: str | None
    status: str
    created_at: str


@dataclass(frozen=True, slots=True)
class Command:
    id: str
    session_id: str
    pid: str | None
    status: str
    request_id: str | None
    exit_code: int | None
    output_request_id: str | None
    created_at: str


@dataclass(frozen=True, slots=True)
class HistoryPage:
    entries: tuple[Turn | Command, ...]
    preceding_turns: int
    has_older: bool


_SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY, value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, profile_id TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS turns (
    id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id),
    profile_id TEXT NOT NULL, kind TEXT NOT NULL, pid TEXT, status TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS session_turns ON turns(session_id, created_at);
CREATE INDEX IF NOT EXISTS process_turns ON turns(pid, created_at);
CREATE TABLE IF NOT EXISTS refs (
    turn_id TEXT NOT NULL REFERENCES turns(id), kind TEXT NOT NULL, ref_id TEXT NOT NULL,
    UNIQUE(turn_id, kind, ref_id)
);
CREATE TABLE IF NOT EXISTS patches (
    turn_id TEXT PRIMARY KEY REFERENCES turns(id), body TEXT, flow TEXT NOT NULL,
    sha256 TEXT NOT NULL, created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS step_details (
    operation_id TEXT PRIMARY KEY, turn_id TEXT NOT NULL REFERENCES turns(id), status TEXT NOT NULL,
    body TEXT, flow TEXT NOT NULL, sha256 TEXT NOT NULL, created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS reference_lookup ON refs(kind,ref_id,turn_id);
CREATE TABLE IF NOT EXISTS commands (
    id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id),
    fingerprint TEXT NOT NULL, pid TEXT, status TEXT NOT NULL, request_id TEXT,
    exit_code INTEGER, output_request_id TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS actors (pid TEXT PRIMARY KEY);
CREATE INDEX IF NOT EXISTS session_commands ON commands(session_id, created_at);
CREATE INDEX IF NOT EXISTS pending_session_commands ON commands(session_id, created_at)
    WHERE status IN ('waiting_approval','waiting_output','waiting_presentation');
"""
_COMMAND_FIELDS = "id,session_id,pid,status,request_id,exit_code,output_request_id,created_at"


def index_fingerprint(*parts: object) -> str:
    value = json.dumps(parts, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(value.encode("ascii")).hexdigest()


def legacy_index_matches(
    path: Path, key: str, bindings: set[tuple[str, str, str, str]], cli_pids: set[str],
) -> bool:
    """Verify an older sidecar against process/session identities from the leased Runtime."""
    with existing_terminal_session_index(path) as candidate:
        bound = candidate.execute("SELECT value FROM settings WHERE key='postgres_index'").fetchone()
        if bound:
            return bound == (key,)
        if cli_pids:
            return any(pid in cli_pids for (pid,) in candidate.execute("SELECT pid FROM turns WHERE kind='cli'"))
        for role, record_id, session, pid in bindings:
            table = "turns" if role == "turn" else "commands"
            if candidate.execute(
                f"SELECT 1 FROM {table} WHERE id=? AND session_id=? AND (pid=? OR pid IS NULL)",
                (record_id, session, pid),
            ).fetchone():
                return True
        return False


def copy_legacy_index(source: Path, target: Path, key: str, *, retain_trust: bool) -> None:
    """Snapshot SQLite (including its journal) and atomically publish a complete private index."""
    fd, name = tempfile.mkstemp(dir=target.parent, suffix=".sqlite.tmp")
    os.close(fd)
    staged = Path(name)
    try:
        with (existing_terminal_session_index(source, writable=True) as original,
              existing_terminal_session_index(staged, writable=True) as migrated):
            with original:
                original.execute("INSERT OR IGNORE INTO settings VALUES ('postgres_index', ?)", (key,))
                if original.execute("SELECT value FROM settings WHERE key='postgres_index'").fetchone() != (key,):
                    raise ValidationError("Legacy terminal history was already bound to another PostgreSQL store")
            original.backup(migrated)
            if not retain_trust:
                # The old DSN filename can no longer attest the workspace inode.
                with migrated:
                    migrated.execute("DELETE FROM settings WHERE key='trusted' AND value='1'")
        os.replace(staged, target)
    finally:
        staged.unlink(missing_ok=True)


class TerminalSessionStore:
    """Store Runtime record references, command receipts, and intact labeled history patches."""

    def __init__(
        self, path: Path | None, config: AgentLibOSConfig, project_is_current: Callable[[], bool],
    ) -> None:
        self.path = path
        self.config = config
        self._project_is_current = project_is_current
        self._lock = threading.RLock()
        self._sql = open_terminal_session_index(path, _SCHEMA)
        try:
            with self._sql:
                self._expire_patches()
        except BaseException:
            self._sql.close()
            raise

    def close(self) -> None:
        with self._lock:
            self._sql.close()

    @property
    def trusted(self) -> bool:
        with self._lock:
            row = self._sql.execute("SELECT value FROM settings WHERE key='trusted'").fetchone()
            try:
                return row == ("1",) and self._project_is_current()
            except (OSError, ValidationError):
                return False

    def set_trusted(self, trusted: bool) -> None:
        with self._lock, self._sql:
            if trusted and not self._project_is_current():
                raise ValidationError("TUI workspace identity changed; reopen the project")
            self._sql.execute("INSERT OR REPLACE INTO settings VALUES ('trusted', ?)", ("1" if trusted else "0",))

    def owns_legacy_actor(self, session_id: str | None, pid: str) -> bool:
        with self._lock:
            return self._sql.execute(
                "SELECT 1 FROM sessions WHERE id=? UNION ALL SELECT 1 FROM actors WHERE pid=? LIMIT 1",
                (session_id, pid),
            ).fetchone() is not None

    @property
    def trust_was_revoked(self) -> bool:
        with self._lock:
            return self._sql.execute("SELECT value FROM settings WHERE key='trusted'").fetchone() == ("0",)

    @property
    def theme(self) -> str | None:
        with self._lock:
            row = self._sql.execute("SELECT value FROM settings WHERE key='theme'").fetchone()
            return row[0] if row else None

    def set_theme(self, theme: str) -> None:
        with self._lock, self._sql:
            self._sql.execute("INSERT OR REPLACE INTO settings VALUES ('theme', ?)", (theme,))

    def new_session(self, profile_id: str) -> Session:
        record = Session(new_id("session"), profile_id, utc_now())
        with self._lock, self._sql:
            self._sql.execute("INSERT INTO sessions VALUES (?, ?, ?)", (record.id, profile_id, record.created_at))
            self._remember_selection(record.id)
        return record

    def _remember_selection(self, session_id: str) -> None:
        self._sql.execute("INSERT OR REPLACE INTO settings VALUES ('active_session', ?)", (session_id,))

    def select_session(self, session_id: str) -> Session:
        with self._lock, self._sql:
            row = self._sql.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
            if row is None:
                raise ValidationError("unknown TUI session")
            self._remember_selection(session_id)
            return Session(*row)

    def active_session(self) -> Session | None:
        with self._lock:
            row = self._sql.execute(
                "SELECT * FROM sessions WHERE id=(SELECT value FROM settings WHERE key='active_session')"
            ).fetchone()
            if row is None:
                row = self._sql.execute("SELECT * FROM sessions ORDER BY created_at DESC LIMIT 1").fetchone()
            return Session(*row) if row else None

    def sessions(self) -> list[Session]:
        with self._lock:
            return [Session(*r) for r in self._sql.execute("SELECT * FROM sessions ORDER BY created_at DESC")]

    def set_profile(self, session_id: str, profile_id: str) -> None:
        with self._lock, self._sql:
            if not self._sql.execute("UPDATE sessions SET profile_id=? WHERE id=?", (profile_id, session_id)).rowcount:
                raise ValidationError("unknown TUI session")

    def start_turn(self, session_id: str, turn_id: str, profile_id: str, kind: str = "agent") -> Turn:
        with self._lock, self._sql:
            self._sql.execute(
                "INSERT INTO turns VALUES (?,?,?,?,NULL,'prepared',?) ON CONFLICT(id) DO NOTHING",
                (turn_id, session_id, profile_id, kind, utc_now()),
            )
            row = self._sql.execute("SELECT * FROM turns WHERE id=?", (turn_id,)).fetchone()
            turn = Turn(*row)
            if (session_id, profile_id, kind) != (turn.session_id, turn.profile_id, turn.kind):
                raise ValidationError("TUI turn id reused with a different intent")
            return turn

    def record_cli_wake(self, previous: Turn, message_id: str, created_at: str) -> Turn:
        """Bind a previously sealed CLI turn's external wake to its actual input time."""
        turn_id = "turn_" + index_fingerprint(previous.id, message_id)
        with self._lock, self._sql:
            self._sql.execute(
                "INSERT OR IGNORE INTO turns VALUES (?,?,?,'cli',?,'running',?)",
                (turn_id, previous.session_id, previous.profile_id, previous.pid, created_at),
            )
            self._sql.executemany("INSERT OR IGNORE INTO refs VALUES (?,?,?)", [
                (turn_id, "user", message_id), (turn_id, "input_at", created_at),
            ])
            row = self._sql.execute("SELECT * FROM turns WHERE id=?", (turn_id,)).fetchone()
            return Turn(*row)

    def bind_pid(self, turn_id: str, pid: str, *, pending_input: tuple[str, str] | None = None) -> None:
        status = "unknown" if pending_input else "running"
        with self._lock, self._sql:
            bound = self._sql.execute(
                "UPDATE turns SET pid=?, status=? WHERE id=? AND pid IS NULL "
                "AND (status='prepared' OR (kind='restart' AND status='unknown'))",
                (pid, status, turn_id),
            )
            if not bound.rowcount and self._sql.execute("SELECT pid FROM turns WHERE id=?", (turn_id,)).fetchone() != (pid,):
                raise ValidationError("TUI turn process identity conflict")
            if pending_input:
                correlation, digest = pending_input
                self._sql.executemany("INSERT OR IGNORE INTO refs VALUES (?,?,?)",
                                      [(turn_id, "delivery", correlation), (turn_id, "input_hash", digest)])

    def finish(self, turn_id: str, status: str) -> None:
        with self._lock, self._sql:
            if not self._sql.execute("UPDATE turns SET status=? WHERE id=?", (status, turn_id)).rowcount:
                raise ValidationError("unknown TUI turn")

    def turns(self, session_id: str) -> list[Turn]:
        with self._lock:
            return [Turn(*r) for r in self._sql.execute(
                "SELECT * FROM turns WHERE session_id=? ORDER BY created_at, rowid", (session_id,),
            )]

    def latest_for_pid(self, pid: str, *, skip_not_started: bool = False) -> Turn | None:
        eligible = "AND status != 'not_started'" if skip_not_started else ""
        with self._lock:
            row = self._sql.execute(f"SELECT * FROM turns WHERE pid=? {eligible} ORDER BY created_at DESC LIMIT 1",
                                    (pid,)).fetchone()
            return Turn(*row) if row else None

    def get_turn(self, turn_id: str) -> Turn | None:
        with self._lock:
            row = self._sql.execute("SELECT * FROM turns WHERE id=?", (turn_id,)).fetchone()
            return None if row is None else Turn(*row)

    def turn_at(self, session_id: str, pid: str, instant: str) -> Turn | None:
        """Resolve evidence by its start time, including while the same PID is reused."""
        with self._lock:
            row = self._sql.execute(
                "SELECT * FROM turns WHERE session_id=? AND pid=? AND created_at<=? "
                "ORDER BY created_at DESC,rowid DESC LIMIT 1", (session_id, pid, instant),
            ).fetchone()
            return Turn(*row) if row else None

    def seal_turn(self, turn_id: str, status: str, refs: Sequence[tuple[str, str]]) -> None:
        sealing = any(kind == "sealed_at" for kind, _ in refs)
        with self._lock, self._sql:
            self._sql.execute("UPDATE turns SET status=? WHERE id=?", (status, turn_id))
            if sealing:
                # Live listeners may already have indexed work performed after
                # the handoff. Preserve the order of the verified live steps.
                retained = set(refs)
                existing = self._sql.execute(
                    "SELECT kind,ref_id FROM refs WHERE turn_id=? AND kind IN ('operation','coding_step','human_request')",
                    (turn_id,),
                ).fetchall()
                self._sql.executemany("DELETE FROM refs WHERE turn_id=? AND kind=? AND ref_id=?",
                                      ((turn_id, kind, ref) for kind, ref in existing if (kind, ref) not in retained))
            self._sql.executemany("INSERT OR IGNORE INTO refs VALUES (?,?,?)",
                                  [(turn_id, kind, ref) for kind, ref in refs])
            if sealing:
                self._sql.execute(
                    "DELETE FROM step_details WHERE turn_id=? AND NOT EXISTS "
                    "(SELECT 1 FROM refs WHERE turn_id=step_details.turn_id "
                    "AND kind='coding_step' AND ref_id=step_details.operation_id)",
                    (turn_id,),
                )

    def submission_turn(self, session_id: str, receipt: str) -> Turn | None:
        with self._lock:
            row = self._sql.execute(
                "SELECT * FROM turns WHERE session_id=? AND (id=? OR id IN "
                "(SELECT turn_id FROM refs WHERE kind='submission' AND ref_id=?))",
                (session_id, receipt, receipt),
            ).fetchone()
            return Turn(*row) if row else None

    def boundary_turn(self, session_id: str, *, latest: bool, skip_not_started: bool = False) -> Turn | None:
        order = "DESC" if latest else "ASC"
        admitted = "AND status != 'not_started'" if skip_not_started else ""
        with self._lock:
            row = self._sql.execute(
                f"SELECT * FROM turns WHERE session_id=? {admitted} ORDER BY created_at {order}, id {order} LIMIT 1",
                (session_id,),
            ).fetchone()
        return Turn(*row) if row else None

    def page(self, session_id: str, limit: int, before: tuple[str, str] | None = None) -> HistoryPage:
        """Read one shared chronological page for commands and model turns."""
        if limit <= 0:
            raise ValueError("TUI history page size must be positive")
        where = " WHERE session_id=?"
        params = (session_id,)
        if before is not None:
            where += " AND (created_at,id) < (?,?)"
            params += before
        query = where + " ORDER BY created_at DESC,id DESC LIMIT ?"
        with self._lock:
            turns = self._sql.execute("SELECT * FROM turns" + query, (*params, limit + 1))
            entries: list[Turn | Command] = [Turn(*row) for row in turns]
            commands = self._sql.execute("SELECT " + _COMMAND_FIELDS + " FROM commands" + query, (*params, limit + 1))
            entries.extend(Command(*row) for row in commands)
            entries.sort(key=lambda row: (row.created_at, row.id), reverse=True)
            page = tuple(reversed(entries[:limit]))
            preceding = 0
            if page and len(entries) > limit:
                preceding, = self._sql.execute(
                    "SELECT count(*) FROM turns WHERE session_id=? AND (created_at,id) < (?,?)",
                    (session_id, page[0].created_at, page[0].id),
                ).fetchone()
            return HistoryPage(page, preceding, len(entries) > limit)

    def page_end(self, session_id: str, limit: int, start: tuple[str, str] | None = None) -> tuple[str, str] | None:
        """Find the exclusive end key of the first page, or of a page starting at a known key."""
        if limit <= 0:
            raise ValueError("TUI history page size must be positive")
        where = "WHERE session_id=?"
        params = (session_id,)
        with self._lock:
            if start is None:
                # Pages are aligned to the live end. Only the oldest page can be short.
                total, = self._sql.execute(
                    "SELECT (SELECT count(*) FROM turns WHERE session_id=?)"
                    " + (SELECT count(*) FROM commands WHERE session_id=?)", (session_id, session_id),
                ).fetchone()
                if total <= limit:
                    return None
                offset = total % limit or limit
            else:
                where += " AND (created_at,id) >= (?,?)"
                params += start
                offset = limit
            return self._sql.execute(
                f"SELECT created_at,id FROM turns {where} UNION ALL SELECT created_at,id FROM commands {where}"
                " ORDER BY created_at,id LIMIT 1 OFFSET ?", (*params, *params, offset),
            ).fetchone()

    def pending_commands(self, session_id: str) -> list[Command]:
        with self._lock:
            rows = self._sql.execute(
                f"SELECT {_COMMAND_FIELDS} FROM commands WHERE session_id=? AND status IN "
                "('waiting_approval','waiting_output','waiting_presentation') ORDER BY created_at",
                (session_id,),
            )
            return [Command(*row) for row in rows]

    def add_ref(self, turn_id: str, kind: str, ref_id: str) -> None:
        with self._lock, self._sql:
            self._sql.execute(
                "INSERT OR IGNORE INTO refs SELECT ?,?,? WHERE ? NOT IN ('operation','coding_step','human_request') "
                "OR NOT EXISTS (SELECT 1 FROM refs WHERE turn_id=? AND kind='sealed_at')",
                (turn_id, kind, ref_id, kind, turn_id),
            )

    def step_in_window(
        self, session_id: str, operation_id: str, started_at: str, completed_at: str | None,
        *, turn_id: str | None = None, turn_end: Callable[[Turn], str | None] | None = None,
    ) -> bool:
        """Check an indexed tool receipt against its session and the original turn interval."""
        if not started_at or completed_at is None or completed_at < started_at:
            return False
        with self._lock:
            row = self._sql.execute(
                "SELECT t.* FROM refs r JOIN turns t ON t.id=r.turn_id "
                "WHERE r.kind='coding_step' AND r.ref_id=? AND t.session_id=? AND t.created_at<=? "
                "AND (? IS NULL OR t.id=?) AND NOT EXISTS "
                "(SELECT 1 FROM refs s WHERE s.turn_id=t.id AND s.kind='sealed_at' AND s.ref_id<?) LIMIT 1",
                (operation_id, session_id, started_at, turn_id, turn_id, completed_at),
            ).fetchone()
        if row is None:
            return False
        end = turn_end(Turn(*row)) if turn_end else None
        return end is None or completed_at <= end

    def refs(self, turn_id: str) -> list[tuple[str, str]]:
        with self._lock:
            return self._sql.execute("SELECT kind,ref_id FROM refs WHERE turn_id=? ORDER BY rowid", (turn_id,)).fetchall()

    def _expire_patches(self) -> None:
        policy = self.config.runtime
        for table in ("patches", "step_details"):
            query = f"UPDATE {table} SET body=NULL, flow='{{}}' WHERE body IS NOT NULL"
            if self.path is not None and not self.config.llm.persist_full_io:
                self._sql.execute(query)
            elif policy.payload_retention_enabled and policy.payload_retention_summary_after_seconds is not None:
                self._sql.execute(query + " AND created_at <= ?",
                                  (time.time() - policy.payload_retention_summary_after_seconds,))

    def _can_retain(self, text: str, flow: DataFlowContext) -> bool:
        return len(text.encode("utf-8")) <= self.config.git.patch_max_bytes and (
            self.path is None or (self.config.llm.persist_full_io and
                flow.labels.sensitivity.value in {"normal", "public"} and
                flow.labels.principal is None and flow.labels.tenant is None)
        )

    def save_step(self, turn_id: str, operation_id: str, status: str, text: str, flow: DataFlowContext) -> None:
        with self._lock, self._sql:
            keep = self.trusted and self._can_retain(text, flow)
            context = flow.to_dict() if keep else {}
            digest = index_fingerprint(turn_id, operation_id, status, text, context)
            self._sql.execute(
                "INSERT OR IGNORE INTO step_details SELECT ?,?,?,?,?,?,? WHERE EXISTS "
                "(SELECT 1 FROM refs WHERE turn_id=? AND kind='coding_step' AND ref_id=?)",
                (operation_id, turn_id, status if keep else "unavailable", text if keep else None,
                 json.dumps(context), digest, time.time(), turn_id, operation_id),
            )
            self._expire_patches()

    def load_step(
        self, session_id: str, operation_id: str, *, operation_times: tuple[str, str | None] | None = None,
        turn_end: Callable[[Turn], str | None] | None = None,
    ) -> tuple[str, str, DataFlowContext] | None:
        with self._lock, self._sql:
            self._expire_patches()
            row = self._sql.execute(
                "SELECT d.turn_id,d.status,d.body,d.flow,d.sha256 FROM step_details d JOIN turns t ON t.id=d.turn_id "
                "WHERE d.operation_id=? AND t.session_id=?", (operation_id, session_id)
            ).fetchone()
            if not row or row[2] is None or not self.trusted:
                return None
            context = json.loads(row[3])
            if index_fingerprint(row[0], operation_id, row[1], row[2], context) != row[4]:
                return None
        if operation_times and not self.step_in_window(session_id, operation_id, *operation_times,
                                                      turn_id=row[0], turn_end=turn_end):
            return None
        return row[1], row[2], DataFlowContext.from_dict(context)

    def save_patch(self, turn_id: str, text: str, flow: DataFlowContext) -> None:
        """Save the original boundary once; a later refresh may never replace it."""
        context = flow.to_dict()
        digest = index_fingerprint(text, context, turn_id)
        retain = self._can_retain(text, flow)
        with self._lock, self._sql:
            retain = retain and self.trusted
            self._sql.execute(
                "INSERT INTO patches VALUES (?,?,?,?,?) ON CONFLICT(turn_id) DO NOTHING",
                (turn_id, text if retain else None, json.dumps(context) if retain else "{}", digest, time.time()),
            )
            self._expire_patches()

    def load_patch(self, turn_id: str) -> tuple[str, DataFlowContext] | None:
        """Host-only. The caller must publish the exact bytes through the current presentation Sink."""
        with self._lock, self._sql:
            self._expire_patches()
            row = self._sql.execute("SELECT body,flow,sha256 FROM patches WHERE turn_id=?", (turn_id,)).fetchone()
            if not row or row[0] is None or not self.trusted:
                return None
            context = json.loads(row[1])
            if index_fingerprint(row[0], context, turn_id) != row[2]:
                return None
            return row[0], DataFlowContext.from_dict(context)

    def begin_command(
        self, session_id: str, command_id: str, argv: Sequence[str], cwd: str,
    ) -> tuple[Command, bool]:
        fingerprint = index_fingerprint(argv, cwd, session_id)
        with self._lock, self._sql:
            created = self._sql.execute(
                "INSERT INTO commands(id,session_id,fingerprint,status,created_at) VALUES (?,?,?,'prepared',?) "
                "ON CONFLICT(id) DO NOTHING",
                (command_id, session_id, fingerprint, utc_now()),
            )
            if self._sql.execute("SELECT fingerprint FROM commands WHERE id=?", (command_id,)).fetchone() != (fingerprint,):
                raise ValidationError("TUI command id reused with a different intent")
            return self.get_command(command_id), bool(created.rowcount)

    def get_command(self, command_id: str) -> Command:
        with self._lock:
            row = self._sql.execute(f"SELECT {_COMMAND_FIELDS} FROM commands WHERE id=?", (command_id,)).fetchone()
            if row is None:
                raise ValidationError("unknown TUI command")
            return Command(*row)

    def update_command(
        self, command_id: str, *, expected_status: str, status: str, pid: str | None = None,
        request_id: str | None = None, exit_code: int | None = None, output_request_id: str | None = None,
    ) -> Command:
        with self._lock, self._sql:
            changed = self._sql.execute(
                "UPDATE commands SET status=?, pid=COALESCE(?,pid), request_id=COALESCE(?,request_id), "
                "exit_code=COALESCE(?,exit_code), output_request_id=COALESCE(?,output_request_id) "
                "WHERE id=? AND status=? AND (pid IS NULL OR ? IS NULL OR pid=?)",
                (status, pid, request_id, exit_code, output_request_id, command_id, expected_status, pid, pid),
            )
            if not changed.rowcount:
                raise ValidationError("TUI command state changed")
            return self.get_command(command_id)

    def commands(self, session_id: str | None = None) -> list[Command]:
        with self._lock:
            query = f"SELECT {_COMMAND_FIELDS} FROM commands"
            args = ()
            if session_id is not None:
                query += " WHERE session_id=?"
                args = (session_id,)
            return [Command(*r) for r in self._sql.execute(query + " ORDER BY created_at,rowid", args)]

    def register_actor(self, pid: str) -> None:
        with self._lock, self._sql:
            self._sql.execute("INSERT OR IGNORE INTO actors VALUES (?)", (pid,))

    def project_pids(self) -> list[str]:
        with self._lock:
            return [pid for (pid,) in self._sql.execute(
                "SELECT pid FROM actors UNION SELECT pid FROM commands WHERE pid IS NOT NULL "
                "UNION SELECT pid FROM turns WHERE pid IS NOT NULL"
            )]

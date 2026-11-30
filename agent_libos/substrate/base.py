from __future__ import annotations

import hashlib
import os
import re
import shutil
import socket
import stat
import sys
import tempfile
import threading
import time
import unicodedata
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, tzinfo
from pathlib import Path
from typing import Any, Iterator, Literal, Mapping, Protocol, runtime_checkable

from agent_libos.config import DEFAULT_CONFIG
from agent_libos.models import (
    JsonRpcEndpointSpec,
    JsonRpcMethodSpec,
    JsonRpcTransportResult,
    McpProviderDiscoveryResult,
    McpProviderCallResult,
    McpServerSpec,
    McpToolListResult,
    McpToolSpec,
)
from agent_libos.models.external_effect import ExternalEffectClassification
from agent_libos.models.exceptions import FilesystemPathRejected, ValidationError

_TOOL_DEFAULTS = DEFAULT_CONFIG.tools
_PROVIDER_DNS_MAX_IN_FLIGHT = 8
_PROVIDER_DNS_SLOTS = threading.BoundedSemaphore(_PROVIDER_DNS_MAX_IN_FLIGHT)


def _bounded_provider_getaddrinfo(
    host: str,
    port: int,
    *,
    deadline: float | None,
    operation: str,
) -> list[Any]:
    """Resolve one Host name within shared provider capacity and a deadline."""

    remaining = None if deadline is None else deadline - time.monotonic()
    if remaining is not None and remaining <= 0:
        raise TimeoutError(
            f"{operation} absolute deadline exhausted waiting for DNS resolver capacity"
        )
    if not _PROVIDER_DNS_SLOTS.acquire(timeout=remaining):
        raise TimeoutError(
            f"{operation} absolute deadline exhausted waiting for DNS resolver capacity"
        )
    done = threading.Event()
    outcome: dict[str, Any] = {}

    def resolve() -> None:
        try:
            outcome["infos"] = socket.getaddrinfo(
                host,
                port,
                type=socket.SOCK_STREAM,
            )
        except BaseException as exc:
            outcome["error"] = exc
        finally:
            _PROVIDER_DNS_SLOTS.release()
            done.set()

    try:
        threading.Thread(
            target=resolve,
            name=f"agent-libos-provider-dns-{operation.lower()}",
            daemon=True,
        ).start()
    except BaseException:
        _PROVIDER_DNS_SLOTS.release()
        raise

    remaining = None if deadline is None else deadline - time.monotonic()
    if remaining is not None and remaining <= 0:
        raise TimeoutError(
            f"{operation} absolute deadline exhausted during DNS resolution for {host}"
        )
    if not done.wait(remaining):
        raise TimeoutError(
            f"{operation} absolute deadline exhausted during DNS resolution for {host}"
        )
    error = outcome.get("error")
    if error is not None:
        raise error
    return list(outcome.get("infos", []))


class HierarchicalPathLock:
    """A fair, re-entrant lock for overlapping lexical path scopes.

    The same path and ancestor/descendant scopes exclude each other while
    unrelated siblings can proceed concurrently.  A queued overlapping scope
    cannot be bypassed by later arrivals, preventing directory operations from
    starving behind a stream of child operations.  Re-entrancy may keep or
    narrow an owned scope; widening an owned child to an ancestor is rejected
    instead of risking a lock-upgrade deadlock.

    Lock keys use conservative Unicode normalization and case folding.  That
    may serialize distinct names on a case-sensitive filesystem, but it never
    allows aliases on case-insensitive Host filesystems to bypass exclusion.
    """

    def __init__(self) -> None:
        self._condition = threading.Condition(threading.RLock())
        self._active: dict[int, tuple[tuple[str, ...], int]] = {}
        self._waiters: list[tuple[int, tuple[str, ...], int]] = []
        self._next_token = 0
        self._root_tokens = threading.local()

    @staticmethod
    def order_key(path: str) -> tuple[str, ...]:
        """Return the canonical key used to order and compare path scopes.

        Callers that need to acquire several scopes can sort by this key to
        preserve the lock's canonical acquisition order.  The key is also
        suitable for coalescing aliases that this lock deliberately treats as
        the same path.
        """

        normalized = str(path).replace("\\", "/").strip("/")
        if normalized in {"", "."}:
            return ()
        return tuple(
            unicodedata.normalize("NFC", part).casefold()
            for part in normalized.split("/")
            if part not in {"", "."}
        )

    @classmethod
    def _parts(cls, path: str) -> tuple[str, ...]:
        return cls.order_key(path)

    @staticmethod
    def creation_scope(path: str) -> str:
        """Return a scope covering every parent a create may materialize.

        The workspace root already exists.  Locking the first path component
        therefore covers all possibly missing descendants shared by concurrent
        sibling creates without turning every workspace write back into one
        global lock.
        """

        normalized = str(path).replace("\\", "/").strip("/")
        if normalized in {"", "."}:
            return "."
        if "/" not in normalized:
            return normalized
        return normalized.split("/", 1)[0] or "."

    @staticmethod
    def _overlap(left: tuple[str, ...], right: tuple[str, ...]) -> bool:
        shared = min(len(left), len(right))
        return left[:shared] == right[:shared]

    @staticmethod
    def _contains(
        ancestor: tuple[str, ...],
        descendant: tuple[str, ...],
    ) -> bool:
        return (
            len(ancestor) <= len(descendant)
            and descendant[: len(ancestor)] == ancestor
        )

    def _owned_parts(self, owner: int) -> tuple[tuple[str, ...], ...]:
        return tuple(
            parts
            for parts, active_owner in self._active.values()
            if active_owner == owner
        )

    def _reentrant_narrow(
        self,
        parts: tuple[str, ...],
        owner: int,
    ) -> bool:
        return any(
            self._contains(owned, parts)
            for owned in self._owned_parts(owner)
        )

    def _reject_widening_upgrade(
        self,
        parts: tuple[str, ...],
        owner: int,
    ) -> None:
        owned_parts = self._owned_parts(owner)
        if any(self._contains(owned, parts) for owned in owned_parts):
            return
        if any(self._contains(parts, owned) for owned in owned_parts):
            raise RuntimeError(
                "cannot widen an owned filesystem path lock; "
                "acquire the ancestor scope first"
            )

    def _can_acquire(
        self,
        token: int,
        parts: tuple[str, ...],
        owner: int,
        *,
        reentrant_narrow: bool,
    ) -> bool:
        if any(
            active_owner != owner and self._overlap(parts, active_parts)
            for active_parts, active_owner in self._active.values()
        ):
            return False
        if reentrant_narrow:
            return True
        for waiter_token, waiter_parts, _waiter_owner in self._waiters:
            if waiter_token == token:
                return True
            if self._overlap(parts, waiter_parts):
                return False
        return False

    def _acquire(
        self,
        parts: tuple[str, ...],
        *,
        blocking: bool,
        timeout: float,
    ) -> int | None:
        owner = threading.get_ident()
        deadline = None if timeout < 0 else time.monotonic() + timeout
        with self._condition:
            self._reject_widening_upgrade(parts, owner)
            reentrant_narrow = self._reentrant_narrow(parts, owner)
            self._next_token += 1
            token = self._next_token
            waiter = (token, parts, owner)
            self._waiters.append(waiter)
            try:
                while not self._can_acquire(
                    token,
                    parts,
                    owner,
                    reentrant_narrow=reentrant_narrow,
                ):
                    if not blocking:
                        return None
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        return None
                    self._condition.wait(remaining)
                self._active[token] = (parts, owner)
                return token
            finally:
                if waiter in self._waiters:
                    self._waiters.remove(waiter)
                self._condition.notify_all()

    def _release(self, token: int) -> None:
        owner = threading.get_ident()
        with self._condition:
            active = self._active.get(token)
            if active is None or active[1] != owner:
                raise RuntimeError("cannot release an unowned filesystem path lock")
            self._active.pop(token)
            self._condition.notify_all()

    @contextmanager
    def hold(self, path: str) -> Iterator[None]:
        token = self._acquire(self._parts(path), blocking=True, timeout=-1)
        assert token is not None
        try:
            yield
        finally:
            self._release(token)

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if not blocking and timeout != -1:
            raise ValueError("can't specify a timeout for a non-blocking acquire")
        token = self._acquire((), blocking=blocking, timeout=timeout)
        if token is None:
            return False
        tokens = getattr(self._root_tokens, "tokens", None)
        if tokens is None:
            tokens = []
            self._root_tokens.tokens = tokens
        tokens.append(token)
        return True

    def release(self) -> None:
        tokens = getattr(self._root_tokens, "tokens", None)
        if not tokens:
            raise RuntimeError("cannot release an un-acquired filesystem root lock")
        self._release(tokens.pop())

    def __enter__(self) -> "HierarchicalPathLock":
        self.acquire()
        return self

    def __exit__(self, _exc_type: Any, _exc: BaseException | None, _tb: Any) -> None:
        self.release()


def _executable_stat_identity(value: os.stat_result) -> tuple[int, int, int, int, int]:
    change_identity = int(value.st_ctime_ns)
    if os.name == "nt":
        # Python 3.14 exposes Windows creation time as st_birthtime_ns while
        # st_ctime_ns from a descriptor and from its path can disagree for the
        # same file.  Birth time remains stable across both APIs and, together
        # with the file ID, size, mtime, and content hash, identifies the file
        # without treating every Windows executable as a replacement race.
        change_identity = int(
            getattr(value, "st_birthtime_ns", value.st_ctime_ns)
        )
    return (
        int(value.st_dev),
        int(value.st_ino),
        int(value.st_size),
        int(value.st_mtime_ns),
        change_identity,
    )


def _check_executable_absolute_deadline(
    deadline: float | None,
    *,
    stage: str,
) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError(
            f"executable operation absolute deadline exhausted during {stage}"
        )


def executable_content_sha256(
    executable: str | Path,
    *,
    deadline: float | None = None,
) -> str:
    """Hash one stable regular-file executable within an optional deadline."""

    selected = Path(executable)
    _check_executable_absolute_deadline(deadline, stage="fingerprint setup")
    try:
        path_before = os.stat(selected, follow_symlinks=False)
    except OSError:
        _check_executable_absolute_deadline(deadline, stage="fingerprint path stat")
        raise
    if stat.S_ISLNK(path_before.st_mode) or not stat.S_ISREG(path_before.st_mode):
        raise ValidationError(f"executable identity is not a regular file: {selected}")
    _check_executable_absolute_deadline(deadline, stage="fingerprint source open")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    # A path that was a regular file at resolution time can be swapped for a
    # FIFO/device before open.  O_NONBLOCK makes that adversarial race return
    # a descriptor (or an error) instead of waiting forever; fstat below then
    # rejects every non-regular target before a read is attempted.
    flags |= getattr(os, "O_NONBLOCK", 0)
    try:
        descriptor = os.open(selected, flags)
    except FileNotFoundError:
        raise
    except OSError as exc:
        _check_executable_absolute_deadline(deadline, stage="fingerprint source open")
        raise ValidationError(
            f"executable identity cannot be opened without following links: {selected}"
        ) from exc
    try:
        _check_executable_absolute_deadline(deadline, stage="fingerprint source stat")
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValidationError(f"executable identity is not a regular file: {selected}")
        if _executable_stat_identity(path_before) != _executable_stat_identity(before):
            raise ValidationError(
                f"executable identity changed while it was fingerprinted: {selected}"
            )
        digest = hashlib.sha256()
        while True:
            _check_executable_absolute_deadline(deadline, stage="fingerprint read")
            try:
                chunk = os.read(descriptor, 1024 * 1024)
            finally:
                _check_executable_absolute_deadline(
                    deadline,
                    stage="fingerprint read",
                )
            if not chunk:
                break
            digest.update(chunk)
        _check_executable_absolute_deadline(deadline, stage="fingerprint source stat")
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)

    _check_executable_absolute_deadline(deadline, stage="fingerprint path stat")
    try:
        current = os.stat(selected, follow_symlinks=False)
    except OSError as exc:
        _check_executable_absolute_deadline(deadline, stage="fingerprint path stat")
        raise ValidationError(
            f"executable identity changed while it was fingerprinted: {selected}"
        ) from exc
    _check_executable_absolute_deadline(deadline, stage="fingerprint path stat")
    if stat.S_ISLNK(current.st_mode) or not stat.S_ISREG(current.st_mode):
        raise ValidationError(f"executable identity changed to a non-regular file: {selected}")

    if (
        _executable_stat_identity(before) != _executable_stat_identity(after)
        or _executable_stat_identity(after) != _executable_stat_identity(current)
    ):
        raise ValidationError(
            f"executable identity changed while it was fingerprinted: {selected}"
        )
    return digest.hexdigest()


class ExecutableSnapshot:
    """Host-owned immutable copy of one validated executable file.

    The copy lives in a private directory outside the model-visible workspace.
    Callers pass ``executable_path`` to the provider and keep this object alive
    until the process has consumed the executable (or, for scripts, until the
    interpreter no longer needs to reopen it).
    """

    def __init__(
        self,
        *,
        source_path: Path,
        executable_path: Path,
        content_sha256: str,
        directory: Path,
    ) -> None:
        self.source_path = source_path
        self.executable_path = executable_path
        self.content_sha256 = content_sha256
        self._directory = directory
        self._closed = False

    def verify(self, *, deadline: float | None = None) -> None:
        if self._closed:
            raise ValidationError("executable snapshot is already closed")
        try:
            actual = executable_content_sha256(
                self.executable_path,
                deadline=deadline,
            )
        except TimeoutError:
            raise
        except (OSError, ValidationError) as exc:
            raise ValidationError("Host executable snapshot is no longer available") from exc
        if actual != self.content_sha256:
            raise ValidationError("Host executable snapshot content changed")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            os.chmod(self._directory, 0o700)
        except OSError:
            pass
        shutil.rmtree(self._directory, ignore_errors=True)

    def __enter__(self) -> "ExecutableSnapshot":
        return self

    def __exit__(self, _exc_type: Any, _exc: BaseException | None, _tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _copy_executable_snapshot_bytes(
    source_fd: int,
    destination_fd: int,
    *,
    deadline: float | None = None,
) -> tuple[str, bytes]:
    digest = hashlib.sha256()
    header = bytearray()
    while True:
        _check_executable_absolute_deadline(deadline, stage="snapshot read")
        try:
            chunk = os.read(source_fd, 1024 * 1024)
        finally:
            _check_executable_absolute_deadline(deadline, stage="snapshot read")
        if not chunk:
            break
        if len(header) < 2:
            header.extend(chunk[: 2 - len(header)])
        digest.update(chunk)
        remaining = memoryview(chunk)
        while remaining:
            _check_executable_absolute_deadline(deadline, stage="snapshot write")
            try:
                written = os.write(destination_fd, remaining)
            finally:
                _check_executable_absolute_deadline(deadline, stage="snapshot write")
            if written <= 0:
                raise OSError("executable snapshot write made no progress")
            remaining = remaining[written:]
    return digest.hexdigest(), bytes(header)


def _validate_executable_snapshot_source_identity(
    selected: Path,
    source_fd: int,
    before: os.stat_result,
    *,
    deadline: float | None = None,
) -> None:
    _check_executable_absolute_deadline(deadline, stage="snapshot source stat")
    after = os.fstat(source_fd)
    _check_executable_absolute_deadline(deadline, stage="snapshot path stat")
    try:
        current = os.stat(selected, follow_symlinks=False)
    except OSError as exc:
        _check_executable_absolute_deadline(deadline, stage="snapshot path stat")
        raise ValidationError(
            f"executable identity changed while it was snapshotted: {selected}"
        ) from exc
    _check_executable_absolute_deadline(deadline, stage="snapshot path stat")
    if stat.S_ISLNK(current.st_mode) or not stat.S_ISREG(current.st_mode):
        raise ValidationError(
            f"executable identity changed to a non-regular file: {selected}"
        )
    if (
        _executable_stat_identity(before) != _executable_stat_identity(after)
        or _executable_stat_identity(after) != _executable_stat_identity(current)
    ):
        raise ValidationError(
            f"executable identity changed while it was snapshotted: {selected}"
        )


def _mirror_executable_snapshot_siblings(
    selected: Path,
    dispatch_directory: Path,
    snapshot_root: Path,
    *,
    sibling_limit: int,
    sibling_policy: str,
    header: bytes,
    deadline: float | None = None,
) -> None:
    mirrored = 0
    _check_executable_absolute_deadline(deadline, stage="snapshot sibling setup")
    should_mirror_direct = sibling_policy == "all" or (
        sibling_policy == "scripts" and header == b"#!"
    )
    if should_mirror_direct:
        mirrored = _mirror_executable_siblings(
            selected,
            dispatch_directory,
            sibling_limit=sibling_limit,
            mirrored=mirrored,
            deadline=deadline,
        )
    # Native launchers commonly resolve shared libraries through
    # ``$ORIGIN/../lib`` or ``@executable_path/../lib``. Keep the copied
    # executable one directory below the private root and expose the original
    # prefix siblings there so moving the bytes does not break the loader.
    # Windows resolves adjacent DLLs in the executable directory instead.
    should_mirror_prefix = (
        os.name != "nt"
        and header != b"#!"
        and sibling_policy in {"all", "scripts"}
    )
    if should_mirror_prefix:
        _mirror_executable_siblings(
            selected.parent,
            snapshot_root,
            sibling_limit=sibling_limit,
            mirrored=mirrored,
            deadline=deadline,
        )


def _copy_snapshot_support_file(
    source: Path,
    destination: Path,
    *,
    deadline: float | None = None,
) -> None:
    """Copy one stable regular support file into an executable snapshot."""

    _check_executable_absolute_deadline(deadline, stage="snapshot support stat")
    try:
        path_before = os.stat(source, follow_symlinks=False)
    except OSError as exc:
        _check_executable_absolute_deadline(deadline, stage="snapshot support stat")
        raise ValidationError(
            f"executable snapshot cannot inspect support file: {source}"
        ) from exc
    if stat.S_ISLNK(path_before.st_mode) or not stat.S_ISREG(path_before.st_mode):
        raise ValidationError(
            f"executable snapshot support file is not a regular file: {source}"
        )

    source_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    source_flags |= getattr(os, "O_CLOEXEC", 0)
    source_flags |= getattr(os, "O_NOFOLLOW", 0)
    destination_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    destination_flags |= getattr(os, "O_BINARY", 0)
    destination_flags |= getattr(os, "O_CLOEXEC", 0)
    source_fd: int | None = None
    destination_fd: int | None = None
    try:
        _check_executable_absolute_deadline(deadline, stage="snapshot support open")
        source_fd = os.open(source, source_flags)
        before = os.fstat(source_fd)
        if (
            not stat.S_ISREG(before.st_mode)
            or _executable_stat_identity(path_before)
            != _executable_stat_identity(before)
        ):
            raise ValidationError(
                f"executable snapshot support file changed before copy: {source}"
            )
        destination_fd = os.open(destination, destination_flags, 0o600)
        _copy_executable_snapshot_bytes(
            source_fd,
            destination_fd,
            deadline=deadline,
        )
        _check_executable_absolute_deadline(deadline, stage="snapshot support fsync")
        os.fsync(destination_fd)
        _validate_executable_snapshot_source_identity(
            source,
            source_fd,
            before,
            deadline=deadline,
        )
    finally:
        if destination_fd is not None:
            os.close(destination_fd)
        if source_fd is not None:
            os.close(source_fd)


def _prepare_windows_python_venv_snapshot(
    selected: Path,
    snapshot_root: Path,
    *,
    deadline: float | None = None,
) -> None:
    """Preserve Windows virtual-environment startup beside copied Python."""

    if (
        os.name != "nt"
        or selected.parent.name.casefold() != "scripts"
        or re.fullmatch(
            r"python(?:w)?(?:\d+(?:\.\d+)*)?\.exe",
            selected.name,
            flags=re.IGNORECASE,
        )
        is None
    ):
        return
    venv_root = selected.parent.parent
    configuration = venv_root / "pyvenv.cfg"
    try:
        os.stat(configuration, follow_symlinks=False)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise ValidationError(
            "executable snapshot cannot inspect Windows virtual environment"
        ) from exc

    _copy_snapshot_support_file(
        configuration,
        snapshot_root / "pyvenv.cfg",
        deadline=deadline,
    )
    site_packages = venv_root / "Lib" / "site-packages"
    if not site_packages.is_dir():
        return
    _check_executable_absolute_deadline(
        deadline,
        stage="snapshot virtual environment bootstrap",
    )
    bootstrap = snapshot_root / "Lib" / "site-packages"
    bootstrap.mkdir(parents=True)
    # A copied Windows venv launcher derives sys.prefix from the private
    # snapshot. Re-run normal site-directory processing for the selected venv
    # so its .pth files (notably pywin32.pth) retain their ordinary semantics.
    bootstrap_line = (
        "import site; site.addsitedir("
        f"{ascii(str(site_packages))})\n"
    )
    (bootstrap / "agent_libos_venv.pth").write_text(
        bootstrap_line,
        encoding="utf-8",
    )
    _check_executable_absolute_deadline(
        deadline,
        stage="snapshot virtual environment bootstrap",
    )


def snapshot_executable(
    executable: str | Path,
    *,
    sibling_limit: int = _TOOL_DEFAULTS.executable_snapshot_sibling_limit,
    sibling_policy: str = "all",
    deadline: float | None = None,
) -> ExecutableSnapshot:
    """Copy one stable executable into a private Host-owned dispatch object.

    ``scripts`` mirrors the existing bounded sibling set only for a shebang
    script. Native POSIX executables retain a bounded view of their install
    prefix so relative dynamic-loader paths keep working after the bytes are
    moved into the private snapshot.
    """

    if sibling_policy not in {"all", "scripts", "none"}:
        raise ValidationError("executable snapshot sibling policy is invalid")

    _check_executable_absolute_deadline(deadline, stage="snapshot setup")
    selected = Path(executable)
    source_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    source_flags |= getattr(os, "O_CLOEXEC", 0)
    source_flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        source_fd = os.open(selected, source_flags)
    except FileNotFoundError:
        raise
    except OSError as exc:
        _check_executable_absolute_deadline(deadline, stage="snapshot source open")
        raise ValidationError(
            f"executable snapshot cannot open source without following links: {selected}"
        ) from exc

    directory: Path | None = None
    destination_fd: int | None = None
    try:
        _check_executable_absolute_deadline(deadline, stage="snapshot directory creation")
        directory = Path(tempfile.mkdtemp(prefix="agent-libos-executable-"))
        dispatch_directory = directory / (selected.parent.name or "bin")
        _check_executable_absolute_deadline(deadline, stage="snapshot directory creation")
        dispatch_directory.mkdir(mode=0o700)
        _check_executable_absolute_deadline(deadline, stage="snapshot directory creation")
        destination = dispatch_directory / (selected.name or "executable")
        _check_executable_absolute_deadline(deadline, stage="snapshot source stat")
        before = os.fstat(source_fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValidationError(f"executable snapshot source is not a regular file: {selected}")
        destination_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        destination_flags |= getattr(os, "O_BINARY", 0)
        destination_flags |= getattr(os, "O_CLOEXEC", 0)
        _check_executable_absolute_deadline(deadline, stage="snapshot destination open")
        destination_fd = os.open(destination, destination_flags, 0o700)
        digest, header = _copy_executable_snapshot_bytes(
            source_fd,
            destination_fd,
            deadline=deadline,
        )
        _check_executable_absolute_deadline(deadline, stage="snapshot fsync")
        os.fsync(destination_fd)
        _check_executable_absolute_deadline(deadline, stage="snapshot fsync")
        executable_mode = stat.S_IMODE(before.st_mode) & 0o555
        _check_executable_absolute_deadline(deadline, stage="snapshot mode pinning")
        if hasattr(os, "fchmod"):
            os.fchmod(destination_fd, executable_mode)
        else:  # pragma: no cover - Windows has no descriptor chmod.
            os.chmod(destination, executable_mode)
        _check_executable_absolute_deadline(deadline, stage="snapshot mode pinning")
        _validate_executable_snapshot_source_identity(
            selected,
            source_fd,
            before,
            deadline=deadline,
        )
        os.close(destination_fd)
        destination_fd = None
        _mirror_executable_snapshot_siblings(
            selected,
            dispatch_directory,
            directory,
            sibling_limit=sibling_limit,
            sibling_policy=sibling_policy,
            header=header,
            deadline=deadline,
        )
        _prepare_windows_python_venv_snapshot(
            selected,
            directory,
            deadline=deadline,
        )
        _check_executable_absolute_deadline(deadline, stage="snapshot finalization")
        os.chmod(directory, 0o500)
        _check_executable_absolute_deadline(deadline, stage="snapshot path resolution")
        source_path = selected.resolve(strict=True)
        _check_executable_absolute_deadline(deadline, stage="snapshot path resolution")
        snapshot = ExecutableSnapshot(
            source_path=source_path,
            executable_path=destination,
            content_sha256=digest,
            directory=directory,
        )
        snapshot.verify(deadline=deadline)
        _check_executable_absolute_deadline(deadline, stage="snapshot finalization")
        return snapshot
    except BaseException:
        if destination_fd is not None:
            try:
                os.close(destination_fd)
            except OSError:
                pass
        if directory is not None:
            try:
                os.chmod(directory, 0o700)
            except OSError:
                pass
            shutil.rmtree(directory, ignore_errors=True)
        raise
    finally:
        os.close(source_fd)


def _validate_executable_sibling_progress(
    *,
    sibling_limit: int,
    mirrored: int,
) -> None:
    if (
        isinstance(sibling_limit, bool)
        or not isinstance(sibling_limit, int)
        or sibling_limit <= 0
    ):
        raise ValidationError(
            "executable snapshot sibling limit must be a positive integer"
        )
    if (
        isinstance(mirrored, bool)
        or not isinstance(mirrored, int)
        or mirrored < 0
        or mirrored > sibling_limit
    ):
        raise ValidationError(
            "executable snapshot mirrored sibling count is invalid"
        )


def _mirror_executable_siblings(
    source: Path,
    snapshot_directory: Path,
    *,
    sibling_limit: int,
    mirrored: int = 0,
    deadline: float | None = None,
) -> int:
    """Expose sibling resources beside a private executable snapshot.

    Scripts commonly resolve resources relative to ``$0`` or ``__file__``.
    Executing the stable copy from a private directory must not make those
    sibling resources disappear.  The links preserve the original live
    resource semantics while the executable bytes themselves remain pinned.
    The direct sibling set is bounded and all-or-nothing.  Silently omitting a
    configuration file, plugin, or directory can change the executable's
    behavior after its Sink identity was authorized, so any enumeration/link
    failure aborts before final provider dispatch.
    """

    _validate_executable_sibling_progress(
        sibling_limit=sibling_limit,
        mirrored=mirrored,
    )
    siblings: list[Path] = []
    _check_executable_absolute_deadline(deadline, stage="snapshot sibling enumeration")
    try:
        iterator = iter(source.parent.iterdir())
        while True:
            _check_executable_absolute_deadline(
                deadline,
                stage="snapshot sibling enumeration",
            )
            try:
                sibling = next(iterator)
            except StopIteration:
                break
            _check_executable_absolute_deadline(
                deadline,
                stage="snapshot sibling enumeration",
            )
            if sibling.name == source.name:
                continue
            if mirrored + len(siblings) >= sibling_limit:
                raise ValidationError(
                    "executable snapshot sibling count exceeds configured limit "
                    f"{sibling_limit}"
                )
            siblings.append(sibling)
    except TimeoutError:
        raise
    except ValidationError:
        raise
    except OSError as exc:
        _check_executable_absolute_deadline(
            deadline,
            stage="snapshot sibling enumeration",
        )
        raise ValidationError(
            "executable snapshot cannot enumerate sibling resources"
        ) from exc
    for sibling in siblings:
        _check_executable_absolute_deadline(deadline, stage="snapshot sibling mirror")
        mirror = snapshot_directory / sibling.name
        is_directory = sibling.is_dir()
        _check_executable_absolute_deadline(deadline, stage="snapshot sibling mirror")
        try:
            mirror.symlink_to(
                sibling.absolute(),
                target_is_directory=is_directory,
            )
        except OSError as symlink_error:
            _check_executable_absolute_deadline(
                deadline,
                stage="snapshot sibling mirror",
            )
            # Windows may not permit unprivileged symlink creation. A hard
            # link preserves ordinary sibling-file access without copying
            # content; directory mirroring instead fails closed on that Host.
            if os.name != "nt" or is_directory:
                raise ValidationError(
                    "executable snapshot cannot expose sibling resource "
                    f"{sibling.name!r}"
                ) from symlink_error
            is_file = sibling.is_file()
            _check_executable_absolute_deadline(
                deadline,
                stage="snapshot sibling mirror",
            )
            if not is_file:
                raise ValidationError(
                    "executable snapshot cannot expose sibling resource "
                    f"{sibling.name!r}"
                ) from symlink_error
            try:
                os.link(sibling, mirror)
            except OSError as link_error:
                _check_executable_absolute_deadline(
                    deadline,
                    stage="snapshot sibling mirror",
                )
                raise ValidationError(
                    "executable snapshot cannot expose sibling resource "
                    f"{sibling.name!r}"
                ) from link_error
        _check_executable_absolute_deadline(deadline, stage="snapshot sibling mirror")
    return mirrored + len(siblings)


def resolve_runtime_python_alias(
    command: str,
    *,
    workspace_root: str | Path,
) -> str | None:
    """Resolve supported bare Python aliases to the Host runtime interpreter.

    A workspace-local virtualenv entry is never returned. Its resolved target
    must be outside the workspace so a model-writable checkout cannot replace
    the executable selected for the Sink identity or provider dispatch.
    """

    raw_command = Path(command)
    if raw_command.is_absolute() or "/" in command or "\\" in command:
        return None
    normalized = command.casefold()
    if normalized.endswith(".exe"):
        normalized = normalized[:-4]
    aliases = {
        "python",
        "python3",
        f"python{sys.version_info.major}",
        f"python{sys.version_info.major}.{sys.version_info.minor}",
    }
    if normalized not in aliases:
        return None
    root = Path(workspace_root).resolve(strict=False)
    candidates = (
        getattr(sys, "_base_executable", None),
        sys.executable,
    )
    for candidate in candidates:
        if not candidate:
            continue
        raw_executable = Path(candidate).expanduser()
        if not raw_executable.is_absolute():
            continue
        # Reject workspace-local aliases before following symlinks. A writable
        # virtualenv link can otherwise be retargeted to a different external
        # binary after the runtime starts.
        if raw_executable == root or root in raw_executable.parents:
            continue
        executable = raw_executable.resolve(strict=False)
        if executable == root or root in executable.parents:
            continue
        return str(executable)
    return None


@dataclass(frozen=True)
class ResolvedPath:
    relative: str
    display: str
    is_root: bool = False
    provider_identity: object | None = field(
        default=None,
        repr=False,
        compare=False,
    )


@dataclass(frozen=True)
class PathState:
    exists: bool
    kind: str
    size_bytes: int | None = None
    modified_at: str | None = None
    owner_executable: bool | None = None


@dataclass(frozen=True)
class DirectoryEntrySnapshot:
    name: str
    path: str
    kind: str
    size_bytes: int | None
    modified_at: str


@dataclass(frozen=True)
class CommandResult:
    argv: list[str]
    returncode: int
    stdout: str
    stderr: str
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    metrics: "CommandMetrics | None" = None


@dataclass(frozen=True)
class GitCommandResult:
    """Byte-preserving result returned by the Host Git provider."""

    argv: tuple[str, ...]
    returncode: int
    stdout: bytes
    stderr: bytes
    stdout_sha256: str
    stderr_sha256: str
    metrics: "CommandMetrics"


@dataclass(frozen=True)
class GitRepositoryLayout:
    """Validated identity of one worktree belonging to the pinned repository."""

    root: Path
    git_dir: Path
    common_dir: Path
    object_format: str
    linked_worktree: bool
    repository_id: str
    worktree_id: str
    git_version: str


@dataclass(frozen=True)
class GitRepositoryState:
    """Complete bounded repository state used to derive opaque CAS tokens."""

    layout: GitRepositoryLayout
    head_ref: str | None
    head_oid: str | None
    index_sha256: str
    config_sha256: str
    refs_sha256: str
    worktrees_sha256: str
    pull_requests_sha256: str
    worktree_sha256: str
    status_porcelain: bytes
    status_sha256: str


@dataclass(frozen=True)
class CommandMetrics:
    wall_seconds: float = 0.0
    cpu_seconds: float = 0.0
    peak_memory_bytes: int = 0
    killed: bool = False
    limit_kind: str | None = None


@dataclass(frozen=True)
class SubprocessLimits:
    wall_seconds: float | None = None
    cpu_seconds: float | None = None
    memory_bytes: int | None = None


class SubprocessLimitExceeded(Exception):
    def __init__(self, message: str, *, metrics: CommandMetrics, result: CommandResult | None = None) -> None:
        super().__init__(message)
        self.metrics = metrics
        self.result = result


class SubprocessTimeoutExpired(TimeoutError):
    def __init__(self, message: str, *, metrics: CommandMetrics, result: CommandResult | None = None) -> None:
        super().__init__(message)
        self.metrics = metrics
        self.result = result


class ProviderEffectNotStarted(RuntimeError):
    """Provider-certified failure before the current provider phase began.

    Primitives treat every other exception from an effectful provider call as
    an ambiguous outcome: one-shot authority remains consumed and an unknown
    external-effect record is persisted.  A provider may raise this exception
    only when it can guarantee that this callable/phase attempted no mutation,
    delivery, remote request, or other externally visible operation.  The
    certificate is phase-local: it does not erase DNS, validation, ingress, or
    any other phase already completed by a composite operation.
    """


class FilesystemContentConflict(ValidationError, ProviderEffectNotStarted):
    """A filesystem compare-and-swap precondition failed before mutation."""


class FilesystemFileMissing(FileNotFoundError):
    """Opening a file for reading failed before a content handle was acquired."""


class FilesystemProvider(Protocol):
    namespace: str
    root_display: str

    def resolve(self, path: Any) -> ResolvedPath: ...

    def state(self, path: ResolvedPath) -> PathState: ...

    def read_bytes(self, path: ResolvedPath, *, max_bytes: int | None = None) -> bytes: ...

    def write_text(
        self,
        path: ResolvedPath,
        text: str,
        encoding: str,
        newline: str | None = "\n",
        *,
        overwrite: bool = True,
    ) -> None: ...

    def make_directory(self, path: ResolvedPath, *, parents: bool, exist_ok: bool) -> None: ...

    def list_directory(self, path: ResolvedPath, *, limit: int | None = None) -> Sequence[DirectoryEntrySnapshot]: ...

    def delete_file(self, path: ResolvedPath) -> None: ...

    def contains_descendant_name(
        self,
        path: ResolvedPath,
        *,
        names: tuple[str, ...],
    ) -> bool: ...

    def delete_directory(self, path: ResolvedPath, *, recursive: bool) -> None: ...

    def delete_directory_protected(
        self,
        path: ResolvedPath,
        *,
        recursive: bool,
        protected_descendant_names: tuple[str, ...],
    ) -> None: ...

    def classify_external_effect(
        self,
        operation: str,
        context: dict[str, Any],
        result: Any,
    ) -> ExternalEffectClassification: ...


@runtime_checkable
class FilesystemCompareAndSwapProvider(Protocol):
    """Optional provider extension for atomic conditional text writes."""

    def write_text_compare_and_swap(
        self,
        path: ResolvedPath,
        text: str,
        encoding: str,
        newline: str | None = "\n",
        *,
        overwrite: bool = True,
        expected_content_sha256: str | Literal["missing"],
    ) -> None: ...


class ClockProvider(Protocol):
    def now(self, timezone: tzinfo) -> datetime: ...

    def monotonic(self) -> float: ...

    def sleep(self, seconds: float) -> None: ...

    async def asleep(self, seconds: float) -> None: ...

    def classify_external_effect(
        self,
        operation: str,
        context: dict[str, Any],
        result: Any,
    ) -> ExternalEffectClassification: ...


class ShellProvider(Protocol):
    def resolve_argv(self, argv: list[str], *, cwd: str | None = None) -> list[str]: ...

    def run(
        self,
        argv: list[str],
        *,
        timeout: float = _TOOL_DEFAULTS.shell_timeout_s,
        cwd: str | None = None,
        limits: SubprocessLimits | None = None,
        stdout_limit_chars: int | None = None,
        stderr_limit_chars: int | None = None,
        executable_snapshot: ExecutableSnapshot | None = None,
    ) -> CommandResult: ...

    def classify_external_effect(
        self,
        operation: str,
        context: dict[str, Any],
        result: Any,
    ) -> ExternalEffectClassification: ...


class GitProvider(Protocol):
    def validate_operation(
        self,
        operation: str,
        *,
        worktree: str | Path | None = None,
        remote: str | None = None,
    ) -> dict[str, str]: ...

    def validate_read_only_operation(
        self,
        operation: str,
        *,
        worktree: str | Path | None = None,
    ) -> dict[str, str]: ...

    def repository_layout(
        self,
        *,
        worktree: str | Path | None = None,
    ) -> GitRepositoryLayout: ...

    def repository_state(
        self,
        *,
        worktree: str | Path | None = None,
    ) -> GitRepositoryState: ...

    def run(
        self,
        args: Sequence[str],
        *,
        worktree: str | Path | None = None,
        timeout: float | None = None,
        stdin: bytes | None = None,
        max_output_bytes: int | None = None,
        read_only: bool = True,
        remote: str | None = None,
        expected_remote_fingerprint: str | None = None,
        verify_after: bool = True,
    ) -> GitCommandResult: ...

    def repository_lock(
        self,
        *,
        worktree: str | Path | None = None,
        timeout: float | None = None,
    ) -> Iterator[GitRepositoryLayout]: ...

    def reconcile_external_effect(self, effect: Any) -> dict[str, Any]: ...

    def remote_fingerprint(
        self,
        remote: str,
        *,
        worktree: str | Path | None = None,
    ) -> dict[str, Any]: ...

    def preflight_remote_fingerprint(
        self,
        remote: str,
        *,
        worktree: str | Path | None = None,
    ) -> dict[str, Any]: ...

    def remote_configuration(
        self,
        remote: str,
        *,
        worktree: str | Path | None = None,
    ) -> tuple[str, str, dict[str, Any]]: ...

    def prepare_managed_worktree(self, worktree_id: str) -> Path: ...

    def path_content_sha256(
        self,
        path: bytes,
        *,
        worktree: str | Path | None = None,
    ) -> str | None: ...

    def path_kind(
        self,
        path: bytes,
        *,
        worktree: str | Path | None = None,
    ) -> str: ...

    def preflight_path_kind(
        self,
        path: bytes,
        *,
        worktree: str | Path | None = None,
    ) -> str: ...

    def read_pull_request_metadata(self, pr_id: str) -> tuple[bytes, str] | None: ...

    def list_pull_request_metadata(self, *, limit: int) -> tuple[tuple[str, bytes, str], ...]: ...

    def write_pull_request_metadata(
        self,
        pr_id: str,
        data: bytes,
        *,
        expected_sha256: str | None,
        create: bool = False,
    ) -> str: ...

    def classify_external_effect(
        self,
        operation: str,
        context: dict[str, Any],
        result: Any,
    ) -> ExternalEffectClassification: ...


@runtime_checkable
class GitSubprocessScopeProvider(Protocol):
    """Optional Git provider extension for scoped subprocess supervision.

    Budgeted callers must also require ``supports_subprocess_limits`` to be
    true; the method may remain available on a platform that cannot enforce
    the requested operating-system limits.
    """

    supports_subprocess_limits: bool

    def subprocess_scope(
        self,
        *,
        limits: SubprocessLimits | None = None,
    ) -> Iterator[Any]: ...


@runtime_checkable
class GitLimitedRunProvider(Protocol):
    """Optional Git provider extension for one bounded direct invocation.

    Budgeted callers must also require ``supports_subprocess_limits`` to be
    true before calling ``run_with_limits``.
    """

    supports_subprocess_limits: bool

    def run_with_limits(
        self,
        args: Sequence[str],
        *,
        worktree: str | Path | None = None,
        timeout: float | None = None,
        stdin: bytes | None = None,
        max_output_bytes: int | None = None,
        read_only: bool = True,
        remote: str | None = None,
        expected_remote_fingerprint: str | None = None,
        verify_after: bool = True,
        limits: SubprocessLimits,
    ) -> GitCommandResult: ...


class HumanProvider(Protocol):
    def write(self, message: str) -> None: ...

    def read(self, prompt: str) -> str: ...

    def classify_external_effect(
        self,
        operation: str,
        context: dict[str, Any],
        result: Any,
    ) -> ExternalEffectClassification: ...


class JsonRpcProvider(Protocol):
    def call(
        self,
        endpoint: JsonRpcEndpointSpec,
        method: JsonRpcMethodSpec,
        request_body: bytes,
        *,
        timeout_s: float,
        max_response_bytes: int,
        resolved_addresses: tuple[str, ...] | None = None,
        resolved_headers: Mapping[str, str] | None = None,
    ) -> JsonRpcTransportResult: ...

    def classify_external_effect(
        self,
        operation: str,
        context: dict[str, Any],
        result: Any,
    ) -> ExternalEffectClassification: ...


class McpProvider(Protocol):
    def validate_and_call(
        self,
        server: McpServerSpec,
        tool: McpToolSpec,
        arguments: dict[str, Any],
        *,
        timeout_s: float,
        max_response_bytes: int,
        executable_snapshot: ExecutableSnapshot | None = None,
        runtime_environment: Mapping[str, str] | None = None,
    ) -> McpProviderCallResult: ...

    def list_tools(
        self,
        server: McpServerSpec,
        *,
        timeout_s: float,
        max_response_bytes: int,
        executable_snapshot: ExecutableSnapshot | None = None,
        runtime_environment: Mapping[str, str] | None = None,
    ) -> McpToolListResult: ...

    def call_tool(
        self,
        server: McpServerSpec,
        tool: McpToolSpec,
        arguments: dict[str, Any],
        *,
        timeout_s: float,
        max_response_bytes: int,
        executable_snapshot: ExecutableSnapshot | None = None,
        runtime_environment: Mapping[str, str] | None = None,
    ) -> McpProviderCallResult: ...

    def classify_external_effect(
        self,
        operation: str,
        context: dict[str, Any],
        result: Any,
    ) -> ExternalEffectClassification: ...


@runtime_checkable
class McpModernProtocolProvider(Protocol):
    """Opt-in SPI for MCP providers supporting modern protocol discovery.

    The marker keeps existing :class:`McpProvider` implementations source and
    runtime compatible. Runtime code must verify the exact marker before using
    this optional interface for a Manifest v2 server.
    """

    supports_mcp_modern_protocol: Literal[True]

    def discover(
        self,
        server: McpServerSpec,
        *,
        timeout_s: float,
        max_response_bytes: int,
        executable_snapshot: ExecutableSnapshot | None = None,
        runtime_environment: Mapping[str, str] | None = None,
        limits: SubprocessLimits | None = None,
    ) -> McpProviderDiscoveryResult: ...


@runtime_checkable
class McpAbsoluteDeadlineProvider(Protocol):
    """Opt-in MCP SPI whose dispatch methods accept ``deadline=``.

    The absolute monotonic deadline is shared with primitive DNS, executable
    snapshotting, negotiation, pagination, and the final Tool call. Providers
    exposing this exact marker must not replace it with a fresh relative timer.
    """

    supports_mcp_absolute_deadline: Literal[True]


@runtime_checkable
class McpSubprocessLimitsProvider(Protocol):
    """Opt-in marker for MCP dispatch methods that accept ``limits=``.

    A provider exposing this marker with the exact value ``True`` guarantees
    that its ``validate_and_call``, ``list_tools``, and ``call_tool`` methods
    accept an optional :class:`SubprocessLimits` keyword argument.
    """

    supports_subprocess_limits: Literal[True]


class ResourceProviderSubstrate(Protocol):
    """Collection of host-effect providers behind libOS primitives.

    Providers implement concrete filesystem, clock, shell, and human I/O
    backends. Primitive managers remain responsible for process identity,
    capability checks, approval, events, and audit before calling providers.
    """

    filesystem: FilesystemProvider
    clock: ClockProvider
    shell: ShellProvider
    git: GitProvider
    human: HumanProvider
    jsonrpc: JsonRpcProvider
    mcp: McpProvider
    workspace_display: str

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class LibOSError(Exception):
    """Base exception for Agent libOS runtime errors.

    ``details`` is an optional bag of identifier-shaped diagnostic codes (for
    example ``{"hint": "list_field_is_not_a_list"}``).  The tool boundary
    projects only entries whose key and value satisfy the closed identifier
    grammar to the model; the message text itself stays hashed.
    """

    def __init__(
        self,
        *args: Any,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(*args)
        # Only materialize the attribute when there is something to carry, so
        # exceptions that never declare codes keep their minimal attribute set.
        # Subclasses such as ``GitError`` assign ``details`` before delegating
        # here; merge instead of clobbering so their codes survive.
        existing = vars(self).get("details")
        if details or existing is not None:
            merged: dict[str, Any] = dict(existing or {})
            merged.update(details or {})
            self.details = merged


class NotFound(LibOSError):
    pass


class CapabilityDenied(LibOSError):
    pass


class FilesystemPathRejected(CapabilityDenied):
    """A provider inspected path metadata and rejected the path before content access."""


class SemanticAuthorityTripDeferred(CapabilityDenied):
    """Payload-free safety trip that must be persisted after UoW rollback.

    Semantic authority is revalidated from inside protected-effect
    transactions.  Persisting the durable kill switch in a nested savepoint
    would be undone when the authority denial rolls back that outer
    transaction.  This exception carries only Host-generated digests so the
    boundary can retry the trip after the outer transaction has unwound.
    """

    def __init__(
        self,
        message: str,
        *,
        trip_code: str,
        evidence_sha256: str,
        tenant_bucket_sha256: str | None,
    ) -> None:
        if not isinstance(trip_code, str) or not trip_code:
            raise TypeError("deferred semantic safety trip requires trip_code")
        if (
            not isinstance(evidence_sha256, str)
            or len(evidence_sha256) != 64
            or any(character not in "0123456789abcdef" for character in evidence_sha256)
        ):
            raise TypeError(
                "deferred semantic safety trip requires a SHA-256 evidence digest"
            )
        if tenant_bucket_sha256 is not None and (
            not isinstance(tenant_bucket_sha256, str)
            or len(tenant_bucket_sha256) != 64
            or any(
                character not in "0123456789abcdef"
                for character in tenant_bucket_sha256
            )
        ):
            raise TypeError(
                "deferred semantic safety trip tenant bucket must be a SHA-256 digest"
            )
        self.trip_code = trip_code
        self.evidence_sha256 = evidence_sha256
        self.tenant_bucket_sha256 = tenant_bucket_sha256
        super().__init__(message)


class HumanApprovalRequired(LibOSError):
    def __init__(self, request_id: str, message: str):
        super().__init__(message)
        self.request_id = request_id


class HumanResponseRequired(HumanApprovalRequired):
    pass


class ProcessWaitRequired(LibOSError):
    def __init__(self, child_pid: str, message: str, resume_action: dict | None = None):
        super().__init__(message)
        self.child_pid = child_pid
        self.resume_action = dict(resume_action) if resume_action is not None else None


class ProcessMessageWaitRequired(LibOSError):
    def __init__(self, recipient_pid: str, filters: dict, message: str):
        super().__init__(message)
        self.recipient_pid = recipient_pid
        self.filters = dict(filters)


class PolicyDenied(LibOSError):
    pass


class ProcessError(LibOSError):
    pass


class ProcessRevisionConflict(ProcessError):
    """A process mutation lost its compare-and-swap race."""

    pass


class TaskRunRevisionConflict(ProcessError):
    """A durable TaskRun mutation lost its revision or epoch fence."""

    pass


class TaskRunCommandConflict(TaskRunRevisionConflict):
    """A TaskRun idempotency key was reused for a different request."""

    pass


class ProcessTerminalCleanupRequired(ProcessError):
    """A terminal outcome committed, but its durable cleanup is incomplete."""

    def __init__(
        self,
        *,
        pid: str,
        phase: str,
        attempt: int,
    ) -> None:
        self.pid = str(pid)
        self.phase = str(phase)
        self.attempt = int(attempt)
        super().__init__(
            "process terminal cleanup remains incomplete: "
            f"{self.pid} phase={self.phase} attempt={self.attempt}"
        )


class RuntimePublicationPending(ProcessError):
    """A linked runtime publication still owns an operation's final outcome."""

    def __init__(
        self,
        *,
        publication_id: str,
        operation_id: str,
        state: str,
        phase: str,
    ) -> None:
        self.publication_id = str(publication_id)
        self.operation_id = str(operation_id)
        self.state = str(state)
        self.phase = str(phase)
        super().__init__(
            "runtime publication outcome remains pending: "
            f"{self.publication_id} ({self.state}/{self.phase})"
        )


class RuntimeRecoveryRequired(ProcessError):
    """A failed exec compensation requires reopen before further mutation."""

    def __init__(
        self,
        *,
        publication_id: str,
        operation_id: str,
        pid: str,
        state: str,
        phase: str,
        _issuer_token: object | None = None,
    ) -> None:
        self.publication_id = str(publication_id)
        self.operation_id = str(operation_id)
        self.pid = str(pid)
        self.state = str(state)
        self.phase = str(phase)
        self._issuer_token = _issuer_token
        super().__init__(
            "runtime recovery is required before further mutation: "
            f"{self.publication_id} ({self.state}/{self.phase})"
        )


class ResourceLimitExceeded(ProcessError):
    pass


class ValidationError(LibOSError):
    pass


class FileReadLimitExceeded(ValidationError):
    """A complete file snapshot cannot fit within the requested byte limit."""


class TaskRunCompletionContractError(ValidationError):
    """A Durable TaskRun completion contract failed local integrity checks.

    The exception deliberately carries only the Run identity and an already
    sanitized blocker projection.  Callers may validate the contract while a
    Store critical section is held, then persist ``needs_attention`` only after
    that critical section has unwound.
    """

    def __init__(
        self,
        message: str,
        *,
        run_id: str,
        blocker: dict,
    ) -> None:
        self.run_id = str(run_id)
        self.blocker = dict(blocker)
        super().__init__(message)


class SkillPackageChanged(ValidationError):
    """A hash-pinned Skill activation no longer matches visible content.

    ``details`` carries identifier-shaped codes only: the current package hash
    lets the model re-pin in one retry instead of re-running discovery, which
    is exactly what a fresh discovery would return.  A model copying a
    64-character hash by hand mistypes one digit surprisingly often.
    """

    def __init__(
        self,
        message: str,
        *,
        current_package_sha256: str | None = None,
    ) -> None:
        super().__init__(message)
        self.current_package_sha256 = current_package_sha256
        self.details: dict[str, str] = {}
        if current_package_sha256:
            self.details = {
                "hint": "retry_activation_with_current_package_sha256",
                "current_package_sha256": current_package_sha256,
            }


class GitError(LibOSError):
    """Stable domain error raised by the first-class Git boundary."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        operation: str | None = None,
        retryable: bool = False,
        details: dict | None = None,
    ) -> None:
        self.code = str(code)
        self.operation = str(operation) if operation is not None else None
        self.retryable = bool(retryable)
        self.details = dict(details or {})
        super().__init__(message)

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "message": str(self),
            "operation": self.operation,
            "retryable": self.retryable,
            "details": dict(self.details),
        }


class DurableObjectFinalizerUnavailable(ValidationError):
    """A durable cleanup intent has no restart-stable handler."""

    pass


class ProviderHostError(LibOSError, RuntimeError):
    """Stable public replacement for an exception raised by a Host provider."""

    def __init__(self, *, code: str, error_type: str, correlation_id: str):
        self.code = str(code)
        self.error_type = str(error_type)
        self.correlation_id = str(correlation_id)
        super().__init__(
            f"{self.code}: {self.error_type} (correlation_id={self.correlation_id})"
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "error_type": self.error_type,
            "correlation_id": self.correlation_id,
        }


class UnsupportedStoreVersion(ValidationError):
    """The runtime store belongs to an unsupported on-disk schema generation."""

    pass


class SandboxError(LibOSError):
    pass

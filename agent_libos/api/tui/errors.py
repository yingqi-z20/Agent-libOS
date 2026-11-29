"""Errors that carry Host-authored, directly displayable workbench guidance."""
from agent_libos.models.exceptions import ValidationError


class WorkbenchInputError(ValidationError):
    """A workbench input error whose message is safe for the local operator."""


class SubmissionNotStarted(WorkbenchInputError):
    """Admission failed before input delivery; another submission may use a fresh receipt."""

    def __init__(self, reason: Exception) -> None:
        super().__init__("Turn did not start")
        self.reason = reason

from __future__ import annotations

import threading
from typing import Any

from agent_libos.capability.effect_binding import canonical_effect_hash
from agent_libos.models.external_effect import ExternalEffectRecord
from agent_libos.models.exceptions import ValidationError


class HumanPresentationService:
    """Own per-provider presentation delivery receipts."""

    def __init__(self, *, receipt_limit: int) -> None:
        self._lock = threading.RLock()
        self._receipts: dict[tuple[str, str, int], tuple[str, Any]] = {}
        self._receipt_limit = max(1, receipt_limit)

    @staticmethod
    def normalize(value: str) -> str:
        selected = str(value).strip().lower()
        if selected not in {"gui", "tui"}:
            raise ValidationError(f"unsupported Human presentation: {value}")
        return selected

    @staticmethod
    def is_prepared_view(effect: ExternalEffectRecord) -> bool:
        """Identify display-only writes, including those created by older hosts."""
        context = effect.provider_metadata.get("context")
        if not isinstance(context, dict):
            return False
        channel = context.get("channel")
        purpose = context.get("purpose")
        if purpose in ("gui_presentation", "tui_presentation"):
            request_id = context.get("request_id")
            if not (
                isinstance(request_id, str) and request_id and purpose == f"{channel}_presentation"
                and (effect.idempotency_key or "").startswith(f"human:{channel}:present:{request_id}:")
            ):
                raise ValidationError(f"invalid prepared Human presentation identity: {effect.effect_id}")
            return True
        # The original CLI/TUI display bound the entire observation as its
        # canonical arguments. A durable output instead binds its request and
        # message; missing request identity on such a record must still fail.
        fields = {"bytes", "channel", "sha256"}
        if purpose == "terminal_display":
            fields.add("purpose")
        return set(context) == fields and effect.canonical_args_hash == canonical_effect_hash(context)

    def was_delivered(
        self,
        *,
        presentation: str,
        request_id: str,
        provider: Any,
        view_sha256: str,
    ) -> bool:
        key = (presentation, request_id, id(provider))
        with self._lock:
            receipt = self._receipts.get(key)
            delivered = bool(
                receipt is not None
                and receipt[0] == view_sha256
                and receipt[1] is provider
            )
            if delivered:
                self._receipts[key] = self._receipts.pop(key)
            return delivered

    def mark_delivered(
        self,
        *,
        presentation: str,
        request_id: str,
        provider: Any,
        view_sha256: str,
    ) -> None:
        key = (presentation, request_id, id(provider))
        with self._lock:
            self._receipts.pop(key, None)
            self._receipts[key] = (view_sha256, provider)
            while len(self._receipts) > self._receipt_limit:
                oldest = next(iter(self._receipts))
                self._receipts.pop(oldest, None)

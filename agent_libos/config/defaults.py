from __future__ import annotations

import hashlib
import math
import re
from dataclasses import field
from typing import Annotated, Final, Literal
from urllib.parse import SplitResult, unquote_plus, urlsplit, urlunsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BeforeValidator, ConfigDict, StrictBool, StrictFloat, StrictInt, StrictStr
from pydantic.dataclasses import dataclass

from agent_libos.models.capability import AuthorityRule
from agent_libos.models.data_flow import (
    DataIntegrity,
    DataSensitivity,
    SinkTrustLevel,
    SinkTrustRule,
    sensitivity_rank,
)
from agent_libos.models.semantic import SemanticPolicyEpochV1
from agent_libos.utils.yaml_loader import YAML_MAX_UTF8_BYTES

_PYDANTIC_CONFIG = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
_TIMEZONE_KEY_PATTERN = re.compile(
    r"[A-Za-z0-9._+-]+(?:/[A-Za-z0-9._+-]+)*\Z"
)
_ENVIRONMENT_VARIABLE_NAME_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_FIXED_TIMEZONE_FALLBACK_KEYS = frozenset({"Asia/Shanghai"})

# The current MCP release contract allows automatic modern discovery to consume no more
# than five seconds, even when the enclosing operation has a longer deadline.
MCP_PROTOCOL_PROBE_TIMEOUT_MAX_S: Final[float] = 5.0
MCP_LIST_MAX_PAGES_HARD: Final[int] = 16
MCP_TOOL_CATALOG_HARD_LIMIT: Final[int] = 100
MCP_COMPLETION_VALUES_HARD_LIMIT: Final[int] = 100
MCP_V3_CATALOG_HARD_LIMIT: Final[int] = 1_000
MCP_LEGACY_LIST_LIMIT_DEFAULT: Final[int] = 100

ShellPolicyLevel = Literal[
    "always_deny",
    "allowlist_auto_else_ask",
    "blocklist_ask_else_auto",
    "always_allow",
]


def _normalize_prompt_cache_retention(value: object) -> object:
    if value == "in-memory":
        return "in_memory"
    return value


PromptCacheRetention = Annotated[
    Literal["in_memory", "24h"] | None,
    BeforeValidator(_normalize_prompt_cache_retention),
]
PromptLayout = Literal["auto", "legacy_v1", "cache_optimized_v2"]
PromptCacheMode = Literal["auto", "provider_default", "implicit", "explicit"]
PromptCacheTTL = Literal["30m"] | None
ReasoningContext = Literal["auto", "current_turn", "all_turns"]

_SENSITIVE_LLM_URL_QUERY_KEY_NAMES = frozenset(
    {
        "api_key",
        "apikey",
        "auth",
        "authorization",
        "code",
        "credential",
        "credentials",
        "key",
        "pass",
        "passwd",
        "password",
        "pwd",
        "secret",
        "sig",
        "signature",
        "token",
    }
)
_SENSITIVE_LLM_URL_QUERY_KEY_SUFFIXES = (
    "_api_key",
    "_auth",
    "_credential",
    "_credentials",
    "_key",
    "_pass",
    "_passwd",
    "_password",
    "_secret",
    "_sig",
    "_signature",
    "_token",
)
_SENSITIVE_LLM_URL_QUERY_KEY_COMPACT_SUFFIXES = (
    "apikey",
    "credential",
    "credentials",
    "passwd",
    "password",
    "secret",
    "signature",
    "token",
)


def _is_sensitive_llm_url_query_key(raw_key: str) -> bool:
    decoded = unquote_plus(raw_key).strip().casefold()
    normalized = re.sub(r"[^a-z0-9]+", "_", decoded).strip("_")
    return (
        normalized in _SENSITIVE_LLM_URL_QUERY_KEY_NAMES
        or normalized.endswith(_SENSITIVE_LLM_URL_QUERY_KEY_SUFFIXES)
        or normalized.endswith(_SENSITIVE_LLM_URL_QUERY_KEY_COMPACT_SUFFIXES)
    )


def _llm_url_query_fields(query: str) -> tuple[str, ...]:
    return tuple(field for field in re.split(r"[&;]", query) if field)


def _split_llm_base_url(value: str, *, label: str) -> SplitResult:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty HTTP(S) URL")
    if (
        value != value.strip()
        or "\\" in value
        or any(
            character.isspace() or ord(character) < 32 or ord(character) == 127
            for character in value
        )
    ):
        raise ValueError(f"{label} must be a valid HTTP(S) URL")
    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        parsed.port
    except (UnicodeError, ValueError) as exc:
        raise ValueError(f"{label} must be a valid HTTP(S) URL") from exc
    if (
        parsed.scheme.casefold() not in {"http", "https"}
        or not parsed.netloc
        or not hostname
    ):
        raise ValueError(f"{label} must be an HTTP(S) URL")
    return parsed


def validate_llm_base_url(value: str, *, label: str = "LLM profile base_url") -> str:
    """Validate an endpoint without permitting credentials in URL components."""

    parsed = _split_llm_base_url(value, label=label)
    if "@" in parsed.netloc:
        raise ValueError(f"{label} must not include userinfo")
    if "#" in value:
        raise ValueError(f"{label} must not include a fragment")
    for field in _llm_url_query_fields(parsed.query):
        raw_key = field.partition("=")[0]
        if _is_sensitive_llm_url_query_key(raw_key):
            raise ValueError(f"{label} must not include sensitive query parameters")
    return value


def sanitize_llm_base_url_for_summary(value: object) -> str | None:
    """Return a display-safe endpoint for profiles that bypassed validation."""

    if not isinstance(value, str):
        return None
    try:
        parsed = _split_llm_base_url(value, label="LLM profile base_url")
    except ValueError:
        return None
    _userinfo, separator, hostinfo = parsed.netloc.rpartition("@")
    netloc = hostinfo if separator else parsed.netloc
    safe_query_fields = tuple(
        field
        for field in _llm_url_query_fields(parsed.query)
        if not _is_sensitive_llm_url_query_key(field.partition("=")[0])
    )
    return urlunsplit(
        SplitResult(
            parsed.scheme,
            netloc,
            parsed.path,
            "&".join(safe_query_fields),
            "",
        )
    )


def _validate_runtime_page_bounds(
    name: str,
    *,
    page_size: int,
    hard_limit: int,
) -> None:
    if page_size <= 0:
        raise ValueError(f"runtime.{name}_page_size must be greater than zero")
    if hard_limit <= 0:
        raise ValueError(f"runtime.{name}_page_hard_limit must be greater than zero")
    if page_size > hard_limit:
        raise ValueError(
            f"runtime.{name}_page_size must not exceed "
            f"runtime.{name}_page_hard_limit"
        )


class _ImmutableDict(dict):
    """Small immutable dict used by frozen configuration value objects."""

    @staticmethod
    def _reject_mutation(*args: object, **kwargs: object) -> None:
        raise TypeError("configuration mappings are immutable")

    __setitem__ = _reject_mutation
    __delitem__ = _reject_mutation
    __ior__ = _reject_mutation
    clear = _reject_mutation
    pop = _reject_mutation
    popitem = _reject_mutation
    setdefault = _reject_mutation
    update = _reject_mutation

    def __copy__(self) -> "_ImmutableDict":
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> "_ImmutableDict":
        return self


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class ShellCommandRule:
    argv: tuple[str, ...]
    match: Literal["exact", "prefix"] = "exact"
    description: str = ""

    def __post_init__(self) -> None:
        if not self.argv:
            raise ValueError("shell command rule argv must include an executable")
        if not self.argv[0].strip():
            raise ValueError("shell command rule argv[0] must be a non-empty executable")
        if any("\x00" in token for token in self.argv):
            raise ValueError("shell command rule argv must not contain NUL bytes")


CURRENT_CODING_IMAGE_ID = "coding-agent:v1"
LEGACY_CODING_IMAGE_ID = "coding-agent:v0"


def is_coding_image(image_id: str, configured_id: str) -> bool:
    return image_id == configured_id or (
        configured_id == CURRENT_CODING_IMAGE_ID and image_id == LEGACY_CODING_IMAGE_ID
    )


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class RuntimeDefaults:
    local_store_target: str = "user"
    # Compatibility-only 1.x input; the runtime store target is authoritative.
    runtime_db_filename: str = ".agent_libos.sqlite"
    store_backend: Literal["sqlite", "postgres"] = "sqlite"
    store_dsn: str | None = None
    workspace_namespace: str = "workspace"
    default_image_id: str = "base-agent:v0"
    coding_image_id: str = CURRENT_CODING_IMAGE_ID
    default_human: str = "owner"
    terminal_channel: str = "terminal"
    run_until_idle_max_quanta: int | None = None
    launcher_max_quanta: int = 40
    launch_authority_mode: Literal["manifest_required"] = "manifest_required"
    publication_recovery_max_attempts: StrictInt = 3
    publication_reconciliation_page_size: StrictInt = 500
    publication_reconciliation_page_hard_limit: StrictInt = 5_000
    publication_artifact_lookup_hard_limit: StrictInt = 5_000
    resource_usage_reservation_recovery_page_size: StrictInt = 500
    resource_usage_reservation_recovery_page_hard_limit: StrictInt = 5_000
    capability_use_reservation_recovery_page_size: StrictInt = 500
    capability_use_reservation_recovery_page_hard_limit: StrictInt = 5_000
    object_payload_recovery_page_size: StrictInt = 500
    object_payload_recovery_page_hard_limit: StrictInt = 5_000
    object_task_recovery_page_size: StrictInt = 500
    object_task_recovery_page_hard_limit: StrictInt = 5_000
    jit_rehydration_page_size: StrictInt = 500
    jit_rehydration_page_hard_limit: StrictInt = 5_000
    external_effect_recovery_page_size: StrictInt = 500
    external_effect_recovery_page_hard_limit: StrictInt = 5_000
    operation_recovery_page_size: StrictInt = 500
    operation_recovery_page_hard_limit: StrictInt = 5_000
    payload_retention_enabled: bool = False
    payload_retention_summary_after_seconds: StrictInt | None = None
    payload_retention_hash_only_after_seconds: StrictInt | None = None
    payload_retention_page_size: StrictInt = 100
    payload_retention_page_hard_limit: StrictInt = 1_000
    process_terminal_cleanup_recovery_page_size: StrictInt = 500
    process_terminal_cleanup_recovery_page_hard_limit: StrictInt = 5_000

    def __post_init__(self) -> None:
        if self.publication_recovery_max_attempts <= 0:
            raise ValueError(
                "runtime.publication_recovery_max_attempts must be greater than zero"
            )
        _validate_runtime_page_bounds(
            "publication_reconciliation",
            page_size=self.publication_reconciliation_page_size,
            hard_limit=self.publication_reconciliation_page_hard_limit,
        )
        if self.publication_artifact_lookup_hard_limit <= 0:
            raise ValueError(
                "runtime.publication_artifact_lookup_hard_limit must be greater than zero"
            )
        _validate_runtime_page_bounds(
            "resource_usage_reservation_recovery",
            page_size=self.resource_usage_reservation_recovery_page_size,
            hard_limit=self.resource_usage_reservation_recovery_page_hard_limit,
        )
        _validate_runtime_page_bounds(
            "capability_use_reservation_recovery",
            page_size=self.capability_use_reservation_recovery_page_size,
            hard_limit=self.capability_use_reservation_recovery_page_hard_limit,
        )
        _validate_runtime_page_bounds(
            "object_payload_recovery",
            page_size=self.object_payload_recovery_page_size,
            hard_limit=self.object_payload_recovery_page_hard_limit,
        )
        _validate_runtime_page_bounds(
            "object_task_recovery",
            page_size=self.object_task_recovery_page_size,
            hard_limit=self.object_task_recovery_page_hard_limit,
        )
        _validate_runtime_page_bounds(
            "jit_rehydration",
            page_size=self.jit_rehydration_page_size,
            hard_limit=self.jit_rehydration_page_hard_limit,
        )
        _validate_runtime_page_bounds(
            "external_effect_recovery",
            page_size=self.external_effect_recovery_page_size,
            hard_limit=self.external_effect_recovery_page_hard_limit,
        )
        _validate_runtime_page_bounds(
            "operation_recovery",
            page_size=self.operation_recovery_page_size,
            hard_limit=self.operation_recovery_page_hard_limit,
        )
        _validate_runtime_page_bounds(
            "process_terminal_cleanup_recovery",
            page_size=self.process_terminal_cleanup_recovery_page_size,
            hard_limit=self.process_terminal_cleanup_recovery_page_hard_limit,
        )
        for name in (
            "payload_retention_summary_after_seconds",
            "payload_retention_hash_only_after_seconds",
        ):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(
                    f"runtime.{name} must be a non-negative integer or None"
                )
        if (
            self.payload_retention_enabled
            and self.payload_retention_summary_after_seconds is None
        ):
            raise ValueError(
                "runtime.payload_retention_enabled requires "
                "payload_retention_summary_after_seconds"
            )
        if (
            self.payload_retention_hash_only_after_seconds is not None
            and self.payload_retention_summary_after_seconds is None
        ):
            raise ValueError(
                "runtime.payload_retention_hash_only_after_seconds requires "
                "payload_retention_summary_after_seconds"
            )
        if (
            self.payload_retention_hash_only_after_seconds is not None
            and self.payload_retention_summary_after_seconds is not None
            and self.payload_retention_hash_only_after_seconds
            < self.payload_retention_summary_after_seconds
        ):
            raise ValueError(
                "runtime.payload_retention_hash_only_after_seconds must be at least "
                "payload_retention_summary_after_seconds"
            )
        if self.payload_retention_page_size <= 0:
            raise ValueError(
                "runtime.payload_retention_page_size must be greater than zero"
            )
        if self.payload_retention_page_hard_limit <= 0:
            raise ValueError(
                "runtime.payload_retention_page_hard_limit must be greater than zero"
            )
        if self.payload_retention_page_size > self.payload_retention_page_hard_limit:
            raise ValueError(
                "runtime.payload_retention_page_size must not exceed "
                "runtime.payload_retention_page_hard_limit"
            )

    @property
    def default_human_resource(self) -> str:
        return f"human:{self.default_human}"

    @property
    def default_human_actor(self) -> str:
        return f"human:{self.default_human}"


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class GuiDefaults:
    """Local desktop console defaults.

    The GUI server is a localhost-only host control surface, but it still needs
    bounded buffers and request sizes so a renderer bug cannot exhaust the
    Python runtime process.
    """

    event_buffer_limit: int = 1_000
    request_body_max_bytes: int = 25_165_824
    scheduler_shutdown_join_timeout_s: float = 2.0
    http_shutdown_delay_s: float = 0.2
    object_task_wait_default_timeout_s: float = 30.0
    object_task_wait_max_timeout_s: float = 300.0
    snapshot_event_limit: int = 200
    snapshot_audit_limit: int = 200
    snapshot_llm_call_limit: int = 100
    snapshot_process_message_limit: int = 100
    snapshot_process_llm_call_limit: int = 20
    snapshot_object_task_limit: int = 100
    snapshot_collection_max_items: int = 200
    snapshot_string_max_chars: int = 8_192
    sse_payload_max_bytes: int = 262_144
    agent_rating_comment_max_chars: int = 2_000
    tui_poll_interval_s: StrictFloat = 0.65
    tui_history_page_size: StrictInt = 8
    tui_input_history_limit: StrictInt = 50
    tui_theme: StrictStr = "textual-dark"


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class CapabilityDefaults:
    default_delegation_depth: int = 4
    max_rights_per_capability: int = 16
    max_constraints_bytes: int = 16_384
    list_limit: int = 100
    decision_explain_preview_chars: int = 2_000
    regex_pattern_max_bytes: StrictInt = 1_024
    regex_token_max_bytes: StrictInt = 4_096
    regex_match_timeout_s: StrictFloat = 0.05


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class DataFlowDefaults:
    """Host-owned defaults for runtime-mediated data egress.

    Unmatched sinks are intentionally fixed to untrusted/normal. Additional
    clearance must be attached to a concrete or trailing-wildcard sink rule.
    """

    default_trust_level: SinkTrustLevel = SinkTrustLevel.UNTRUSTED
    default_max_sensitivity: DataSensitivity = DataSensitivity.NORMAL
    sink_rules: tuple[SinkTrustRule, ...] = ()
    operation_minimum_integrity: dict[str, DataIntegrity] = field(default_factory=dict)
    registry_resource: str = "data_flow_sink_registry:*"
    registry_list_limit: int = 100
    decision_list_limit: int = 1_000
    file_binding_list_limit: int = 1_000

    def __post_init__(self) -> None:
        normalized: dict[str, DataIntegrity] = {}
        for raw_name, raw_integrity in self.operation_minimum_integrity.items():
            name = str(raw_name)
            if not name or name != name.strip():
                raise ValueError(
                    "data_flow.operation_minimum_integrity keys must be "
                    "non-empty exact contract names"
                )
            normalized[name] = DataIntegrity(raw_integrity)
        object.__setattr__(
            self,
            "operation_minimum_integrity",
            _ImmutableDict(normalized),
        )


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class SchedulerDefaults:
    max_quanta: int | None = None
    poll_interval_s: float = 0.01
    max_workers: StrictInt = 8
    drain_window_s: float = 0.5
    shutdown_join_timeout_s: float = 2.0


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class ProcessDefaults:
    max_tool_calls: StrictInt = 256
    max_child_processes: int = 16
    max_runtime_seconds: float | None = None
    max_context_materialization_tokens: int = 262_144
    max_context_materialization_total_tokens: int | None = None
    max_llm_calls: int | None = None
    max_llm_total_tokens: int | None = None
    max_subprocess_wall_seconds: float | None = None
    max_subprocess_cpu_seconds: float | None = None
    max_subprocess_memory_bytes: int | None = None
    max_external_read_bytes: int | None = None
    max_external_write_bytes: int | None = None
    max_jsonrpc_bytes: int | None = None
    max_mcp_bytes: int | None = None
    max_deno_syscalls: int | None = None
    default_goal_text: str = "Run agent process"
    default_working_directory: str = "."
    fork_budget_divisor: int = 2
    fork_min_tool_calls: int = 1
    fork_min_child_processes: int = 0


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class ProviderToolsConfig:
    """Host-owned, provider-specific hosted tools; no transport escape hatch."""

    provider: Literal["openai", "aliyun"]
    web_search: StrictBool = False
    web_extractor: StrictBool = False
    code_interpreter: StrictBool = False
    file_ids: tuple[StrictStr, ...] = ()

    def __post_init__(self) -> None:
        if self.provider == "openai" and self.web_extractor:
            raise ValueError("OpenAI provider tools do not support web_extractor")
        if self.web_extractor and not self.web_search:
            raise ValueError("provider web_extractor requires web_search")
        if self.file_ids and self.provider != "openai":
            raise ValueError("provider file_ids are supported only for OpenAI")
        if self.file_ids and not self.code_interpreter:
            raise ValueError("provider file_ids require code_interpreter")
        if len(self.file_ids) > 100:
            raise ValueError("provider file_ids must contain at most 100 identifiers")
        if len(set(self.file_ids)) != len(self.file_ids):
            raise ValueError("provider file_ids must not contain duplicates")
        if any(
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,255}", value) is None
            for value in self.file_ids
        ):
            raise ValueError("provider file_ids must be bounded remote identifiers, not paths or URLs")

    @property
    def enabled(self) -> bool:
        return self.web_search or self.web_extractor or self.code_interpreter


def normalize_provider_tools(
    value: ProviderToolsConfig | dict[str, object] | None,
) -> ProviderToolsConfig | None:
    """Validate an optional tools configuration and canonicalize disabled tools."""

    if value is None:
        return None
    if isinstance(value, dict):
        value = ProviderToolsConfig(**value)
    if not isinstance(value, ProviderToolsConfig):
        raise ValueError("provider_tools must be a ProviderToolsConfig object or null")
    return value if value.enabled else None


def validate_provider_tools_api_mode(
    tools: ProviderToolsConfig | None, api_mode: str | None,
    reasoning_effort: str | None = None,
) -> None:
    if (tools is not None and tools.provider == "aliyun"
            and (tools.code_interpreter or tools.web_extractor)
            and isinstance(reasoning_effort, str) and reasoning_effort.strip().lower() == "none"):
        raise ValueError("Aliyun code_interpreter and web_extractor require thinking; reasoning_effort cannot be none")
    if tools is None or api_mode != "chat":
        return
    if tools.provider != "aliyun" or tools.code_interpreter or tools.web_extractor:
        raise ValueError("Chat provider tools support only Aliyun web_search; select Responses")


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class LLMProfile:
    kind: Literal["openai_compatible"] = "openai_compatible"
    base_url: str | None = None
    model: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    api_mode: Literal["auto", "responses", "chat"] | None = None
    timeout_s: float | None = None
    max_retries: int | None = None
    store: bool | None = None
    reasoning_effort: str | None = None
    reasoning_context: ReasoningContext | None = None
    responses_replay: StrictBool | None = None
    provider_tools: ProviderToolsConfig | None = None
    verbosity: Literal["low", "medium", "high"] | None = None
    safety_identifier: str | None = None
    safety_identifier_env: str | None = None
    prompt_cache_key: str | None = None
    prompt_layout: PromptLayout | None = None
    prompt_cache_retention: PromptCacheRetention = None
    prompt_cache_mode: PromptCacheMode | None = None
    prompt_cache_ttl: PromptCacheTTL = None
    responses_previous_response_id: bool | None = None
    parallel_tool_calls: bool | None = None
    auto_wait_on_empty_tool_calls: bool | None = None
    fallback_json_actions: bool | None = None
    temperature: StrictFloat | None = None
    max_tokens: StrictInt | None = None
    max_input_tokens_per_call: StrictInt | None = None
    max_total_tokens_per_call: StrictInt | None = None
    context_window_tokens: int | None = None
    allow_custom_base_url: bool = False
    logical_call_timeout_s: StrictFloat | None = None

    def __post_init__(self) -> None:
        tools = normalize_provider_tools(self.provider_tools)
        object.__setattr__(self, "provider_tools", tools)
        validate_provider_tools_api_mode(tools, self.api_mode, self.reasoning_effort)


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class LLMDefaults:
    default_profile_id: str = "default"
    openai_model: str = "gpt-6-astra"
    openai_reasoning_effort: str = "medium"
    openai_reasoning_context: Literal["current_turn", "all_turns"] = "all_turns"
    openai_prompt_cache_ttl: Literal["30m"] = "30m"
    profiles: dict[str, LLMProfile] = field(default_factory=lambda: {"default": LLMProfile()})
    temperature: StrictFloat = 0.2
    max_tokens: StrictInt = 16_384
    max_input_tokens_per_call: StrictInt = 245_760
    max_total_tokens_per_call: StrictInt = 262_144
    context_window_tokens: int = 262_144
    # Long-context completion and final evidence synthesis can legitimately
    # exceed one minute. A longer first attempt avoids three ambiguous,
    # potentially billable retries against a still-working provider.
    timeout_s: float = 180.0
    max_retries: int = 2
    api_mode: Literal["auto", "responses", "chat"] = "auto"
    store: bool = False
    reasoning_context: ReasoningContext = "auto"
    responses_replay: StrictBool | None = None
    safety_identifier: str | None = None
    responses_replay_max_bytes: StrictInt = 8 * 1024 * 1024
    responses_replay_max_turns: StrictInt = 128
    prompt_layout: PromptLayout = "legacy_v1"
    prompt_cache_key: str | None = None
    prompt_cache_retention: PromptCacheRetention = None
    prompt_cache_mode: PromptCacheMode = "provider_default"
    prompt_cache_ttl: PromptCacheTTL = None
    responses_previous_response_id: bool = False
    parallel_tool_calls: bool = False
    auto_wait_on_empty_tool_calls: bool = False
    fallback_json_actions: bool = False
    compatibility_retry_attempts: int = 8
    action_repair_attempts: int = 2
    tool_output_prompt_max_chars: int = 32_768
    content_preview_chars: int = 500
    tool_arguments_preview_chars: int = 500
    call_record_preview_chars: int = 1_000
    call_record_list_limit: int = 100
    call_record_hard_limit: int = 1_000
    persist_full_io: bool = True
    json_instruction: str = "You must respond with a valid JSON object."
    fallback_status_codes: tuple[int, ...] = (404, 405)
    # Explicit Host opt-in: one deadline across every physical attempt in a
    # logical call. timeout_s remains the SDK's independent I/O timeout.
    logical_call_timeout_s: StrictFloat | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "profiles", _ImmutableDict(self.profiles))


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class SemanticDefaults:
    """Host-owned semantic assessment and enforcement settings."""

    mode: Literal["off", "shadow", "enforce_deny", "canary_auto"] = "off"
    adapter: Literal["deterministic", "scripted", "external"] = "deterministic"
    external_profile_id: str | None = None
    policy_epoch: SemanticPolicyEpochV1 | None = None
    max_concurrency: StrictInt = 2
    assessment_timeout_s: StrictFloat = 30.0
    job_lease_s: StrictFloat = 60.0
    shutdown_join_timeout_s: StrictFloat = 2.0
    projection_ttl_s: StrictInt = 300
    recovery_batch_limit: StrictInt = 500
    intent_max_chars: StrictInt = 2_000
    projection_max_bytes: StrictInt = 16_384
    assessment_list_limit: StrictInt = 100
    assessment_list_hard_limit: StrictInt = 1_000
    flow_query_limit: StrictInt = 100
    flow_query_hard_limit: StrictInt = 1_000
    settlement_list_limit: StrictInt = 100
    settlement_list_hard_limit: StrictInt = 1_000


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class ToolDefaults:
    version: str = "1.0.0"
    default_timeout_s: float = 30.0
    standard_timeout_s: float = 5.0
    interactive_timeout_s: float = 2.0
    default_text_encoding: str = "utf-8"
    tool_observability_preview_chars: int = 256
    tool_call_args_hard_limit_bytes: int = 1_500_000
    tool_result_payload_hard_limit_bytes: int = 1_500_000
    filesystem_read_max_bytes: int = 65_536
    filesystem_read_hard_limit_bytes: int = 1_048_576
    directory_entry_limit: int = 1_024
    directory_entry_hard_limit: int = 10_000
    executable_snapshot_sibling_limit: int = 1_024
    memory_payload_chars: int = 12_000
    memory_payload_hard_limit_chars: int = 200_000
    memory_payload_hard_limit_bytes: int = 200_000
    memory_append_entry_max_bytes: int = 32_768
    message_subject_max_chars: int = 512
    message_body_max_chars: int = 32_000
    message_payload_max_bytes: int = 131_072
    message_id_max_chars: int = 128
    message_read_limit: int = 100
    message_read_hard_limit: int = 1_000
    message_filter_ids_hard_limit: int = 1_000
    message_filter_json_max_bytes: int = 16_384
    message_wait_status_max_chars: int = 32_768
    human_request_payload_max_bytes: int = 131_072
    human_output_max_chars: int = 32_000
    human_request_list_limit: int = 1_000
    object_file_max_bytes: int = 1_048_576
    object_file_hard_limit_bytes: int = 10_485_760
    shell_timeout_s: float = 30.0
    # Compatibility-only 1.x input; individual sandbox limits are authoritative.
    sandbox_timeout_s: float = 5.0
    jit_source_max_chars: int = 65_536
    jit_tests_max_count: int = 32
    jit_test_case_max_bytes: int = 32_768
    # Static checks start a fresh Deno process and can exceed the interactive
    # execution window on cold or contended Windows hosts.
    jit_validation_timeout_s: float = 15.0
    jit_validation_log_max_chars: int = 131_072
    deno_executable: str = "deno"
    deno_timeout_s: float = 5.0
    deno_timeout_hard_limit_s: float = 60.0
    deno_max_rpc_calls: int = 64
    deno_max_stdout_bytes: int = 1_000_000
    deno_max_stderr_bytes: int = 100_000
    deno_jsr_allowlist: tuple[str, ...] = (
        "@std/assert",
        "@std/collections",
        "@std/encoding",
        "@std/path",
        "@std/yaml",
    )
    static_tool_id_digest_chars: int = 16
    approval_preview_chars: int = 256
    clock_timezone: str = "UTC"
    max_sleep_seconds: float = 60.0
    sleep_timeout_grace_s: float = 5.0
    human_response_payload_max_bytes: int = 131_072
    human_response_max_depth: int = 32
    human_response_max_nodes: int = 4_096
    coding_search_page_size: int = 50
    coding_search_scan_bytes: int = 8 * 1_048_576
    coding_search_timeout_s: float = 10.0
    coding_search_pattern_max_chars: int = 512
    coding_ignore_rule_max_chars: int = 4_096
    coding_ignore_max_chars: int = 65_536
    coding_ignore_max_rules: int = 1_024
    coding_line_preview_chars: int = 2_000
    coding_read_lines: int = 100

    @property
    def sleep_tool_timeout_s(self) -> float:
        return self.max_sleep_seconds + self.sleep_timeout_grace_s


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class ShellDefaults:
    policy_capability_key: str = "shell_policy_level"
    policy_resource: str = "shell:*"
    default_policy_level: ShellPolicyLevel = "allowlist_auto_else_ask"
    timeout_hard_limit_s: float = 300.0
    max_stdout_chars: int = 32_000
    max_stderr_chars: int = 32_000
    stdout_hard_limit_chars: int = 200_000
    stderr_hard_limit_chars: int = 200_000
    rules: tuple[AuthorityRule, ...] = ()
    whitelist: tuple[ShellCommandRule, ...] = (
        ShellCommandRule(("git", "status")),
        ShellCommandRule(("git", "status", "--short")),
        ShellCommandRule(("git", "branch", "--show-current")),
        ShellCommandRule(("git", "rev-parse", "--show-toplevel")),
        ShellCommandRule(("git", "diff", "--stat")),
        ShellCommandRule(("python", "--version")),
        ShellCommandRule(("python3", "--version")),
        ShellCommandRule(("uv", "--version")),
    )
    blacklist: tuple[ShellCommandRule, ...] = (
        ShellCommandRule(("cmd",), match="prefix"),
        ShellCommandRule(("powershell",), match="prefix"),
        ShellCommandRule(("pwsh",), match="prefix"),
        ShellCommandRule(("sh",), match="prefix"),
        ShellCommandRule(("bash",), match="prefix"),
        ShellCommandRule(("zsh",), match="prefix"),
        ShellCommandRule(("fish",), match="prefix"),
        ShellCommandRule(("python",), match="prefix"),
        ShellCommandRule(("python3",), match="prefix"),
        ShellCommandRule(("py",), match="prefix"),
        ShellCommandRule(("node",), match="prefix"),
        ShellCommandRule(("npm",), match="prefix"),
        ShellCommandRule(("npx",), match="prefix"),
        ShellCommandRule(("yarn",), match="prefix"),
        ShellCommandRule(("pnpm",), match="prefix"),
        ShellCommandRule(("uv",), match="prefix"),
        ShellCommandRule(("pip",), match="prefix"),
        ShellCommandRule(("pip3",), match="prefix"),
        ShellCommandRule(("ruby",), match="prefix"),
        ShellCommandRule(("perl",), match="prefix"),
        ShellCommandRule(("php",), match="prefix"),
        ShellCommandRule(("java",), match="prefix"),
        ShellCommandRule(("cargo",), match="prefix"),
        ShellCommandRule(("docker",), match="prefix"),
        ShellCommandRule(("kubectl",), match="prefix"),
        ShellCommandRule(("ssh",), match="prefix"),
        ShellCommandRule(("scp",), match="prefix"),
        ShellCommandRule(("sftp",), match="prefix"),
        ShellCommandRule(("curl",), match="prefix"),
        ShellCommandRule(("wget",), match="prefix"),
        ShellCommandRule(("nc",), match="prefix"),
        ShellCommandRule(("ncat",), match="prefix"),
        ShellCommandRule(("netcat",), match="prefix"),
        ShellCommandRule(("rm",), match="prefix"),
        ShellCommandRule(("del",), match="prefix"),
        ShellCommandRule(("rmdir",), match="prefix"),
        ShellCommandRule(("remove-item",), match="prefix"),
        ShellCommandRule(("move-item",), match="prefix"),
        ShellCommandRule(("copy-item",), match="prefix"),
        ShellCommandRule(("chmod",), match="prefix"),
        ShellCommandRule(("chown",), match="prefix"),
        ShellCommandRule(("icacls",), match="prefix"),
        ShellCommandRule(("reg",), match="prefix"),
        ShellCommandRule(("regedit",), match="prefix"),
        ShellCommandRule(("taskkill",), match="prefix"),
        ShellCommandRule(("sudo",), match="prefix"),
        ShellCommandRule(("su",), match="prefix"),
        ShellCommandRule(("runas",), match="prefix"),
    )

    @property
    def always_deny_level(self) -> ShellPolicyLevel:
        return "always_deny"

    @property
    def allowlist_auto_else_ask_level(self) -> ShellPolicyLevel:
        return "allowlist_auto_else_ask"

    @property
    def blocklist_ask_else_auto_level(self) -> ShellPolicyLevel:
        return "blocklist_ask_else_auto"

    @property
    def always_allow_level(self) -> ShellPolicyLevel:
        return "always_allow"


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class GitDefaults:
    enabled: bool = True
    executable: str = "git"
    minimum_version: str = "2.26.0"
    repository_resource: str = "git:workspace"
    worktree_root: str = "agent_outputs/git_worktrees"
    trusted_metadata_roots: tuple[str, ...] = ()
    local_timeout_s: float = 30.0
    remote_timeout_s: float = 120.0
    timeout_hard_limit_s: float = 300.0
    lock_timeout_s: float = 10.0
    status_entry_limit: int = 2_000
    status_entry_hard_limit: int = 20_000
    log_entry_limit: int = 50
    log_entry_hard_limit: int = 1_000
    output_max_bytes: int = 262_144
    output_hard_limit_bytes: int = 8_388_608
    patch_max_bytes: int = 1_048_576
    patch_hard_limit_bytes: int = 8_388_608
    state_content_hard_limit_bytes: int = 67_108_864
    allowed_remote_schemes: tuple[str, ...] = ("https", "ssh")
    allow_scp_style_ssh: bool = True
    allow_file_remotes: bool = False
    inherit_credential_helpers: bool = True
    inherit_ssh_agent: bool = True
    protect_git_metadata: bool = True
    ref_list_limit: StrictInt = 200
    pull_request_list_limit: StrictInt = 100


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class JsonRpcDefaults:
    registry_resource: str = "jsonrpc_endpoint:*"
    endpoint_id_max_chars: int = 96
    method_id_max_chars: int = 96
    rpc_method_max_chars: int = 256
    header_name_max_chars: int = 128
    header_value_max_chars: int = 8_192
    manifest_max_bytes: int = 262_144
    timeout_s: float = 10.0
    timeout_hard_limit_s: float = 60.0
    max_request_bytes: int = 65_536
    max_response_bytes: int = 1_048_576
    max_request_hard_limit_bytes: int = 1_048_576
    max_response_hard_limit_bytes: int = 8_388_608
    list_limit: int = 100
    audit_preview_chars: int = 512
    header_env_allowlist: tuple[str, ...] = ("AGENT_LIBOS_JSONRPC_*",)


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class McpDefaults:
    registry_resource: str = "mcp_server:*"
    server_id_max_chars: int = 96
    tool_id_max_chars: int = 96
    mcp_name_max_chars: int = 256
    header_name_max_chars: int = 128
    header_value_max_chars: int = 8_192
    manifest_max_bytes: int = 262_144
    timeout_s: float = 10.0
    timeout_hard_limit_s: float = 60.0
    max_request_bytes: int = 65_536
    max_response_bytes: int = 1_048_576
    max_request_hard_limit_bytes: int = 1_048_576
    max_response_hard_limit_bytes: int = 8_388_608
    list_limit: int = MCP_LEGACY_LIST_LIMIT_DEFAULT
    # Deprecated legacy v1/v2 Tools-only compatibility limit. New surfaces use
    # purpose-specific limits so changing one catalog cannot silently expand
    # another authority or resource boundary.
    server_page_limit: StrictInt = 100
    tool_catalog_limit: StrictInt = MCP_TOOL_CATALOG_HARD_LIMIT
    resource_catalog_limit: StrictInt = 200
    resource_template_limit: StrictInt = 200
    prompt_catalog_limit: StrictInt = 200
    provider_capability_limit: StrictInt = 64
    max_content_blocks: StrictInt = 256
    max_prompt_messages: StrictInt = 128
    max_completion_values: StrictInt = MCP_COMPLETION_VALUES_HARD_LIMIT
    protocol_probe_timeout_s: float = MCP_PROTOCOL_PROBE_TIMEOUT_MAX_S
    list_max_pages: int = 16
    schema_max_depth: int = 64
    schema_max_nodes: int = 10_000
    schema_max_ref_hops: int = 128
    schema_max_composition_expansions: int = 1_024
    schema_regex_pattern_max_bytes: StrictInt = 1_024
    schema_regex_max_evaluations: StrictInt = 4_096
    schema_regex_match_timeout_s: StrictFloat = 0.05
    connection_idle_ttl_s: StrictFloat = 30.0
    connection_absolute_ttl_s: StrictFloat = 300.0
    connection_max_open: StrictInt = 64
    mrtr_max_rounds: StrictInt = 8
    mrtr_max_input_requests: StrictInt = 16
    mrtr_request_state_max_bytes: StrictInt = 65_536
    continuation_ttl_s: StrictFloat = 3_600.0
    continuation_max_records: StrictInt = 1_000
    continuation_terminal_records: StrictInt = 256
    subscription_max_open: StrictInt = 8
    subscription_queue_events: StrictInt = 256
    subscription_event_max_bytes: StrictInt = 65_536
    subscription_max_lifetime_s: StrictFloat = 3_600.0
    remote_task_poll_min_interval_s: StrictFloat = 0.25
    remote_task_max_wait_s: StrictFloat = 3_600.0
    remote_task_max_records: StrictInt = 1_000
    remote_task_terminal_records: StrictInt = 256
    # Modern Resources/Prompts do not retain response bodies.  These bounds
    # cover only the explicitly implemented opaque cursor vault, durable
    # subscription terminal diagnostics, and untrusted provider cache hints.
    cursor_handle_limit: StrictInt = 256
    subscription_terminal_records: StrictInt = 256
    cache_hint_ttl_cap_ms: StrictInt = 3_600_000
    oauth_enabled: StrictBool = False
    oauth_state_ttl_s: StrictFloat = 600.0
    tasks_extension_enabled: StrictBool = False
    tasks_extension_spec_sha256: str | None = None
    audit_preview_chars: int = 512
    header_env_allowlist: tuple[str, ...] = ("AGENT_LIBOS_MCP_*",)
    stdio_env_allowlist: tuple[str, ...] = ("AGENT_LIBOS_MCP_*",)


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class ImageDefaults:
    registry_resource: str = "image:*"
    id_max_chars: int = 128
    name_max_chars: int = 128
    version_max_chars: int = 64
    manifest_hard_limit_bytes: int = 1_048_576
    structured_field_hard_limit_bytes: int = 262_144
    max_default_tools: int = 128
    max_required_capabilities: int = 64
    max_required_modules: int = 64
    package_manifest_name: str = "IMAGE.yaml"
    package_workspace_dir: str = "workspace"
    package_tools_dir: str = "tools"
    package_resources_dir: str = "resources"
    materialized_workspace_root: str = "agent_outputs/image_workspaces"
    package_manifest_max_bytes: int = 262_144
    package_manifest_hard_limit_bytes: int = 1_048_576
    package_file_max_bytes: int = 1_048_576
    package_max_bytes: int = 16_777_216
    package_max_files: int = 512
    prompt_max_chars: int = 64_000
    max_package_jit_tools: int = 64
    max_workspace_grants: int = 64


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class ImageCommitDefaults:
    artifact_version: int = 2
    artifact_hard_limit_bytes: int = 16_777_216
    payload_capture_limit_bytes: int = 1_048_576
    max_required_capabilities: int = 128
    max_committed_tools: int = 256
    max_committed_jit_sources: int = 64
    # Compatibility-only 1.x input; image metadata is no longer preview-truncated.
    metadata_preview_chars: int = 512


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class ObjectMemoryDefaults:
    object_schema_version: str = "1"
    materialize_budget_tokens: int = 262_144
    query_limit: int = 50
    context_policy: str = "plan_first"
    metadata_sensitivity: str = "normal"
    metadata_retention_policy: str = "default"
    process_namespace_prefix: str = "process"
    query_scan_page_size: StrictInt = 128
    query_scan_ceiling: StrictInt = 1_024
    metadata_text_max_chars: StrictInt = 32_000
    metadata_collection_max_items: StrictInt = 128
    metadata_collection_item_max_chars: StrictInt = 2_048
    metadata_max_bytes: StrictInt = 131_072
    # ``working_set`` rendering window.  The newest N feedback Objects (tool
    # results, error traces, test results) prefer verbatim rendering, and older
    # feedback keeps rendering verbatim while its estimated rendered tokens fit
    # the verbatim token window; feedback beyond that renders as a bounded stub
    # that names the tool and its target, and an observation superseded by a
    # fresher read of the same target is omitted.  A long task therefore keeps a
    # record of what it already did without replaying every payload on every
    # quantum, while a multi-file orientation stays fully in view.  Human input
    # results (message reads, answers) are never compacted and compete before
    # observations and plans. A result too large to fit beside the selected
    # goal/input renders as a retrievable stub even inside the recent window.
    working_set_recent_feedback: StrictInt = 8
    working_set_supersede_observations: bool = True
    working_set_verbatim_feedback_tokens: StrictInt = 48_000
    # A focused memory read can have a tiny value inside a large receipt.
    # Preserve that exact value in a budget stub when it fits; zero disables.
    working_set_inline_read_payload_chars: StrictInt = 512


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class ObjectTaskDefaults:
    max_running_global: int = 16
    max_running_per_object: int = 4
    notification_channel: str = "object-task"
    owner_watch_channel: str = "object-task-owner"
    owner_watch_events: tuple[str, ...] = ("updated", "linked")
    shutdown_join_timeout_s: float = 2.0


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class TaskRunDefaults:
    """Host-owned durable TaskRun persistence and bounded recovery controls."""

    enabled: bool = True
    plaintext_payloads_enabled: bool = False
    payload_max_bytes: StrictInt = 1_048_576
    command_result_max_bytes: StrictInt = 262_144
    recovery_page_size: StrictInt = 500
    recovery_page_hard_limit: StrictInt = 5_000
    list_page_size: StrictInt = 100
    list_hard_limit: StrictInt = 1_000
    ledger_page_size: StrictInt = 500
    ledger_page_hard_limit: StrictInt = 500
    recovery_sample_limit: StrictInt = 100

    def __post_init__(self) -> None:
        for name in (
            "payload_max_bytes",
            "command_result_max_bytes",
            "recovery_page_size",
            "recovery_page_hard_limit",
            "list_page_size",
            "list_hard_limit",
            "ledger_page_size",
            "ledger_page_hard_limit",
            "recovery_sample_limit",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"task_runs.{name} must be greater than zero")
        for prefix in ("recovery", "ledger"):
            selected = getattr(self, f"{prefix}_page_size")
            hard_limit = getattr(self, f"{prefix}_page_hard_limit")
            if selected > hard_limit:
                raise ValueError(
                    f"task_runs.{prefix}_page_size must not exceed "
                    f"task_runs.{prefix}_page_hard_limit"
                )
        if self.list_page_size > self.list_hard_limit:
            raise ValueError(
                "task_runs.list_page_size must not exceed task_runs.list_hard_limit"
            )


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class LLMContextDefaults:
    policy: str = "source_only"
    schema_version: int = 1
    object_name_prefix: str = "llm_context"
    recent_event_limit: int = 20
    prompt_event_payload_max_chars: int = 2_048
    compaction_chunk_target_tokens: StrictInt = 16_384
    storage_compaction_threshold_bytes: int = 96_000
    storage_compaction_max_chunks: int = 4
    storage_compaction_preserve_recent_entries: int = 0
    # Source materialization budget headroom.  The executor derives the
    # per-quantum materialization budget from the resolved per-call input limit
    # minus the fixed prompt overhead (system prompt, loaded Skill bodies, tool
    # schemas) and this reserve for the volatile sections, so ``working_set``
    # omits stale feedback before provider admission would reject the request.
    # The floor keeps a minimum context even when the fixed overhead is large.
    materialization_headroom_tokens: StrictInt = 12_288
    materialization_budget_floor_tokens: StrictInt = 16_384
    # Events scanned past the process cursor each quantum.  Only the newest
    # ``recent_event_limit`` visible events render; the rest are counted, so a
    # busy multi-call quantum cannot leave actionable events stuck behind a
    # backlog of bookkeeping rows for several quanta.
    recent_event_scan_limit: StrictInt = 200
    # Global event-log rows walked backwards (newest first) to rebuild the
    # payload-free digest of what a process did before the last Runtime
    # reopen.  Tool results are released on reopen; without this digest the
    # model re-reads every file it had already read or written.
    reopen_digest_event_scan_limit: StrictInt = 4_000


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class CheckpointDefaults:
    list_limit: int = 100
    payload_capture_limit_bytes: int = 1_048_576
    snapshot_hard_limit_bytes: int = 16_777_216
    diff_preview_items: int = 25


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class SkillDefaults:
    schema_version: int = 1
    registry_resource: str = "skill:*"
    trust_resource: str = "skill_trust:*"
    global_dirs: tuple[str, ...] = ("~/.agent-libos/skills",)
    # Keep the standard Agent Skills compatibility roots in the configured
    # default rather than adding them implicitly in discovery.  This makes a
    # host override authoritative while preserving the historical defaults.
    workspace_dirs: tuple[str, ...] = (
        "skills",
        ".agent_libos/skills",
        ".agents/skills",
        ".claude/skills",
    )
    resource_dirs: tuple[str, ...] = ("scripts", "references", "assets")
    trusted_global_package_sha256: tuple[str, ...] = ()
    global_requires_trust: bool = True
    skill_md_max_bytes: int = 262_144
    skill_md_hard_limit_bytes: int = 1_048_576
    resource_read_max_bytes: int = 262_144
    package_max_bytes: int = 2_097_152
    max_package_files: int = 256
    # Match the built-in 16 KiB instruction-byte cap. A Host may lower this,
    # but activation then rejects a larger body instead of clipping it.
    max_prompt_instruction_chars: int = 16 * 1_024
    max_jit_source_chars: int = 64_000
    discover_limit: int = 100
    id_max_chars: int = 128
    name_max_chars: int = 128
    description_max_chars: int = 1_024
    version_max_chars: int = 64
    max_tools: int = 128
    max_actions: int = 128
    max_jit_tools: int = 32
    max_required_capabilities: int = 64
    max_package_directories: StrictInt = 256
    max_package_depth: StrictInt = 32
    catalog_scan_limit: StrictInt = 1_000
    # Prompt ergonomics only: once a loaded Skill's tool has succeeded for this
    # process, that tool's ``### `name``` subsection of the ``## Tool guide``
    # is left out of later prompts (the tool schema still carries parameter
    # semantics).  The subsection returns after a failure of that tool or a
    # Runtime reopen.  Activation, authority, and the package hash are
    # unaffected.  Off by default: each compaction changes the stable prompt
    # prefix once, so the provider-cache trade-off depends on task length.
    compact_tool_guides_after_use: bool = False

    @property
    def manifest_max_bytes(self) -> int:
        return self.skill_md_max_bytes

    @property
    def manifest_hard_limit_bytes(self) -> int:
        return self.skill_md_hard_limit_bytes


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class ModuleDefaults:
    schema_version: int = 1
    manifest_paths: tuple[str, ...] = ()
    trusted_modules: tuple[str, ...] = ()
    trusted_sha256: tuple[str, ...] = ()
    manifest_max_bytes: int = 262_144
    manifest_hard_limit_bytes: int = 1_048_576
    source_max_bytes: int = 1_048_576
    package_max_bytes: int = 8_388_608
    max_package_files: int = 256
    load_policy: Literal["fail", "warn"] = "fail"
    discover_limit: int = 100
    id_max_chars: int = 128
    name_max_chars: int = 128
    version_max_chars: int = 64
    entrypoint_max_chars: int = 512
    max_declared_tools: int = 128
    max_declared_images: int = 128
    max_declared_syscalls: int = 128
    max_declared_provider_hooks: int = 64
    max_declared_startup_hooks: int = 64


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class LauncherDefaults:
    permission_presets: tuple[str, ...] = ("read-only", "edit", "full")
    default_permission_preset: str = "edit"
    read_only_preset: str = "read-only"
    edit_preset: str = "edit"
    full_preset: str = "full"


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class ScriptDefaults:
    ask_file_max_bytes: int = 65_536
    ask_file_max_quanta: int = 10
    document_summary_max_bytes: int = 65_536
    document_summary_max_read_bytes: int = 1_048_576
    document_summary_max_quanta: int = 10
    document_context_min_tokens: int = 8_000
    document_context_slack_tokens: int = 12_000
    document_context_max_tokens: int = 120_000
    object_copy_max_quanta: int = 5
    llm_write_smoke_max_quanta: int = 5
    clock_demo_iterations: int = 3
    clock_demo_interval_s: float = 0.2
    clock_demo_timezone: str = "Asia/Shanghai"
    chat_max_turns: int = 20
    chat_context_tokens: int = 64_000
    chat_quanta_per_turn: int = 5
    chat_quanta_overhead: int = 8


@dataclass(frozen=True, config=_PYDANTIC_CONFIG)
class AgentLibOSConfig:
    runtime: RuntimeDefaults = field(default_factory=RuntimeDefaults)
    gui: GuiDefaults = field(default_factory=GuiDefaults)
    capability: CapabilityDefaults = field(default_factory=CapabilityDefaults)
    data_flow: DataFlowDefaults = field(default_factory=DataFlowDefaults)
    scheduler: SchedulerDefaults = field(default_factory=SchedulerDefaults)
    process: ProcessDefaults = field(default_factory=ProcessDefaults)
    llm: LLMDefaults = field(default_factory=LLMDefaults)
    tools: ToolDefaults = field(default_factory=ToolDefaults)
    shell: ShellDefaults = field(default_factory=ShellDefaults)
    git: GitDefaults = field(default_factory=GitDefaults)
    jsonrpc: JsonRpcDefaults = field(default_factory=JsonRpcDefaults)
    mcp: McpDefaults = field(default_factory=McpDefaults)
    image: ImageDefaults = field(default_factory=ImageDefaults)
    image_commit: ImageCommitDefaults = field(default_factory=ImageCommitDefaults)
    memory: ObjectMemoryDefaults = field(default_factory=ObjectMemoryDefaults)
    object_tasks: ObjectTaskDefaults = field(default_factory=ObjectTaskDefaults)
    task_runs: TaskRunDefaults = field(default_factory=TaskRunDefaults)
    llm_context: LLMContextDefaults = field(default_factory=LLMContextDefaults)
    checkpoint: CheckpointDefaults = field(default_factory=CheckpointDefaults)
    skills: SkillDefaults = field(default_factory=SkillDefaults)
    modules: ModuleDefaults = field(default_factory=ModuleDefaults)
    launcher: LauncherDefaults = field(default_factory=LauncherDefaults)
    scripts: ScriptDefaults = field(default_factory=ScriptDefaults)
    semantic: SemanticDefaults = field(default_factory=SemanticDefaults)

    def __post_init__(self) -> None:
        _validate_config(self)
        _validate_coding_limits(self.tools)


def _validate_coding_limits(tools: ToolDefaults) -> None:
    for name in ("coding_search_page_size", "coding_search_scan_bytes", "coding_search_timeout_s",
                 "coding_search_pattern_max_chars", "coding_ignore_rule_max_chars",
                 "coding_ignore_max_chars", "coding_ignore_max_rules",
                 "coding_line_preview_chars", "coding_read_lines"):
        _positive(f"tools.{name}", getattr(tools, name))


def _validate_git_config(git: GitDefaults) -> None:
    for name in ("executable", "minimum_version", "repository_resource", "worktree_root"):
        _require_non_empty(f"git.{name}", getattr(git, name))
    for name in (
        "local_timeout_s",
        "remote_timeout_s",
        "timeout_hard_limit_s",
        "lock_timeout_s",
    ):
        _positive(f"git.{name}", getattr(git, name))
    for name in (
        "status_entry_limit",
        "status_entry_hard_limit",
        "log_entry_limit",
        "log_entry_hard_limit",
        "ref_list_limit",
        "pull_request_list_limit",
        "output_max_bytes",
        "output_hard_limit_bytes",
        "patch_max_bytes",
        "patch_hard_limit_bytes",
        "state_content_hard_limit_bytes",
    ):
        _positive(f"git.{name}", getattr(git, name))
    for hard_name, hard_value, selected_name, selected_value in (
        ("git.timeout_hard_limit_s", git.timeout_hard_limit_s, "git.remote_timeout_s", git.remote_timeout_s),
        ("git.timeout_hard_limit_s", git.timeout_hard_limit_s, "git.local_timeout_s", git.local_timeout_s),
        ("git.status_entry_hard_limit", git.status_entry_hard_limit, "git.status_entry_limit", git.status_entry_limit),
        ("git.log_entry_hard_limit", git.log_entry_hard_limit, "git.log_entry_limit", git.log_entry_limit),
        ("git.output_hard_limit_bytes", git.output_hard_limit_bytes, "git.output_max_bytes", git.output_max_bytes),
        ("git.patch_hard_limit_bytes", git.patch_hard_limit_bytes, "git.patch_max_bytes", git.patch_max_bytes),
        ("git.output_hard_limit_bytes", git.output_hard_limit_bytes, "git.patch_hard_limit_bytes", git.patch_hard_limit_bytes),
    ):
        _require_at_least(hard_name, hard_value, selected_name, selected_value)
    _require_non_empty_items("git.allowed_remote_schemes", git.allowed_remote_schemes)
    _require_non_empty_items("git.trusted_metadata_roots", git.trusted_metadata_roots)
    if re.fullmatch(r"\d+\.\d+(?:\.\d+)?", git.minimum_version) is None:
        raise ValueError("git.minimum_version must be a dotted numeric version")
    normalized_schemes = tuple(scheme.casefold() for scheme in git.allowed_remote_schemes)
    if len(set(normalized_schemes)) != len(normalized_schemes):
        raise ValueError("git.allowed_remote_schemes must not contain duplicates")
    if set(normalized_schemes) - {"https", "ssh"}:
        raise ValueError("git.allowed_remote_schemes may contain only https and ssh")
    if not git.protect_git_metadata:
        raise ValueError("git.protect_git_metadata must remain enabled")


def _validate_capability_config(capability: CapabilityDefaults) -> None:
    _positive("capability.default_delegation_depth", capability.default_delegation_depth)
    _positive("capability.max_rights_per_capability", capability.max_rights_per_capability)
    _nonnegative("capability.max_constraints_bytes", capability.max_constraints_bytes)
    _positive("capability.list_limit", capability.list_limit)
    _nonnegative(
        "capability.decision_explain_preview_chars",
        capability.decision_explain_preview_chars,
    )
    _positive("capability.regex_match_timeout_s", capability.regex_match_timeout_s)


def _validate_shell_config(shell: ShellDefaults, tools: ToolDefaults) -> None:
    _require_non_empty("shell.policy_capability_key", shell.policy_capability_key)
    _require_non_empty("shell.policy_resource", shell.policy_resource)
    _positive("shell.timeout_hard_limit_s", shell.timeout_hard_limit_s)
    for name in (
        "max_stdout_chars",
        "max_stderr_chars",
        "stdout_hard_limit_chars",
        "stderr_hard_limit_chars",
    ):
        _nonnegative(f"shell.{name}", getattr(shell, name))
    _require_at_least("shell.stdout_hard_limit_chars", shell.stdout_hard_limit_chars, "shell.max_stdout_chars", shell.max_stdout_chars)
    _require_at_least("shell.stderr_hard_limit_chars", shell.stderr_hard_limit_chars, "shell.max_stderr_chars", shell.max_stderr_chars)
    _require_at_least("shell.timeout_hard_limit_s", shell.timeout_hard_limit_s, "tools.shell_timeout_s", tools.shell_timeout_s)


def _validate_deno_timeout_config(tools: ToolDefaults) -> None:
    _positive("tools.deno_timeout_s", tools.deno_timeout_s)
    _positive(
        "tools.deno_timeout_hard_limit_s",
        tools.deno_timeout_hard_limit_s,
    )
    _require_at_least(
        "tools.deno_timeout_hard_limit_s",
        tools.deno_timeout_hard_limit_s,
        "tools.deno_timeout_s",
        tools.deno_timeout_s,
    )


def _validate_llm_context_config(
    llm_context: LLMContextDefaults,
    tools: ToolDefaults,
) -> None:
    _positive(
        "llm_context.compaction_chunk_target_tokens",
        llm_context.compaction_chunk_target_tokens,
    )
    if llm_context.policy not in {"source_only", "llm_context_object"}:
        raise ValueError(
            "llm_context.policy must be source_only or llm_context_object"
        )
    _positive(
        "llm_context.prompt_event_payload_max_chars",
        llm_context.prompt_event_payload_max_chars,
    )
    _positive(
        "llm_context.materialization_headroom_tokens",
        llm_context.materialization_headroom_tokens,
    )
    _positive(
        "llm_context.materialization_budget_floor_tokens",
        llm_context.materialization_budget_floor_tokens,
    )
    _positive("llm_context.recent_event_limit", llm_context.recent_event_limit)
    _require_at_least(
        "llm_context.recent_event_scan_limit",
        llm_context.recent_event_scan_limit,
        "llm_context.recent_event_limit",
        llm_context.recent_event_limit,
    )
    _positive(
        "llm_context.reopen_digest_event_scan_limit",
        llm_context.reopen_digest_event_scan_limit,
    )
    if llm_context.prompt_event_payload_max_chars < 512:
        raise ValueError(
            "llm_context.prompt_event_payload_max_chars must be at least 512"
        )
    _positive(
        "llm_context.storage_compaction_threshold_bytes",
        llm_context.storage_compaction_threshold_bytes,
    )
    _positive(
        "llm_context.storage_compaction_max_chunks",
        llm_context.storage_compaction_max_chunks,
    )
    _nonnegative(
        "llm_context.storage_compaction_preserve_recent_entries",
        llm_context.storage_compaction_preserve_recent_entries,
    )
    if llm_context.storage_compaction_max_chunks > 64:
        raise ValueError(
            "llm_context.storage_compaction_max_chunks must not exceed 64"
        )
    if llm_context.storage_compaction_preserve_recent_entries > 128:
        raise ValueError(
            "llm_context.storage_compaction_preserve_recent_entries must not exceed 128"
        )
    if (
        llm_context.storage_compaction_threshold_bytes
        >= tools.memory_payload_hard_limit_bytes
    ):
        raise ValueError(
            "llm_context.storage_compaction_threshold_bytes must be less than "
            "tools.memory_payload_hard_limit_bytes"
        )


def _validate_object_memory_config(memory: ObjectMemoryDefaults) -> None:
    _require_non_empty("memory.object_schema_version", memory.object_schema_version)
    _positive("memory.materialize_budget_tokens", memory.materialize_budget_tokens)
    _positive("memory.query_limit", memory.query_limit)
    for name in (
        "query_scan_page_size",
        "query_scan_ceiling",
        "metadata_text_max_chars",
        "metadata_collection_max_items",
        "metadata_collection_item_max_chars",
        "metadata_max_bytes",
    ):
        _positive(f"memory.{name}", getattr(memory, name))
    _positive(
        "memory.working_set_recent_feedback",
        memory.working_set_recent_feedback,
    )
    _nonnegative(
        "memory.working_set_inline_read_payload_chars",
        memory.working_set_inline_read_payload_chars,
    )
    if (
        isinstance(memory.working_set_verbatim_feedback_tokens, bool)
        or memory.working_set_verbatim_feedback_tokens < 0
    ):
        raise ValueError("memory.working_set_verbatim_feedback_tokens must be non-negative")
    if type(memory.working_set_supersede_observations) is not bool:
        raise ValueError("memory.working_set_supersede_observations must be a boolean")
    _require_at_least(
        "memory.query_scan_ceiling",
        memory.query_scan_ceiling,
        "memory.query_scan_page_size",
        memory.query_scan_page_size,
    )
    _require_at_least(
        "memory.query_scan_ceiling",
        memory.query_scan_ceiling,
        "memory.query_limit",
        memory.query_limit,
    )
    for name in (
        "context_policy",
        "metadata_sensitivity",
        "metadata_retention_policy",
        "process_namespace_prefix",
    ):
        _require_non_empty(f"memory.{name}", getattr(memory, name))


def _validate_runtime_config(runtime: RuntimeDefaults) -> None:
    for name in (
        "local_store_target",
        "runtime_db_filename",
        "store_backend",
        "workspace_namespace",
        "default_image_id",
        "coding_image_id",
        "launch_authority_mode",
        "default_human",
        "terminal_channel",
    ):
        _require_non_empty(name, getattr(runtime, name))
    if runtime.store_backend == "postgres":
        if runtime.store_dsn is None:
            raise ValueError("runtime.store_dsn is required when runtime.store_backend is postgres")
        _require_non_empty("store_dsn", runtime.store_dsn)
        if (
            urlsplit(runtime.store_dsn).scheme.lower() not in {"postgres", "postgresql"}
            or "://" not in runtime.store_dsn
        ):
            raise ValueError(
                "runtime.store_dsn must use a postgres:// or postgresql:// URI "
                "when runtime.store_backend is postgres"
            )
    elif runtime.store_dsn is not None:
        raise ValueError("runtime.store_dsn must be unset when runtime.store_backend is sqlite")
    if runtime.store_backend == "sqlite":
        local_store_scheme = urlsplit(runtime.local_store_target).scheme.lower()
        if local_store_scheme in {"postgres", "postgresql"}:
            raise ValueError(
                "runtime.local_store_target selects PostgreSQL while runtime.store_backend is sqlite; "
                "use runtime.store_dsn with runtime.store_backend=postgres"
            )
        if "://" in runtime.local_store_target and local_store_scheme not in {"sqlite"}:
            raise ValueError(
                "runtime.local_store_target must be user, a filesystem path, "
                "local, :memory:, or a sqlite:// URI"
            )
    _positive_optional("runtime.run_until_idle_max_quanta", runtime.run_until_idle_max_quanta)
    _positive("runtime.launcher_max_quanta", runtime.launcher_max_quanta)


def _validate_data_flow_config(data_flow: DataFlowDefaults) -> None:
    if data_flow.default_trust_level is not SinkTrustLevel.UNTRUSTED:
        raise ValueError("data_flow.default_trust_level must remain untrusted")
    if sensitivity_rank(data_flow.default_max_sensitivity) > sensitivity_rank(
        DataSensitivity.NORMAL
    ):
        raise ValueError("data_flow.default_max_sensitivity must not exceed normal")
    _require_non_empty("data_flow.registry_resource", data_flow.registry_resource)
    _positive("data_flow.registry_list_limit", data_flow.registry_list_limit)
    _positive("data_flow.decision_list_limit", data_flow.decision_list_limit)
    _positive("data_flow.file_binding_list_limit", data_flow.file_binding_list_limit)
    patterns: set[str] = set()
    priorities: dict[tuple[str, int], str] = {}
    for index, rule in enumerate(data_flow.sink_rules):
        if not isinstance(rule, SinkTrustRule):
            raise ValueError(
                f"data_flow.sink_rules[{index}] must be a SinkTrustRule"
            )
        if rule.pattern in patterns:
            raise ValueError(
                "data_flow.sink_rules contains duplicate pattern: "
                f"{rule.pattern}"
            )
        patterns.add(rule.pattern)
        base = rule.pattern[:-1] if rule.pattern.endswith("*") else rule.pattern
        priority = (base, len(base))
        conflict = priorities.get(priority)
        if conflict is not None:
            raise ValueError(
                "data_flow.sink_rules contains equal-priority overlapping patterns: "
                f"{conflict!r} and {rule.pattern!r}"
            )
        priorities[priority] = rule.pattern


def _validate_mcp_config(mcp: McpDefaults) -> None:
    for name in (
        "registry_resource",
        "server_id_max_chars",
        "tool_id_max_chars",
        "mcp_name_max_chars",
        "header_name_max_chars",
        "header_value_max_chars",
        "manifest_max_bytes",
        "timeout_s",
        "timeout_hard_limit_s",
        "max_request_bytes",
        "max_response_bytes",
        "max_request_hard_limit_bytes",
        "max_response_hard_limit_bytes",
        "list_limit",
        "server_page_limit",
        "tool_catalog_limit",
        "resource_catalog_limit",
        "resource_template_limit",
        "prompt_catalog_limit",
        "provider_capability_limit",
        "max_content_blocks",
        "max_prompt_messages",
        "max_completion_values",
        "protocol_probe_timeout_s",
        "list_max_pages",
        "schema_max_depth",
        "schema_max_nodes",
        "schema_max_ref_hops",
        "schema_max_composition_expansions",
        "schema_regex_pattern_max_bytes",
        "schema_regex_max_evaluations",
        "schema_regex_match_timeout_s",
        "connection_idle_ttl_s",
        "connection_absolute_ttl_s",
        "connection_max_open",
        "mrtr_max_rounds",
        "mrtr_max_input_requests",
        "mrtr_request_state_max_bytes",
        "continuation_ttl_s",
        "continuation_max_records",
        "continuation_terminal_records",
        "subscription_max_open",
        "subscription_queue_events",
        "subscription_event_max_bytes",
        "subscription_max_lifetime_s",
        "remote_task_poll_min_interval_s",
        "remote_task_max_wait_s",
        "remote_task_max_records",
        "remote_task_terminal_records",
        "cursor_handle_limit",
        "subscription_terminal_records",
        "cache_hint_ttl_cap_ms",
        "oauth_state_ttl_s",
        "audit_preview_chars",
    ):
        _positive_or_non_empty(f"mcp.{name}", getattr(mcp, name))
    for name in (
        "continuation_terminal_records",
        "remote_task_terminal_records",
    ):
        if getattr(mcp, name) > 499:
            raise ValueError(f"mcp.{name} must be <= 499")
    _require_at_least("mcp.timeout_hard_limit_s", mcp.timeout_hard_limit_s, "mcp.timeout_s", mcp.timeout_s)
    _require_at_least("mcp.max_request_hard_limit_bytes", mcp.max_request_hard_limit_bytes, "mcp.max_request_bytes", mcp.max_request_bytes)
    _require_at_least("mcp.max_response_hard_limit_bytes", mcp.max_response_hard_limit_bytes, "mcp.max_response_bytes", mcp.max_response_bytes)
    if mcp.protocol_probe_timeout_s > MCP_PROTOCOL_PROBE_TIMEOUT_MAX_S:
        raise ValueError(
            "mcp.protocol_probe_timeout_s must be <= release maximum "
            f"{MCP_PROTOCOL_PROBE_TIMEOUT_MAX_S}"
        )
    if mcp.list_max_pages > MCP_LIST_MAX_PAGES_HARD:
        raise ValueError(
            f"mcp.list_max_pages must be <= {MCP_LIST_MAX_PAGES_HARD}"
        )
    if mcp.tool_catalog_limit > MCP_TOOL_CATALOG_HARD_LIMIT:
        raise ValueError(
            "mcp.tool_catalog_limit must be <= "
            f"{MCP_TOOL_CATALOG_HARD_LIMIT}"
        )
    for name in (
        "resource_catalog_limit",
        "resource_template_limit",
        "prompt_catalog_limit",
    ):
        if getattr(mcp, name) > MCP_V3_CATALOG_HARD_LIMIT:
            raise ValueError(f"mcp.{name} must be <= {MCP_V3_CATALOG_HARD_LIMIT}")
    if mcp.max_completion_values > MCP_COMPLETION_VALUES_HARD_LIMIT:
        raise ValueError(
            "mcp.max_completion_values must be <= "
            f"{MCP_COMPLETION_VALUES_HARD_LIMIT}"
        )
    if mcp.connection_absolute_ttl_s < mcp.connection_idle_ttl_s:
        raise ValueError(
            "mcp.connection_absolute_ttl_s must be >= connection_idle_ttl_s"
        )
    tasks_digest = mcp.tasks_extension_spec_sha256
    if tasks_digest is not None and (
        type(tasks_digest) is not str
        or re.fullmatch(r"[0-9a-f]{64}", tasks_digest) is None
    ):
        raise ValueError(
            "mcp.tasks_extension_spec_sha256 must be a lowercase SHA-256"
        )
    if mcp.tasks_extension_enabled and tasks_digest is None:
        raise ValueError(
            "mcp.tasks_extension_enabled requires tasks_extension_spec_sha256"
        )
    if mcp.manifest_max_bytes > YAML_MAX_UTF8_BYTES:
        raise ValueError(
            "mcp.manifest_max_bytes must be <= YAML_MAX_UTF8_BYTES="
            f"{YAML_MAX_UTF8_BYTES}"
        )
    _require_mcp_env_allowlist(
        "mcp.header_env_allowlist",
        mcp.header_env_allowlist,
    )
    _require_mcp_env_allowlist(
        "mcp.stdio_env_allowlist",
        mcp.stdio_env_allowlist,
    )


TUI_THEME_PATTERN: Final = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")


def _validate_gui_config(gui: GuiDefaults) -> None:
    for name in (
        "event_buffer_limit",
        "request_body_max_bytes",
        "snapshot_event_limit",
        "snapshot_audit_limit",
        "snapshot_llm_call_limit",
        "snapshot_process_message_limit",
        "snapshot_process_llm_call_limit",
        "snapshot_object_task_limit",
        "snapshot_collection_max_items",
        "snapshot_string_max_chars",
        "sse_payload_max_bytes",
        "agent_rating_comment_max_chars",
        "tui_poll_interval_s",
        "tui_history_page_size",
        "tui_input_history_limit",
    ):
        _positive(f"gui.{name}", getattr(gui, name))
    if not TUI_THEME_PATTERN.fullmatch(gui.tui_theme):
        raise ValueError("gui.tui_theme must be a lowercase theme name such as 'textual-dark'")
    _nonnegative("gui.scheduler_shutdown_join_timeout_s", gui.scheduler_shutdown_join_timeout_s)
    _nonnegative("gui.http_shutdown_delay_s", gui.http_shutdown_delay_s)
    _nonnegative("gui.object_task_wait_default_timeout_s", gui.object_task_wait_default_timeout_s)
    _nonnegative("gui.object_task_wait_max_timeout_s", gui.object_task_wait_max_timeout_s)
    _require_at_least(
        "gui.object_task_wait_max_timeout_s",
        gui.object_task_wait_max_timeout_s,
        "gui.object_task_wait_default_timeout_s",
        gui.object_task_wait_default_timeout_s,
    )


def _validate_config(config: AgentLibOSConfig) -> None:
    _validate_runtime_config(config.runtime)
    _validate_data_flow_config(config.data_flow)
    _validate_gui_config(config.gui)
    _validate_capability_config(config.capability)
    _positive("capability.regex_pattern_max_bytes", config.capability.regex_pattern_max_bytes)
    _positive("capability.regex_token_max_bytes", config.capability.regex_token_max_bytes)

    scheduler = config.scheduler
    _positive_optional("scheduler.max_quanta", scheduler.max_quanta)
    _positive("scheduler.poll_interval_s", scheduler.poll_interval_s)
    _positive("scheduler.max_workers", scheduler.max_workers)
    _nonnegative("scheduler.drain_window_s", scheduler.drain_window_s)
    _nonnegative("scheduler.shutdown_join_timeout_s", scheduler.shutdown_join_timeout_s)

    process = config.process
    _nonnegative_optional_fields(
        "process",
        process,
        (
            "max_tool_calls",
            "max_child_processes",
            "max_runtime_seconds",
            "max_context_materialization_total_tokens",
            "max_llm_calls",
            "max_llm_total_tokens",
            "max_subprocess_wall_seconds",
            "max_subprocess_cpu_seconds",
            "max_subprocess_memory_bytes",
            "max_external_read_bytes",
            "max_external_write_bytes",
            "max_jsonrpc_bytes",
            "max_mcp_bytes",
            "max_deno_syscalls",
        ),
    )
    _positive("process.max_context_materialization_tokens", process.max_context_materialization_tokens)
    _require_non_empty("process.default_goal_text", process.default_goal_text)
    _require_non_empty("process.default_working_directory", process.default_working_directory)
    _positive("process.fork_budget_divisor", process.fork_budget_divisor)
    _nonnegative("process.fork_min_tool_calls", process.fork_min_tool_calls)
    _nonnegative("process.fork_min_child_processes", process.fork_min_child_processes)

    _validate_llm_config(config.llm, config.semantic)

    tools = config.tools
    _require_non_empty("tools.version", tools.version)
    for name in (
        "default_timeout_s",
        "standard_timeout_s",
        "interactive_timeout_s",
        "shell_timeout_s",
        "sandbox_timeout_s",
        "jit_validation_timeout_s",
        "sleep_timeout_grace_s",
    ):
        _positive(f"tools.{name}", getattr(tools, name))
    _validate_deno_timeout_config(tools)
    _nonnegative_fields(
        "tools",
        tools,
        (
            "tool_observability_preview_chars",
            "max_sleep_seconds",
        ),
    )
    for name in (
        "tool_result_payload_hard_limit_bytes",
        "tool_call_args_hard_limit_bytes",
        "filesystem_read_max_bytes",
        "filesystem_read_hard_limit_bytes",
        "directory_entry_limit",
        "directory_entry_hard_limit",
        "executable_snapshot_sibling_limit",
        "memory_payload_chars",
        "memory_payload_hard_limit_chars",
        "memory_payload_hard_limit_bytes",
        "memory_append_entry_max_bytes",
        "message_subject_max_chars",
        "message_body_max_chars",
        "message_payload_max_bytes",
        "message_id_max_chars",
        "message_read_limit",
        "message_read_hard_limit",
        "message_filter_ids_hard_limit",
        "message_filter_json_max_bytes",
        "message_wait_status_max_chars",
        "human_request_payload_max_bytes",
        "human_response_payload_max_bytes",
        "human_response_max_depth",
        "human_response_max_nodes",
        "human_output_max_chars",
        "human_request_list_limit",
        "object_file_max_bytes",
        "object_file_hard_limit_bytes",
        "jit_source_max_chars",
        "jit_tests_max_count",
        "jit_test_case_max_bytes",
        "jit_validation_log_max_chars",
        "deno_max_rpc_calls",
        "deno_max_stdout_bytes",
        "deno_max_stderr_bytes",
        "static_tool_id_digest_chars",
        "approval_preview_chars",
    ):
        _positive(f"tools.{name}", getattr(tools, name))
    _require_non_empty("tools.default_text_encoding", tools.default_text_encoding)
    _require_non_empty("tools.deno_executable", tools.deno_executable)
    _require_timezone_key("tools.clock_timezone", tools.clock_timezone)
    _require_non_empty_items("tools.deno_jsr_allowlist", tools.deno_jsr_allowlist)
    _require_at_least("tools.filesystem_read_hard_limit_bytes", tools.filesystem_read_hard_limit_bytes, "tools.filesystem_read_max_bytes", tools.filesystem_read_max_bytes)
    _require_at_least("tools.directory_entry_hard_limit", tools.directory_entry_hard_limit, "tools.directory_entry_limit", tools.directory_entry_limit)
    _require_at_least("tools.memory_payload_hard_limit_chars", tools.memory_payload_hard_limit_chars, "tools.memory_payload_chars", tools.memory_payload_chars)
    _require_at_least("tools.message_read_hard_limit", tools.message_read_hard_limit, "tools.message_read_limit", tools.message_read_limit)
    _require_at_least("tools.object_file_hard_limit_bytes", tools.object_file_hard_limit_bytes, "tools.object_file_max_bytes", tools.object_file_max_bytes)

    _validate_llm_context_config(config.llm_context, tools)

    _validate_shell_config(config.shell, tools)
    _validate_git_config(config.git)

    jsonrpc = config.jsonrpc
    for name in (
        "registry_resource",
        "endpoint_id_max_chars",
        "method_id_max_chars",
        "rpc_method_max_chars",
        "header_name_max_chars",
        "header_value_max_chars",
        "manifest_max_bytes",
        "timeout_s",
        "timeout_hard_limit_s",
        "max_request_bytes",
        "max_response_bytes",
        "max_request_hard_limit_bytes",
        "max_response_hard_limit_bytes",
        "list_limit",
        "audit_preview_chars",
    ):
        _positive_or_non_empty(f"jsonrpc.{name}", getattr(jsonrpc, name))
    _require_at_least("jsonrpc.timeout_hard_limit_s", jsonrpc.timeout_hard_limit_s, "jsonrpc.timeout_s", jsonrpc.timeout_s)
    _require_at_least("jsonrpc.max_request_hard_limit_bytes", jsonrpc.max_request_hard_limit_bytes, "jsonrpc.max_request_bytes", jsonrpc.max_request_bytes)
    _require_at_least("jsonrpc.max_response_hard_limit_bytes", jsonrpc.max_response_hard_limit_bytes, "jsonrpc.max_response_bytes", jsonrpc.max_response_bytes)
    _require_non_empty_items("jsonrpc.header_env_allowlist", jsonrpc.header_env_allowlist)

    _validate_mcp_config(config.mcp)

    image = config.image
    for name in (
        "registry_resource",
        "id_max_chars",
        "name_max_chars",
        "version_max_chars",
        "manifest_hard_limit_bytes",
        "structured_field_hard_limit_bytes",
        "max_default_tools",
        "max_required_capabilities",
        "max_required_modules",
        "package_manifest_name",
        "package_workspace_dir",
        "package_tools_dir",
        "package_resources_dir",
        "materialized_workspace_root",
        "package_manifest_max_bytes",
        "package_manifest_hard_limit_bytes",
        "package_file_max_bytes",
        "package_max_bytes",
        "package_max_files",
        "prompt_max_chars",
        "max_package_jit_tools",
        "max_workspace_grants",
    ):
        _positive_or_non_empty(f"image.{name}", getattr(image, name))
    _require_at_least("image.package_manifest_hard_limit_bytes", image.package_manifest_hard_limit_bytes, "image.package_manifest_max_bytes", image.package_manifest_max_bytes)
    _require_at_least("image.package_max_bytes", image.package_max_bytes, "image.package_file_max_bytes", image.package_file_max_bytes)

    image_commit = config.image_commit
    for name in ("artifact_version", "artifact_hard_limit_bytes", "payload_capture_limit_bytes", "max_required_capabilities", "max_committed_tools", "max_committed_jit_sources", "metadata_preview_chars"):
        _positive(f"image_commit.{name}", getattr(image_commit, name))
    _require_at_least("image_commit.artifact_hard_limit_bytes", image_commit.artifact_hard_limit_bytes, "image_commit.payload_capture_limit_bytes", image_commit.payload_capture_limit_bytes)

    _validate_object_memory_config(config.memory)

    object_tasks = config.object_tasks
    _positive("object_tasks.max_running_global", object_tasks.max_running_global)
    _positive("object_tasks.max_running_per_object", object_tasks.max_running_per_object)
    _require_at_least("object_tasks.max_running_global", object_tasks.max_running_global, "object_tasks.max_running_per_object", object_tasks.max_running_per_object)
    _require_non_empty("object_tasks.notification_channel", object_tasks.notification_channel)
    _require_non_empty("object_tasks.owner_watch_channel", object_tasks.owner_watch_channel)
    _require_owner_watch_events(object_tasks.owner_watch_events)
    _nonnegative("object_tasks.shutdown_join_timeout_s", object_tasks.shutdown_join_timeout_s)

    llm_context = config.llm_context
    _positive("llm_context.schema_version", llm_context.schema_version)
    _positive("llm_context.recent_event_limit", llm_context.recent_event_limit)
    for name in ("policy", "object_name_prefix"):
        _require_non_empty(f"llm_context.{name}", getattr(llm_context, name))

    checkpoint = config.checkpoint
    for name in ("list_limit", "payload_capture_limit_bytes", "snapshot_hard_limit_bytes", "diff_preview_items"):
        _positive(f"checkpoint.{name}", getattr(checkpoint, name))
    _require_at_least("checkpoint.snapshot_hard_limit_bytes", checkpoint.snapshot_hard_limit_bytes, "checkpoint.payload_capture_limit_bytes", checkpoint.payload_capture_limit_bytes)

    skills = config.skills
    for name in (
        "schema_version",
        "registry_resource",
        "trust_resource",
        "skill_md_max_bytes",
        "skill_md_hard_limit_bytes",
        "resource_read_max_bytes",
        "package_max_bytes",
        "max_package_files",
        "max_package_directories",
        "max_package_depth",
        "catalog_scan_limit",
        "max_prompt_instruction_chars",
        "max_jit_source_chars",
        "discover_limit",
        "id_max_chars",
        "name_max_chars",
        "description_max_chars",
        "version_max_chars",
        "max_tools",
        "max_actions",
        "max_jit_tools",
        "max_required_capabilities",
    ):
        _positive_or_non_empty(f"skills.{name}", getattr(skills, name))
    _require_non_empty_items("skills.global_dirs", skills.global_dirs)
    _require_non_empty_items("skills.workspace_dirs", skills.workspace_dirs)
    _require_non_empty_items("skills.resource_dirs", skills.resource_dirs)
    _require_at_least("skills.skill_md_hard_limit_bytes", skills.skill_md_hard_limit_bytes, "skills.skill_md_max_bytes", skills.skill_md_max_bytes)
    _require_at_least("skills.package_max_bytes", skills.package_max_bytes, "skills.resource_read_max_bytes", skills.resource_read_max_bytes)

    modules = config.modules
    for name in (
        "schema_version",
        "manifest_max_bytes",
        "manifest_hard_limit_bytes",
        "source_max_bytes",
        "package_max_bytes",
        "max_package_files",
        "discover_limit",
        "id_max_chars",
        "name_max_chars",
        "version_max_chars",
        "entrypoint_max_chars",
        "max_declared_tools",
        "max_declared_images",
        "max_declared_syscalls",
        "max_declared_provider_hooks",
        "max_declared_startup_hooks",
    ):
        _positive(f"modules.{name}", getattr(modules, name))
    _require_non_empty_items("modules.manifest_paths", modules.manifest_paths)
    _require_non_empty_items("modules.trusted_modules", modules.trusted_modules)
    _require_non_empty_items("modules.trusted_sha256", modules.trusted_sha256)
    _require_at_least("modules.manifest_hard_limit_bytes", modules.manifest_hard_limit_bytes, "modules.manifest_max_bytes", modules.manifest_max_bytes)
    _require_at_least("modules.package_max_bytes", modules.package_max_bytes, "modules.source_max_bytes", modules.source_max_bytes)

    launcher = config.launcher
    _require_non_empty_items("launcher.permission_presets", launcher.permission_presets)
    for name in ("default_permission_preset", "read_only_preset", "edit_preset", "full_preset"):
        _require_non_empty(f"launcher.{name}", getattr(launcher, name))
    if launcher.default_permission_preset not in launcher.permission_presets:
        raise ValueError("launcher.default_permission_preset must be in launcher.permission_presets")

    scripts = config.scripts
    for name in (
        "ask_file_max_bytes",
        "ask_file_max_quanta",
        "document_summary_max_bytes",
        "document_summary_max_read_bytes",
        "document_summary_max_quanta",
        "document_context_min_tokens",
        "document_context_slack_tokens",
        "document_context_max_tokens",
        "object_copy_max_quanta",
        "llm_write_smoke_max_quanta",
        "clock_demo_iterations",
        "clock_demo_interval_s",
        "chat_max_turns",
        "chat_context_tokens",
        "chat_quanta_per_turn",
        "chat_quanta_overhead",
    ):
        _positive(f"scripts.{name}", getattr(scripts, name))
    _require_timezone_key("scripts.clock_demo_timezone", scripts.clock_demo_timezone)
    _require_at_least("scripts.document_summary_max_read_bytes", scripts.document_summary_max_read_bytes, "scripts.document_summary_max_bytes", scripts.document_summary_max_bytes)
    _require_at_least("scripts.document_context_max_tokens", scripts.document_context_max_tokens, "scripts.document_context_min_tokens", scripts.document_context_min_tokens)


def _validate_llm_config(
    llm: LLMDefaults,
    semantic: SemanticDefaults | None = None,
) -> None:
    _require_non_empty("llm.default_profile_id", llm.default_profile_id)
    _require_non_empty("llm.openai_model", llm.openai_model)
    _require_non_empty("llm.openai_reasoning_effort", llm.openai_reasoning_effort)
    if llm.default_profile_id not in llm.profiles:
        raise ValueError(
            "llm.default_profile_id does not reference a configured profile: "
            f"{llm.default_profile_id}"
        )
    for profile_id, profile in llm.profiles.items():
        prefix = f"llm.profiles[{profile_id!r}]"
        _validate_llm_profile(profile_id, profile, llm, prefix=prefix)
    _optional_non_empty("llm.safety_identifier", llm.safety_identifier)
    _optional_max_chars("llm.safety_identifier", llm.safety_identifier, 64)
    _optional_non_empty("llm.prompt_cache_key", llm.prompt_cache_key)
    _validate_prompt_cache_policy(
        "llm",
        mode=llm.prompt_cache_mode,
        key=llm.prompt_cache_key,
        retention=llm.prompt_cache_retention,
        ttl=llm.prompt_cache_ttl,
    )
    _nonnegative("llm.temperature", llm.temperature)
    _positive("llm.responses_replay_max_bytes", llm.responses_replay_max_bytes)
    _positive("llm.responses_replay_max_turns", llm.responses_replay_max_turns)
    _positive("llm.max_tokens", llm.max_tokens)
    _positive("llm.max_input_tokens_per_call", llm.max_input_tokens_per_call)
    _positive("llm.max_total_tokens_per_call", llm.max_total_tokens_per_call)
    _positive("llm.context_window_tokens", llm.context_window_tokens)
    if llm.max_tokens >= llm.context_window_tokens:
        raise ValueError("llm.max_tokens must be less than llm.context_window_tokens")
    if llm.max_input_tokens_per_call > llm.max_total_tokens_per_call:
        raise ValueError(
            "llm.max_input_tokens_per_call must not exceed "
            "llm.max_total_tokens_per_call"
        )
    if llm.max_tokens > llm.max_total_tokens_per_call:
        raise ValueError(
            "llm.max_tokens must not exceed llm.max_total_tokens_per_call"
        )
    _positive("llm.timeout_s", llm.timeout_s)
    _positive_optional("llm.logical_call_timeout_s", llm.logical_call_timeout_s)
    _nonnegative("llm.max_retries", llm.max_retries)
    _positive("llm.compatibility_retry_attempts", llm.compatibility_retry_attempts)
    _positive("llm.action_repair_attempts", llm.action_repair_attempts)
    _positive("llm.tool_output_prompt_max_chars", llm.tool_output_prompt_max_chars)
    if llm.tool_output_prompt_max_chars < 128:
        raise ValueError("llm.tool_output_prompt_max_chars must be at least 128")
    _nonnegative("llm.content_preview_chars", llm.content_preview_chars)
    _nonnegative("llm.tool_arguments_preview_chars", llm.tool_arguments_preview_chars)
    _nonnegative("llm.call_record_preview_chars", llm.call_record_preview_chars)
    _positive("llm.call_record_list_limit", llm.call_record_list_limit)
    _positive("llm.call_record_hard_limit", llm.call_record_hard_limit)
    _require_at_least(
        "llm.call_record_hard_limit",
        llm.call_record_hard_limit,
        "llm.call_record_list_limit",
        llm.call_record_list_limit,
    )
    _require_non_empty("llm.json_instruction", llm.json_instruction)
    _require_status_codes("llm.fallback_status_codes", llm.fallback_status_codes)
    if semantic is not None:
        _validate_semantic_config(semantic, llm)


def _validate_llm_profile(
    profile_id: str,
    profile: LLMProfile,
    llm: LLMDefaults,
    *,
    prefix: str,
) -> None:
    _require_non_empty("llm.profiles key", profile_id)
    if profile.kind != "openai_compatible":
        raise ValueError(f"{prefix}.kind is not supported: {profile.kind}")
    if profile.base_url is not None:
        _require_non_empty(f"{prefix}.base_url", profile.base_url)
        validate_llm_base_url(profile.base_url, label=f"{prefix}.base_url")
    if profile.model is not None:
        _require_non_empty(f"{prefix}.model", profile.model)
    _require_non_empty(f"{prefix}.api_key_env", profile.api_key_env)
    if profile.api_mode is not None and profile.api_mode not in {
        "auto",
        "responses",
        "chat",
    }:
        raise ValueError(f"{prefix}.api_mode is not supported: {profile.api_mode}")
    validate_provider_tools_api_mode(profile.provider_tools, profile.api_mode or llm.api_mode, profile.reasoning_effort)
    _optional_non_empty(f"{prefix}.safety_identifier", profile.safety_identifier)
    _optional_max_chars(f"{prefix}.safety_identifier", profile.safety_identifier, 64)
    _optional_non_empty(
        f"{prefix}.safety_identifier_env",
        profile.safety_identifier_env,
    )
    _optional_non_empty(f"{prefix}.prompt_cache_key", profile.prompt_cache_key)
    _validate_llm_profile_cache(profile, llm, prefix=prefix)
    _positive_optional(f"{prefix}.timeout_s", profile.timeout_s)
    _positive_optional(f"{prefix}.logical_call_timeout_s", profile.logical_call_timeout_s)
    _nonnegative_optional(f"{prefix}.max_retries", profile.max_retries)
    _nonnegative_optional(f"{prefix}.temperature", profile.temperature)
    for field in (
        "max_tokens",
        "max_input_tokens_per_call",
        "max_total_tokens_per_call",
        "context_window_tokens",
    ):
        _positive_optional(f"{prefix}.{field}", getattr(profile, field))
    _validate_llm_profile_token_bounds(profile, llm, prefix=prefix)


def _validate_llm_profile_cache(
    profile: LLMProfile,
    llm: LLMDefaults,
    *,
    prefix: str,
) -> None:
    def inherited(field: str) -> Any:
        profile_value = getattr(profile, field)
        return getattr(llm, field) if profile_value is None else profile_value

    _validate_prompt_cache_policy(
        prefix,
        mode=inherited("prompt_cache_mode"),
        key=inherited("prompt_cache_key"),
        retention=inherited("prompt_cache_retention"),
        ttl=inherited("prompt_cache_ttl"),
    )


def _validate_llm_profile_token_bounds(
    profile: LLMProfile,
    llm: LLMDefaults,
    *,
    prefix: str,
) -> None:
    effective_max_tokens = profile.max_tokens or llm.max_tokens
    effective_context_window = (
        profile.context_window_tokens or llm.context_window_tokens
    )
    effective_max_input_tokens = (
        profile.max_input_tokens_per_call or llm.max_input_tokens_per_call
    )
    effective_max_total_tokens = (
        profile.max_total_tokens_per_call or llm.max_total_tokens_per_call
    )
    if effective_max_tokens >= effective_context_window:
        raise ValueError(
            f"{prefix} effective max_tokens must be less than "
            "effective context_window_tokens"
        )
    if effective_max_input_tokens > effective_max_total_tokens:
        raise ValueError(
            f"{prefix} effective max_input_tokens_per_call must not exceed "
            "effective max_total_tokens_per_call"
        )
    if effective_max_tokens > effective_max_total_tokens:
        raise ValueError(
            f"{prefix} effective max_tokens must not exceed "
            "effective max_total_tokens_per_call"
        )


def _validate_semantic_config(semantic: SemanticDefaults, llm: LLMDefaults) -> None:
    _validate_semantic_active_policy(semantic)
    _validate_semantic_worker_bounds(semantic)
    _validate_semantic_query_bounds(semantic)
    if semantic.adapter != "external":
        if semantic.external_profile_id is not None:
            raise ValueError(
                "semantic.external_profile_id is allowed only with adapter=external"
            )
        return
    if semantic.mode == "off":
        # An external adapter can be staged while disabled without resolving
        # credentials or requiring an installed profile.
        return
    _validate_semantic_external_profile(semantic.external_profile_id, llm)
    if semantic.mode == "canary_auto":
        _validate_semantic_canary_classifier_pin(semantic, llm)


def _validate_semantic_active_policy(semantic: SemanticDefaults) -> None:
    if semantic.mode in {"enforce_deny", "canary_auto"}:
        if semantic.policy_epoch is None:
            raise ValueError(
                f"semantic mode {semantic.mode} requires a static policy_epoch"
            )
    if semantic.policy_epoch is not None and not isinstance(
        semantic.policy_epoch, SemanticPolicyEpochV1
    ):
        raise TypeError("semantic.policy_epoch must be SemanticPolicyEpochV1")
    if (
        semantic.mode == "canary_auto"
        and semantic.policy_epoch is not None
        and not semantic.policy_epoch.auto_approval_rules
    ):
        raise ValueError(
            "semantic canary_auto requires at least one auto_approval_rule"
        )
    if semantic.mode == "canary_auto" and semantic.adapter != "external":
        raise ValueError(
            "semantic canary_auto requires the external classifier adapter"
        )


def _validate_semantic_worker_bounds(semantic: SemanticDefaults) -> None:
    _positive("semantic.max_concurrency", semantic.max_concurrency)
    if semantic.max_concurrency > 32:
        raise ValueError("semantic.max_concurrency must not exceed 32")
    _positive("semantic.assessment_timeout_s", semantic.assessment_timeout_s)
    _positive("semantic.job_lease_s", semantic.job_lease_s)
    _positive(
        "semantic.shutdown_join_timeout_s",
        semantic.shutdown_join_timeout_s,
    )
    _require_at_least(
        "semantic.job_lease_s",
        semantic.job_lease_s,
        "semantic.assessment_timeout_s",
        semantic.assessment_timeout_s,
    )
    _require_at_least(
        "semantic.job_lease_s",
        semantic.job_lease_s,
        "semantic.shutdown_join_timeout_s",
        semantic.shutdown_join_timeout_s,
    )
    _positive("semantic.projection_ttl_s", semantic.projection_ttl_s)
    _positive("semantic.recovery_batch_limit", semantic.recovery_batch_limit)
    if semantic.recovery_batch_limit > 500:
        raise ValueError("semantic.recovery_batch_limit must not exceed 500")
    _require_at_least(
        "semantic.projection_ttl_s",
        semantic.projection_ttl_s,
        "semantic.job_lease_s",
        semantic.job_lease_s,
    )
    _positive("semantic.intent_max_chars", semantic.intent_max_chars)
    if semantic.intent_max_chars > 2_000:
        raise ValueError("semantic.intent_max_chars must not exceed 2000")
    if semantic.projection_max_bytes < 512 or semantic.projection_max_bytes > 16_384:
        raise ValueError("semantic.projection_max_bytes must be from 512 through 16384")


def _validate_semantic_query_bounds(semantic: SemanticDefaults) -> None:
    _positive("semantic.assessment_list_limit", semantic.assessment_list_limit)
    _positive("semantic.assessment_list_hard_limit", semantic.assessment_list_hard_limit)
    _require_at_least(
        "semantic.assessment_list_hard_limit",
        semantic.assessment_list_hard_limit,
        "semantic.assessment_list_limit",
        semantic.assessment_list_limit,
    )
    for list_name, hard_name in (
        ("flow_query_limit", "flow_query_hard_limit"),
        ("settlement_list_limit", "settlement_list_hard_limit"),
    ):
        selected = getattr(semantic, list_name)
        hard = getattr(semantic, hard_name)
        _positive(f"semantic.{list_name}", selected)
        _positive(f"semantic.{hard_name}", hard)
        _require_at_least(
            f"semantic.{hard_name}",
            hard,
            f"semantic.{list_name}",
            selected,
        )
        if hard > 1_000:
            raise ValueError(f"semantic.{hard_name} must not exceed 1000")


def _validate_semantic_canary_classifier_pin(
    semantic: SemanticDefaults,
    llm: LLMDefaults,
) -> None:
    epoch = semantic.policy_epoch
    assert epoch is not None
    if epoch.classifier_profile_id != semantic.external_profile_id:
        raise ValueError(
            "semantic policy epoch must pin the external classifier profile"
        )
    if epoch.classifier_model_sha256 is None:
        raise ValueError(
            "semantic canary_auto policy epoch must pin the classifier model digest"
        )
    if epoch.classifier_profile_sha256 is None:
        raise ValueError(
            "semantic canary_auto policy epoch must pin the classifier profile identity digest"
        )
    profile = llm.profiles[semantic.external_profile_id]
    assert profile.model is not None
    model_sha256 = hashlib.sha256(profile.model.encode("utf-8")).hexdigest()
    if epoch.classifier_model_sha256 != model_sha256:
        raise ValueError(
            "semantic policy epoch classifier model digest does not match the configured model"
        )


def _validate_semantic_external_profile(
    profile_id: str | None,
    llm: LLMDefaults,
) -> None:
    _require_non_empty("semantic.external_profile_id", profile_id)
    assert profile_id is not None
    if profile_id == llm.default_profile_id:
        raise ValueError("semantic external adapter requires a non-default LLM profile")
    profile = llm.profiles.get(profile_id)
    if profile is None:
        raise ValueError("semantic.external_profile_id does not reference an LLM profile")
    if profile.model is None or not profile.model.strip():
        raise ValueError("semantic external LLM profile must set model explicitly")
    if profile.provider_tools is not None:
        raise ValueError("semantic external LLM profile must disable provider tools")
    if profile.store is not False:
        raise ValueError("semantic external LLM profile must set store=false")
    if profile.max_retries != 0:
        raise ValueError("semantic external LLM profile must set max_retries=0")
    if profile.timeout_s is None:
        raise ValueError("semantic external LLM profile must set a finite timeout_s")
    if profile.api_mode not in {"chat", "responses"}:
        raise ValueError("semantic external LLM profile must set api_mode explicitly")
    _validate_semantic_external_retention(profile, llm)


def _validate_semantic_external_retention(
    profile: LLMProfile,
    llm: LLMDefaults,
) -> None:
    if (
        profile.prompt_cache_key is not None
        or profile.prompt_cache_retention is not None
        or profile.prompt_cache_mode not in {None, "provider_default"}
        or profile.prompt_cache_ttl is not None
        or llm.prompt_cache_key is not None
        or llm.prompt_cache_retention is not None
        or llm.prompt_cache_mode not in {"auto", "provider_default"}
        or llm.prompt_cache_ttl is not None
    ):
        raise ValueError("semantic external LLM profile must disable prompt caching")
    if profile.responses_previous_response_id is not False:
        raise ValueError("semantic external LLM profile must disable response chaining")
    if profile.responses_replay is True:
        raise ValueError("semantic external LLM profile must disable Responses replay")
    if profile.fallback_json_actions is not False:
        raise ValueError("semantic external LLM profile must disable JSON action fallback")


def _positive_or_non_empty(name: str, value: object) -> None:
    if isinstance(value, str):
        _require_non_empty(name, value)
    else:
        _positive(name, value)


def _validate_prompt_cache_policy(
    prefix: str,
    *,
    mode: str,
    key: str | None,
    retention: str | None,
    ttl: str | None,
) -> None:
    if mode not in {"auto", "provider_default", "implicit", "explicit"}:
        raise ValueError(f"{prefix}.prompt_cache_mode is not supported: {mode}")
    if ttl is not None and ttl != "30m":
        raise ValueError(f"{prefix}.prompt_cache_ttl must be 30m or null")
    if retention is not None and ttl is not None:
        raise ValueError(
            f"{prefix}.prompt_cache_retention and prompt_cache_ttl are mutually exclusive"
        )
    if mode in {"implicit", "explicit"} and not str(key or "").strip():
        raise ValueError(
            f"{prefix}.prompt_cache_key is required when prompt_cache_mode is {mode}"
        )
    if mode == "provider_default" and ttl is not None:
        raise ValueError(
            f"{prefix}.prompt_cache_ttl requires implicit or explicit prompt_cache_mode"
        )
    if mode in {"implicit", "explicit"} and retention is not None:
        raise ValueError(
            f"{prefix}.prompt_cache_retention cannot be combined with prompt_cache_mode {mode}"
        )


def _nonnegative_fields(prefix: str, obj: object, names: tuple[str, ...]) -> None:
    for name in names:
        _nonnegative(f"{prefix}.{name}", getattr(obj, name))


def _nonnegative_optional_fields(prefix: str, obj: object, names: tuple[str, ...]) -> None:
    for name in names:
        _nonnegative_optional(f"{prefix}.{name}", getattr(obj, name))


def _positive(name: str, value: object) -> None:
    _require_number(name, value)
    if value <= 0:  # type: ignore[operator]
        raise ValueError(f"{name} must be > 0")


def _positive_optional(name: str, value: object | None) -> None:
    if value is None:
        return
    _positive(name, value)


def _nonnegative(name: str, value: object) -> None:
    _require_number(name, value)
    if value < 0:  # type: ignore[operator]
        raise ValueError(f"{name} must be >= 0")


def _nonnegative_optional(name: str, value: object | None) -> None:
    if value is None:
        return
    _nonnegative(name, value)


def _require_number(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number")


def _require_non_empty(name: str, value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _require_timezone_key(name: str, value: object) -> None:
    _require_non_empty(name, value)
    assert isinstance(value, str)
    if (
        value != value.strip()
        or len(value) > 255
        or _TIMEZONE_KEY_PATTERN.fullmatch(value) is None
        or any(part in {".", ".."} for part in value.split("/"))
    ):
        raise ValueError(f"{name} must be a valid IANA timezone key")
    if value.upper() == "UTC" or value in _FIXED_TIMEZONE_FALLBACK_KEYS:
        return
    try:
        ZoneInfo(value)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(f"{name} must be a known IANA timezone key") from exc


def _optional_non_empty(name: str, value: object | None) -> None:
    if value is not None:
        _require_non_empty(name, value)


def _optional_max_chars(name: str, value: object | None, max_chars: int) -> None:
    if value is not None and isinstance(value, str) and len(value) > max_chars:
        raise ValueError(f"{name} must be at most {max_chars} characters")


def _require_non_empty_items(name: str, values: tuple[str, ...]) -> None:
    for index, value in enumerate(values):
        _require_non_empty(f"{name}[{index}]", value)


def _require_mcp_env_allowlist(name: str, values: tuple[str, ...]) -> None:
    """Validate exact names or one non-empty name prefix plus trailing ``*``."""

    for index, value in enumerate(values):
        candidate = (
            value[:-1]
            if isinstance(value, str) and value.endswith("*")
            else value
        )
        if (
            not isinstance(value, str)
            or _ENVIRONMENT_VARIABLE_NAME_PATTERN.fullmatch(candidate) is None
            or ("*" in value and not value.endswith("*"))
            or value.count("*") > 1
        ):
            raise ValueError(
                f"{name}[{index}] must be a valid environment variable name "
                "or a non-empty valid prefix followed by one trailing '*'"
            )


def _require_at_least(max_name: str, max_value: int | float, min_name: str, min_value: int | float) -> None:
    if max_value < min_value:
        raise ValueError(f"{max_name} must be >= {min_name}")


def _require_status_codes(name: str, values: tuple[int, ...]) -> None:
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, int) or value < 100 or value > 599:
            raise ValueError(f"{name}[{index}] must be an HTTP status code")


def _require_owner_watch_events(values: tuple[str, ...]) -> None:
    allowed = {"updated", "linked"}
    _require_non_empty_items("object_tasks.owner_watch_events", values)
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(f"object_tasks.owner_watch_events contains unsupported events: {unknown}")


DEFAULT_CONFIG = AgentLibOSConfig()

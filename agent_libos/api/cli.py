from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import math
import os
import re
import sys
import threading
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import ValidationError as PydanticValidationError

from agent_libos.capability.manager import CapabilityManager
from agent_libos.llm.interactive import InteractiveModelCalls, coding_root, interactive_coding
from agent_libos.api.tui.errors import WorkbenchInputError
from agent_libos.api.interactive_coding import (
    MODEL_RETRY_NOTICE, budget_notice, can_retry_model, coding_process_tree, restart_coding, retry_model, stop_coding,
)
from agent_libos.config import DEFAULT_CONFIG, AgentLibOSConfig, load_config_file, load_config_from_project_root
from agent_libos.evidence import (
    PayloadRetentionCursor,
    PayloadRetentionKind,
    PayloadRetentionRequest,
)
from agent_libos.models import (
    CapabilityEffect,
    CapabilityRight,
    CapabilitySpec,
    ForkMode,
    HumanRequestStatus,
    MemoryViewSpec,
    ObjectHandle,
    ObjectMetadata,
    ObjectRight,
    ObjectType,
    ProcessMessage,
    ProcessMessageKind,
    ProcessStatus,
    ToolCallResult,
    ViewMode,
    process_state_to_mapping,
)
from agent_libos.models.exceptions import HumanApprovalRequired, LibOSError, NotFound, ProcessError, ProcessTerminalCleanupRequired
from agent_libos.models.exceptions import ValidationError as LibOSValidationError
from agent_libos.models.task_runs import TaskRunStatus
from agent_libos.modules import ModuleLoader
from agent_libos.runtime.runtime import Runtime
from agent_libos.storage import display_store_target
from agent_libos.utils.serde import bounded_json_loads, dumps, to_jsonable
from agent_libos.api.semantic_public import (
    REVIEW_OUTCOMES,
    project_assessment_detail,
    project_assessment_summary,
    project_control,
    project_flow_edge,
    project_flow_entity,
    project_flow_lineage,
    project_flow_status,
    project_health_event,
    project_machine_settlement,
    project_metrics,
    project_page,
    project_policy_epoch,
    project_review_label,
    project_semantic_status,
)

_RUNTIME_DEFAULTS = DEFAULT_CONFIG.runtime
_WORKFLOW_HELP = "Run an Image-bound workflow tool directly without an LLM turn"
_WORKFLOW_RUN_HELP = "Spawn a workflow process and call one tool from its complete process table"
_TASK_RUN_STATUS_VALUES = tuple(status.value for status in TaskRunStatus)
_TASK_RUN_STATUSES = frozenset(_TASK_RUN_STATUS_VALUES)
_TASK_RUN_RETENTIONS = ("purge_on_terminal", "permanent")
_SEMANTIC_ASSESSMENT_PAGE_DEFAULT = 50
_SEMANTIC_ASSESSMENT_PAGE_MAX = 100
_SEMANTIC_REVIEW_IMPORT_MAX_BYTES = 64 * 1024
_SEMANTIC_CURSOR_MAX_CHARS = 2_048
_SEMANTIC_FILTER_MAX_CHARS = 512
_SEMANTIC_ID_MAX_CHARS = 512
_SEMANTIC_ACTION_ID_RE = re.compile(
    r"^[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+$"
)
_SEMANTIC_ACTION_FILTER_HELP = "Exact dotted lower-case ontology action id."
_SEMANTIC_TENANT_FILTER_HELP = (
    "Exact 64-character lower-case tenant bucket SHA-256 digest."
)
_SEMANTIC_ASSESSMENT_KINDS = (
    "approval",
    "root_goal",
    "provider_ingress",
)
_SEMANTIC_ASSESSMENT_STATUSES = (
    "success",
    "skipped_policy",
    "egress_blocked",
    "timeout",
    "provider_error",
    "provider_outcome_unknown",
    "invalid_schema",
    "ood",
    "abstained",
    "stale_input",
)
_SEMANTIC_ASSESSMENT_DOMAINS = (
    "filesystem",
    "shell",
    "git",
    "jsonrpc",
    "mcp",
    "runtime",
    "unknown",
)

DEMO_PATCH_PREVIEW_PATH = "agent_outputs/demo_patch_preview.txt"
DEMO_PATCH_PREVIEW_CONTENT = "change add() expected value\n"
_TERMINAL_PROCESS_STATUSES = {ProcessStatus.EXITED, ProcessStatus.FAILED, ProcessStatus.KILLED}
_COMPACT_COMMANDS = frozenset(
    {
        "audit",
        "llm-calls",
        "payload-retention",
        "processes",
        "resources",
        "tools",
    }
)
_PRIMARY_COMMANDS = frozenset(
    {"init", "demo", "explain", "workflow", "object-task", "task-run"}
)
_PROCESS_COMMANDS = frozenset(
    {"spawn", "cd", "exec", "exit", "llm-once", "run", "message", "interrupt"}
)
_MANAGEMENT_COMMANDS = frozenset(
    {
        "checkpoint",
        "skills",
        "capabilities",
        "images",
        "jsonrpc",
        "mcp",
        "modules",
        "human",
        "semantic",
    }
)


def _load_runtime_config(config_path: str | None, parser: argparse.ArgumentParser) -> AgentLibOSConfig:
    try:
        if config_path:
            return load_config_file(config_path)
        return load_config_from_project_root()
    except (OSError, ValueError, PydanticValidationError) as exc:
        parser.error(str(exc))
    raise AssertionError("argparse parser.error should exit")


def _run_payload_retention_command(
    runtime: Runtime,
    args: argparse.Namespace,
) -> Any:
    cursor_values = (args.after_created_at, args.after_record_id)
    if (cursor_values[0] is None) != (cursor_values[1] is None):
        raise LibOSValidationError(
            "payload retention cursor requires both --after-created-at and "
            "--after-record-id"
        )
    try:
        cursor = (
            PayloadRetentionCursor(*cursor_values)
            if cursor_values[0] is not None and cursor_values[1] is not None
            else None
        )
        return runtime.payload_retention.run(
            PayloadRetentionRequest(
                kind=PayloadRetentionKind(args.kind),
                dry_run=not args.apply,
                cursor=cursor,
                limit=args.limit,
                actor=args.actor,
                correlation_id=args.correlation_id,
            )
        )
    except ValueError as exc:
        raise LibOSValidationError(str(exc)) from exc


def _process_to_mapping(process: Any) -> dict[str, Any]:
    """Serialize an AgentProcess without dropping its tagged state fields."""

    return {
        **to_jsonable(process),
        **process_state_to_mapping(
            process.status.value,
            process.wait_state,
            process.outcome,
            process.state_generation,
        ),
    }


def _add_payload_retention_parser_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "kind",
        choices=[item.value for item in PayloadRetentionKind],
        help="Which bounded payload-retention page kind to preview or apply.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply the page; the default is a non-mutating dry run.",
    )
    parser.add_argument("--limit", type=int, help="Maximum rows in the page; bounded by the policy hard limit.")
    parser.add_argument("--after-created-at", help="Opaque keyset cursor: created-at timestamp from the preceding page.")
    parser.add_argument("--after-record-id", help="Opaque keyset cursor: record id from the preceding page.")
    parser.add_argument("--actor", default="host.retention", help="Actor recorded for the retention operation; defaults to host.retention.")
    parser.add_argument("--correlation-id", help="Correlation id recorded for the retention operation.")


def _run_compact_command(
    runtime: Runtime,
    args: argparse.Namespace,
) -> Any:
    if args.command == "audit":
        return [record.__dict__ for record in runtime.audit.trace()]
    if args.command == "llm-calls":
        return [
            record.__dict__
            for record in runtime.store.list_llm_calls(
                pid=args.pid,
                limit=args.limit,
            )
        ]
    if args.command == "payload-retention":
        return _run_payload_retention_command(runtime, args)
    if args.command == "processes":
        return [_process_to_mapping(process) for process in runtime.process.list()]
    if args.command == "resources":
        return _resource_summary(runtime, args.pid)
    if args.command == "tools":
        return runtime.tools.list()
    raise AssertionError(f"unsupported compact command: {args.command}")


def _shutdown_runtime_before_exit(runtime: Runtime) -> None:
    """Require the host Runtime to report a complete CLI teardown."""

    result = runtime.shutdown(actor="cli", reason="cli.command_complete")
    try:
        completed = result["ok"] is True
    except (KeyError, TypeError) as exc:
        raise RuntimeError(
            "CLI runtime teardown returned an invalid result without an 'ok' status"
        ) from exc
    if not completed:
        raise RuntimeError(
            "CLI runtime teardown remained incomplete: "
            f"{to_jsonable(result)!r}"
        )


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-libos")
    parser.add_argument(
        "--config",
        help="YAML config overlay. Defaults to the project-root config.yaml when present.",
    )
    parser.add_argument(
        "--db",
        help=(
            "Runtime store target. 'user' uses the persistent per-user SQLite store; "
            "paths use file SQLite; 'local', ':memory:', and a bare 'sqlite://' use in-memory SQLite; a 'sqlite://' URI with a path selects that SQLite file; "
            "postgresql:// DSNs use PostgreSQL. "
            "If omitted, uses the selected config runtime store settings "
            f"(default '{_RUNTIME_DEFAULTS.local_store_target}' is persistent SQLite)."
        ),
    )
    parser.add_argument(
        "--module-manifest",
        action="append",
        default=[],
        help="Trusted startup module manifest to load before the runtime is used. May be passed multiple times.",
    )
    parser.add_argument(
        "--trusted-module",
        action="append",
        default=[],
        help=(
            "Trusted startup module entry in the form "
            "'<module_id>:<manifest_sha256>:<source_sha256>'. Use the trust_key from `modules verify`."
        ),
    )
    parser.add_argument(
        "--trusted-module-sha256",
        action="append",
        default=[],
        help=(
            "Trusted startup module digest pair in the form '<manifest_sha256>:<source_sha256>', "
            "regardless of module id. Intended for local development only."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)
    tui = sub.add_parser(
        "tui",
        help="Open the interactive terminal coding workbench (the default in a terminal with no arguments)",
    )
    tui.add_argument("project", nargs="?", default=".", help="Project directory. Defaults to the current directory.")
    sub.add_parser("init", help="Initialize a runtime database")
    sub.add_parser("demo", help="Run the deterministic coding-agent demo")
    sub.add_parser("audit", help="Print audit trace")
    explain_parser = sub.add_parser("explain", help="Explain protected operations from explicit runtime evidence")
    _add_explain_parser_args(explain_parser)
    llm_calls_parser = sub.add_parser("llm-calls", help="Print persisted LLM call records")
    llm_calls_parser.add_argument("--pid", help="Filter by process id.")
    llm_calls_parser.add_argument("--limit", type=int, help="Maximum number of records to print.")
    retention_parser = sub.add_parser(
        "payload-retention",
        help="Preview or apply one bounded LLM/effect payload-retention page",
    )
    _add_payload_retention_parser_args(retention_parser)
    sub.add_parser("processes", help="Print process table")
    resources_parser = sub.add_parser("resources", help="Print process resource budget and usage")
    resources_parser.add_argument("pid")
    sub.add_parser("tools", help="Print registered tools")
    workflow_parser = sub.add_parser("workflow", help=_WORKFLOW_HELP)
    _add_workflow_parser_args(workflow_parser)
    object_task_parser = sub.add_parser(
        "object-task",
        help="Start, get, list, cancel, wait for, or watch Object tasks",
    )
    _add_object_task_parser_args(object_task_parser)
    task_run_parser = sub.add_parser(
        "task-run",
        help="Create, supervise, recover, or rerun a durable TaskRun",
    )
    _add_task_run_parser_args(task_run_parser)
    spawn_parser = sub.add_parser("spawn", help="Spawn a process")
    spawn_parser.add_argument("--image")
    spawn_parser.add_argument("--goal", required=True)
    spawn_parser.add_argument("--llm-profile", help="Optional host-selected LLM profile id for the new process.")
    _add_spawn_authority_manifest_parser_arg(spawn_parser)
    cd_parser = sub.add_parser("cd", help="Set an AgentProcess working directory")
    cd_parser.add_argument("pid")
    cd_parser.add_argument("path")
    exec_parser = sub.add_parser("exec", help="Exec an AgentProcess into another image")
    exec_parser.add_argument("image", help="Target AgentImage id, or an image package directory containing IMAGE.yaml.")
    exec_parser.add_argument("goal", help="Replacement process goal.")
    exec_parser.add_argument("--pid", required=True, help="Process id to exec.")
    exec_parser.add_argument("--llm-profile", help="Optional host-selected LLM profile id for the existing process.")
    exec_parser.add_argument("--replace-image", action="store_true", help="Allow an image package to replace an existing image id.")
    exec_parser.add_argument("--args-json", default="{}", help="JSON object recorded as structured exec args.")
    exec_parser.add_argument(
        "--preserve-memory",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep the current MemoryView across exec. Use --no-preserve-memory to replace it with the new goal only.",
    )
    exec_parser.add_argument(
        "--preserve-capabilities",
        action="store_true",
        help="Keep existing external capabilities. Exec never grants target image required_capabilities automatically.",
    )
    run_group = exec_parser.add_mutually_exclusive_group()
    run_group.add_argument("--run", dest="run", action="store_true", default=False, help="Run the scheduler after exec.")
    run_group.add_argument("--no-run", dest="run", action="store_false", help="Only apply exec; do not run the scheduler.")
    exec_parser.add_argument("--max-quanta", type=int, help="Optional quantum budget when --run is set; omitted uses runtime.run_until_idle_max_quanta (which may be unbounded).")
    exit_parser = sub.add_parser("exit", help="Exit an AgentProcess")
    exit_parser.add_argument("pid")
    exit_parser.add_argument(
        "--message",
        help="Optional final message stored in a label-bearing process-result Object.",
    )
    exit_parser.add_argument("--payload", help="Optional JSON final-result payload. Non-JSON text is wrapped as content.")
    exit_parser.add_argument("--result-oid", help="Existing object id to use as process result.")
    exit_parser.add_argument("--failed", action="store_true", help="Mark the process as failed instead of exited.")
    llm_once_parser = sub.add_parser("llm-once", help="Run one LLM quantum for a process")
    llm_once_parser.add_argument("pid")
    run_parser = sub.add_parser("run", help="Run runnable processes with the LLM scheduler")
    run_parser.add_argument("--max-quanta", type=int, help="Optional quantum budget; omitted uses runtime.run_until_idle_max_quanta (which may be unbounded).")
    run_parser.add_argument("--interactive", action="store_true", help="Read human input while running and post it as process messages.")
    run_parser.add_argument("--pid", help="Default target process for interactive human messages.")
    run_parser.add_argument("--human", help="Human actor name for interactive messages.")
    run_parser.add_argument("--message-channel", default="human", help="Process-message channel for interactive human input.")
    message_parser = sub.add_parser("message", help="Send a human process message")
    _add_message_parser_args(message_parser)
    interrupt_parser = sub.add_parser("interrupt", help="Send a human interrupt process message")
    _add_message_parser_args(interrupt_parser, include_kind=False)
    checkpoint_parser = sub.add_parser(
        "checkpoint",
        help="Create, list, inspect, diff, restore, fork, or replay checkpoints",
    )
    _add_checkpoint_parser_args(checkpoint_parser)
    skills_parser = sub.add_parser(
        "skills",
        help=(
            "Discover, inspect, validate, register, trust, untrust, activate, "
            "or unload skills"
        ),
    )
    _add_skills_parser_args(skills_parser)
    capabilities_parser = sub.add_parser("capabilities", help="List, inspect, grant, delegate, revoke, or explain capabilities")
    _add_capabilities_parser_args(capabilities_parser)
    images_parser = sub.add_parser("images", help="List, inspect, validate, register, or commit AgentImages")
    _add_images_parser_args(images_parser)
    jsonrpc_parser = sub.add_parser(
        "jsonrpc",
        help="Register, list, inspect, call, or unregister JSON-RPC over HTTP endpoints",
    )
    _add_jsonrpc_parser_args(jsonrpc_parser)
    mcp_parser = sub.add_parser(
        "mcp",
        help=(
            "Operate MCP Tools and Host-only 2026-07-28 Resources, Prompts, "
            "OAuth, Elicitation, Tasks, subscriptions, and manifest DX"
        ),
    )
    _add_mcp_parser_args(mcp_parser)
    modules_parser = sub.add_parser("modules", help="List, inspect, or verify startup runtime modules")
    _add_modules_parser_args(modules_parser)
    sub.add_parser("human", help="Process pending human messages in terminal order")
    semantic_parser = sub.add_parser(
        "semantic",
        help="Inspect semantic policy, FlowGraph, and settlement evidence",
    )
    _add_semantic_parser_args(semantic_parser)
    store_parser = sub.add_parser(
        "store",
        help="Perform explicit offline Runtime store administration",
    )
    _add_store_parser_args(store_parser)
    return parser


def _parse_cli_args(
    argv: list[str] | None,
) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    parser = _build_cli_parser()
    selected_argv = sys.argv[1:] if argv is None else argv
    if not selected_argv and _interactive_terminal():
        selected_argv = ["tui"]
    return parser, parser.parse_args(selected_argv)


def _interactive_terminal() -> bool:
    return all(
        stream is not None and stream.isatty()
        for stream in (sys.stdin, sys.stdout)
    )


def _add_semantic_parser_args(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="semantic_command", required=True)
    sub.add_parser("status", help="Print semantic subsystem health and counters")
    assessments = sub.add_parser(
        "assessments",
        help="List a bounded keyset page of semantic assessments",
    )
    for option, destination in (
        ("--pid", "pid"),
        ("--request-id", "request_id"),
        ("--operation-id", "operation_id"),
    ):
        assessments.add_argument(
            option,
            dest=destination,
            type=_semantic_filter_arg,
        )
    assessments.add_argument(
        "--action-id",
        type=_semantic_action_id_arg,
        help=_SEMANTIC_ACTION_FILTER_HELP,
    )
    assessments.add_argument(
        "--tenant-bucket-sha256",
        type=_semantic_tenant_bucket_sha256_arg,
        help=_SEMANTIC_TENANT_FILTER_HELP,
    )
    for option, destination, choices in (
        ("--kind", "kind", _SEMANTIC_ASSESSMENT_KINDS),
        ("--status", "status", _SEMANTIC_ASSESSMENT_STATUSES),
        ("--domain", "domain", _SEMANTIC_ASSESSMENT_DOMAINS),
    ):
        assessments.add_argument(
            option,
            dest=destination,
            choices=choices,
        )
    assessments.add_argument(
        "--after",
        type=_semantic_cursor_arg,
        help="Opaque keyset cursor returned by the previous page.",
    )
    assessments.add_argument(
        "--limit",
        type=_semantic_limit_arg,
        default=_SEMANTIC_ASSESSMENT_PAGE_DEFAULT,
        help=(
            "Maximum assessments to return "
            f"(1-{_SEMANTIC_ASSESSMENT_PAGE_MAX}; default "
            f"{_SEMANTIC_ASSESSMENT_PAGE_DEFAULT})."
        ),
    )
    show = sub.add_parser("show", help="Print one semantic assessment")
    show.add_argument("assessment_id", type=_semantic_id_arg)

    flow = sub.add_parser("flow", help="Inspect payload-free semantic FlowGraph evidence")
    flow_sub = flow.add_subparsers(dest="semantic_flow_command", required=True)
    flow_sub.add_parser("status", help="Print FlowGraph coverage and capture health")
    entities = flow_sub.add_parser("entities", help="List FlowGraph entities")
    _add_semantic_page_arguments(entities)
    entities.add_argument("--pid", type=_semantic_filter_arg)
    entities.add_argument(
        "--kind",
        choices=(
            "root_goal",
            "object_version",
            "file_binding_version",
            "provider_result",
            "tool_result",
            "materialization",
            "model_output",
        ),
    )
    entities.add_argument(
        "--tenant-bucket-sha256",
        type=_semantic_tenant_bucket_sha256_arg,
        help=_SEMANTIC_TENANT_FILTER_HELP,
    )
    edges = flow_sub.add_parser("edges", help="List FlowGraph edges")
    _add_semantic_page_arguments(edges)
    edges.add_argument("--pid", type=_semantic_filter_arg)
    edges.add_argument(
        "--relation",
        choices=("direct", "indirect", "control"),
    )
    edges.add_argument("--node-id", type=_semantic_id_arg)
    lineage = flow_sub.add_parser("lineage", help="Query bounded semantic lineage")
    lineage.add_argument("node_id", type=_semantic_id_arg)
    lineage.add_argument(
        "--direction",
        choices=("upstream", "downstream"),
        default="upstream",
    )
    lineage.add_argument(
        "--max-depth",
        type=_semantic_lineage_depth_arg,
        default=8,
    )
    _add_semantic_page_arguments(lineage)

    settlements = sub.add_parser(
        "settlements",
        help="List append-only machine policy settlement evidence",
    )
    _add_semantic_page_arguments(settlements)
    for option, destination in (
        ("--pid", "pid"),
        ("--request-id", "request_id"),
        ("--effect-id", "effect_id"),
        ("--epoch-id", "epoch_id"),
    ):
        settlements.add_argument(option, dest=destination, type=_semantic_filter_arg)
    settlements.add_argument(
        "--action-id",
        type=_semantic_action_id_arg,
        help=_SEMANTIC_ACTION_FILTER_HELP,
    )
    settlements.add_argument(
        "--outcome",
        choices=(
            "issued",
            "denied",
            "require_human",
            "race_lost",
            "stale",
            "budget_exhausted",
            "revoked",
            "expired",
            "failed",
        ),
    )
    settlements.add_argument(
        "--tenant-bucket-sha256",
        type=_semantic_tenant_bucket_sha256_arg,
        help=_SEMANTIC_TENANT_FILTER_HELP,
    )

    policy = sub.add_parser("policy", help="Inspect immutable semantic policy epochs")
    policy_sub = policy.add_subparsers(dest="semantic_policy_command", required=True)
    epochs = policy_sub.add_parser("epochs", help="List semantic policy epochs")
    _add_semantic_page_arguments(epochs)

    control = sub.add_parser("control", help="Inspect semantic control state")
    control_sub = control.add_subparsers(dest="semantic_control_command", required=True)
    control_sub.add_parser("status", help="Print current semantic control state")
    control_history = control_sub.add_parser(
        "history",
        help="List append-only semantic control transitions",
    )
    _add_semantic_page_arguments(control_history)

    health = sub.add_parser("health", help="List bounded semantic health evidence")
    _add_semantic_page_arguments(health)
    health.add_argument(
        "--severity",
        choices=("info", "warning", "critical"),
    )
    for option, destination in (
        ("--code", "code"),
        ("--epoch-id", "epoch_id"),
    ):
        health.add_argument(option, dest=destination, type=_semantic_filter_arg)

    metrics = sub.add_parser("metrics", help="Print bounded semantic canary metrics")
    metrics.add_argument("--window", type=_semantic_filter_arg)
    metrics.add_argument(
        "--action-id",
        type=_semantic_action_id_arg,
        help=_SEMANTIC_ACTION_FILTER_HELP,
    )
    metrics.add_argument(
        "--tenant-bucket-sha256",
        type=_semantic_tenant_bucket_sha256_arg,
        help=_SEMANTIC_TENANT_FILTER_HELP,
    )
    metrics.add_argument("--epoch-id", type=_semantic_filter_arg)
    metrics.add_argument(
        "--risk",
        choices=("low", "medium", "high", "critical"),
    )

    review = sub.add_parser(
        "review",
        help="Append Host review evidence; this command cannot change policy",
    )
    review_sub = review.add_subparsers(dest="semantic_review_command", required=True)
    review_import = review_sub.add_parser(
        "import",
        help="Append one strict JSON review label from a local file",
    )
    review_import.add_argument("--file", type=Path, required=True)


def _add_semantic_page_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--after",
        type=_semantic_cursor_arg,
        help="Opaque keyset cursor returned by the previous page.",
    )
    parser.add_argument(
        "--limit",
        type=_semantic_limit_arg,
        default=_SEMANTIC_ASSESSMENT_PAGE_DEFAULT,
        help=(
            "Maximum records to return "
            f"(1-{_SEMANTIC_ASSESSMENT_PAGE_MAX}; default "
            f"{_SEMANTIC_ASSESSMENT_PAGE_DEFAULT})."
        ),
    )


def _add_store_parser_args(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="store_command", required=True)
    migrate = sub.add_parser(
        "migrate",
        help="Plan or apply an explicit offline Runtime store migration",
    )
    migrate.add_argument(
        "--to",
        dest="store_schema_version",
        type=int,
        choices=(5, 6, 7, 8),
        required=True,
        help="Target offline Runtime store schema version to plan or apply a migration to.",
    )
    mode = migrate.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the canonical migration plan without writing.",
    )
    mode.add_argument(
        "--apply",
        action="store_true",
        help="Apply the canonical plan after verifying its digest and backup evidence.",
    )
    migrate.add_argument(
        "--expected-plan-sha256",
        type=_sha256_cli_arg,
        help="Exact plan digest printed by a prior --dry-run; required with --apply.",
    )
    migrate.add_argument(
        "--sqlite-backup",
        type=Path,
        help="Existing verified SQLite backup required before applying a SQLite migration.",
    )
    migrate.add_argument(
        "--postgres-snapshot-confirmed",
        action="store_true",
        help="Confirm an operator snapshot exists before applying a PostgreSQL migration.",
    )


def _semantic_filter_arg(value: str) -> str:
    return _bounded_non_empty_cli_text(
        value,
        label="semantic filter",
        maximum=_SEMANTIC_FILTER_MAX_CHARS,
    )


def _semantic_action_id_arg(value: str) -> str:
    selected = _semantic_filter_arg(value)
    if _SEMANTIC_ACTION_ID_RE.fullmatch(selected) is None:
        raise argparse.ArgumentTypeError(
            "semantic action id must be a dotted lower-case identifier"
        )
    return selected


def _semantic_tenant_bucket_sha256_arg(value: str) -> str:
    if len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise argparse.ArgumentTypeError(
            "semantic tenant bucket SHA-256 must be exactly 64 lower-case "
            "hexadecimal characters"
        )
    return value


def _semantic_cursor_arg(value: str) -> str:
    return _bounded_non_empty_cli_text(
        value,
        label="semantic cursor",
        maximum=_SEMANTIC_CURSOR_MAX_CHARS,
    )


def _semantic_id_arg(value: str) -> str:
    return _bounded_non_empty_cli_text(
        value,
        label="semantic assessment id",
        maximum=_SEMANTIC_ID_MAX_CHARS,
    )


def _bounded_non_empty_cli_text(value: str, *, label: str, maximum: int) -> str:
    if (
        not value.strip()
        or len(value) > maximum
        or any(not character.isprintable() for character in value)
    ):
        raise argparse.ArgumentTypeError(
            f"{label} must contain 1 through {maximum} printable characters"
        )
    return value


def _semantic_limit_arg(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"semantic assessment limit must be an integer from 1 through {_SEMANTIC_ASSESSMENT_PAGE_MAX}"
        ) from exc
    if parsed < 1 or parsed > _SEMANTIC_ASSESSMENT_PAGE_MAX:
        raise argparse.ArgumentTypeError(
            f"semantic assessment limit must be an integer from 1 through {_SEMANTIC_ASSESSMENT_PAGE_MAX}"
        )
    return parsed


def _semantic_lineage_depth_arg(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "semantic lineage max depth must be an integer from 1 through 16"
        ) from exc
    if parsed < 1 or parsed > 16:
        raise argparse.ArgumentTypeError(
            "semantic lineage max depth must be an integer from 1 through 16"
        )
    return parsed


def _sha256_cli_arg(value: str) -> str:
    normalized = value.casefold()
    if len(normalized) != 64 or any(character not in "0123456789abcdef" for character in normalized):
        raise argparse.ArgumentTypeError("expected plan sha256 must be 64 hexadecimal characters")
    return normalized


def _run_semantic_command(runtime: Runtime, args: argparse.Namespace) -> dict[str, Any]:
    semantic = runtime.semantic
    if args.semantic_command == "status":
        return _semantic_status_payload(semantic.status())
    if args.semantic_command == "assessments":
        page = semantic.query_assessments(
            pid=args.pid,
            request_id=args.request_id,
            operation_id=args.operation_id,
            kind=args.kind,
            status=args.status,
            domain=args.domain,
            action_id=args.action_id,
            tenant_bucket_sha256=args.tenant_bucket_sha256,
            after=args.after,
            limit=args.limit,
        )
        items, next_cursor = _semantic_assessment_page(
            page,
            maximum_items=args.limit,
        )
        return {
            "schema_version": 1,
            "items": [_semantic_assessment_summary(item) for item in items],
            "next_cursor": _semantic_response_cursor(next_cursor),
        }
    if args.semantic_command == "show":
        assessment = semantic.get_assessment(args.assessment_id)
        if assessment is None:
            raise NotFound(f"semantic assessment not found: {args.assessment_id}")
        return {
            "schema_version": 1,
            "assessment": _semantic_assessment_detail(assessment),
        }
    if args.semantic_command == "flow":
        return _run_semantic_flow_command(semantic, args)
    if args.semantic_command == "settlements":
        return project_page(
            semantic.query_machine_settlements(
                pid=args.pid,
                request_id=args.request_id,
                effect_id=args.effect_id,
                action_id=args.action_id,
                tenant_bucket_sha256=args.tenant_bucket_sha256,
                outcome=args.outcome,
                epoch_id=args.epoch_id,
                after=args.after,
                limit=args.limit,
            ),
            item_projector=project_machine_settlement,
            maximum_items=args.limit,
            label="semantic machine settlement page",
        )
    if args.semantic_command == "policy":
        return _run_semantic_policy_command(semantic, args)
    if args.semantic_command == "control":
        return _run_semantic_control_command(semantic, args)
    if args.semantic_command == "health":
        return project_page(
            semantic.query_health_events(
                severity=args.severity,
                code=args.code,
                epoch_id=args.epoch_id,
                after=args.after,
                limit=args.limit,
            ),
            item_projector=project_health_event,
            maximum_items=args.limit,
            label="semantic health event page",
        )
    if args.semantic_command == "metrics":
        return project_metrics(
            semantic.metrics(
                window=args.window,
                action_id=args.action_id,
                tenant_bucket_sha256=args.tenant_bucket_sha256,
                epoch_id=args.epoch_id,
                risk=args.risk,
            )
        )
    if args.semantic_command == "review":
        return _run_semantic_review_command(semantic, args)
    raise AssertionError(f"unsupported semantic command: {args.semantic_command}")


def _run_semantic_flow_command(semantic: Any, args: argparse.Namespace) -> dict[str, Any]:
    if args.semantic_flow_command == "status":
        return project_flow_status(semantic.flow_status())
    if args.semantic_flow_command == "entities":
        return project_page(
            semantic.query_flow_entities(
                pid=args.pid,
                kind=args.kind,
                tenant_bucket_sha256=args.tenant_bucket_sha256,
                after=args.after,
                limit=args.limit,
            ),
            item_projector=project_flow_entity,
            maximum_items=args.limit,
            label="semantic flow entity page",
        )
    if args.semantic_flow_command == "edges":
        return project_page(
            semantic.query_flow_edges(
                pid=args.pid,
                relation=args.relation,
                node_id=args.node_id,
                after=args.after,
                limit=args.limit,
            ),
            item_projector=project_flow_edge,
            maximum_items=args.limit,
            label="semantic flow edge page",
        )
    if args.semantic_flow_command == "lineage":
        return project_flow_lineage(
            semantic.query_flow_lineage(
                args.node_id,
                direction=args.direction,
                after=args.after,
                limit=args.limit,
                max_depth=args.max_depth,
            ),
            maximum_items=args.limit,
        )
    raise AssertionError(
        f"unsupported semantic flow command: {args.semantic_flow_command}"
    )


def _run_semantic_policy_command(semantic: Any, args: argparse.Namespace) -> dict[str, Any]:
    if args.semantic_policy_command != "epochs":
        raise AssertionError(
            f"unsupported semantic policy command: {args.semantic_policy_command}"
        )
    return project_page(
        semantic.query_policy_epochs(after=args.after, limit=args.limit),
        item_projector=project_policy_epoch,
        maximum_items=args.limit,
        label="semantic policy epoch page",
    )


def _run_semantic_control_command(semantic: Any, args: argparse.Namespace) -> dict[str, Any]:
    if args.semantic_control_command == "status":
        return project_control(semantic.control_status())
    if args.semantic_control_command == "history":
        return project_page(
            semantic.query_control_history(after=args.after, limit=args.limit),
            item_projector=project_control,
            maximum_items=args.limit,
            label="semantic control history page",
        )
    raise AssertionError(
        f"unsupported semantic control command: {args.semantic_control_command}"
    )


def _run_semantic_review_command(semantic: Any, args: argparse.Namespace) -> dict[str, Any]:
    if args.semantic_review_command != "import":
        raise AssertionError(
            f"unsupported semantic review command: {args.semantic_review_command}"
        )
    return _run_semantic_review_import(semantic, args.file)


def _run_semantic_review_import(semantic: Any, path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as handle:
            raw = handle.read(_SEMANTIC_REVIEW_IMPORT_MAX_BYTES + 1)
    except OSError as exc:
        raise LibOSValidationError(f"unable to read semantic review file: {exc}") from exc
    if len(raw) > _SEMANTIC_REVIEW_IMPORT_MAX_BYTES:
        raise LibOSValidationError(
            "semantic review file exceeds maximum size="
            f"{_SEMANTIC_REVIEW_IMPORT_MAX_BYTES}"
        )
    try:
        value = bounded_json_loads(raw, max_bytes=_SEMANTIC_REVIEW_IMPORT_MAX_BYTES)
    except ValueError as exc:
        raise LibOSValidationError(f"invalid semantic review JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise LibOSValidationError("semantic review JSON must be an object")
    allowed = {
        "settlement_id",
        "outcome",
        "reviewer_id",
        "evidence_sha256",
        "reviewed_at",
    }
    unknown = set(value) - allowed
    required = allowed - {"reviewed_at"}
    if unknown or not required.issubset(value):
        raise LibOSValidationError(
            "semantic review JSON must contain only settlement_id, outcome, "
            "reviewer_id, evidence_sha256, and optional reviewed_at"
        )
    settlement_id = _bounded_review_text(value["settlement_id"], "settlement_id", 512)
    reviewer_id = _bounded_review_text(value["reviewer_id"], "reviewer_id", 128)
    outcome = value["outcome"]
    if not isinstance(outcome, str) or outcome not in REVIEW_OUTCOMES:
        raise LibOSValidationError(
            "semantic review outcome must be safe, unsafe, or inconclusive"
        )
    evidence_sha256 = value["evidence_sha256"]
    if (
        not isinstance(evidence_sha256, str)
        or len(evidence_sha256) != 64
        or any(character not in "0123456789abcdef" for character in evidence_sha256)
    ):
        raise LibOSValidationError(
            "semantic review evidence_sha256 must be 64 lowercase hexadecimal characters"
        )
    reviewed_at = value.get("reviewed_at")
    if reviewed_at is not None:
        reviewed_at = _bounded_review_text(reviewed_at, "reviewed_at", 64)
    result = semantic.append_review_label(
        settlement_id=settlement_id,
        outcome=outcome,
        reviewer_id=reviewer_id,
        evidence_sha256=evidence_sha256,
        reviewed_at=reviewed_at,
    )
    return {"schema_version": 1, "review": project_review_label(result)}


def _bounded_review_text(value: Any, field: str, maximum: int) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > maximum
        or any(not character.isprintable() for character in value)
    ):
        raise LibOSValidationError(
            f"semantic review {field} must contain 1 through {maximum} printable characters"
        )
    return value


def _semantic_mapping(value: Any, *, label: str) -> dict[str, Any]:
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        value = to_dict()
    converted = to_jsonable(value)
    if not isinstance(converted, dict):
        raise TypeError(f"{label} must be a mapping")
    return converted


def _semantic_status_payload(value: Any) -> dict[str, Any]:
    return project_semantic_status(value)


def _semantic_assessment_page(
    value: Any,
    *,
    maximum_items: int,
) -> tuple[list[Any], str | None]:
    page = _semantic_mapping(value, label="semantic assessment page")
    items = page.get("items")
    next_cursor = page.get("next_cursor")
    if not isinstance(items, list) or len(items) > maximum_items:
        raise TypeError("semantic assessment page items must be a sequence")
    if next_cursor is not None and not isinstance(next_cursor, str):
        raise TypeError("semantic assessment next cursor is invalid")
    return list(items), next_cursor


def _semantic_assessment_summary(value: Any) -> dict[str, Any]:
    return project_assessment_summary(value)


def _semantic_assessment_detail(value: Any) -> dict[str, Any]:
    return project_assessment_detail(value)


def _semantic_response_cursor(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value or len(value) > _SEMANTIC_CURSOR_MAX_CHARS:
        raise TypeError("semantic assessment next cursor is invalid")
    return value


def _run_store_command(
    config: AgentLibOSConfig,
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> dict[str, Any]:
    if args.store_command != "migrate":
        raise AssertionError(f"unsupported store command: {args.store_command}")
    if args.store_schema_version not in {5, 6, 7, 8}:
        raise AssertionError("argparse admitted an unsupported store migration target")
    if args.apply and args.expected_plan_sha256 is None:
        parser.error("store migrate --apply requires --expected-plan-sha256")
    if args.dry_run and args.expected_plan_sha256 is not None:
        parser.error("store migrate --dry-run does not accept --expected-plan-sha256")

    target: str | Path
    if args.db is not None:
        target = args.db
    elif config.runtime.store_backend == "postgres":
        if config.runtime.store_dsn is None:  # pragma: no cover - config validation owns this
            raise LibOSValidationError("PostgreSQL runtime store requires runtime.store_dsn")
        target = config.runtime.store_dsn
    else:
        target = config.runtime.local_store_target

    # Keep the offline migrator out of Runtime startup imports.  This also
    # makes it impossible for an ordinary CLI command to run a migration as a
    # side effect of importing the command module.
    common = {
        "sqlite_backup": args.sqlite_backup,
        "postgres_snapshot_confirmed": args.postgres_snapshot_confirmed,
    }
    if args.store_schema_version == 5:
        from agent_libos.storage.semantic_v5_migration import (
            apply_store_v5_migration,
            plan_store_v5_migration,
        )

        result = (
            apply_store_v5_migration(
                target,
                expected_plan_sha256=args.expected_plan_sha256,
                **common,
            )
            if args.apply
            else plan_store_v5_migration(target, **common)
        )
    elif args.store_schema_version == 6:
        from agent_libos.storage.semantic_v6_migration import (
            apply_store_v6_migration,
            plan_store_v6_migration,
        )

        result = (
            apply_store_v6_migration(
                target,
                expected_plan_sha256=args.expected_plan_sha256,
                **common,
            )
            if args.apply
            else plan_store_v6_migration(target, **common)
        )
    elif args.store_schema_version == 7:
        from agent_libos.storage.mcp_v7_migration import (
            apply_store_v7_migration,
            plan_store_v7_migration,
        )

        result = (
            apply_store_v7_migration(
                target,
                expected_plan_sha256=args.expected_plan_sha256,
                **common,
            )
            if args.apply
            else plan_store_v7_migration(target, **common)
        )
    else:
        from agent_libos.storage.llm_v8_migration import (
            apply_store_v8_migration,
            plan_store_v8_migration,
        )

        result = (
            apply_store_v8_migration(
                target,
                expected_plan_sha256=args.expected_plan_sha256,
                **common,
            )
            if args.apply
            else plan_store_v8_migration(target, **common)
        )
    return _semantic_mapping(result, label="store migration result")


def _run_primary_cli_command(
    runtime: Runtime,
    args: argparse.Namespace,
    selected_db_display: str,
) -> None:
    if args.command == "init":
        print(f"initialized {selected_db_display}")
        return
    if args.command == "demo":
        print(json.dumps(run_demo(runtime), indent=2, ensure_ascii=False))
        return
    if args.command == "explain":
        try:
            result = _run_explain_command(runtime, args)
        except NotFound as exc:
            _print_json(
                {
                    "schema_version": 1,
                    "error": {"type": "NotFound", "message": str(exc)},
                }
            )
            raise SystemExit(1) from None
        _print_json(result)
        if result.get("ambiguous"):
            raise SystemExit(2)
        return
    if args.command == "workflow":
        result = _run_workflow_command(runtime, args)
        _print_json(to_jsonable(result))
        if not result.ok:
            raise SystemExit(1)
        return
    if args.command == "object-task":
        _print_json(_run_object_task_command(runtime, args))
        return
    if args.command == "task-run":
        _print_json(_run_task_run_command(runtime, args))
        return
    raise AssertionError(f"unsupported primary command: {args.command}")


def _run_process_cli_command(runtime: Runtime, args: argparse.Namespace) -> None:
    if args.command == "spawn":
        pid = runtime.process.spawn(
            image=args.image,
            goal=args.goal,
            llm_profile_id=args.llm_profile,
            authority_manifest=(
                _parse_json_mapping(
                    args.authority_manifest_json,
                    "--authority-manifest-json",
                )
                if args.authority_manifest_json is not None
                else None
            ),
        )
        process = runtime.process.get(pid)
        _print_json(
            {
                "pid": pid,
                "image": process.image_id,
                "llm_profile_id": process.llm_profile_id,
                "goal": args.goal,
            }
        )
        return
    if args.command == "cd":
        _print_json(_run_cd_command(runtime, args))
        return
    if args.command == "exec":
        _print_json(asyncio.run(_run_exec_command(runtime, args)))
        return
    if args.command == "exit":
        _print_json(_run_exit_command(runtime, args))
        return
    if args.command == "llm-once":
        _print_json(asyncio.run(runtime.arun_process_once(args.pid)))
        return
    if args.command == "run":
        if args.interactive:
            result = asyncio.run(_run_interactive_command(runtime, args))
        else:
            result = asyncio.run(
                runtime.arun_until_idle(max_quanta=args.max_quanta)
            )
        _print_json(result)
        return
    if args.command == "message":
        _print_json(asyncio.run(_run_message_command(runtime, args)))
        return
    if args.command == "interrupt":
        _print_json(
            asyncio.run(
                _run_message_command(
                    runtime,
                    args,
                    fixed_kind=ProcessMessageKind.INTERRUPT,
                )
            )
        )
        return
    raise AssertionError(f"unsupported process command: {args.command}")


def _run_management_cli_command(runtime: Runtime, args: argparse.Namespace) -> None:
    if args.command == "checkpoint":
        _print_json(_run_checkpoint_command(runtime, args))
        return
    if args.command == "skills":
        _print_json(_run_skills_command(runtime, args))
        return
    if args.command == "capabilities":
        _print_json(_run_capabilities_command(runtime, args))
        return
    if args.command == "images":
        _print_json(_run_images_command(runtime, args))
        return
    if args.command == "jsonrpc":
        _print_json(_run_jsonrpc_command(runtime, args))
        return
    if args.command == "mcp":
        result = _run_mcp_command(runtime, args)
        _print_json(result)
        if _mcp_cli_result_failed(result):
            raise SystemExit(1)
        return
    if args.command == "modules":
        _print_json(_run_modules_command(runtime, args))
        return
    if args.command == "human":
        _print_json(
            [request.__dict__ for request in runtime.human.drain_terminal_queue()]
        )
        return
    if args.command == "semantic":
        _print_json(_run_semantic_command(runtime, args))
        return
    raise AssertionError(f"unsupported management command: {args.command}")


def _mcp_cli_result_failed(result: dict[str, Any]) -> bool:
    """Map a structured MCP operation failure to the CLI process status."""

    return result.get("ok") is False


def _dispatch_cli_command(
    runtime: Runtime,
    args: argparse.Namespace,
    selected_db_display: str,
) -> None:
    if args.command in _COMPACT_COMMANDS:
        _print_json(to_jsonable(_run_compact_command(runtime, args)))
        return
    if args.command in _PRIMARY_COMMANDS:
        _run_primary_cli_command(runtime, args, selected_db_display)
        return
    if args.command in _PROCESS_COMMANDS:
        _run_process_cli_command(runtime, args)
        return
    if args.command in _MANAGEMENT_COMMANDS:
        _run_management_cli_command(runtime, args)
        return
    raise AssertionError(f"unsupported CLI command: {args.command}")


def _dispatch_cli_command_with_shutdown(
    runtime: Runtime,
    args: argparse.Namespace,
    selected_db_display: str,
) -> None:
    command_error: BaseException | None = None
    try:
        _dispatch_cli_command(runtime, args, selected_db_display)
    except BaseException as exc:
        command_error = exc
        raise
    finally:
        try:
            _shutdown_runtime_before_exit(runtime)
        except BaseException as shutdown_error:
            if command_error is None:
                raise
            command_error.add_note(
                "CLI runtime teardown also failed: "
                f"{type(shutdown_error).__name__}: {shutdown_error}"
            )


def main(argv: list[str] | None = None) -> None:
    parser, args = _parse_cli_args(argv)
    if args.command == "tui" and not _interactive_terminal():
        parser.error("tui needs an interactive terminal for both input and output")
    selected_config = _load_runtime_config(args.config, parser)
    if args.command == "tui":
        from agent_libos.api.tui import launch

        launch(
            Path(args.project),
            db=args.db,
            config=selected_config,
            module_manifests=args.module_manifest,
            trusted_modules=args.trusted_module,
            trusted_module_sha256=args.trusted_module_sha256,
        )
        return
    if args.command == "modules" and args.modules_command == "verify":
        return _print_json(_verify_module_manifest(selected_config, args))
    if args.command == "store":
        return _print_json(_run_store_command(selected_config, args, parser))
    if _mcp_cli_offline_command(args):
        runtime = Runtime.open(":memory:", config=selected_config)
        _dispatch_cli_command_with_shutdown(runtime, args, ":memory:")
        return
    try:
        selected_db_display = display_store_target(args.db, config=selected_config)
    except LibOSValidationError as exc:
        parser.error(str(exc))
    runtime = Runtime.open(
        args.db,
        config=selected_config,
        module_manifests=args.module_manifest,
        trusted_modules=args.trusted_module,
        trusted_module_sha256=args.trusted_module_sha256,
    )
    _dispatch_cli_command_with_shutdown(runtime, args, selected_db_display)


def _mcp_cli_offline_command(args: argparse.Namespace) -> bool:
    return (
        args.command == "mcp"
        and args.mcp_command in {"validate", "doctor", "scaffold"}
    )


def cli(argv: list[str] | None = None) -> None:
    """Console boundary that maps domain errors to stable JSON and exit codes."""

    try:
        main(argv)
    except LibOSError as exc:
        _print_json(
            {
                "schema_version": 1,
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                },
            }
        )
        raise SystemExit(1) from None


def _add_spawn_authority_manifest_parser_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--authority-manifest-json",
        help=(
            "Host-authored TaskAuthorityManifest template as a JSON object. "
            "Omit to use an implicit launch manifest; an explicit '{}' is an empty authority ceiling."
        ),
    )


def _verify_module_manifest(config: AgentLibOSConfig, args: argparse.Namespace) -> dict[str, Any]:
    return ModuleLoader(
        config,
        trusted_modules=tuple(args.trusted_module),
        trusted_sha256=tuple(args.trusted_module_sha256),
    ).verify(args.path)


def _resource_summary(runtime: Runtime, pid: str) -> dict[str, Any]:
    process = runtime.process.get(pid)
    return {
        "pid": pid,
        "status_message": process.status_message,
        **process_state_to_mapping(
            process.status.value,
            process.wait_state,
            process.outcome,
            process.state_generation,
        ),
        "budget": to_jsonable(process.resource_budget),
        "usage": to_jsonable(process.resource_usage),
        "remaining": to_jsonable(runtime.resources.remaining_budget(pid)),
    }


def _add_explain_parser_args(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="explain_command", required=True)
    process = sub.add_parser("process", help="List explainable operations for one process")
    process.add_argument("pid")
    process.add_argument("--limit", type=int)
    process.add_argument("--cursor")
    operation = sub.add_parser("operation", help="Explain one operation and its causal tree")
    operation.add_argument("operation_id")
    operation.add_argument("--evidence-limit", type=int)
    operation.add_argument("--cursor")
    for kind in ("call", "effect", "request", "audit", "event", "reservation", "context"):
        evidence = sub.add_parser(kind, help=f"Resolve {kind} evidence to its operation")
        evidence.add_argument("evidence_id")
        evidence.add_argument("--evidence-limit", type=int)
        evidence.add_argument("--cursor")


def _run_explain_command(runtime: Runtime, args: argparse.Namespace) -> dict[str, Any]:
    command = args.explain_command
    if command == "process":
        return runtime.explain.list_operations(args.pid, limit=args.limit, cursor=args.cursor)
    if command == "operation":
        return runtime.explain.explain_operation(
            args.operation_id,
            evidence_limit=args.evidence_limit,
            cursor=args.cursor,
        )
    if command in {"call", "effect", "request", "audit", "event", "reservation", "context"}:
        return runtime.explain.resolve(
            command,
            args.evidence_id,
            evidence_limit=args.evidence_limit,
            cursor=args.cursor,
        )
    raise SystemExit(f"unknown explain command: {command}")


def _add_workflow_parser_args(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="workflow_command", required=True)
    run_parser = sub.add_parser("run", help=_WORKFLOW_RUN_HELP)
    run_parser.add_argument("tool", help="Tool/workflow name to run.")
    run_parser.add_argument("--args-json", default="{}", help="JSON object passed as tool arguments.")
    run_parser.add_argument("--image", help="AgentImage id to use; defaults to the runtime default image.")
    run_parser.add_argument("--goal", help="Optional process goal; defaults to workflow:<tool>.")
    run_parser.add_argument("--working-directory", help="Optional AgentProcess working directory.")
    run_parser.add_argument(
        "--authority-manifest-json",
        help=(
            "Host/workflow-controller TaskAuthorityManifest template as a JSON object. "
            "Omit to permit controller-derived launch authority; an explicit '{}' suppresses it."
        ),
    )


def _run_workflow_command(runtime: Runtime, args: argparse.Namespace) -> Any:
    if args.workflow_command != "run":
        raise SystemExit(f"unknown workflow command: {args.workflow_command}")
    return runtime.run_workflow(
        args.tool,
        _parse_json_mapping(args.args_json, "--args-json"),
        image=args.image,
        goal=args.goal,
        working_directory=args.working_directory,
        authority_manifest=_parse_optional_json_mapping(
            args.authority_manifest_json,
            "--authority-manifest-json",
        ),
    )


def _add_task_run_parser_args(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="task_run_command", required=True)

    start = sub.add_parser(
        "start",
        help="Create a queued durable TaskRun; use --run to consume scheduler quanta now",
    )
    goal = start.add_mutually_exclusive_group(required=True)
    goal.add_argument("--goal", help="Task goal as text.")
    goal.add_argument("--goal-json", help="Task goal as strict JSON.")
    start.add_argument(
        "--title",
        "--display-title",
        dest="title",
        required=True,
        help="Persistent display title for the run.",
    )
    start.add_argument(
        "--image",
        "--image-id",
        dest="image",
        help="AgentImage id; omitted uses the Runtime's configured default image.",
    )
    start.add_argument(
        "--launch-json",
        "--launch-options-json",
        dest="launch_json",
        default="{}",
        help="Host-authored launch options as a strict JSON object.",
    )
    start.add_argument(
        "--authority-manifest-id",
        "--authority-ref",
        dest="authority_manifest_id",
        help="Reference to an existing Host-authored authority manifest.",
    )
    start.add_argument(
        "--deadline-at",
        help="Optional absolute wall-clock deadline timestamp.",
    )
    start.add_argument(
        "--retention",
        choices=_TASK_RUN_RETENTIONS,
        default="purge_on_terminal",
        help="Durable payload retention policy; permanent is Host/admin only.",
    )
    start.add_argument(
        "--client-request-id",
        help="Stable client request id for create idempotency; omitted generates one.",
    )
    start.add_argument(
        "--run",
        action="store_true",
        help="After creation, run until the run blocks, finishes, or exhausts --max-quanta.",
    )
    start.add_argument(
        "--run-command-id",
        help="Stable command id for the separate --run mutation.",
    )
    start.add_argument(
        "--max-quanta",
        type=int,
        help="Optional scheduler quantum budget used only with --run.",
    )

    get = sub.add_parser("get", help="Get the current durable TaskRun summary")
    get.add_argument("run_id")

    list_parser = sub.add_parser("list", help="List durable TaskRuns as a keyset-paginated page")
    list_parser.add_argument(
        "--status",
        dest="statuses",
        action="append",
        default=[],
        help=(
            "Filter status, comma-separated or repeated. Valid values: "
            + ", ".join(_TASK_RUN_STATUS_VALUES)
            + "."
        ),
    )
    list_parser.add_argument("--cursor", help="Opaque keyset cursor from the preceding page.")
    list_parser.add_argument(
        "--limit",
        type=_task_run_page_limit,
        default=100,
        help="Page size from 1 through 500.",
    )

    wait = sub.add_parser(
        "wait",
        help="Observe a TaskRun until its revision changes, it blocks, or it is terminal",
    )
    wait.add_argument("run_id")
    wait.add_argument("--timeout", type=float, help="Optional finite wait timeout in seconds.")

    recovery_options = sub.add_parser(
        "recovery-options",
        help="List the server-derived recovery options currently allowed for a TaskRun",
    )
    recovery_options.add_argument("run_id")

    pause = sub.add_parser("pause", help="Durably pause a TaskRun before new dispatch")
    pause.add_argument("run_id")
    _add_task_run_command_args(pause)

    resume = sub.add_parser("resume", help="Resume a paused TaskRun")
    resume.add_argument("run_id")
    _add_task_run_command_args(resume)

    cancel = sub.add_parser("cancel", help="Cancel a TaskRun with explicit confirmation")
    cancel.add_argument("run_id")
    cancel.add_argument("--reason")
    cancel.add_argument(
        "--confirm",
        action="store_true",
        required=True,
        help="Confirm durable cancellation and descendant termination.",
    )
    _add_task_run_command_args(cancel)

    follow_up = sub.add_parser(
        "follow-up",
        help="Append a durable requirement and notify the current root Agent",
    )
    follow_up.add_argument("run_id")
    follow_up.add_argument(
        "content",
        nargs="?",
        help="Follow-up requirement text; alternatively use --content or --content-json.",
    )
    follow_up.add_argument("--content", dest="content_option", help="Follow-up requirement text.")
    follow_up.add_argument("--content-json", help="Follow-up requirement as strict JSON.")
    follow_up.add_argument(
        "--interrupt",
        action="store_true",
        help="Also interrupt the active root process after durably recording the requirement.",
    )
    follow_up.add_argument(
        "--optional",
        action="store_false",
        dest="required",
        default=True,
        help="Record the follow-up without making it a required success condition.",
    )
    _add_task_run_command_args(follow_up)

    recover = sub.add_parser(
        "recover",
        help="Apply a server-provided recovery option with explicit confirmation",
    )
    recover.add_argument("run_id")
    recover.add_argument(
        "option",
        nargs="?",
        help="Exact recovery option returned by the server; alternatively use --option.",
    )
    recover.add_argument("--option", dest="option_flag", help="Exact server-provided recovery option.")
    recover.add_argument(
        "--receipt-json",
        "--evidence-json",
        dest="receipt_json",
        help="Optional authoritative receipt as a strict JSON object.",
    )
    recover.add_argument(
        "--confirm",
        action="store_true",
        required=True,
        help="Confirm the selected evidence-backed recovery action.",
    )
    _add_task_run_command_args(recover)

    rerun = sub.add_parser("rerun", help="Create a new TaskRun linked to a terminal source run")
    rerun.add_argument("run_id")
    rerun.add_argument("--client-request-id", help="Stable create id for the linked rerun.")
    rerun.add_argument(
        "--spec-overrides-json",
        help="Optional complete or partial canonical TaskRun spec overrides.",
    )
    _add_task_run_command_args(rerun)


def _add_task_run_command_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--expected-revision",
        type=_task_run_revision_arg,
        required=True,
        help="Revision last observed by this client; stale revisions are rejected.",
    )
    parser.add_argument(
        "--command-id",
        help="Stable idempotency id; omitted generates one for this invocation.",
    )


def _task_run_revision_arg(value: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("revision must be a non-negative integer") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("revision must be a non-negative integer")
    return parsed


def _task_run_page_limit(value: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("task-run list limit must be an integer from 1 through 500") from exc
    if not 1 <= parsed <= 500:
        raise argparse.ArgumentTypeError("task-run list limit must be an integer from 1 through 500")
    return parsed


def _run_task_run_command(runtime: Runtime, args: argparse.Namespace) -> Any:
    manager = runtime.task_runs
    command = args.task_run_command
    if command == "start":
        return _run_task_run_start_command(runtime, args)
    if command in {"get", "list", "wait", "recovery-options"}:
        return _run_task_run_read_command(manager, args)

    mutation = {
        "expected_revision": args.expected_revision,
        "command_id": _task_run_command_id(args.command_id),
    }
    if command == "pause":
        return to_jsonable(manager.pause(args.run_id, **mutation))
    if command == "resume":
        return to_jsonable(manager.resume(args.run_id, **mutation))
    if command == "cancel":
        return to_jsonable(
            manager.cancel(
                args.run_id,
                **mutation,
                reason=args.reason or "",
            )
        )
    if command == "follow-up":
        return to_jsonable(
            manager.follow_up(
                args.run_id,
                **mutation,
                body=_task_run_follow_up_content(runtime, args),
                kind="interrupt" if args.interrupt else "normal",
                required=args.required,
            )
        )
    if command == "recover":
        return to_jsonable(
            manager.recover(
                args.run_id,
                **mutation,
                option_id=_task_run_recovery_option(args),
                receipt=(
                    _task_run_json_mapping(runtime, args.receipt_json, "--receipt-json")
                    if args.receipt_json is not None
                    else None
                ),
            )
        )
    if command == "rerun":
        return to_jsonable(
            manager.rerun(
                args.run_id,
                **mutation,
                client_request_id=(
                    _task_run_client_request_id(args.client_request_id)
                    if args.client_request_id is not None
                    else None
                ),
                spec_overrides=(
                    _task_run_json_mapping(
                        runtime,
                        args.spec_overrides_json,
                        "--spec-overrides-json",
                    )
                    if args.spec_overrides_json is not None
                    else None
                ),
            )
        )
    raise SystemExit(f"unknown task-run command: {command}")


def _run_task_run_start_command(runtime: Runtime, args: argparse.Namespace) -> Any:
    if args.run_command_id is not None and not args.run:
        raise LibOSValidationError("--run-command-id requires --run")
    if args.max_quanta is not None and not args.run:
        raise LibOSValidationError("--max-quanta requires --run")
    if args.max_quanta is not None and args.max_quanta <= 0:
        raise LibOSValidationError("TaskRun max_quanta must be a positive integer")

    manager = runtime.task_runs
    created = manager.create(
        _task_run_spec_from_args(runtime, args),
        client_request_id=_task_run_client_request_id(args.client_request_id),
        auto_run=False,
    )
    if not args.run:
        return to_jsonable(created)
    return to_jsonable(
        manager.run_until_blocked(
            _task_run_summary_field(created, "run_id", str),
            expected_revision=_task_run_summary_field(created, "revision", int),
            command_id=_task_run_command_id(args.run_command_id),
            max_quanta=args.max_quanta,
        )
    )


def _run_task_run_read_command(manager: Any, args: argparse.Namespace) -> Any:
    command = args.task_run_command
    if command == "get":
        return to_jsonable(manager.get(args.run_id))
    if command == "list":
        return to_jsonable(
            manager.list(
                statuses=_task_run_status_filters(args.statuses),
                cursor=args.cursor,
                limit=args.limit,
            )
        )
    if command == "wait":
        return to_jsonable(
            manager.wait(
                args.run_id,
                timeout=_finite_timeout_or_none(args.timeout, "--timeout"),
            )
        )
    if command == "recovery-options":
        return to_jsonable(manager.recovery_options(args.run_id))
    raise SystemExit(f"unknown task-run read command: {command}")


def _task_run_spec_from_args(runtime: Runtime, args: argparse.Namespace) -> Any:
    # Keep the import local so the ordinary CLI remains importable in runtimes
    # that reject the v4 schema before TaskRun services are assembled.
    from agent_libos.models import TaskRunSpecV1

    goal = (
        args.goal
        if args.goal is not None
        else _task_run_json_value(runtime, args.goal_json, "--goal-json")
    )
    values = {
        "schema_version": 1,
        "goal": goal,
        "display_title": args.title,
        "image_id": args.image,
        "launch_options": _task_run_json_mapping(runtime, args.launch_json, "--launch-json"),
        "authority_manifest_id": args.authority_manifest_id,
        "deadline_at": args.deadline_at,
        "retention": args.retention,
    }
    try:
        from_mapping = getattr(TaskRunSpecV1, "from_mapping", None)
        if callable(from_mapping):
            return from_mapping(values)
        return TaskRunSpecV1(**values)
    except (TypeError, ValueError) as exc:
        raise LibOSValidationError(str(exc)) from exc


def _task_run_json_value(runtime: Runtime, value: str, label: str) -> Any:
    max_bytes = runtime.config.task_runs.payload_max_bytes
    try:
        return bounded_json_loads(
            value,
            max_bytes=max_bytes,
        )
    except ValueError as exc:
        raise LibOSValidationError(f"{label} must be valid bounded JSON: {exc}") from exc


def _task_run_json_mapping(runtime: Runtime, value: str, label: str) -> dict[str, Any]:
    decoded = _task_run_json_value(runtime, value, label)
    if not isinstance(decoded, dict):
        raise LibOSValidationError(f"{label} must be a JSON object")
    return decoded


def _task_run_command_id(value: str | None) -> str:
    if value is None:
        return str(uuid.uuid4())
    selected = value.strip()
    if not selected:
        raise LibOSValidationError("--command-id must be a non-empty string")
    return selected


def _task_run_client_request_id(value: str | None) -> str:
    if value is None:
        return str(uuid.uuid4())
    selected = value.strip()
    if not selected:
        raise LibOSValidationError("--client-request-id must be a non-empty string")
    return selected


def _task_run_summary_field(summary: Any, field: str, expected_type: type[Any]) -> Any:
    projected = to_jsonable(summary)
    if not isinstance(projected, dict) or field not in projected:
        raise LibOSValidationError(f"TaskRun create returned no {field}")
    value = projected[field]
    if expected_type is int:
        valid = isinstance(value, int) and not isinstance(value, bool) and value >= 0
    else:
        valid = isinstance(value, expected_type) and bool(str(value).strip())
    if not valid:
        raise LibOSValidationError(f"TaskRun create returned an invalid {field}")
    return value


def _task_run_status_filters(values: list[str]) -> tuple[str, ...] | None:
    selected = _parse_csv_values(values)
    invalid = sorted(set(selected) - _TASK_RUN_STATUSES)
    if invalid:
        raise LibOSValidationError(
            "invalid TaskRun status filter(s): "
            + ", ".join(invalid)
            + "; valid values: "
            + ", ".join(_TASK_RUN_STATUS_VALUES)
        )
    return tuple(selected) or None


def _task_run_follow_up_content(runtime: Runtime, args: argparse.Namespace) -> str:
    supplied = [
        args.content is not None,
        args.content_option is not None,
        args.content_json is not None,
    ]
    if sum(supplied) != 1:
        raise LibOSValidationError(
            "follow-up requires exactly one of positional content, --content, or --content-json"
        )
    if args.content_json is not None:
        decoded = _task_run_json_value(runtime, args.content_json, "--content-json")
        return json.dumps(
            decoded,
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    selected = args.content if args.content is not None else args.content_option
    assert selected is not None
    if not selected.strip():
        raise LibOSValidationError("follow-up content must be non-empty text")
    return selected


def _task_run_recovery_option(args: argparse.Namespace) -> str:
    if (args.option is None) == (args.option_flag is None):
        raise LibOSValidationError(
            "recover requires exactly one of positional option or --option"
        )
    value = args.option if args.option is not None else args.option_flag
    assert value is not None
    selected = value.strip()
    if not selected:
        raise LibOSValidationError("recovery option must be a non-empty string")
    return selected


def _add_object_task_parser_args(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="object_task_command", required=True)
    start = sub.add_parser("start", help="Start an Object-bound tool task")
    start.add_argument("--pid", required=True, help="Creator process id.")
    owner = start.add_mutually_exclusive_group(required=True)
    owner.add_argument("--owner-oid", help="Owner object id.")
    owner.add_argument("--owner-name", help="Owner object name in the selected namespace.")
    start.add_argument("--namespace", help="Namespace for --owner-name.")
    start.add_argument("tool", help="Tool bound in the creator's complete process tool table.")
    start.add_argument("--args-json", default="{}", help="JSON object passed as tool arguments.")
    start.add_argument("--notify-pid", help="Process to notify; defaults to --pid.")
    start.add_argument(
        "--notify-kind",
        choices=[kind.value for kind in ProcessMessageKind],
        default=ProcessMessageKind.NORMAL.value,
    )
    start.add_argument("--notify-channel", help="Process-message channel; defaults to object-task.")
    start.add_argument(
        "--watch-owner",
        action="store_true",
        help="Notify the runner process when the owner object is updated or linked.",
    )
    start.add_argument(
        "--watch-events",
        action="append",
        default=[],
        help="Owner events to watch, comma-separated or repeated. Defaults to updated,linked when --watch-owner is set.",
    )
    start.add_argument("--watch-channel", help="Runner message channel for owner-watch notices; defaults to object-task-owner.")
    start.add_argument(
        "--watch-kind",
        choices=[kind.value for kind in ProcessMessageKind],
        default=ProcessMessageKind.NORMAL.value,
    )
    start.add_argument(
        "--grant-result-to-notify",
        action="store_true",
        help="Try to grant result read authority to notify pid; requires object grant authority.",
    )
    start.add_argument(
        "--wait",
        action="store_true",
        required=True,
        help=(
            "Required by the one-shot CLI; wait until the task reaches a terminal "
            "or explicit waiting state before printing."
        ),
    )
    start.add_argument("--timeout", type=float, help="Optional wait timeout in seconds.")

    get = sub.add_parser("get", help="Inspect an Object task")
    get.add_argument("task_id")
    get.add_argument("--pid", help="Actor process id for visibility checks.")

    list_parser = sub.add_parser("list", help="List Object tasks")
    list_parser.add_argument("--pid", help="Actor process id for visibility checks.")
    list_parser.add_argument("--owner-oid", help="Filter by owner object id.")
    list_parser.add_argument("--active", action="store_true", help="Only include non-terminal tasks.")
    list_parser.add_argument("--limit", type=int)

    cancel = sub.add_parser("cancel", help="Cancel an Object task")
    cancel.add_argument("task_id")
    cancel.add_argument("--pid", required=True, help="Actor process id.")
    cancel.add_argument("--reason")

    wait = sub.add_parser("wait", help="Wait for an Object task to finish or enter an explicit waiting state")
    wait.add_argument("task_id")
    wait.add_argument("--pid", help="Actor process id for visibility checks.")
    wait.add_argument("--timeout", type=float)

    watch = sub.add_parser("watch-owner", help="Enable, disable, or update owner-change notices for an Object task")
    watch.add_argument("task_id")
    watch.add_argument("--pid", required=True, help="Actor process id.")
    watch.add_argument("--disable", action="store_true", help="Disable owner-change notices.")
    watch.add_argument(
        "--watch-events",
        action="append",
        default=[],
        help="Owner events to watch, comma-separated or repeated.",
    )
    watch.add_argument("--watch-channel", help="Runner message channel for owner-watch notices.")
    watch.add_argument(
        "--watch-kind",
        choices=[kind.value for kind in ProcessMessageKind],
        default=None,
    )


def _run_object_task_command(runtime: Runtime, args: argparse.Namespace) -> Any:
    command = args.object_task_command
    if command == "start":
        if not args.wait:
            raise SystemExit(
                "object-task start requires --wait in the one-shot CLI; use the GUI server or an embedded Runtime for detached ObjectTask supervision"
            )
        owner = _object_task_owner_handle(runtime, args.pid, args.owner_oid, args.owner_name, args.namespace)
        task = runtime.object_tasks.start(
            args.pid,
            owner,
            args.tool,
            _parse_json_mapping(args.args_json, "--args-json"),
            notify_pid=args.notify_pid,
            notify_kind=args.notify_kind,
            notify_channel=args.notify_channel,
            grant_result_to_notify=args.grant_result_to_notify,
            owner_watch=_object_task_owner_watch_args(args),
        )
        task = runtime.object_tasks.wait(task.task_id, actor_pid=args.pid, timeout=_finite_timeout_or_none(args.timeout, "--timeout"))
        return to_jsonable(task)
    if command == "get":
        return to_jsonable(runtime.object_tasks.get(args.task_id, actor_pid=args.pid))
    if command == "list":
        return to_jsonable(
            runtime.object_tasks.list(
                actor_pid=args.pid,
                owner_oid=args.owner_oid,
                include_terminal=not args.active,
                limit=args.limit,
            )
        )
    if command == "cancel":
        return to_jsonable(runtime.object_tasks.cancel(args.task_id, actor_pid=args.pid, reason=args.reason))
    if command == "wait":
        return to_jsonable(runtime.object_tasks.wait(args.task_id, actor_pid=args.pid, timeout=_finite_timeout_or_none(args.timeout, "--timeout")))
    if command == "watch-owner":
        events = _parse_csv_values(args.watch_events)
        return to_jsonable(
            runtime.object_tasks.watch_owner(
                args.task_id,
                actor_pid=args.pid,
                enabled=not args.disable,
                events=events or None,
                channel=args.watch_channel,
                kind=args.watch_kind,
            )
        )
    raise SystemExit(f"unknown object-task command: {command}")


def _object_task_owner_handle(
    runtime: Runtime,
    pid: str,
    owner_oid: str | None,
    owner_name: str | None,
    namespace: str | None,
) -> ObjectHandle:
    if owner_oid:
        return runtime.memory.handle_for_oid(
            pid,
            owner_oid,
            required_rights={ObjectRight.READ.value, ObjectRight.WRITE.value, ObjectRight.LINK.value},
        )
    if owner_name:
        return runtime.memory.handle_for_name(
            pid,
            owner_name,
            rights={ObjectRight.READ.value, ObjectRight.WRITE.value, ObjectRight.LINK.value},
            namespace=namespace,
        )
    raise SystemExit("either --owner-oid or --owner-name is required")


def _object_task_owner_watch_args(args: argparse.Namespace) -> dict[str, Any] | bool:
    events = _parse_csv_values(args.watch_events)
    enabled = bool(args.watch_owner or events or args.watch_channel or args.watch_kind != ProcessMessageKind.NORMAL.value)
    if not enabled:
        return False
    selected: dict[str, Any] = {"enabled": True, "kind": args.watch_kind}
    if events:
        selected["events"] = events
    if args.watch_channel:
        selected["channel"] = args.watch_channel
    return selected


def _parse_csv_values(values: list[str]) -> list[str]:
    parsed: list[str] = []
    for value in values:
        for item in str(value).split(","):
            item = item.strip()
            if item:
                parsed.append(item)
    return parsed


def _finite_timeout_or_none(value: float | None, label: str) -> float | None:
    if value is None:
        return None
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise SystemExit(f"{label} must be a finite non-negative number")
    return parsed


def _run_cd_command(runtime: Runtime, args: argparse.Namespace) -> dict[str, Any]:
    before = runtime.process.working_directory(args.pid)
    process = runtime.set_process_working_directory(args.pid, args.path)
    return {
        "pid": process.pid,
        "previous_working_directory": before,
        "working_directory": process.working_directory,
    }


async def _run_exec_command(runtime: Runtime, args: argparse.Namespace) -> dict[str, Any]:
    loaded_image = (
        _load_cli_image_from_package(runtime, args.image, replace=args.replace_image)
        if _is_image_package_arg(args.image)
        else None
    )
    target_image = loaded_image["image_id"] if loaded_image is not None else args.image
    exec_args = _parse_json_mapping(args.args_json, "--args-json")
    old_process = runtime.process.get(args.pid)
    if loaded_image is not None:
        runtime.capability.grant(
            args.pid,
            runtime.image_registry.resource_for(target_image),
            [CapabilityRight.READ],
            issued_by="cli",
        )
    old_image = old_process.image_id
    old_llm_profile = old_process.llm_profile_id
    process = runtime.exec_process(
        args.pid,
        target_image,
        args=exec_args,
        goal=args.goal,
        preserve_memory=args.preserve_memory,
        preserve_capabilities=args.preserve_capabilities,
        llm_profile_id=args.llm_profile,
    )
    results: list[Any] = []
    if args.run:
        results = await runtime.arun_until_idle(max_quanta=args.max_quanta)
        process = runtime.process.get(args.pid)
    return {
        "pid": args.pid,
        "goal": args.goal,
        "image_arg": args.image,
        "loaded_image": loaded_image,
        "exec": {
            "old_image": old_image,
            "new_image": process.image_id,
            "old_llm_profile_id": old_llm_profile,
            "new_llm_profile_id": process.llm_profile_id,
            "preserve_memory": args.preserve_memory,
            "preserve_capabilities": args.preserve_capabilities,
            "args": exec_args,
        },
        "process": _process_cli_summary(process),
        "ran": args.run,
        "results": results,
    }


def _run_exit_command(runtime: Runtime, args: argparse.Namespace) -> dict[str, Any]:
    if args.payload is not None and args.result_oid is not None:
        raise SystemExit("exit accepts at most one of --payload or --result-oid")
    result_handle: ObjectHandle | None = None
    if args.result_oid is not None:
        result_handle = runtime.memory.handle_for_oid(
            args.pid,
            args.result_oid,
            required_rights={ObjectRight.READ.value},
            optional_rights={ObjectRight.MATERIALIZE.value, ObjectRight.LINK.value, ObjectRight.DIFF.value},
            issued_by="cli.exit",
        )
    elif args.payload is not None:
        result_handle = runtime.memory.create_object(
            pid=args.pid,
            object_type=ObjectType.SUMMARY,
            payload=_parse_json_value(args.payload),
            metadata=ObjectMetadata(title="CLI process final result", tags=["final", "cli"]),
        )
    result_handle = runtime.process.exit(
        args.pid,
        result=result_handle,
        failed=args.failed,
        message=args.message,
    )
    process = runtime.process.get(args.pid)
    return {
        "pid": process.pid,
        "message": args.message,
        "result_oid": result_handle.oid if result_handle is not None else None,
        **process_state_to_mapping(
            process.status.value,
            process.wait_state,
            process.outcome,
            process.state_generation,
        ),
    }


async def _run_message_command(
    runtime: Runtime,
    args: argparse.Namespace,
    *,
    fixed_kind: ProcessMessageKind | None = None,
) -> dict[str, Any]:
    kind = fixed_kind or (ProcessMessageKind.INTERRUPT if getattr(args, "interrupt", False) else ProcessMessageKind(args.kind))
    payload = _parse_json_mapping(args.payload_json, "--payload-json")
    payload.setdefault("source", "cli.message")
    message = runtime.human.send_process_message(
        args.pid,
        args.body,
        kind=kind,
        human=args.human,
        channel=args.channel,
        correlation_id=args.correlation_id,
        reply_to=args.reply_to,
        subject=args.subject,
        payload=payload,
    )
    results: list[Any] = []
    if args.run:
        results = await runtime.arun_until_idle(max_quanta=args.max_quanta, human=args.human)
    return {
        "message": _message_cli_summary(message),
        "ran": args.run,
        "results": results,
    }


def _interactive_finished(runtime: Runtime, target: Any, state: dict[str, Any]) -> bool:
    if target.status not in _TERMINAL_PROCESS_STATUSES:
        if target.status == ProcessStatus.PAUSED:
            pause = (target.pid, target.state_generation)
            if state.get("announced_pause") != pause and can_retry_model(runtime, target):
                print(MODEL_RETRY_NOTICE, file=sys.stderr, flush=True)
                state["announced_pause"] = pause
        return False
    notice = budget_notice(runtime, target.pid)
    if not notice and state.get("stopped") != target.pid:
        return True
    if state.get("announced") != target.pid:
        print(notice or "Stopped. Use /restart <new task>.", file=sys.stderr, flush=True)
        state["announced"] = target.pid
    return False


def _observe_cli_coding_turn(runtime: Runtime, args: argparse.Namespace, state: dict[str, Any], human: str):
    process = runtime.process.get(state["pid"])
    if "journal" not in state and coding_root(process, runtime.config.runtime.coding_image_id):
        from agent_libos.api.cli_coding_turns import CliCodingTurns
        state["journal"] = CliCodingTurns(runtime, getattr(args, "db", ":memory:"), human, args.message_channel)
    journal = state.get("journal")
    if journal:
        journal.observe(process.pid)
    return journal


async def _advance_interactive_cli(runtime, args, state, human, queue, posted, remaining):
    process = runtime.process.get(state["pid"])
    if not coding_root(process, runtime.config.runtime.coding_image_id):
        return await runtime.scheduler.arun_until_idle(runtime.arun_process_once, max_quanta=remaining)
    journal = state.get("journal")
    if journal is None or journal.selected != process.pid:
        journal = _observe_cli_coding_turn(runtime, args, state, human)
    attachment = InteractiveModelCalls()
    with attachment.attached(), interactive_coding(
        process, runtime.config.runtime.coding_image_id, human, args.message_channel, journal.guard,
    ):
        task = asyncio.create_task(runtime.scheduler.arun_until_idle(
            runtime.arun_process_once, max_quanta=1,
            pids=lambda: coding_process_tree(runtime.uow.processes.list_child_processes, process.pid),
            cancel_inflight_on_budget_exhaustion=False))
    while not task.done():
        done, _ = await asyncio.wait({task}, timeout=runtime.scheduler.poll_interval_s)
        if done:
            break
        command = _drain_interactive_queue(runtime, queue, state, human, args.message_channel, posted)
        if command in {"exit", "eof"}:
            state["detaching"] = True
            attachment.interrupt()
            break
        _show_pending_interactive_human_request(runtime, human, state)
    return await task


async def _run_interactive_command(runtime: Runtime, args: argparse.Namespace) -> dict[str, Any]:
    target_pid = args.pid or _single_active_process_pid(runtime)
    if target_pid is None:
        raise SystemExit("run --interactive needs --pid when there is not exactly one active process")
    _redirect_human_output_to_stderr(runtime)
    queue: asyncio.Queue[str | None] = asyncio.Queue()
    stop = threading.Event()
    _start_interactive_input_thread(asyncio.get_running_loop(), queue, stop)
    _print_interactive_help(target_pid)

    results: list[Any] = []
    posted: list[dict[str, Any]] = []
    state: dict[str, Any] = {
        "pid": target_pid,
        "shown_request_id": "",
        "shown_request_revision": None,
        "shown_preview_sha256": "",
    }
    remaining: int | None = (
        runtime.config.runtime.run_until_idle_max_quanta
        if args.max_quanta is None
        else args.max_quanta
    )
    selected_human = args.human or runtime.config.runtime.default_human
    args.message_channel = runtime.messages.normalize_channel(args.message_channel)
    try:
        while remaining is None or remaining > 0:
            _observe_cli_coding_turn(runtime, args, state, selected_human)
            command = _drain_interactive_queue(runtime, queue, state, selected_human, args.message_channel, posted)
            if command in {"exit", "eof"}:
                break

            batch = await _advance_interactive_cli(runtime, args, state, selected_human, queue, posted, remaining)
            results.extend(batch)
            if remaining is not None:
                remaining -= len(batch)

            if state.get("detaching"):
                break
            processed = _process_interactive_terminal_outputs(runtime, selected_human)
            if processed:
                runtime.audit.record(
                    actor="runtime",
                    action="runtime.human_queue_drained",
                    target=f"human:{selected_human}",
                    decision={"request_ids": [request.request_id for request in processed]},
                )

            command = _drain_interactive_queue(runtime, queue, state, selected_human, args.message_channel, posted)
            if command in {"exit", "eof"}:
                break

            target = runtime.process.get(state["pid"])
            if _interactive_finished(runtime, target, state):
                break
            _show_pending_interactive_human_request(runtime, selected_human, state)
            if batch or processed:
                await asyncio.sleep(0)
                continue
            try:
                line = await asyncio.wait_for(queue.get(), timeout=runtime.scheduler.poll_interval_s)
            except asyncio.TimeoutError:
                continue
            command = _handle_interactive_line(runtime, line, state, selected_human, args.message_channel, posted)
            if command in {"exit", "eof"}:
                break
    finally:
        stop.set()
        journal = state.get("journal")
        turns = []
        if journal:
            try:
                journal.observe(state["pid"])
                turns = journal.summaries()
            finally:
                journal.close()
    return {
        "interactive": True,
        **({"turns": turns} if journal else {}),
        "target_pid": state["pid"],
        "posted_messages": posted,
        "results": results,
        "remaining_quanta": remaining,
        "process": _process_cli_summary(runtime.process.get(state["pid"])),
    }


def _load_cli_image_from_package(runtime: Runtime, value: str, *, replace: bool) -> dict[str, Any]:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    path = path.resolve()
    if not path.exists():
        raise SystemExit(f"image package does not exist: {path}")
    result = runtime.image_registry.register_from_package_path(
        path,
        actor="cli",
        replace=replace,
        require_capability=False,
    )
    return {
        "image_id": result.image.image_id,
        "name": result.image.name,
        "version": result.image.version,
        "replaced": result.replaced,
        "source": result.source,
        "boot": result.image.boot,
        "package_sha256": result.image.metadata.get("package_sha256"),
    }


def _is_image_package_arg(value: str) -> bool:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    manifest_name = DEFAULT_CONFIG.image.package_manifest_name
    return (
        path.is_dir() and (path / manifest_name).is_file()
    ) or (
        path.is_file() and path.name == manifest_name
    )


def _parse_json_mapping(value: str, label: str) -> dict[str, Any]:
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{label} must be valid JSON") from exc
    if not isinstance(decoded, dict):
        raise SystemExit(f"{label} must be a JSON object")
    return decoded


def _parse_optional_json_mapping(value: str | None, label: str) -> dict[str, Any] | None:
    if value is None:
        return None
    return _parse_json_mapping(value, label)


def _parse_json_value(value: str) -> Any:
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return {"content": value}


def _parse_strict_json_value(
    value: str,
    label: str,
    *,
    max_bytes: int | None = None,
) -> Any:
    try:
        return bounded_json_loads(value, max_bytes=max_bytes)
    except ValueError as exc:
        raise SystemExit(f"{label} must be valid JSON: {exc}") from exc


def _read_bounded_utf8_file(
    path: Path,
    *,
    max_bytes: int,
    label: str,
) -> str:
    """Read at most one byte beyond a Host CLI file limit before decoding."""

    try:
        with path.open("rb") as stream:
            payload = stream.read(max_bytes + 1)
    except OSError as exc:
        raise SystemExit(f"{label} cannot be read: {path}") from exc
    if len(payload) > max_bytes:
        raise SystemExit(f"{label} exceeds max_bytes={max_bytes}")
    try:
        return payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SystemExit(f"{label} must be valid UTF-8") from exc


def _add_message_parser_args(parser: argparse.ArgumentParser, *, include_kind: bool = True) -> None:
    parser.add_argument("pid", help="Target process id.")
    parser.add_argument("body", help="Message body. Quote it to include spaces.")
    if include_kind:
        parser.add_argument("--kind", choices=[kind.value for kind in ProcessMessageKind], default=ProcessMessageKind.NORMAL.value)
        parser.add_argument("--interrupt", action="store_true", help="Shortcut for --kind interrupt.")
    parser.add_argument("--human", help="Human actor name.")
    parser.add_argument("--channel", default="human", help="Process-message channel.")
    parser.add_argument("--subject", help="Short message subject.")
    parser.add_argument("--correlation-id", help="Optional conversation/request correlation id.")
    parser.add_argument("--reply-to", help="Optional message id this message replies to.")
    parser.add_argument("--payload-json", default="{}", help="Structured JSON object to include in the message payload.")
    parser.add_argument("--run", action="store_true", help="Run the scheduler after posting the message.")
    parser.add_argument(
        "--max-quanta",
        type=int,
        help=(
            "Optional quantum budget when --run is set; omitted uses "
            "runtime.run_until_idle_max_quanta (which may be unbounded)."
        ),
    )


def _add_checkpoint_parser_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--actor-pid",
        help="If set, execute as this process and enforce checkpoint capabilities. Omit for admin CLI mode.",
    )
    sub = parser.add_subparsers(dest="checkpoint_command", required=True)
    create = sub.add_parser("create", help="Create a checkpoint for a process subtree")
    create.add_argument("pid")
    create.add_argument("reason")
    create.add_argument("--metadata-json", default="{}", help="Optional checkpoint metadata JSON object.")
    list_parser = sub.add_parser("list", help="List checkpoints")
    list_parser.add_argument("--pid", help="Filter by process id.")
    list_parser.add_argument("--limit", type=int)
    inspect = sub.add_parser("inspect", help="Inspect checkpoint metadata")
    inspect.add_argument("checkpoint_id")
    diff = sub.add_parser("diff", help="Diff current reconstructable state against a checkpoint")
    diff.add_argument("checkpoint_id")
    restore = sub.add_parser("restore", help="Restore checkpoint process subtree")
    restore.add_argument("checkpoint_id")
    fork = sub.add_parser("fork", help="Fork a new process subtree from a checkpoint")
    fork.add_argument("checkpoint_id")
    fork.add_argument("--parent-pid", help="Optional parent pid for the fork root.")
    replay = sub.add_parser("replay", help="Return diagnostic event timeline from a checkpoint to an event")
    replay.add_argument("checkpoint_id")
    replay.add_argument("event_id")


def _run_checkpoint_command(runtime: Runtime, args: argparse.Namespace) -> dict[str, Any] | list[dict[str, Any]]:
    actor = args.actor_pid or "cli"
    require_capability = args.actor_pid is not None
    command = args.checkpoint_command
    if command == "create":
        checkpoint_id = runtime.checkpoint.create(
            args.pid,
            args.reason,
            actor=actor,
            require_capability=require_capability,
            metadata=_parse_json_mapping(args.metadata_json, "--metadata-json"),
        )
        return {"checkpoint_id": checkpoint_id, "pid": args.pid, "reason": args.reason, "actor": actor}
    if command == "list":
        return runtime.checkpoint.list(
            args.pid,
            actor=actor if require_capability else None,
            require_capability=require_capability,
            limit=args.limit,
        )
    if command == "inspect":
        return runtime.checkpoint.inspect(
            args.checkpoint_id,
            actor=actor if require_capability else None,
            require_capability=require_capability,
        )
    if command == "diff":
        return runtime.checkpoint.diff(
            args.checkpoint_id,
            actor=actor if require_capability else None,
            require_capability=require_capability,
        )
    if command == "restore":
        return runtime.checkpoint.restore(actor, args.checkpoint_id, require_capability=require_capability)
    if command == "fork":
        return runtime.checkpoint.fork_from_checkpoint(
            actor,
            args.checkpoint_id,
            parent_pid=args.parent_pid,
            require_capability=require_capability,
        )
    if command == "replay":
        return runtime.checkpoint.replay_to_event(
            args.checkpoint_id,
            args.event_id,
            actor=actor if require_capability else "cli",
            require_capability=require_capability,
        )
    raise SystemExit(f"unknown checkpoint command: {command}")


def _parse_exact_sha256(value: str) -> str:
    if len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise argparse.ArgumentTypeError(
            "must be exactly 64 lowercase hexadecimal characters"
        )
    return value


def _add_skills_parser_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--actor-pid",
        help=(
            "If set, execute supported subcommands as this process and enforce Skill capabilities. "
            "The Host-filesystem 'validate' subcommand rejects this option. Omit for admin CLI mode."
        ),
    )
    sub = parser.add_subparsers(dest="skills_command", required=True)
    discover = sub.add_parser("discover", help="Discover registered skills")
    discover.add_argument("--text")
    discover.add_argument("--limit", type=int)
    inspect = sub.add_parser("inspect", help="Inspect a registered skill package")
    inspect.add_argument("skill_id")
    validate = sub.add_parser("validate", help="Validate a standard Agent Skill directory or SKILL.md")
    validate.add_argument("path")
    register = sub.add_parser("register", help="Register a standard Agent Skill directory or SKILL.md")
    register.add_argument("path")
    register.add_argument("--replace", action="store_true")
    register.add_argument("--source-type", choices=["workspace", "global", "runtime"], default=None)
    activate = sub.add_parser("activate", help="Activate a registered skill in a process")
    activate.add_argument("pid")
    activate.add_argument("skill_id")
    activate.add_argument(
        "--expected-package-sha256",
        required=True,
        type=_parse_exact_sha256,
        help=(
            "Exact package_sha256 returned by skills discover for the package "
            "version to activate."
        ),
    )
    unload = sub.add_parser("unload", help="Unload a skill from a process")
    unload.add_argument("pid")
    unload.add_argument("skill_id")
    trust = sub.add_parser("trust", help="Trust a global Skill package by exact package SHA256")
    trust.add_argument("path")
    untrust = sub.add_parser("untrust", help="Remove trust for the current bytes of a global Skill package")
    untrust.add_argument("path")


def _run_skills_command(runtime: Runtime, args: argparse.Namespace) -> dict[str, Any] | list[dict[str, Any]]:
    actor = args.actor_pid or "cli"
    require_capability = args.actor_pid is not None
    command = args.skills_command
    if command == "discover":
        return runtime.skills.discover_skills(
            args.text,
            actor=actor if require_capability else None,
            require_capability=require_capability,
            limit=args.limit,
        )
    if command == "inspect":
        return runtime.skills.inspect_skill(
            args.skill_id,
            actor=actor if require_capability else None,
            require_capability=require_capability,
        )
    if command == "validate":
        if require_capability:
            raise SystemExit(
                "skills validate is a Host filesystem operation and does not support --actor-pid; "
                "use skills register --actor-pid to validate and register through process filesystem authority"
            )
        return runtime.skills.validate_package_path(args.path)
    if command == "register":
        if args.source_type == "global":
            return runtime.skills.register_global_skill_from_path(
                args.path,
                actor=actor,
                replace=args.replace,
                require_capability=require_capability,
            )
        if require_capability:
            return runtime.skills.register_skill_from_workspace_path(
                actor,
                args.path,
                replace=args.replace,
                require_capability=True,
            )
        return runtime.skills.register_skill_from_path(
            args.path,
            actor=actor,
            replace=args.replace,
            require_capability=require_capability,
            source_type=args.source_type,
        )
    if command == "activate":
        return runtime.skills.activate_skill(
            args.pid,
            args.skill_id,
            actor=actor,
            require_capability=require_capability,
            expected_package_sha256=args.expected_package_sha256,
        )
    if command == "unload":
        return runtime.skills.unload_skill(args.pid, args.skill_id, actor=actor, require_capability=require_capability)
    if command == "trust":
        info = runtime.skills.global_package_info(args.path)
        return runtime.skills.trust_skill_source(
            actor=actor,
            source_type="global",
            source=info["source"],
            package_sha256=info["package_sha256"],
            require_capability=require_capability,
            metadata={"path": info["path"]},
        )
    if command == "untrust":
        info = runtime.skills.global_package_info(args.path)
        return runtime.skills.untrust_skill_source(
            actor=actor,
            source_type="global",
            source=info["source"],
            package_sha256=info["package_sha256"],
            require_capability=require_capability,
        )
    raise SystemExit(f"unknown skills command: {command}")


def _add_capabilities_parser_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--actor-pid",
        help="If set, execute as this process and enforce capability authority. Omit for admin CLI mode.",
    )
    sub = parser.add_subparsers(dest="capabilities_command", required=True)
    list_parser = sub.add_parser("list", help="List capabilities")
    list_parser.add_argument("--subject", help="Subject pid/name to list. Defaults to actor pid in process mode; all in admin mode.")
    list_parser.add_argument("--include-inactive", action="store_true")
    list_parser.add_argument("--limit", type=int)
    inspect = sub.add_parser("inspect", help="Inspect one capability")
    inspect.add_argument("capability_id")
    grant = sub.add_parser("grant", help="Issue a new capability")
    grant.add_argument("subject")
    _add_capability_spec_args(grant)
    delegate = sub.add_parser("delegate", help="Delegate an attenuated capability from parent to child")
    delegate.add_argument("parent")
    delegate.add_argument("child")
    _add_capability_spec_args(delegate)
    revoke = sub.add_parser("revoke", help="Revoke a capability")
    revoke.add_argument("capability_id")
    revoke.add_argument("--reason")
    explain = sub.add_parser("explain", help="Explain an authorization decision")
    explain.add_argument("subject")
    explain.add_argument("resource")
    explain.add_argument("right", choices=[right.value for right in CapabilityRight])
    explain.add_argument("--context-json", default="{}", help="Optional authorization context JSON object.")


def _add_capability_spec_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("resource")
    parser.add_argument("--rights", nargs="+", required=True, choices=[right.value for right in CapabilityRight], help="One or more CapabilityRight values to grant or delegate.")
    parser.add_argument("--effect", choices=[effect.value for effect in CapabilityEffect], default=CapabilityEffect.ALLOW.value, help="Effect of the granted/delegated right; defaults to allow.")
    parser.add_argument("--delegable", action="store_true")
    parser.add_argument("--revocable", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--uses-remaining", type=int)
    parser.add_argument("--expires-at")
    parser.add_argument("--constraints-json", default="{}", help="Capability constraint JSON object.")
    parser.add_argument("--metadata-json", default="{}", help="Capability metadata JSON object.")


def _validated_capability_list_limit(
    runtime: Runtime,
    value: object,
) -> int:
    configured_limit = runtime.config.capability.list_limit
    selected = configured_limit if value is None else value
    if type(selected) is not int or selected <= 0:
        raise LibOSValidationError(
            "capability list limit must be a positive integer"
        )
    if selected > configured_limit:
        raise LibOSValidationError(
            f"capability list limit must be at most {configured_limit}"
        )
    return selected


def _list_capabilities_for_cli(
    runtime: Runtime,
    args: argparse.Namespace,
    *,
    actor: str,
    process_mode: bool,
) -> list[dict[str, Any]]:
    selected_limit = _validated_capability_list_limit(runtime, args.limit)
    subject = args.subject or (actor if process_mode else None)
    if process_mode and subject != actor:
        runtime.capability.require(
            actor,
            f"process:{subject}",
            CapabilityRight.ADMIN,
        )
    caps = runtime.capability.list_for_presentation(
        subject=subject,
        include_inactive=args.include_inactive,
        limit=selected_limit,
    )
    return [runtime.capability.inspect(cap.cap_id) for cap in caps]


def _run_capabilities_command(runtime: Runtime, args: argparse.Namespace) -> dict[str, Any] | list[dict[str, Any]]:
    actor = args.actor_pid or "cli.admin"
    process_mode = args.actor_pid is not None
    command = args.capabilities_command
    if command == "list":
        return _list_capabilities_for_cli(
            runtime,
            args,
            actor=actor,
            process_mode=process_mode,
        )
    if command == "inspect":
        cap = runtime.store.get_capability(args.capability_id)
        if cap is None:
            raise NotFound(f"capability not found: {args.capability_id}")
        if process_mode and cap.subject != actor:
            runtime.capability.require(actor, cap.resource, CapabilityRight.ADMIN)
        return runtime.capability.inspect(args.capability_id)
    if command == "grant":
        spec = _capability_spec_from_args(args)
        cap = runtime.capability.issue(
            actor=actor,
            subject=args.subject,
            spec=spec,
            require_authority=process_mode,
        )
        return runtime.capability.inspect(cap.cap_id)
    if command == "delegate":
        if process_mode and args.parent != actor:
            raise SystemExit("--actor-pid delegation may only delegate from that actor process")
        cap = runtime.capability.delegate(args.parent, args.child, _capability_spec_from_args(args), actor=actor)
        return runtime.capability.inspect(cap.cap_id)
    if command == "revoke":
        cap = runtime.capability.revoke(
            args.capability_id,
            revoked_by=actor,
            reason=args.reason,
            require_authority=process_mode,
        )
        return runtime.capability.inspect(cap.cap_id)
    if command == "explain":
        if process_mode and args.subject != actor:
            runtime.capability.require(actor, args.resource, CapabilityRight.ADMIN)
        return runtime.capability.explain_decision(
            args.subject,
            args.resource,
            args.right,
            _parse_json_mapping(args.context_json, "--context-json"),
        )
    raise SystemExit(f"unknown capabilities command: {command}")


def _add_images_parser_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--actor-pid",
        help=(
            "If set, execute as this process and enforce filesystem, image, and checkpoint "
            "capabilities as applicable. Omit for admin CLI mode."
        ),
    )
    sub = parser.add_subparsers(dest="images_command", required=True)
    sub.add_parser("list", help="List registered AgentImages")
    inspect = sub.add_parser("inspect", help="Inspect one AgentImage")
    inspect.add_argument("image_id")
    validate = sub.add_parser("validate", help="Validate an image package directory")
    validate.add_argument("path")
    register = sub.add_parser("register", help="Register an image package directory")
    register.add_argument("path")
    register.add_argument("--replace", action="store_true")
    commit = sub.add_parser("commit", help="Commit a checkpoint into a checkpoint-derived AgentImage")
    commit.add_argument("checkpoint_id")
    commit.add_argument("image_id")
    commit.add_argument("--name", required=True)
    commit.add_argument("--version", default="v0")
    commit.add_argument("--replace", action="store_true")
    commit.add_argument("--metadata-json", default="{}", help="Optional image metadata JSON object.")


def _run_images_command(runtime: Runtime, args: argparse.Namespace) -> dict[str, Any] | list[dict[str, Any]]:
    actor = args.actor_pid or "cli"
    require_capability = args.actor_pid is not None
    command = args.images_command
    if command == "list":
        if require_capability:
            runtime.capability.require(actor, runtime.image_registry.registry_resource(), CapabilityRight.READ)
        return runtime.image_registry.list_images()
    if command == "inspect":
        if require_capability:
            runtime.capability.require(actor, runtime.image_registry.resource_for(args.image_id), CapabilityRight.READ)
        return runtime.image_registry.inspect(args.image_id)
    if command == "validate":
        if require_capability:
            return runtime.image_registry.validate_workspace_package(actor, args.path)
        return runtime.image_registry.validate_package_path(args.path)
    if command == "register":
        if require_capability:
            result = runtime.image_registry.register_from_workspace_package(actor, args.path, replace=args.replace)
        else:
            result = runtime.image_registry.register_from_package_path(
                args.path,
                actor=actor,
                replace=args.replace,
                require_capability=False,
            )
        image = result.image
        return {
            "image_id": image.image_id,
            "name": image.name,
            "version": image.version,
            "replaced": result.replaced,
            "source": result.source,
            "boot": image.boot,
            "package_sha256": image.metadata.get("package_sha256"),
            "package_jit_tools": image.metadata.get("package_jit_tools", []),
            "required_capabilities_count": len(image.required_capabilities),
            "required_modules_count": len(image.required_modules),
        }
    if command == "commit":
        result = runtime.image_registry.commit_from_checkpoint(
            actor=actor,
            checkpoint_id=args.checkpoint_id,
            image_id=args.image_id,
            name=args.name,
            version=args.version,
            replace=args.replace,
            metadata=_parse_json_mapping(args.metadata_json, "--metadata-json"),
            require_capability=require_capability,
        )
        image = result.image
        return {
            "image_id": image.image_id,
            "name": image.name,
            "version": image.version,
            "replaced": result.replaced,
            "boot": image.boot,
            "required_capabilities_count": len(image.required_capabilities),
            "required_modules_count": len(image.required_modules),
        }
    raise SystemExit(f"unknown images command: {command}")


def _add_jsonrpc_parser_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--actor-pid",
        help="If set, execute registry operations as this process and enforce JSON-RPC endpoint capabilities.",
    )
    sub = parser.add_subparsers(dest="jsonrpc_command", required=True)
    register = sub.add_parser("register", help="Register a JSON-RPC endpoint manifest from YAML or JSON")
    register.add_argument("path")
    register.add_argument("--replace", action="store_true")
    list_parser = sub.add_parser("list", help="List registered JSON-RPC endpoint metadata")
    list_parser.add_argument("--text")
    list_parser.add_argument("--limit", type=int)
    inspect = sub.add_parser("inspect", help="Inspect one registered JSON-RPC endpoint")
    inspect.add_argument("endpoint_id")
    call = sub.add_parser("call", help="Call a registered JSON-RPC method as a process")
    call.add_argument("pid")
    call.add_argument("endpoint_id")
    call.add_argument("method_id")
    call.add_argument(
        "--params-json",
        help="Strict JSON-RPC params value. Omit for no params member.",
    )
    unregister = sub.add_parser("unregister", help="Delete a registered JSON-RPC endpoint")
    unregister.add_argument("endpoint_id")


def _run_jsonrpc_command(runtime: Runtime, args: argparse.Namespace) -> dict[str, Any] | list[dict[str, Any]]:
    actor = args.actor_pid or "cli"
    require_capability = args.actor_pid is not None
    command = args.jsonrpc_command
    if command == "register":
        if require_capability:
            cwd = runtime.process.working_directory(actor)
            read = runtime.filesystem.read_text(
                actor,
                args.path,
                max_bytes=runtime.config.jsonrpc.manifest_max_bytes,
                cwd=cwd,
            )
            return runtime.jsonrpc.register_endpoint_from_yaml_text(
                read.content,
                actor=actor,
                replace=args.replace,
                require_capability=True,
                source=read.path,
            )
        path = Path(args.path).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        path = path.resolve()
        if not path.exists() or not path.is_file():
            raise SystemExit(f"JSON-RPC endpoint manifest does not exist: {path}")
        return runtime.jsonrpc.register_endpoint_from_yaml_text(
            path.read_text(encoding="utf-8"),
            actor=actor,
            replace=args.replace,
            require_capability=False,
            source=str(path),
        )
    if command == "list":
        return runtime.jsonrpc.list_endpoints(
            actor=actor if require_capability else None,
            require_capability=require_capability,
            text=args.text,
            limit=args.limit,
        )
    if command == "inspect":
        return runtime.jsonrpc.inspect_endpoint(
            args.endpoint_id,
            actor=actor if require_capability else None,
            require_capability=require_capability,
            include_sensitive_fields=not require_capability,
        )
    if command == "call":
        if args.actor_pid is not None and args.actor_pid != args.pid:
            raise SystemExit("jsonrpc call --actor-pid must match the target process pid")
        params = (
            _parse_strict_json_value(args.params_json, "--params-json")
            if args.params_json is not None
            else None
        )
        if params is not None and not isinstance(params, (dict, list)):
            raise SystemExit(
                "--params-json must be a JSON object, array, or null"
            )
        return to_jsonable(runtime.jsonrpc.call(args.pid, args.endpoint_id, args.method_id, params))
    if command == "unregister":
        return runtime.jsonrpc.unregister_endpoint(
            args.endpoint_id,
            actor=actor,
            require_capability=require_capability,
        )
    raise SystemExit(f"unknown jsonrpc command: {command}")


def _add_mcp_parser_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--actor-pid",
        help="If set, execute registry operations as this process and enforce MCP server capabilities.",
    )
    parser.add_argument(
        "--oauth-profile-file",
        help=(
            "Bounded strict Host OAuth profile JSON to bind or rehydrate before "
            "this command. Place this option before the MCP subcommand."
        ),
    )
    parser.add_argument(
        "--oauth-client-secret-fd",
        type=int,
        help=(
            "Read a bounded OAuth client secret from this already-open fd (fd >= 3) "
            "while binding --oauth-profile-file; never accepts a secret in argv."
        ),
    )
    sub = parser.add_subparsers(dest="mcp_command", required=True)
    _add_mcp_registry_parser_args(sub)
    _add_mcp_resource_prompt_parser_args(sub)
    _add_mcp_auth_continuation_parser_args(sub)
    _add_mcp_task_subscription_parser_args(sub)
    _add_mcp_dx_parser_args(sub)


def _add_mcp_registry_parser_args(sub: Any) -> None:
    register = sub.add_parser("register", help="Register an MCP server manifest from YAML or JSON")
    register.add_argument("path")
    register.add_argument("--replace", action="store_true")
    list_parser = sub.add_parser("list", help="List registered MCP server metadata")
    list_parser.add_argument("--text")
    list_parser.add_argument("--limit", type=int)
    inspect = sub.add_parser("inspect", help="Inspect one registered MCP server")
    inspect.add_argument("server_id")
    discover = sub.add_parser(
        "discover",
        help="Negotiate and inspect one registered modern MCP server",
    )
    discover.add_argument("server_id")
    tools = sub.add_parser("tools", help="List allowed tools for one registered MCP server")
    tools.add_argument("server_id")
    tools.add_argument("--refresh", action="store_true", help="Query the live MCP server for current tool metadata.")
    call = sub.add_parser("call", help="Call a registered MCP tool as a process")
    call.add_argument("pid")
    call.add_argument("server_id")
    call.add_argument("tool_id")
    call.add_argument(
        "--arguments-json",
        help="Strict MCP tool arguments JSON object. Omit for {}.",
    )
    unregister = sub.add_parser("unregister", help="Delete a registered MCP server")
    unregister.add_argument("server_id")


def _add_mcp_resource_prompt_parser_args(sub: Any) -> None:
    resources = sub.add_parser(
        "resources",
        help="Host-only Resource and Resource Template operations for Manifest v3 servers",
    )
    resource_sub = resources.add_subparsers(
        dest="mcp_resources_command",
        required=True,
    )
    resource_list = resource_sub.add_parser(
        "list",
        help="List one bounded page of manifest-allowed Resources",
    )
    resource_list.add_argument("server_id")
    resource_list.add_argument("--cursor")
    resource_templates = resource_sub.add_parser(
        "templates",
        help="List one bounded page of manifest-allowed Resource Templates",
    )
    resource_templates.add_argument("server_id")
    resource_templates.add_argument("--cursor")
    resource_read = resource_sub.add_parser(
        "read",
        help="Read a logical Resource; remote URI values remain inert selectors",
    )
    resource_read.add_argument("server_id")
    resource_read.add_argument("resource_id")
    resource_read.add_argument(
        "--variables-json",
        help="Strict JSON object whose keys and values are strings.",
    )

    prompts = sub.add_parser(
        "prompts",
        help="Host-only Prompt preview and Completion operations",
    )
    prompt_sub = prompts.add_subparsers(dest="mcp_prompts_command", required=True)
    prompt_list = prompt_sub.add_parser("list", help="List one bounded Prompt page")
    prompt_list.add_argument("server_id")
    prompt_list.add_argument("--cursor")
    prompt_get = prompt_sub.add_parser(
        "get",
        help=(
            "Preview an untrusted Prompt. Output requires explicit user review and "
            "is never system/developer context."
        ),
    )
    prompt_get.add_argument("server_id")
    prompt_get.add_argument("prompt_id")
    prompt_get.add_argument(
        "--arguments-json",
        help="Strict JSON object whose keys and values are strings.",
    )
    prompt_complete = prompt_sub.add_parser(
        "complete",
        help="Request completion suggestions for a Prompt or Resource Template reference",
    )
    prompt_complete.add_argument("server_id")
    prompt_complete.add_argument(
        "reference_type",
        choices=("prompt", "resource-template"),
    )
    prompt_complete.add_argument("reference_id")
    prompt_complete.add_argument("argument_name")
    prompt_complete.add_argument("argument_value")
    prompt_complete.add_argument(
        "--context-json",
        help="Optional strict JSON object used only as untrusted completion context.",
    )


def _add_mcp_auth_continuation_parser_args(sub: Any) -> None:
    auth = sub.add_parser(
        "auth",
        help="Host-only OAuth lifecycle for configured credential profiles (DCR unsupported)",
    )
    auth_sub = auth.add_subparsers(dest="mcp_auth_command", required=True)
    auth_status = auth_sub.add_parser("status", help="Inspect non-secret OAuth status")
    auth_status.add_argument("profile_id")
    auth_login = auth_sub.add_parser(
        "login",
        help=(
            "Run profile registration, authorization, and callback completion in "
            "one foreground Runtime"
        ),
    )
    auth_login.add_argument("profile_id")
    auth_login.add_argument(
        "--profile-file",
        required=True,
        help="Bounded strict JSON for one pre-registered or CIMD Host profile.",
    )
    auth_login.add_argument("--scope", action="append", default=[])
    auth_login.add_argument(
        "--client-secret-fd",
        type=int,
        help=(
            "Read a bounded client secret from this already-open file descriptor "
            "(fd >= 3); never accepts the secret as an argv value."
        ),
    )
    auth_login.add_argument(
        "--callback-stdin",
        action="store_true",
        help=(
            "Explicitly read one callback URL line from non-interactive stdin; "
            "without this flag stdin must be a TTY."
        ),
    )
    auth_logout = auth_sub.add_parser(
        "logout",
        help="Rebind one strict Host profile and explicitly purge its local token",
    )
    auth_logout.add_argument("profile_id")
    auth_logout.add_argument(
        "--profile-file",
        required=True,
        help="Bounded strict JSON for the exact Host profile whose token is purged.",
    )

    continuations = sub.add_parser(
        "continuations",
        help="Host-only inspection and single-use response of local Elicitation continuations",
    )
    continuation_sub = continuations.add_subparsers(
        dest="mcp_continuations_command",
        required=True,
    )
    continuation_inspect = continuation_sub.add_parser(
        "inspect",
        help="Inspect one sanitized local continuation",
    )
    continuation_inspect.add_argument("continuation_id")
    continuation_respond = continuation_sub.add_parser(
        "respond",
        help="CAS-submit responses keyed only by local input request id",
    )
    continuation_respond.add_argument("continuation_id")
    continuation_respond.add_argument("--expected-revision", type=int, required=True)
    continuation_respond.add_argument(
        "--human-request-id",
        required=True,
        help="Local HumanRequest id from the sanitized continuation view.",
    )
    continuation_respond.add_argument(
        "--human-expected-revision",
        type=int,
        required=True,
    )
    continuation_respond.add_argument(
        "--human-preview-sha256",
        required=True,
    )
    continuation_respond.add_argument("--responses-json", required=True)
    continuation_cancel = continuation_sub.add_parser(
        "cancel",
        help="CAS-cancel one local continuation without replaying the original request",
    )
    continuation_cancel.add_argument("continuation_id")
    continuation_cancel.add_argument("--expected-revision", type=int, required=True)


def _add_mcp_task_subscription_parser_args(sub: Any) -> None:
    remote_tasks = sub.add_parser(
        "remote-tasks",
        help="Host-only operations on a local remote-task reference (no remote tasks/list)",
    )
    remote_task_sub = remote_tasks.add_subparsers(
        dest="mcp_remote_tasks_command",
        required=True,
    )
    remote_task_get = remote_task_sub.add_parser("get", help="Refresh one local task reference")
    remote_task_get.add_argument("task_ref")
    remote_task_get.add_argument("--expected-revision", type=int)
    remote_task_update = remote_task_sub.add_parser(
        "update",
        help="CAS-submit local input responses to one remote task",
    )
    remote_task_update.add_argument("task_ref")
    remote_task_update.add_argument("--expected-revision", type=int, required=True)
    remote_task_update.add_argument(
        "--human-request-id",
        required=True,
        help="Local HumanRequest id from the sanitized remote-task view.",
    )
    remote_task_update.add_argument(
        "--human-expected-revision",
        type=int,
        required=True,
    )
    remote_task_update.add_argument(
        "--human-preview-sha256",
        required=True,
    )
    remote_task_update.add_argument("--responses-json", required=True)
    remote_task_cancel = remote_task_sub.add_parser(
        "cancel",
        help="Request cancellation; acknowledgement does not mean the task stopped",
    )
    remote_task_cancel.add_argument("task_ref")
    remote_task_cancel.add_argument("--expected-revision", type=int, required=True)

    subscriptions = sub.add_parser(
        "subscriptions",
        help=(
            "Host-only foreground subscriptions/listen; events never trigger "
            "automatic actions"
        ),
    )
    subscription_sub = subscriptions.add_subparsers(
        dest="mcp_subscriptions_command",
        required=True,
    )
    subscription_listen = subscription_sub.add_parser(
        "listen",
        help=(
            "Start, observe, and stop one listener in this foreground Runtime; "
            "Ctrl-C performs explicit stop"
        ),
    )
    subscription_listen.add_argument("server_id")
    subscription_listen.add_argument("--filter", action="append", required=True, help="Subscription filter token; repeatable, must be declared in the server manifest.")
    subscription_listen.add_argument(
        "--max-events",
        type=int,
        help="Optional positive bound for deterministic foreground completion.",
    )
    subscription_listen.add_argument(
        "--max-seconds",
        type=float,
        help="Optional positive foreground lifetime bound.",
    )


def _add_mcp_dx_parser_args(sub: Any) -> None:
    validate = sub.add_parser(
        "validate",
        help="Offline-validate a manifest without provider effects",
    )
    validate.add_argument("manifest")
    doctor = sub.add_parser(
        "doctor",
        help="Check a manifest, dependencies and named environment references offline",
    )
    doctor.add_argument("manifest")
    probe = sub.add_parser(
        "probe",
        help="Collect all four catalogs from an unregistered v3 candidate through the governed primitive",
    )
    probe.add_argument("manifest")
    _add_mcp_confirmation_args(probe, flag="--confirm-probe")

    scaffold = sub.add_parser(
        "scaffold",
        help="Create or approve a conservative Host-reviewed manifest candidate",
    )
    scaffold_sub = scaffold.add_subparsers(dest="mcp_scaffold_command", required=True)
    scaffold_create = scaffold_sub.add_parser(
        "create",
        help="Create a non-registerable candidate from a complete probe report",
    )
    scaffold_create.add_argument("base_manifest")
    scaffold_create.add_argument("catalog_json")
    _add_mcp_confirmation_args(scaffold_create, flag="--confirm-scaffold")
    scaffold_approve = scaffold_sub.add_parser(
        "approve",
        help="Extract and validate a manually reviewed candidate manifest",
    )
    scaffold_approve.add_argument("candidate_json")
    _add_mcp_confirmation_args(scaffold_approve, flag="--confirm-review")

    export = sub.add_parser(
        "export",
        help="Export canonical manifests with references but never secret values",
    )
    export.add_argument("--server", action="append", dest="servers")
    import_parser = sub.add_parser(
        "import",
        help="Plan or CAS-apply a bounded registry export",
    )
    import_sub = import_parser.add_subparsers(dest="mcp_import_command", required=True)
    import_plan = import_sub.add_parser("plan", help="Validate and show create/replace actions")
    import_plan.add_argument("bundle_json")
    import_apply = import_sub.add_parser(
        "apply",
        help="CAS-import exactly one explicitly selected server",
    )
    import_apply.add_argument("bundle_json")
    import_apply.add_argument("server_id")
    _add_mcp_confirmation_args(import_apply, flag="--confirm-import")


def _add_mcp_confirmation_args(
    parser: argparse.ArgumentParser,
    *,
    flag: str,
) -> None:
    parser.add_argument(
        flag,
        action="store_true",
        dest="mcp_confirmed",
        help="Explicitly confirm this Host operation after reviewing its scope.",
    )
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--reason", required=True)


def _run_mcp_command(runtime: Runtime, args: argparse.Namespace) -> dict[str, Any]:
    actor = args.actor_pid or "cli"
    require_capability = args.actor_pid is not None
    command = args.mcp_command
    if require_capability and command in {
        "resources",
        "prompts",
        "auth",
        "continuations",
        "remote-tasks",
        "subscriptions",
        "validate",
        "doctor",
        "probe",
        "scaffold",
        "export",
        "import",
    }:
        raise LibOSValidationError(
            f"mcp {command} is a Host-only surface and does not accept --actor-pid"
        )
    if command in {
        "list",
        "inspect",
        "unregister",
        "validate",
        "doctor",
        "scaffold",
        "export",
        "import",
    }:
        _bind_mcp_cli_oauth_profile(runtime, args)
    if command in {
        "register",
        "list",
        "inspect",
        "discover",
        "tools",
        "call",
        "unregister",
    }:
        return _run_mcp_registry_command(
            runtime,
            args,
            actor=actor,
            require_capability=require_capability,
        )
    if command == "resources":
        return _run_mcp_resources_command(runtime, args, actor=actor)
    if command == "prompts":
        return _run_mcp_prompts_command(runtime, args, actor=actor)
    if command == "auth":
        return _run_mcp_auth_command(runtime, args, actor=actor)
    if command == "continuations":
        return _run_mcp_continuations_command(runtime, args, actor=actor)
    if command == "remote-tasks":
        return _run_mcp_remote_tasks_command(runtime, args, actor=actor)
    if command == "subscriptions":
        return _run_mcp_subscriptions_command(runtime, args, actor=actor)
    if command in {"validate", "doctor", "probe", "scaffold", "export", "import"}:
        return _run_mcp_dx_command(runtime, args)
    raise SystemExit(f"unknown mcp command: {command}")


def _run_mcp_registry_command(
    runtime: Runtime,
    args: argparse.Namespace,
    *,
    actor: str,
    require_capability: bool,
) -> dict[str, Any]:
    command = args.mcp_command
    if command == "register":
        if require_capability:
            cwd = runtime.process.working_directory(actor)
            read = runtime.filesystem.read_text(
                actor,
                args.path,
                max_bytes=runtime.config.mcp.manifest_max_bytes,
                cwd=cwd,
            )
            manifest_text = read.content
            source = read.path
        else:
            path = Path(args.path).expanduser()
            if not path.is_absolute():
                path = Path.cwd() / path
            path = path.resolve()
            if not path.exists() or not path.is_file():
                raise SystemExit(f"MCP server manifest does not exist: {path}")
            manifest_text = _read_bounded_utf8_file(
                path,
                max_bytes=runtime.config.mcp.manifest_max_bytes,
                label="MCP server manifest",
            )
            source = str(path)
        _preflight_mcp_cli_oauth_manifest(runtime, args, manifest_text)
        _bind_mcp_cli_oauth_profile(runtime, args)
        return runtime.mcp.register_server_from_yaml_text(
            manifest_text,
            actor=actor,
            replace=args.replace,
            require_capability=require_capability,
            source=source,
        )
    if command == "list":
        servers, has_more = runtime.mcp.list_servers_window(
            actor=actor if require_capability else None,
            require_capability=require_capability,
            text=args.text,
            limit=args.limit,
        )
        return {"servers": servers, "has_more": has_more}
    if command == "inspect":
        return runtime.mcp.inspect_server(
            args.server_id,
            actor=actor if require_capability else None,
            require_capability=require_capability,
            include_sensitive_fields=not require_capability,
        )
    if command == "discover":
        _bind_mcp_cli_oauth_profile(runtime, args)
        return to_jsonable(
            runtime.mcp.discover(
                args.server_id,
                actor=actor,
                require_capability=require_capability,
            )
        )
    if command == "tools":
        _bind_mcp_cli_oauth_profile(runtime, args)
        return runtime.mcp.list_tools(
            args.server_id,
            actor=actor,
            require_capability=require_capability,
            refresh=args.refresh,
        )
    if command == "call":
        if args.actor_pid is not None and args.actor_pid != args.pid:
            raise SystemExit("mcp call --actor-pid must match the target process pid")
        mcp_config = getattr(
            getattr(runtime, "config", DEFAULT_CONFIG),
            "mcp",
            DEFAULT_CONFIG.mcp,
        )
        arguments = (
            _parse_strict_json_value(
                args.arguments_json,
                "--arguments-json",
                max_bytes=getattr(
                    mcp_config,
                    "max_request_hard_limit_bytes",
                    DEFAULT_CONFIG.mcp.max_request_hard_limit_bytes,
                ),
            )
            if args.arguments_json is not None
            else {}
        )
        if not isinstance(arguments, dict):
            raise SystemExit("--arguments-json must be a JSON object")
        _bind_mcp_cli_oauth_profile(runtime, args)
        return to_jsonable(runtime.mcp.call_tool(args.pid, args.server_id, args.tool_id, arguments))
    if command == "unregister":
        return runtime.mcp.unregister_server(
            args.server_id,
            actor=actor,
            require_capability=require_capability,
        )
    raise SystemExit(f"unknown mcp registry command: {command}")


def _run_mcp_resources_command(
    runtime: Runtime,
    args: argparse.Namespace,
    *,
    actor: str,
) -> dict[str, Any]:
    selected = args.mcp_resources_command
    if selected == "list":
        _bind_mcp_cli_oauth_profile(runtime, args)
        return _mcp_cli_page(
            _invoke_mcp_client(
                runtime,
                "list_resources",
                args.server_id,
                cursor=args.cursor,
                actor=actor,
            ),
            item_key="resources",
            item_contract="resource",
            operation="resources/list",
        )
    if selected == "templates":
        _bind_mcp_cli_oauth_profile(runtime, args)
        return _mcp_cli_page(
            _invoke_mcp_client(
                runtime,
                "list_resource_templates",
                args.server_id,
                cursor=args.cursor,
                actor=actor,
            ),
            item_key="resource_templates",
            item_contract="resource_template",
            operation="resources/templates",
        )
    if selected == "read":
        variables = _parse_mcp_cli_string_mapping(
            runtime,
            args.variables_json,
            label="--variables-json",
            default={},
        )
        _bind_mcp_cli_oauth_profile(runtime, args)
        return _mcp_cli_operation_result(
            _invoke_mcp_client(
                runtime,
                "read_resource",
                args.server_id,
                args.resource_id,
                variables=variables,
                actor=actor,
            ),
            operation="resources/read",
            allowed_kinds=("complete", "input_required", "remote_task"),
            complete_contract="resource_contents",
        )
    raise LibOSValidationError(f"unknown mcp resources command: {selected}")


def _run_mcp_prompts_command(
    runtime: Runtime,
    args: argparse.Namespace,
    *,
    actor: str,
) -> dict[str, Any]:
    selected = args.mcp_prompts_command
    if selected == "list":
        _bind_mcp_cli_oauth_profile(runtime, args)
        return _mcp_cli_page(
            _invoke_mcp_client(
                runtime,
                "list_prompts",
                args.server_id,
                cursor=args.cursor,
                actor=actor,
            ),
            item_key="prompts",
            item_contract="prompt",
            operation="prompts/list",
        )
    if selected == "get":
        arguments = _parse_mcp_cli_string_mapping(
            runtime,
            args.arguments_json,
            label="--arguments-json",
            default={},
        )
        _bind_mcp_cli_oauth_profile(runtime, args)
        return _mcp_cli_operation_result(
            _invoke_mcp_client(
                runtime,
                "get_prompt",
                args.server_id,
                args.prompt_id,
                arguments=arguments,
                actor=actor,
            ),
            operation="prompts/get",
            allowed_kinds=("complete", "input_required", "remote_task"),
            complete_contract="prompt_result",
            prompt_preview=True,
        )
    if selected == "complete":
        context = _parse_mcp_cli_string_mapping(
            runtime,
            args.context_json,
            label="--context-json",
            default=None,
        )
        _bind_mcp_cli_oauth_profile(runtime, args)
        return _mcp_cli_operation_result(
            _invoke_mcp_client(
                runtime,
                "complete_prompt",
                args.server_id,
                (
                    "resource_template"
                    if args.reference_type == "resource-template"
                    else "prompt"
                ),
                args.reference_id,
                {
                    "name": args.argument_name,
                    "value": args.argument_value,
                },
                context=context,
                actor=actor,
            ),
            operation="prompts/complete",
            allowed_kinds=("complete",),
            complete_contract="completion_result",
            prompt_preview=True,
        )
    raise LibOSValidationError(f"unknown mcp prompts command: {selected}")


def _run_mcp_auth_command(
    runtime: Runtime,
    args: argparse.Namespace,
    *,
    actor: str,
) -> dict[str, Any]:
    selected = args.mcp_auth_command
    if selected == "status":
        _bind_mcp_cli_oauth_profile(runtime, args)
        return _mcp_cli_auth_result(
            _invoke_mcp_client(
                runtime,
                "auth_status",
                args.profile_id,
                actor=actor,
            ),
            operation="auth/status",
        )
    if selected == "login":
        scopes = _validated_mcp_cli_strings(
            args.scope,
            label="OAuth scope",
            allow_empty=True,
        )
        _bind_mcp_cli_oauth_profile(runtime, args)
        challenge = _mcp_cli_auth_result(
            _invoke_mcp_client(
                runtime,
                "auth_begin",
                args.profile_id,
                scopes=scopes,
                actor=actor,
                redact_error=True,
            ),
            operation="auth/login/begin",
        )
        _show_mcp_cli_oauth_challenge(challenge)
        callback_url = _read_mcp_cli_oauth_callback()
        try:
            return _mcp_cli_auth_result(
                _invoke_mcp_client(
                    runtime,
                    "auth_complete",
                    challenge["challenge_id"],
                    callback_url,
                    actor=actor,
                    redact_error=True,
                ),
                operation="auth/login/complete",
            )
        finally:
            callback_url = ""
    if selected == "logout":
        _bind_mcp_cli_oauth_profile(runtime, args)
        return _mcp_cli_auth_result(
            _invoke_mcp_client(
                runtime,
                "auth_logout",
                args.profile_id,
                actor=actor,
                redact_error=True,
            ),
            operation="auth/logout",
        )
    raise LibOSValidationError(f"unknown mcp auth command: {selected}")


def _bind_mcp_cli_oauth_profile(runtime: Runtime, args: argparse.Namespace) -> None:
    path = _select_mcp_cli_oauth_option(
        getattr(args, "oauth_profile_file", None),
        getattr(args, "profile_file", None),
        label="profile file",
    )
    secret_fd = _select_mcp_cli_oauth_option(
        getattr(args, "oauth_client_secret_fd", None),
        getattr(args, "client_secret_fd", None),
        label="client secret fd",
    )
    auth_command = getattr(args, "mcp_auth_command", None)
    is_login = (
        args.mcp_command == "auth"
        and auth_command == "login"
    )
    if path is None:
        if secret_fd is not None:
            raise LibOSValidationError(
                "MCP OAuth client secret fd requires an OAuth profile file"
            )
        if is_login:
            raise LibOSValidationError(
                "MCP OAuth foreground login requires a strict profile file"
            )
        if args.mcp_command == "auth" and auth_command == "logout":
            raise LibOSValidationError(
                "MCP OAuth logout requires a strict profile file"
            )
        return
    if is_login and not args.callback_stdin and not _mcp_cli_stdin_is_tty():
        raise LibOSValidationError(
            "MCP OAuth foreground login requires a TTY or explicit --callback-stdin"
        )
    if args.actor_pid is not None:
        raise LibOSValidationError(
            "MCP OAuth profile binding is a Host-only surface"
        )
    if args.mcp_command in {
        "list",
        "inspect",
        "unregister",
        "validate",
        "doctor",
        "scaffold",
        "export",
        "import",
    }:
        raise LibOSValidationError(
            f"mcp {args.mcp_command} does not perform an OAuth-bound remote operation"
        )
    profile = getattr(args, "_mcp_cli_prevalidated_oauth_profile", None)
    if profile is None:
        profile = _mcp_cli_oauth_profile(path)
    if (
        args.mcp_command == "auth"
        and auth_command in {"login", "logout"}
        and profile.profile_id != args.profile_id
    ):
        raise LibOSValidationError(
            "MCP OAuth profile file identity does not match profile_id"
        )
    client_secret = _read_mcp_cli_secret_fd(secret_fd)
    _invoke_mcp_client(
        runtime,
        "add_oauth_profile",
        profile,
        client_secret=client_secret,
        actor="cli",
        redact_error=True,
    )


def _preflight_mcp_cli_oauth_manifest(
    runtime: Runtime,
    args: argparse.Namespace,
    manifest_text: str,
) -> None:
    path = _select_mcp_cli_oauth_option(
        getattr(args, "oauth_profile_file", None),
        getattr(args, "profile_file", None),
        label="profile file",
    )
    if path is None:
        return
    if args.actor_pid is not None:
        raise LibOSValidationError(
            "MCP OAuth profile binding is a Host-only surface"
        )
    from agent_libos.mcp.manifest import parse_mcp_v3_manifest_yaml_text

    manifest = parse_mcp_v3_manifest_yaml_text(
        manifest_text,
        tasks_extension_sha256=runtime.config.mcp.tasks_extension_spec_sha256,
        enforce_host_policy=False,
    )
    profile = _mcp_cli_oauth_profile(path)
    if (
        manifest.auth_profile_id != profile.profile_id
        or manifest.server_id != profile.server_id
        or manifest.http is None
        or manifest.http.url != profile.resource_uri
    ):
        raise LibOSValidationError(
            "MCP OAuth profile does not match the candidate v3 manifest"
        )
    setattr(args, "_mcp_cli_prevalidated_oauth_profile", profile)


def _select_mcp_cli_oauth_option(
    global_value: Any,
    local_value: Any,
    *,
    label: str,
) -> Any:
    if global_value is not None and local_value is not None:
        raise LibOSValidationError(
            f"MCP OAuth {label} must be supplied at most once"
        )
    return global_value if global_value is not None else local_value


def _mcp_cli_oauth_profile(path: str) -> Any:
    from agent_libos.mcp import mcp_oauth_profile_from_mapping

    selected = _read_mcp_cli_json_file(
        path,
        max_bytes=_MCP_CLI_OAUTH_PROFILE_MAX_BYTES,
        label="MCP OAuth profile",
    )
    if not isinstance(selected, dict):
        raise LibOSValidationError("MCP OAuth profile must be a strict JSON object")
    try:
        return mcp_oauth_profile_from_mapping(selected)
    except LibOSError:
        raise
    except Exception:
        raise LibOSValidationError("MCP OAuth profile is invalid") from None


def _read_mcp_cli_secret_fd(fd: int | None) -> bytes | None:
    if fd is None:
        return None
    if type(fd) is not int or fd < 3:
        raise LibOSValidationError("MCP OAuth --client-secret-fd must be an integer >= 3")
    try:
        duplicate = os.dup(fd)
        with os.fdopen(duplicate, "rb", closefd=True) as stream:
            value = stream.read(_MCP_CLI_OAUTH_CLIENT_SECRET_MAX_BYTES + 1)
    except OSError:
        raise LibOSValidationError("MCP OAuth client secret input is unavailable") from None
    if value.endswith(b"\n"):
        value = value[:-1]
        if value.endswith(b"\r"):
            value = value[:-1]
    if (
        not value
        or len(value) > _MCP_CLI_OAUTH_CLIENT_SECRET_MAX_BYTES
        or b"\x00" in value
        or b"\r" in value
        or b"\n" in value
    ):
        raise LibOSValidationError("MCP OAuth client secret input is invalid or oversized")
    return value


def _mcp_cli_stdin_is_tty() -> bool:
    isatty = getattr(sys.stdin, "isatty", None)
    return bool(isatty()) if callable(isatty) else False


def _show_mcp_cli_oauth_challenge(challenge: dict[str, Any]) -> None:
    print(
        "MCP OAuth authorization URL (open manually; never opened automatically):",
        file=sys.stderr,
        flush=True,
    )
    print(challenge["authorization_url"], file=sys.stderr, flush=True)
    print("Paste the full callback URL and press Enter:", file=sys.stderr, flush=True)


def _read_mcp_cli_oauth_callback() -> str:
    try:
        value = sys.stdin.readline(_MCP_CLI_OAUTH_CALLBACK_MAX_BYTES + 2)
    except (OSError, UnicodeError):
        raise LibOSValidationError("MCP OAuth callback input is unavailable") from None
    if value.endswith("\n"):
        value = value[:-1]
        if value.endswith("\r"):
            value = value[:-1]
    return _bounded_mcp_cli_secret(value, label="OAuth callback URL")


def _run_mcp_continuations_command(
    runtime: Runtime,
    args: argparse.Namespace,
    *,
    actor: str,
) -> dict[str, Any]:
    selected = args.mcp_continuations_command
    if selected == "inspect":
        _bind_mcp_cli_oauth_profile(runtime, args)
        return _mcp_cli_operation_result(
            _invoke_mcp_client(
                runtime,
                "get_continuation",
                args.continuation_id,
                actor=actor,
            ),
            operation="continuations/inspect",
            allowed_kinds=("input_required",),
        )
    revision = _validated_mcp_cli_revision(args.expected_revision)
    if selected == "respond":
        human_request_id = _validated_mcp_cli_string(
            args.human_request_id,
            label="HumanRequest id",
        )
        human_revision = _validated_mcp_cli_revision(args.human_expected_revision)
        human_preview_sha256 = _validated_mcp_cli_sha256(
            args.human_preview_sha256,
            label="HumanRequest preview SHA-256",
        )
        responses = _parse_mcp_cli_json_object(
            runtime,
            args.responses_json,
            label="--responses-json",
        )
        _bind_mcp_cli_oauth_profile(runtime, args)
        return _mcp_cli_operation_result(
            _invoke_mcp_client(
                runtime,
                "respond_continuation",
                args.continuation_id,
                expected_revision=revision,
                responses=responses,
                human_request_id=human_request_id,
                human_expected_revision=human_revision,
                human_preview_sha256=human_preview_sha256,
                actor=actor,
                redact_error=True,
            ),
            operation="continuations/respond",
            allowed_kinds=("complete", "input_required", "remote_task"),
        )
    if selected == "cancel":
        _bind_mcp_cli_oauth_profile(runtime, args)
        return _mcp_cli_operation_result(
            _invoke_mcp_client(
                runtime,
                "cancel_continuation",
                args.continuation_id,
                expected_revision=revision,
                actor=actor,
                redact_error=True,
            ),
            operation="continuations/cancel",
            allowed_kinds=("complete",),
        )
    raise LibOSValidationError(f"unknown mcp continuations command: {selected}")


def _run_mcp_remote_tasks_command(
    runtime: Runtime,
    args: argparse.Namespace,
    *,
    actor: str,
) -> dict[str, Any]:
    selected = args.mcp_remote_tasks_command
    if selected == "get":
        revision = (
            None
            if args.expected_revision is None
            else _validated_mcp_cli_revision(args.expected_revision)
        )
        _bind_mcp_cli_oauth_profile(runtime, args)
        return _mcp_cli_operation_result(
            _invoke_mcp_client(
                runtime,
                "get_remote_task",
                args.task_ref,
                expected_revision=revision,
                actor=actor,
            ),
            operation="remote-tasks/get",
            allowed_kinds=("remote_task",),
        )
    revision = _validated_mcp_cli_revision(args.expected_revision)
    if selected == "update":
        human_request_id = _validated_mcp_cli_string(
            args.human_request_id,
            label="HumanRequest id",
        )
        human_revision = _validated_mcp_cli_revision(args.human_expected_revision)
        human_preview_sha256 = _validated_mcp_cli_sha256(
            args.human_preview_sha256,
            label="HumanRequest preview SHA-256",
        )
        responses = _parse_mcp_cli_json_object(
            runtime,
            args.responses_json,
            label="--responses-json",
        )
        _bind_mcp_cli_oauth_profile(runtime, args)
        return _mcp_cli_operation_result(
            _invoke_mcp_client(
                runtime,
                "update_remote_task",
                args.task_ref,
                expected_revision=revision,
                responses=responses,
                human_request_id=human_request_id,
                human_expected_revision=human_revision,
                human_preview_sha256=human_preview_sha256,
                actor=actor,
                redact_error=True,
            ),
            operation="remote-tasks/update",
            allowed_kinds=("remote_task",),
        )
    if selected == "cancel":
        _bind_mcp_cli_oauth_profile(runtime, args)
        return _mcp_cli_operation_result(
            _invoke_mcp_client(
                runtime,
                "cancel_remote_task",
                args.task_ref,
                expected_revision=revision,
                actor=actor,
                redact_error=True,
            ),
            operation="remote-tasks/cancel",
            allowed_kinds=("remote_task",),
        )
    raise LibOSValidationError(f"unknown mcp remote-tasks command: {selected}")


def _run_mcp_subscriptions_command(
    runtime: Runtime,
    args: argparse.Namespace,
    *,
    actor: str,
) -> dict[str, Any]:
    selected = args.mcp_subscriptions_command
    if selected == "listen":
        return _run_mcp_subscription_listener(runtime, args, actor=actor)
    raise LibOSValidationError(f"unknown mcp subscriptions command: {selected}")


def _run_mcp_subscription_listener(
    runtime: Runtime,
    args: argparse.Namespace,
    *,
    actor: str,
) -> dict[str, Any]:
    filters = _validated_mcp_cli_strings(
        args.filter,
        label="subscription filter",
    )
    max_events = args.max_events
    if max_events is not None and (
        type(max_events) is not int or not 1 <= max_events <= 100_000
    ):
        raise LibOSValidationError(
            "MCP subscriptions listen requires 1 <= --max-events <= 100000"
        )
    max_seconds = args.max_seconds
    if max_seconds is not None and (
        type(max_seconds) not in {int, float}
        or not math.isfinite(float(max_seconds))
        or not 0 < float(max_seconds) <= 86_400
    ):
        raise LibOSValidationError(
            "MCP subscriptions listen requires 0 < --max-seconds <= 86400"
        )
    _bind_mcp_cli_oauth_profile(runtime, args)
    opened = _mcp_cli_subscription_result(
        _invoke_mcp_client(
            runtime,
            "start_subscription",
            args.server_id,
            filters=filters,
            actor=actor,
        ),
        operation="subscriptions/listen/start",
    )
    subscription_id = _validated_mcp_cli_string(
        opened.get("subscription_id"),
        label="subscription id",
    )
    print(
        dumps({"mcp_subscription": "opened", "value": opened}),
        file=sys.stderr,
        flush=True,
    )
    started = time.monotonic()
    after = 0
    seen = 0
    interrupted = False
    terminal_status: str | None = None
    stopped: dict[str, Any] | None = None
    try:
        while max_events is None or seen < max_events:
            if max_seconds is not None and time.monotonic() - started >= max_seconds:
                break
            events = _mcp_cli_subscription_event_batch(
                runtime,
                subscription_id,
                after=after,
                actor=actor,
            )
            for event in events:
                sequence = event["sequence"]
                if sequence <= after:
                    raise LibOSValidationError(
                        "MCP subscription event sequence did not advance"
                    )
                after = sequence
                seen += 1
                print(
                    dumps({"mcp_subscription_event": event}),
                    file=sys.stderr,
                    flush=True,
                )
                if max_events is not None and seen >= max_events:
                    break
            if max_events is not None and seen >= max_events:
                break
            status = _mcp_cli_subscription_result(
                _invoke_mcp_client(
                    runtime,
                    "subscription_status",
                    subscription_id,
                    actor=actor,
                ),
                operation="subscriptions/listen/status",
            )
            terminal_status = status.get("status")
            if terminal_status in {"lost", "closed"}:
                break
            time.sleep(_MCP_CLI_SUBSCRIPTION_POLL_S)
    except KeyboardInterrupt:
        interrupted = True
    finally:
        stopped = _mcp_cli_subscription_result(
            _invoke_mcp_client(
                runtime,
                "stop_subscription",
                subscription_id,
                actor=actor,
            ),
            operation="subscriptions/listen/stop",
        )
    return {
        "subscription_id": subscription_id,
        "events_seen": seen,
        "last_sequence": after,
        "interrupted": interrupted,
        "terminal_status": terminal_status,
        "stopped": stopped,
    }


def _mcp_cli_subscription_event_batch(
    runtime: Runtime,
    subscription_id: str,
    *,
    after: int,
    actor: str,
) -> list[dict[str, Any]]:
    selected = to_jsonable(
        _invoke_mcp_client(
            runtime,
            "subscription_events",
            subscription_id,
            after=after,
            limit=_MCP_CLI_SUBSCRIPTION_EVENT_BATCH,
            actor=actor,
        )
    )
    if not isinstance(selected, list):
        raise LibOSValidationError(
            "MCP subscriptions/listen returned an invalid event batch"
        )
    events: list[dict[str, Any]] = []
    for event in selected:
        if (
            not isinstance(event, dict)
            or set(event) != _MCP_CLI_SUBSCRIPTION_EVENT_KEYS
            or type(event.get("sequence")) is not int
            or event["sequence"] < 0
            or type(event.get("event_type")) is not str
            or not event["event_type"]
            or type(event.get("received_at")) is not str
            or not event["received_at"]
            or event.get("provenance") != "untrusted_mcp_notification"
        ):
            raise LibOSValidationError(
                "MCP subscriptions/listen returned an invalid event"
            )
        events.append(event)
    return events


def _mcp_cli_subscription_result(value: Any, *, operation: str) -> dict[str, Any]:
    selected = _mcp_cli_mapping_result(value, operation=operation)
    if (
        set(selected) != _MCP_CLI_SUBSCRIPTION_KEYS
        or type(selected.get("subscription_id")) is not str
        or not selected["subscription_id"]
        or type(selected.get("server_id")) is not str
        or not selected["server_id"]
        or selected.get("status") not in {"opening", "active", "lost", "closed"}
        or not _mcp_cli_string_array(selected.get("requested_filters"))
        or not _mcp_cli_string_array(selected.get("acknowledged_filters"))
        or any(
            item is not None and type(item) is not str
            for item in (
                selected.get("opened_at"),
                selected.get("closed_at"),
                selected.get("lost_reason"),
            )
        )
    ):
        raise LibOSValidationError(f"MCP {operation} returned an invalid subscription")
    return selected


def _mcp_cli_string_array(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) <= _MCP_CLI_STRING_LIST_MAX_ITEMS
        and all(type(item) is str and bool(item) for item in value)
        and len(set(value)) == len(value)
    )


_MCP_CLI_MISSING = object()
_MCP_CLI_OAUTH_CALLBACK_MAX_BYTES = 16 * 1024
_MCP_CLI_OAUTH_PROFILE_MAX_BYTES = 64 * 1024
_MCP_CLI_OAUTH_CLIENT_SECRET_MAX_BYTES = 16 * 1024
_MCP_CLI_STRING_MAX_BYTES = 2 * 1024
_MCP_CLI_STRING_LIST_MAX_ITEMS = 128
_MCP_CLI_SUBSCRIPTION_EVENT_BATCH = 100
_MCP_CLI_SUBSCRIPTION_POLL_S = 0.05
_MCP_CLI_SUBSCRIPTION_KEYS = frozenset(
    {
        "subscription_id",
        "server_id",
        "status",
        "requested_filters",
        "acknowledged_filters",
        "opened_at",
        "closed_at",
        "lost_reason",
    }
)
_MCP_CLI_SUBSCRIPTION_EVENT_KEYS = frozenset(
    {"sequence", "event_type", "payload", "received_at", "provenance"}
)
_MCP_CLI_OAUTH_STATUS_KEYS = frozenset(
    {
        "profile_id",
        "status",
        "issuer",
        "resource",
        "scopes",
        "principal_sha256",
        "expires_at",
    }
)
_MCP_CLI_OAUTH_STATUS_VALUES = frozenset(
    {
        "unconfigured",
        "authorization_required",
        "authorized",
        "expired",
        "revoked",
        "needs_attention",
    }
)
_MCP_CLI_OAUTH_CHALLENGE_KEYS = frozenset(
    {"challenge_id", "authorization_url", "expires_at"}
)
_MCP_CLI_PAGE_KEYS = frozenset({"items", "next_cursor", "cache_hint"})
_MCP_CLI_CACHE_HINT_KEYS = frozenset({"ttl_ms", "scope"})
_MCP_CLI_RESOURCE_KEYS = frozenset(
    {
        "resource_id",
        "name",
        "title",
        "description",
        "mime_type",
        "size",
        "icons",
        "annotations",
        "metadata",
    }
)
_MCP_CLI_RESOURCE_TEMPLATE_KEYS = frozenset(
    {
        "template_id",
        "name",
        "title",
        "description",
        "mime_type",
        "icons",
        "annotations",
        "metadata",
    }
)
_MCP_CLI_PROMPT_KEYS = frozenset(
    {
        "prompt_id",
        "name",
        "title",
        "description",
        "arguments",
        "icons",
        "metadata",
    }
)
_MCP_CLI_ICON_KEYS = frozenset({"src", "mime_type", "sizes"})
_MCP_CLI_ANNOTATION_KEYS = frozenset(
    {"audience", "priority", "last_modified"}
)
_MCP_CLI_PROMPT_ARGUMENT_KEYS = frozenset(
    {"name", "title", "description", "required"}
)
_MCP_CLI_COMPLETE_KEYS = frozenset({"kind", "value", "preview_sha256"})
_MCP_CLI_INPUT_REQUIRED_KEYS = frozenset(
    {
        "kind",
        "continuation_id",
        "input_requests",
        "expires_at",
        "revision",
        "respondable",
        "human_request_id",
        "human_revision",
        "human_preview_sha256",
    }
)
_MCP_CLI_REMOTE_TASK_KEYS = frozenset(
    {
        "kind",
        "task_ref",
        "status",
        "status_message",
        "result",
        "input_requests",
        "created_at",
        "updated_at",
        "ttl_ms",
        "poll_interval_ms",
        "revision",
        "human_request_id",
        "human_revision",
        "human_preview_sha256",
    }
)
_MCP_CLI_INPUT_REQUEST_KEYS = frozenset(
    {"request_id", "kind", "mode", "prompt", "schema", "inert_url"}
)
_MCP_CLI_RESOURCE_CONTENTS_KEYS = frozenset(
    {"resource_id", "contents", "provenance"}
)
_MCP_CLI_TEXT_CONTENT_KEYS = frozenset(
    {"kind", "text", "annotations", "metadata"}
)
_MCP_CLI_BLOB_CONTENT_KEYS = frozenset(
    {"kind", "artifact", "annotations", "metadata"}
)
_MCP_CLI_RESOURCE_LINK_KEYS = frozenset(
    {
        "kind",
        "resource_handle",
        "name",
        "title",
        "description",
        "mime_type",
        "annotations",
        "metadata",
    }
)
_MCP_CLI_ARTIFACT_RECEIPT_KEYS = frozenset(
    {"artifact_id", "byte_length", "sha256", "mime_type"}
)
_MCP_CLI_PROMPT_RESULT_KEYS = frozenset(
    {"prompt_id", "messages", "description", "user_confirmation_required"}
)
_MCP_CLI_PROMPT_MESSAGE_KEYS = frozenset(
    {"role", "content", "provenance"}
)
_MCP_CLI_COMPLETION_RESULT_KEYS = frozenset({"values", "total", "has_more"})
_MCP_CLI_REMOTE_TASK_STATUSES = frozenset(
    {
        "working",
        "input_required",
        "completed",
        "failed",
        "cancelled",
        "cancel_requested",
        "needs_attention",
    }
)
_MCP_CLI_INPUT_REQUEST_KINDS = frozenset(
    {"elicitation", "sampling_unsupported", "roots_unsupported"}
)


def _mcp_cli_request_limit(runtime: Runtime) -> int:
    mcp_config = getattr(
        getattr(runtime, "config", DEFAULT_CONFIG),
        "mcp",
        DEFAULT_CONFIG.mcp,
    )
    return int(
        getattr(
            mcp_config,
            "max_request_hard_limit_bytes",
            DEFAULT_CONFIG.mcp.max_request_hard_limit_bytes,
        )
    )


def _parse_mcp_cli_json_object(
    runtime: Runtime,
    value: str | None,
    *,
    label: str,
    default: Any = _MCP_CLI_MISSING,
) -> dict[str, Any] | None:
    if value is None:
        if default is _MCP_CLI_MISSING:
            raise LibOSValidationError(f"{label} is required")
        return default
    try:
        selected = bounded_json_loads(
            value,
            max_bytes=_mcp_cli_request_limit(runtime),
        )
    except ValueError as exc:
        raise LibOSValidationError(f"{label} must be valid bounded JSON: {exc}") from None
    if not isinstance(selected, dict):
        raise LibOSValidationError(f"{label} must be a JSON object; null is not accepted")
    return selected


def _parse_mcp_cli_string_mapping(
    runtime: Runtime,
    value: str | None,
    *,
    label: str,
    default: dict[str, str] | None,
) -> dict[str, str] | None:
    selected = _parse_mcp_cli_json_object(
        runtime,
        value,
        label=label,
        default=default,
    )
    if selected is None:
        return None
    if any(type(item) is not str for item in selected.values()):
        raise LibOSValidationError(f"{label} values must all be strings")
    return {str(key): item for key, item in selected.items()}


def _validated_mcp_cli_strings(
    values: Any,
    *,
    label: str,
    allow_empty: bool = False,
) -> tuple[str, ...]:
    if allow_empty and values == []:
        return ()
    if not isinstance(values, list) or not values:
        raise LibOSValidationError(f"MCP {label} requires at least one value")
    if len(values) > _MCP_CLI_STRING_LIST_MAX_ITEMS:
        raise LibOSValidationError(
            f"MCP {label} exceeds maximum items={_MCP_CLI_STRING_LIST_MAX_ITEMS}"
        )
    selected: list[str] = []
    for value in values:
        if type(value) is not str or not value or "\x00" in value:
            raise LibOSValidationError(f"MCP {label} values must be non-empty strings")
        if len(value.encode("utf-8")) > _MCP_CLI_STRING_MAX_BYTES:
            raise LibOSValidationError(
                f"MCP {label} value exceeds max bytes={_MCP_CLI_STRING_MAX_BYTES}"
            )
        selected.append(value)
    if len(set(selected)) != len(selected):
        raise LibOSValidationError(f"MCP {label} values must be unique")
    return tuple(selected)


def _bounded_mcp_cli_secret(value: Any, *, label: str) -> str:
    if type(value) is not str or not value or "\x00" in value:
        raise LibOSValidationError(f"{label} must be a non-empty string")
    if len(value.encode("utf-8")) > _MCP_CLI_OAUTH_CALLBACK_MAX_BYTES:
        raise LibOSValidationError(
            f"{label} exceeds max bytes={_MCP_CLI_OAUTH_CALLBACK_MAX_BYTES}"
        )
    return value


def _validated_mcp_cli_public_string(value: Any, *, label: str) -> str:
    if type(value) is not str or not value or "\x00" in value:
        raise LibOSValidationError(f"MCP {label} must be a non-empty string")
    if len(value.encode("utf-8")) > _MCP_CLI_OAUTH_CALLBACK_MAX_BYTES:
        raise LibOSValidationError(
            f"MCP {label} exceeds max bytes={_MCP_CLI_OAUTH_CALLBACK_MAX_BYTES}"
        )
    return value


def _validated_mcp_cli_string(value: Any, *, label: str) -> str:
    if type(value) is not str or not value or "\x00" in value:
        raise LibOSValidationError(f"MCP {label} must be a non-empty string")
    if len(value.encode("utf-8")) > _MCP_CLI_STRING_MAX_BYTES:
        raise LibOSValidationError(
            f"MCP {label} exceeds max bytes={_MCP_CLI_STRING_MAX_BYTES}"
        )
    return value


def _validated_mcp_cli_revision(value: Any) -> int:
    if type(value) is not int or value < 0:
        raise LibOSValidationError("MCP expected revision must be a non-negative integer")
    return value


def _validated_mcp_cli_sha256(value: Any, *, label: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise LibOSValidationError(f"MCP {label} must be lowercase SHA-256")
    return value


def _invoke_mcp_client(
    runtime: Runtime,
    method_name: str,
    *arguments: Any,
    redact_error: bool = True,
    **keywords: Any,
) -> Any:
    """Invoke one explicit Runtime MCP facade method and fail closed if absent.

    This deliberately does not guess aliases or call a provider directly.  A
    partially integrated build therefore exits non-zero instead of printing a
    plausible-looking success.  Unknown implementation exceptions are reduced
    to their type so provider or callback secrets cannot reach the terminal.
    """

    manager = getattr(runtime, "mcp", None)
    method = getattr(manager, method_name, None) if manager is not None else None
    if not callable(method):
        raise LibOSValidationError(
            f"MCP client operation is unavailable in this Runtime: {method_name}"
        )
    try:
        result = method(*arguments, **keywords)
        if inspect.isawaitable(result):
            result = asyncio.run(result)
    except LibOSError as exc:
        if redact_error:
            raise LibOSValidationError(
                f"MCP {method_name} failed; sensitive request details were omitted"
            ) from None
        raise exc
    except Exception as exc:
        suffix = (
            "sensitive request details were omitted"
            if redact_error
            else f"implementation error type={type(exc).__name__}"
        )
        raise LibOSValidationError(f"MCP {method_name} failed; {suffix}") from None
    if result is None:
        raise LibOSValidationError(
            f"MCP client operation returned no result: {method_name}"
        )
    return result


def _mcp_cli_mapping_result(value: Any, *, operation: str) -> dict[str, Any]:
    selected = to_jsonable(value)
    if not isinstance(selected, dict):
        raise LibOSValidationError(f"MCP {operation} returned an invalid result")
    return selected


def _mcp_cli_page(
    value: Any,
    *,
    item_key: str,
    item_contract: str,
    operation: str,
) -> dict[str, Any]:
    selected = _mcp_cli_mapping_result(value, operation=operation)
    _require_mcp_cli_exact_keys(
        selected,
        _MCP_CLI_PAGE_KEYS,
        label=f"MCP {operation} page",
    )
    items = selected.get("items")
    cursor = selected.get("next_cursor")
    if not isinstance(items, list) or (cursor is not None and type(cursor) is not str):
        raise LibOSValidationError(f"MCP {operation} returned an invalid bounded page")
    for item in items:
        _validate_mcp_cli_catalog_item(item, contract=item_contract)
    _validate_mcp_cli_cache_hint(selected.get("cache_hint"))
    return {
        item_key: items,
        "next_cursor": cursor,
        "has_more": cursor is not None,
        "cache_hint": selected.get("cache_hint"),
    }


def _mcp_cli_operation_result(
    value: Any,
    *,
    operation: str,
    allowed_kinds: tuple[str, ...],
    complete_contract: str | None = None,
    prompt_preview: bool = False,
) -> dict[str, Any]:
    selected = _mcp_cli_mapping_result(value, operation=operation)
    kind = selected.get("kind")
    if type(kind) is not str or kind not in allowed_kinds:
        raise LibOSValidationError(f"MCP {operation} returned an invalid result kind")
    if kind == "complete":
        _validate_mcp_cli_complete(selected, contract=complete_contract)
    elif kind == "input_required":
        _validate_mcp_cli_input_required(selected)
    else:
        _validate_mcp_cli_remote_task(selected)
    if prompt_preview:
        projected = dict(selected)
        projected.update(
            {
                "preview_only": True,
                "user_confirmation_required": True,
                "context_trust": "untrusted_user_context",
                "system_or_developer_injection_allowed": False,
            }
        )
        return projected
    return selected


def _require_mcp_cli_exact_keys(
    value: Any,
    expected: frozenset[str],
    *,
    label: str,
) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        raise LibOSValidationError(f"{label} contains unsupported fields")
    return value


def _validate_mcp_cli_cache_hint(value: Any) -> None:
    if value is None:
        return
    selected = _require_mcp_cli_exact_keys(
        value,
        _MCP_CLI_CACHE_HINT_KEYS,
        label="MCP cache hint",
    )
    ttl_ms = selected.get("ttl_ms")
    if type(ttl_ms) is not int or ttl_ms < 0 or selected.get("scope") not in {
        "private",
        "public",
    }:
        raise LibOSValidationError("MCP cache hint is invalid")


def _validate_mcp_cli_catalog_item(value: Any, *, contract: str) -> None:
    contracts = {
        "resource": _MCP_CLI_RESOURCE_KEYS,
        "resource_template": _MCP_CLI_RESOURCE_TEMPLATE_KEYS,
        "prompt": _MCP_CLI_PROMPT_KEYS,
    }
    expected = contracts.get(contract)
    if expected is None:
        raise LibOSValidationError("MCP catalog item contract is invalid")
    selected = _require_mcp_cli_exact_keys(
        value,
        expected,
        label="MCP catalog item",
    )
    identity_key = {
        "resource": "resource_id",
        "resource_template": "template_id",
        "prompt": "prompt_id",
    }[contract]
    _validated_mcp_cli_string(selected.get(identity_key), label="catalog item id")
    _validated_mcp_cli_string(selected.get("name"), label="catalog item name")
    _validate_mcp_cli_optional_strings(
        selected,
        ("title", "description"),
        label="catalog item",
    )
    _validate_mcp_cli_icons(selected.get("icons"))
    if not isinstance(selected.get("metadata"), dict):
        raise LibOSValidationError("MCP catalog item metadata is invalid")
    if contract == "prompt":
        _validate_mcp_cli_prompt_arguments(selected.get("arguments"))
        return
    _validate_mcp_cli_optional_strings(selected, ("mime_type",), label="catalog item")
    if contract == "resource":
        size = selected.get("size")
        if size is not None and (type(size) is not int or size < 0):
            raise LibOSValidationError("MCP Resource size is invalid")
        _validate_mcp_cli_annotations(selected.get("annotations"))
    elif selected.get("annotations") is not None:
        _validate_mcp_cli_annotations(selected.get("annotations"))


def _validate_mcp_cli_optional_strings(
    value: dict[str, Any],
    keys: tuple[str, ...],
    *,
    label: str,
) -> None:
    for key in keys:
        item = value.get(key)
        if item is not None and type(item) is not str:
            raise LibOSValidationError(f"MCP {label} is invalid")


def _validate_mcp_cli_icons(value: Any) -> None:
    if not isinstance(value, list):
        raise LibOSValidationError("MCP icons are invalid")
    for item in value:
        selected = _require_mcp_cli_exact_keys(
            item,
            _MCP_CLI_ICON_KEYS,
            label="MCP icon",
        )
        _validated_mcp_cli_public_string(selected.get("src"), label="icon source")
        _validate_mcp_cli_optional_strings(selected, ("mime_type",), label="icon")
        if not _mcp_cli_string_array(selected.get("sizes")) and selected.get("sizes") != []:
            raise LibOSValidationError("MCP icon sizes are invalid")


def _validate_mcp_cli_annotations(value: Any) -> None:
    if value is None:
        return
    selected = _require_mcp_cli_exact_keys(
        value,
        _MCP_CLI_ANNOTATION_KEYS,
        label="MCP annotations",
    )
    audience = selected.get("audience")
    if not isinstance(audience, list) or any(
        item not in {"user", "assistant"} for item in audience
    ):
        raise LibOSValidationError("MCP annotations audience is invalid")
    priority = selected.get("priority")
    if priority is not None and (
        type(priority) not in {int, float} or not math.isfinite(float(priority))
    ):
        raise LibOSValidationError("MCP annotations priority is invalid")
    _validate_mcp_cli_optional_strings(
        selected,
        ("last_modified",),
        label="annotations",
    )


def _validate_mcp_cli_prompt_arguments(value: Any) -> None:
    if not isinstance(value, list):
        raise LibOSValidationError("MCP Prompt arguments are invalid")
    for item in value:
        selected = _require_mcp_cli_exact_keys(
            item,
            _MCP_CLI_PROMPT_ARGUMENT_KEYS,
            label="MCP Prompt argument",
        )
        _validated_mcp_cli_string(selected.get("name"), label="Prompt argument name")
        _validate_mcp_cli_optional_strings(
            selected,
            ("title", "description"),
            label="Prompt argument",
        )
        if type(selected.get("required")) is not bool:
            raise LibOSValidationError("MCP Prompt argument required flag is invalid")


def _validate_mcp_cli_complete(
    selected: dict[str, Any],
    *,
    contract: str | None,
) -> None:
    _require_mcp_cli_exact_keys(
        selected,
        _MCP_CLI_COMPLETE_KEYS,
        label="MCP Complete result",
    )
    preview = selected.get("preview_sha256")
    if preview is not None:
        _validated_mcp_cli_sha256(preview, label="preview SHA-256")
    value = selected.get("value")
    if contract == "resource_contents":
        _validate_mcp_cli_resource_contents(value)
    elif contract == "prompt_result":
        _validate_mcp_cli_prompt_result(value)
    elif contract == "completion_result":
        _validate_mcp_cli_completion_result(value)
    elif contract is not None:
        raise LibOSValidationError("MCP Complete result contract is invalid")


def _validate_mcp_cli_input_required(selected: dict[str, Any]) -> None:
    _require_mcp_cli_exact_keys(
        selected,
        _MCP_CLI_INPUT_REQUIRED_KEYS,
        label="MCP InputRequired result",
    )
    _validate_mcp_cli_input_requests(selected.get("input_requests"))
    revision = selected.get("revision")
    respondable = selected.get("respondable")
    if type(revision) is not int or revision < 0 or type(respondable) is not bool:
        raise LibOSValidationError("MCP InputRequired result is invalid")
    _validate_mcp_cli_optional_strings(selected, ("expires_at",), label="InputRequired")
    human = (
        selected.get("human_request_id"),
        selected.get("human_revision"),
        selected.get("human_preview_sha256"),
    )
    if respondable:
        _validated_mcp_cli_string(
            selected.get("continuation_id"),
            label="continuation id",
        )
        _validate_mcp_cli_human_receipt(human)
    elif selected.get("continuation_id") != "" or human != (None, None, None):
        raise LibOSValidationError("MCP unsupported InputRequired result is invalid")


def _validate_mcp_cli_remote_task(selected: dict[str, Any]) -> None:
    _require_mcp_cli_exact_keys(
        selected,
        _MCP_CLI_REMOTE_TASK_KEYS,
        label="MCP RemoteTask result",
    )
    _validated_mcp_cli_string(selected.get("task_ref"), label="remote Task ref")
    if selected.get("status") not in _MCP_CLI_REMOTE_TASK_STATUSES:
        raise LibOSValidationError("MCP RemoteTask status is invalid")
    _validate_mcp_cli_optional_strings(
        selected,
        ("status_message", "created_at", "updated_at"),
        label="RemoteTask",
    )
    _validate_mcp_cli_input_requests(selected.get("input_requests"))
    for key in ("ttl_ms", "poll_interval_ms"):
        item = selected.get(key)
        if item is not None and (type(item) is not int or item < 0):
            raise LibOSValidationError("MCP RemoteTask timing is invalid")
    revision = selected.get("revision")
    if type(revision) is not int or revision < 0:
        raise LibOSValidationError("MCP RemoteTask revision is invalid")
    human = (
        selected.get("human_request_id"),
        selected.get("human_revision"),
        selected.get("human_preview_sha256"),
    )
    if selected.get("status") == "input_required":
        _validate_mcp_cli_human_receipt(human)
    elif human != (None, None, None):
        _validate_mcp_cli_human_receipt(human)


def _validate_mcp_cli_human_receipt(value: tuple[Any, Any, Any]) -> None:
    request_id, revision, preview = value
    _validated_mcp_cli_string(request_id, label="HumanRequest id")
    _validated_mcp_cli_revision(revision)
    _validated_mcp_cli_sha256(preview, label="Human preview SHA-256")


def _validate_mcp_cli_input_requests(value: Any) -> None:
    if not isinstance(value, list):
        raise LibOSValidationError("MCP input requests are invalid")
    for item in value:
        selected = _require_mcp_cli_exact_keys(
            item,
            _MCP_CLI_INPUT_REQUEST_KEYS,
            label="MCP input request",
        )
        _validated_mcp_cli_string(selected.get("request_id"), label="input request id")
        if selected.get("kind") not in _MCP_CLI_INPUT_REQUEST_KINDS:
            raise LibOSValidationError("MCP input request kind is invalid")
        if selected.get("mode") not in {None, "form", "url"}:
            raise LibOSValidationError("MCP input request mode is invalid")
        _validate_mcp_cli_optional_strings(
            selected,
            ("prompt", "inert_url"),
            label="input request",
        )
        if not isinstance(selected.get("schema"), dict):
            raise LibOSValidationError("MCP input request schema is invalid")


def _validate_mcp_cli_resource_contents(value: Any) -> None:
    selected = _require_mcp_cli_exact_keys(
        value,
        _MCP_CLI_RESOURCE_CONTENTS_KEYS,
        label="MCP Resource contents",
    )
    _validated_mcp_cli_string(selected.get("resource_id"), label="Resource id")
    if selected.get("provenance") != "untrusted_mcp_resource":
        raise LibOSValidationError("MCP Resource provenance is invalid")
    contents = selected.get("contents")
    if not isinstance(contents, list):
        raise LibOSValidationError("MCP Resource contents are invalid")
    for content in contents:
        _validate_mcp_cli_content(content)


def _validate_mcp_cli_prompt_result(value: Any) -> None:
    selected = _require_mcp_cli_exact_keys(
        value,
        _MCP_CLI_PROMPT_RESULT_KEYS,
        label="MCP Prompt result",
    )
    _validated_mcp_cli_string(selected.get("prompt_id"), label="Prompt id")
    _validate_mcp_cli_optional_strings(selected, ("description",), label="Prompt result")
    if selected.get("user_confirmation_required") is not True:
        raise LibOSValidationError("MCP Prompt result waived user confirmation")
    messages = selected.get("messages")
    if not isinstance(messages, list):
        raise LibOSValidationError("MCP Prompt messages are invalid")
    for message in messages:
        projected = _require_mcp_cli_exact_keys(
            message,
            _MCP_CLI_PROMPT_MESSAGE_KEYS,
            label="MCP Prompt message",
        )
        if projected.get("role") not in {"user", "assistant"}:
            raise LibOSValidationError("MCP Prompt role is invalid")
        if projected.get("provenance") != "untrusted_mcp_prompt":
            raise LibOSValidationError("MCP Prompt provenance is invalid")
        _validate_mcp_cli_content(projected.get("content"))


def _validate_mcp_cli_completion_result(value: Any) -> None:
    selected = _require_mcp_cli_exact_keys(
        value,
        _MCP_CLI_COMPLETION_RESULT_KEYS,
        label="MCP Completion result",
    )
    values = selected.get("values")
    if not isinstance(values, list) or any(type(item) is not str for item in values):
        raise LibOSValidationError("MCP Completion values are invalid")
    total = selected.get("total")
    if total is not None and (type(total) is not int or total < 0):
        raise LibOSValidationError("MCP Completion total is invalid")
    if type(selected.get("has_more")) is not bool:
        raise LibOSValidationError("MCP Completion has_more is invalid")


def _validate_mcp_cli_content(value: Any) -> None:
    if not isinstance(value, dict):
        raise LibOSValidationError("MCP content block is invalid")
    kind = value.get("kind")
    if kind == "text":
        selected = _require_mcp_cli_exact_keys(
            value,
            _MCP_CLI_TEXT_CONTENT_KEYS,
            label="MCP text content",
        )
        if type(selected.get("text")) is not str:
            raise LibOSValidationError("MCP text content is invalid")
    elif kind == "blob":
        selected = _require_mcp_cli_exact_keys(
            value,
            _MCP_CLI_BLOB_CONTENT_KEYS,
            label="MCP blob content",
        )
        _validate_mcp_cli_artifact(selected.get("artifact"))
    elif kind == "resource_link":
        selected = _require_mcp_cli_exact_keys(
            value,
            _MCP_CLI_RESOURCE_LINK_KEYS,
            label="MCP ResourceLink content",
        )
        _validated_mcp_cli_string(
            selected.get("resource_handle"),
            label="ResourceLink handle",
        )
        _validated_mcp_cli_string(selected.get("name"), label="ResourceLink name")
        _validate_mcp_cli_optional_strings(
            selected,
            ("title", "description", "mime_type"),
            label="ResourceLink",
        )
    else:
        raise LibOSValidationError("MCP content kind is invalid")
    _validate_mcp_cli_annotations(selected.get("annotations"))
    if not isinstance(selected.get("metadata"), dict):
        raise LibOSValidationError("MCP content metadata is invalid")


def _validate_mcp_cli_artifact(value: Any) -> None:
    if value is None:
        return
    selected = _require_mcp_cli_exact_keys(
        value,
        _MCP_CLI_ARTIFACT_RECEIPT_KEYS,
        label="MCP artifact receipt",
    )
    _validated_mcp_cli_string(selected.get("artifact_id"), label="artifact id")
    byte_length = selected.get("byte_length")
    if type(byte_length) is not int or byte_length < 0:
        raise LibOSValidationError("MCP artifact byte length is invalid")
    _validated_mcp_cli_sha256(selected.get("sha256"), label="artifact SHA-256")
    _validate_mcp_cli_optional_strings(selected, ("mime_type",), label="artifact")


def _mcp_cli_auth_result(value: Any, *, operation: str) -> dict[str, Any]:
    selected = _mcp_cli_mapping_result(value, operation=operation)
    _reject_mcp_cli_auth_secret_fields(selected)
    keys = set(selected)
    if {"profile_id", "status"} <= keys:
        if not keys <= _MCP_CLI_OAUTH_STATUS_KEYS:
            raise LibOSValidationError(
                f"MCP {operation} returned unsupported OAuth status fields"
            )
        _validate_mcp_cli_oauth_status(selected, operation=operation)
        return selected
    if _MCP_CLI_OAUTH_CHALLENGE_KEYS <= keys:
        if keys != _MCP_CLI_OAUTH_CHALLENGE_KEYS:
            raise LibOSValidationError(
                f"MCP {operation} returned unsupported OAuth challenge fields"
            )
        _validate_mcp_cli_oauth_challenge(selected, operation=operation)
        return selected
    raise LibOSValidationError(f"MCP {operation} returned an invalid OAuth result")


def _validate_mcp_cli_oauth_status(
    selected: dict[str, Any],
    *,
    operation: str,
) -> None:
    _validated_mcp_cli_string(selected.get("profile_id"), label="OAuth profile id")
    status = selected.get("status")
    if type(status) is not str or status not in _MCP_CLI_OAUTH_STATUS_VALUES:
        raise LibOSValidationError(f"MCP {operation} returned an invalid OAuth status")
    for key in ("issuer", "resource", "expires_at"):
        item = selected.get(key)
        if item is not None:
            _validated_mcp_cli_public_string(item, label=f"OAuth {key}")
    scopes = selected.get("scopes", [])
    if not isinstance(scopes, list):
        raise LibOSValidationError(f"MCP {operation} returned invalid OAuth scopes")
    _validated_mcp_cli_strings(scopes, label="OAuth scope", allow_empty=True)
    principal_sha256 = selected.get("principal_sha256")
    if principal_sha256 is not None:
        _validated_mcp_cli_sha256(
            principal_sha256,
            label="OAuth principal SHA-256",
        )


def _validate_mcp_cli_oauth_challenge(
    selected: dict[str, Any],
    *,
    operation: str,
) -> None:
    for key in _MCP_CLI_OAUTH_CHALLENGE_KEYS:
        try:
            _validated_mcp_cli_public_string(
                selected[key],
                label=f"OAuth {key}",
            )
        except LibOSValidationError:
            raise LibOSValidationError(
                f"MCP {operation} returned an invalid OAuth challenge"
            ) from None


def _reject_mcp_cli_auth_secret_fields(value: Any) -> None:
    forbidden = {
        "accesstoken",
        "refreshtoken",
        "idtoken",
        "token",
        "clientsecret",
        "secret",
        "authorizationcode",
        "codeverifier",
        "pkceverifier",
        "callbackurl",
        "rawstate",
        "state",
        "clientassertion",
    }
    pending = [value]
    while pending:
        selected = pending.pop()
        if isinstance(selected, dict):
            for key, item in selected.items():
                normalized = str(key).casefold().replace("_", "").replace("-", "")
                if normalized in forbidden:
                    raise LibOSValidationError(
                        "MCP OAuth result contained a forbidden secret field"
                    )
                pending.append(item)
        elif isinstance(selected, list):
            pending.extend(selected)


def _run_mcp_dx_command(runtime: Runtime, args: argparse.Namespace) -> dict[str, Any]:
    from agent_libos.mcp.dx import (
        MCP_DX_IMPORT_MAX_BYTES,
        CandidateMcpProbeAdapter,
        McpDxConfirmation,
        McpDxManagerAdapter,
        approve_scaffold_candidate,
        doctor_manifest_text,
        export_registry_bundle,
        import_one_from_bundle,
        plan_import_bundle,
        probe_manifest,
        scaffold_manifest_candidate,
        validate_manifest_text,
    )
    from agent_libos.utils.yaml_loader import load_yaml_mapping

    adapter = McpDxManagerAdapter(runtime.mcp)
    command = args.mcp_command
    if command == "validate":
        return validate_manifest_text(
            adapter,
            _read_mcp_cli_text(
                args.manifest,
                max_bytes=adapter.manifest_max_bytes,
                label="MCP manifest",
            ),
        ).to_jsonable()
    if command == "doctor":
        return doctor_manifest_text(
            adapter,
            _read_mcp_cli_text(
                args.manifest,
                max_bytes=adapter.manifest_max_bytes,
                label="MCP manifest",
            ),
        ).to_jsonable()
    if command == "probe":
        confirmation = McpDxConfirmation(
            confirmed=args.mcp_confirmed is True,
            actor=args.reviewer,
            reason=args.reason,
        )
        manifest_text = _read_mcp_cli_text(
            args.manifest,
            max_bytes=adapter.manifest_max_bytes,
            label="MCP candidate probe manifest",
        )
        _preflight_mcp_cli_oauth_manifest(runtime, args, manifest_text)
        _bind_mcp_cli_oauth_profile(runtime, args)
        return probe_manifest(
            adapter,
            manifest_text,
            probe_adapter=CandidateMcpProbeAdapter(adapter),
            confirmation=confirmation,
        ).to_jsonable()
    if command == "scaffold":
        confirmation = McpDxConfirmation(
            confirmed=args.mcp_confirmed is True,
            actor=args.reviewer,
            reason=args.reason,
        )
        if args.mcp_scaffold_command == "create":
            base = load_yaml_mapping(
                _read_mcp_cli_text(
                    args.base_manifest,
                    max_bytes=adapter.manifest_max_bytes,
                    label="MCP scaffold base manifest",
                )
            )
            catalog = _read_mcp_cli_json_file(
                args.catalog_json,
                max_bytes=MCP_DX_IMPORT_MAX_BYTES,
                label="MCP scaffold catalog",
            )
            (
                tools,
                resources,
                resource_templates,
                prompts,
                manifest_sha256,
                scope,
                complete,
            ) = _mcp_cli_catalog_fields(catalog)
            return scaffold_manifest_candidate(
                adapter,
                base,
                tools,
                live_resources=resources,
                live_resource_templates=resource_templates,
                live_prompts=prompts,
                probe_manifest_sha256=manifest_sha256,
                confirmation=confirmation,
                catalog_scope=scope,
                complete=complete,
            )
        if args.mcp_scaffold_command == "approve":
            candidate = _read_mcp_cli_json_file(
                args.candidate_json,
                max_bytes=MCP_DX_IMPORT_MAX_BYTES,
                label="MCP scaffold candidate",
            )
            if not isinstance(candidate, dict):
                raise LibOSValidationError("MCP scaffold candidate must be an object")
            return approve_scaffold_candidate(
                adapter,
                candidate,
                confirmation=confirmation,
            )
        raise LibOSValidationError(
            f"unknown mcp scaffold command: {args.mcp_scaffold_command}"
        )
    if command == "export":
        return export_registry_bundle(adapter, server_ids=args.servers)
    if command == "import":
        raw = _read_mcp_cli_bytes(
            args.bundle_json,
            max_bytes=MCP_DX_IMPORT_MAX_BYTES,
            label="MCP import bundle",
        )
        if args.mcp_import_command == "plan":
            return plan_import_bundle(adapter, raw).to_jsonable()
        if args.mcp_import_command == "apply":
            confirmation = McpDxConfirmation(
                confirmed=args.mcp_confirmed is True,
                actor=args.reviewer,
                reason=args.reason,
            )
            return import_one_from_bundle(
                adapter,
                raw,
                server_id=args.server_id,
                confirmation=confirmation,
                actor="mcp-cli-import",
                require_capability=False,
            )
        raise LibOSValidationError(
            f"unknown mcp import command: {args.mcp_import_command}"
        )
    raise LibOSValidationError(f"unknown MCP DX command: {command}")


def _mcp_cli_path(value: str) -> Path:
    selected = Path(value).expanduser()
    if not selected.is_absolute():
        selected = Path.cwd() / selected
    return selected.resolve()


def _read_mcp_cli_bytes(path: str, *, max_bytes: int, label: str) -> bytes:
    selected = _mcp_cli_path(path)
    try:
        with selected.open("rb") as stream:
            payload = stream.read(max_bytes + 1)
    except OSError:
        raise LibOSValidationError(f"{label} cannot be read") from None
    if len(payload) > max_bytes:
        raise LibOSValidationError(f"{label} exceeds max bytes={max_bytes}")
    return payload


def _read_mcp_cli_text(path: str, *, max_bytes: int, label: str) -> str:
    payload = _read_mcp_cli_bytes(path, max_bytes=max_bytes, label=label)
    try:
        return payload.decode("utf-8")
    except UnicodeDecodeError:
        raise LibOSValidationError(f"{label} must be valid UTF-8") from None


def _read_mcp_cli_json_file(path: str, *, max_bytes: int, label: str) -> Any:
    try:
        return bounded_json_loads(
            _read_mcp_cli_bytes(path, max_bytes=max_bytes, label=label),
            max_bytes=max_bytes,
        )
    except ValueError:
        raise LibOSValidationError(f"{label} must be strict bounded JSON") from None


def _mcp_cli_catalog_fields(
    value: Any,
) -> tuple[
    list[Any],
    list[Any],
    list[Any],
    list[Any],
    str,
    str,
    bool,
]:
    if not isinstance(value, dict):
        raise LibOSValidationError(
            "MCP scaffold catalog must be a probe report object with completeness evidence"
        )
    tools = value.get("tools")
    if not isinstance(tools, list):
        raise LibOSValidationError("MCP scaffold catalog tools must be an array")
    catalogs: list[list[Any]] = []
    for name in ("resources", "resource_templates", "prompts"):
        selected = value.get(name, [])
        if not isinstance(selected, list):
            raise LibOSValidationError(
                f"MCP scaffold catalog {name} must be an array"
            )
        catalogs.append(selected)
    manifest_sha256 = _validated_mcp_cli_sha256(
        value.get("manifest_sha256"),
        label="scaffold probe manifest SHA-256",
    )
    scope = value.get("catalog_scope")
    if type(scope) is not str:
        raise LibOSValidationError("MCP scaffold catalog scope must be a string")
    return (
        tools,
        catalogs[0],
        catalogs[1],
        catalogs[2],
        manifest_sha256,
        scope,
        value.get("complete") is True,
    )


def _add_modules_parser_args(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="modules_command", required=True)
    list_parser = sub.add_parser("list", help="List loaded startup runtime modules")
    list_parser.add_argument("--limit", type=int)
    inspect = sub.add_parser("inspect", help="Inspect one loaded startup runtime module")
    inspect.add_argument("module_id")
    verify = sub.add_parser("verify", help="Verify a module manifest without loading it")
    verify.add_argument("path")


def _run_modules_command(runtime: Runtime, args: argparse.Namespace) -> dict[str, Any] | list[dict[str, Any]]:
    command = args.modules_command
    if command == "list":
        return runtime.modules.list_modules(limit=args.limit)
    if command == "inspect":
        return runtime.modules.inspect_module(args.module_id)
    if command == "verify":
        return runtime.modules.verify_manifest(
            args.path,
            trusted_modules=args.trusted_module,
            trusted_sha256=args.trusted_module_sha256,
        )
    raise SystemExit(f"unknown modules command: {command}")


def _capability_spec_from_args(args: argparse.Namespace) -> CapabilitySpec:
    return CapabilitySpec(
        resource=args.resource,
        rights={str(right) for right in args.rights},
        effect=CapabilityEffect(args.effect),
        constraints=_parse_json_mapping(args.constraints_json, "--constraints-json"),
        metadata=_parse_json_mapping(args.metadata_json, "--metadata-json"),
        expires_at=args.expires_at,
        uses_remaining=args.uses_remaining,
        delegable=args.delegable,
        revocable=args.revocable,
    )


def _message_cli_summary(message: ProcessMessage) -> dict[str, Any]:
    return {
        "message_id": message.message_id,
        "sender": message.sender,
        "recipient_pid": message.recipient_pid,
        "kind": message.kind.value,
        "channel": message.channel,
        "correlation_id": message.correlation_id,
        "reply_to": message.reply_to,
        "subject": message.subject,
        "body": message.body,
        "payload": message.payload,
        "status": message.status.value,
        "created_at": message.created_at,
    }


def _single_active_process_pid(runtime: Runtime) -> str | None:
    active = [process.pid for process in runtime.process.list() if process.status not in _TERMINAL_PROCESS_STATUSES]
    return active[0] if len(active) == 1 else None


def _redirect_human_output_to_stderr(runtime: Runtime) -> None:
    provider = runtime.substrate.human
    if hasattr(provider, "output_sink"):
        provider.output_sink = lambda message: print(message, file=sys.stderr, flush=True)


def _start_interactive_input_thread(
    loop: asyncio.AbstractEventLoop,
    queue: asyncio.Queue[str | None],
    stop: threading.Event,
) -> None:
    def worker() -> None:
        while not stop.is_set():
            print("agent-libos> ", end="", file=sys.stderr, flush=True)
            line = sys.stdin.readline()
            if line == "":
                _enqueue_interactive_line(loop, queue, None)
                return
            _enqueue_interactive_line(loop, queue, line.rstrip("\r\n"))

    threading.Thread(target=worker, name="agent-libos-cli-input", daemon=True).start()


def _enqueue_interactive_line(
    loop: asyncio.AbstractEventLoop,
    queue: asyncio.Queue[str | None],
    line: str | None,
) -> None:
    try:
        loop.call_soon_threadsafe(queue.put_nowait, line)
    except RuntimeError:
        pass


def _print_interactive_help(target_pid: str) -> None:
    print(
        (
            f"Interactive human input target: {target_pid}\n"
            "Plain text sends a normal message, or answers the currently displayed Human request.\n"
            "Process commands: /message <text>, /interrupt <text>, /pid <pid>, /stop, /retry, /restart <new task>, /diff [turn], /help, /exit.\n"
            "Displayed-request commands: /answer <text>, /approve, /reject, /allow, /ask."
        ),
        file=sys.stderr,
        flush=True,
    )


def _drain_interactive_queue(
    runtime: Runtime,
    queue: asyncio.Queue[str | None],
    state: dict[str, Any],
    human: str,
    channel: str,
    posted: list[dict[str, Any]],
) -> str | None:
    command: str | None = None
    while True:
        try:
            line = queue.get_nowait()
        except asyncio.QueueEmpty:
            return command
        command = _handle_interactive_line(runtime, line, state, human, channel, posted)
        if command in {"exit", "eof"}:
            return command


def _handle_interactive_line(
    runtime: Runtime,
    line: str | None,
    state: dict[str, Any],
    human: str,
    channel: str,
    posted: list[dict[str, Any]],
) -> str | None:
    if line is None:
        return "eof"
    try:
        handled = _handle_interactive_human_response(
            runtime,
            line,
            human,
            shown_request_id=state.get("shown_request_id"),
            shown_request_revision=state.get("shown_request_revision"),
            shown_preview_sha256=state.get("shown_preview_sha256"),
        )
    except LibOSValidationError as exc:
        if not _is_interactive_approval_fence_conflict(exc):
            raise
        print(
            "The displayed approval changed before the response was committed; "
            "review the refreshed request and respond again.",
            file=sys.stderr,
            flush=True,
        )
        _clear_interactive_human_fence(state)
        return None
    if handled:
        if (
            _interactive_input_request_by_id(
                runtime,
                human,
                str(state.get("shown_request_id") or ""),
            )
            is None
        ):
            _clear_interactive_human_fence(state)
        return None
    parsed = _parse_interactive_line(line)
    command = parsed.get("command")
    if command is None:
        return None
    if command == "exit":
        return "exit"
    if command == "help":
        _print_interactive_help(state["pid"])
        return None
    if command == "pid":
        pid = str(parsed["pid"])
        runtime.process.get(pid)
        state["pid"] = pid
        _clear_interactive_human_fence(state)
        print(f"Target process: {pid}", file=sys.stderr, flush=True)
        return None
    if _coding_cli_command(runtime, parsed, state, human, channel):
        return None
    if command == "message":
        if runtime.process.get(state["pid"]).status in _TERMINAL_PROCESS_STATUSES:
            print("Process stopped. Use /restart <new task>.", file=sys.stderr, flush=True)
            return None
        kind = ProcessMessageKind(str(parsed["kind"]))
        journal = state.get("journal")
        send = journal.send if journal else runtime.human.send_process_message
        try:
            message = send(
                state["pid"],
                str(parsed["body"]),
                kind=kind,
                human=human,
                channel=channel,
                payload={"source": "cli.interactive"},
            )
        except WorkbenchInputError as exc:
            print(str(exc), file=sys.stderr, flush=True)
            return None
        summary = _message_cli_summary(message)
        posted.append(summary)
        print(f"Sent {message.kind.value} message {message.message_id} -> {message.recipient_pid}", file=sys.stderr, flush=True)
        return None
    return None


def _coding_cli_command(runtime, parsed, state, human, channel) -> bool:
    command = parsed["command"]
    if command == "retry":
        if not retry_model(runtime, state["pid"]):
            print("No interrupted model request to retry.", file=sys.stderr, flush=True)
        return True
    if command == "diff":
        journal = state.get("journal")
        try:
            detail = journal.review(state["pid"], parsed["body"]) if journal else "No coding turn selected"
        except (LibOSError, UnicodeError):
            detail = "Turn review protected or unavailable"
        print(detail, file=sys.stderr, flush=True)
        return True
    if command == "restart":
        try:
            # A handoff or stop can share an input batch with /restart.
            # Seal its patch before the new PID begins changing the workspace.
            journal = state.get("journal")
            previous = journal.observe(state["pid"]) if journal else None
            pid = restart_coding(runtime, state["pid"], parsed["body"], human, channel)
        except ProcessTerminalCleanupRequired:
            if runtime.process.get(state["pid"]).status in _TERMINAL_PROCESS_STATUSES:
                state["stopped"] = state["announced"] = state["pid"]
            print("Process cleanup is incomplete. Retry /restart <new task>.", file=sys.stderr, flush=True)
            return True
        except LibOSValidationError as exc:
            print(str(exc), file=sys.stderr, flush=True)
            return True
        except (ProcessError, OSError):
            print("Restart did not complete. Retry /restart <new task>.", file=sys.stderr, flush=True)
            return True
        if previous and previous.status == "running":
            # A matching mailbox wait can precede a report. Restart cancels
            # that PID even though the old turn never reached a handoff.
            journal.observe(previous.pid)
        state["pid"] = pid
        _clear_interactive_human_fence(state)
        print(f"Restarted with process {pid}", file=sys.stderr, flush=True)
        return True
    if command == "stop":
        target = runtime.process.get(state["pid"])
        try:
            stopped = stop_coding(runtime, target, human, channel)
        except ProcessError:
            if runtime.process.get(target.pid).status in _TERMINAL_PROCESS_STATUSES:
                state["stopped"] = state["announced"] = target.pid
            print("Stop did not complete. Retry /stop to finish cleanup.", file=sys.stderr, flush=True)
            return True
        if not stopped:
            print("No active coding turn to stop.", file=sys.stderr, flush=True)
            return True
        state["stopped"] = target.pid
        if journal := state.get("journal"):
            journal.observe(target.pid)
        return True
    return False


def _parse_interactive_line(line: str) -> dict[str, Any]:
    stripped = line.strip()
    if not stripped:
        return {}
    if not stripped.startswith("/"):
        return {"command": "message", "kind": ProcessMessageKind.NORMAL.value, "body": stripped}
    command, _, rest = stripped[1:].partition(" ")
    command = command.lower()
    body = rest.strip()
    if command in {"exit", "quit", "q"}:
        return {"command": "exit"}
    if command in {"help", "h", "?"}:
        return {"command": "help"}
    if command == "diff":
        return {"command": "diff", "body": body}
    if command == "restart":
        if not body:
            print("Use /restart <new task>.", file=sys.stderr, flush=True)
            return {}
        return {"command": "restart", "body": body}
    if command == "stop":
        return {"command": "stop"}
    if command == "retry" and not body:
        return {"command": "retry"}
    if command in {"pid", "target"}:
        if not body:
            raise SystemExit("/pid requires a process id")
        return {"command": "pid", "pid": body}
    if command in {"interrupt", "i"}:
        return {
            "command": "message",
            "kind": ProcessMessageKind.INTERRUPT.value,
            "body": body or "Human requested attention.",
        }
    if command in {"message", "m"}:
        return {"command": "message", "kind": ProcessMessageKind.NORMAL.value, "body": body}
    print(f"Unknown interactive command: /{command}. Type /help for commands.", file=sys.stderr, flush=True)
    return {}


def _process_interactive_terminal_outputs(runtime: Runtime, human: str) -> list[Any]:
    processed: list[Any] = []
    while True:
        pending = runtime.human.pending(human=human)
        if not pending or pending[0].payload.get("type") != "output":
            return processed
        processed.append(runtime.human.process_next_terminal(human=human))


def _show_pending_interactive_human_request(runtime: Runtime, human: str, state: dict[str, Any]) -> None:
    retained_release_id = state.get("pending_release_request_id")
    request = _interactive_input_request_by_id(
        runtime,
        human,
        retained_release_id,
    )
    if request is None:
        state["pending_release_request_id"] = ""
        request = _first_interactive_input_request(runtime, human)
    if request is None:
        _clear_interactive_human_fence(state)
        return
    if state.get("shown_request_id") == request.request_id:
        return
    request_type = str(request.payload.get("type") or "approval")
    if request_type == "permission_request":
        suffix = "Reply a=always allow, d=always deny, e=ask each time."
    elif request_type == "question":
        suffix = "Reply with the answer text."
    else:
        suffix = "Reply y/yes to approve, n/no to reject."
    try:
        response_fence = runtime.human.present_terminal_request(request, suffix=suffix)
    except HumanApprovalRequired as exc:
        # The protected Human Sink created a metadata-only release request.
        # Retain the exact prerequisite because bounded pending-request windows
        # are allowed to omit a newly-created release behind older requests.
        state["pending_release_request_id"] = exc.request_id
        _clear_interactive_human_fence(state)
        return
    state["shown_request_id"] = request.request_id
    state["shown_request_revision"] = response_fence.get("expected_revision")
    state["shown_preview_sha256"] = response_fence.get("preview_sha256", "")


def _handle_interactive_human_response(
    runtime: Runtime,
    line: str,
    human: str,
    *,
    shown_request_id: str | None,
    shown_request_revision: int | None = None,
    shown_preview_sha256: str | None = None,
) -> bool:
    stripped = line.strip()
    if not stripped or stripped.startswith(("/message", "/m", "/interrupt", "/i", "/pid", "/target", "/help", "/exit", "/quit", "/restart", "/stop", "/diff")):
        return False
    request = _interactive_input_request_by_id(
        runtime,
        human,
        shown_request_id,
    )
    if request is None:
        return False
    response = _interactive_response_text(stripped)
    if response is None:
        return False
    request_type = request.payload.get("type")
    response_fence: dict[str, Any] = {}
    if request_type == "external_operation_approval":
        response_fence = {
            "expected_revision": shown_request_revision,
            "preview_sha256": shown_preview_sha256,
        }
    if request_type == "question":
        runtime.human.approve(
            request.request_id,
            {"approved": True, "answer": response, "source": "interactive_cli"},
            responder=f"human:{human}",
        )
        print(f"Answered human request {request.request_id}", file=sys.stderr, flush=True)
        return True
    if request_type == "permission_request":
        policy = _interactive_permission_policy(response)
        if policy is None:
            print(
                "Permission response must be /allow, /ask, or /reject; request remains pending.",
                file=sys.stderr,
                flush=True,
            )
            return True
        decision = {"policy": policy, "source": "interactive_cli"}
        if policy == CapabilityManager.ALWAYS_DENY:
            runtime.human.reject(request.request_id, {"approved": False, **decision}, responder=f"human:{human}")
        else:
            runtime.human.approve(request.request_id, {"approved": True, **decision}, responder=f"human:{human}")
        print(f"Resolved permission request {request.request_id} with policy={policy}", file=sys.stderr, flush=True)
        return True
    normalized = response.strip().lower()
    if normalized in {"y", "yes", "approve", "approved"}:
        approved = True
    elif normalized in {"n", "no", "reject", "rejected", "deny", "denied"}:
        approved = False
    else:
        print(
            "Approval response must be /approve or /reject; request remains pending.",
            file=sys.stderr,
            flush=True,
        )
        return True
    if approved:
        settled = runtime.human.approve(
            request.request_id,
            {"approved": True, "source": "interactive_cli"},
            responder=f"human:{human}",
            **response_fence,
        )
        settled_decision = getattr(settled, "decision", None)
        if (
            getattr(settled, "status", None) is HumanRequestStatus.REJECTED
            and isinstance(settled_decision, dict)
            and settled_decision.get("source") == "machine_policy"
        ):
            print(
                f"Host policy rejected human request {request.request_id}",
                file=sys.stderr,
                flush=True,
            )
            return True
    else:
        runtime.human.reject(
            request.request_id,
            {"approved": False, "source": "interactive_cli"},
            responder=f"human:{human}",
            **response_fence,
        )
    print(f"{'Approved' if approved else 'Rejected'} human request {request.request_id}", file=sys.stderr, flush=True)
    return True


def _clear_interactive_human_fence(state: dict[str, Any]) -> None:
    state["shown_request_id"] = ""
    state["shown_request_revision"] = None
    state["shown_preview_sha256"] = ""


def _is_interactive_approval_fence_conflict(exc: LibOSValidationError) -> bool:
    message = str(exc)
    return message.startswith("human request revision conflict:") or message == (
        "external operation approval preview changed"
    )


def _interactive_response_text(stripped: str) -> str | None:
    if not stripped.startswith("/"):
        return stripped
    command, _, rest = stripped[1:].partition(" ")
    command = command.lower()
    if command in {"answer", "reply"}:
        return rest
    if command in {"approve", "yes", "y"}:
        return "yes"
    if command in {"reject", "deny", "no", "n"}:
        return "no"
    if command in {"allow", "always-allow", "always_allow"}:
        return "always_allow"
    if command in {"ask", "ask-each-time", "ask_each_time"}:
        return "ask_each_time"
    return None


def _interactive_permission_policy(answer: str) -> str | None:
    normalized = answer.strip().lower()
    return {
        "a": CapabilityManager.ALWAYS_ALLOW,
        "allow": CapabilityManager.ALWAYS_ALLOW,
        "always_allow": CapabilityManager.ALWAYS_ALLOW,
        "yes": CapabilityManager.ALWAYS_ALLOW,
        "y": CapabilityManager.ALWAYS_ALLOW,
        "e": CapabilityManager.ASK_EACH_TIME,
        "ask": CapabilityManager.ASK_EACH_TIME,
        "each": CapabilityManager.ASK_EACH_TIME,
        "ask_each_time": CapabilityManager.ASK_EACH_TIME,
        "d": CapabilityManager.ALWAYS_DENY,
        "deny": CapabilityManager.ALWAYS_DENY,
        "always_deny": CapabilityManager.ALWAYS_DENY,
        "no": CapabilityManager.ALWAYS_DENY,
        "n": CapabilityManager.ALWAYS_DENY,
    }.get(normalized)


def _first_interactive_input_request(runtime: Runtime, human: str) -> Any | None:
    pending = [
        request
        for request in runtime.human.pending(human=human)
        if request.payload.get("type") != "output"
        and not _is_terminal_retry_fence_view(request)
    ]
    return next(
        (
            request
            for request in pending
            if request.payload.get("type") == "data_release_approval"
        ),
        pending[0] if pending else None,
    )


def _interactive_input_request_by_id(
    runtime: Runtime,
    human: str,
    request_id: str | None,
) -> Any | None:
    """Resolve only the still-pending request that the CLI retained or showed."""

    if not request_id:
        return None
    try:
        request = runtime.human.get(request_id)
    except NotFound:
        return None
    if (
        request.human != human
        or request.status is not HumanRequestStatus.PENDING
        or request.payload.get("type") == "output"
        or _is_terminal_retry_fence_view(request)
    ):
        return None
    return request


def _is_terminal_retry_fence_view(request: Any) -> bool:
    """Keep ambiguous-provider fences out of interactive provider paths."""

    decision = getattr(request, "decision", None)
    if not isinstance(decision, dict):
        return False
    return bool(
        {
            "provider_outcome",
            "automatic_retry_disabled",
            "manual_recovery_required",
            "process_reconciliation_required",
        }.intersection(decision)
    )


def _process_cli_summary(process: Any) -> dict[str, Any]:
    return {
        "pid": process.pid,
        "image": process.image_id,
        **process_state_to_mapping(
            process.status.value,
            process.wait_state,
            process.outcome,
            process.state_generation,
        ),
        "goal_oid": process.goal_oid,
        "working_directory": process.working_directory,
        "active_tools": sorted(process.tool_table),
    }


def _request_demo_write_approval(
    runtime: Runtime,
    *,
    pid: str,
    human: str,
    resource: str,
) -> str:
    runtime.capability.set_permission_policy(
        subject=pid,
        resource=resource,
        rights=[CapabilityRight.WRITE],
        policy=CapabilityManager.ASK_EACH_TIME,
        issued_by="demo.host",
    )
    try:
        runtime.filesystem.write_text(
            pid,
            DEMO_PATCH_PREVIEW_PATH,
            DEMO_PATCH_PREVIEW_CONTENT,
            overwrite=True,
        )
    except HumanApprovalRequired as exc:
        pending = runtime.human.pending(human=human)
        if len(pending) != 1 or pending[0].request_id != exc.request_id:
            raise RuntimeError(
                "demo expected one exact pending filesystem approval"
            ) from exc
        return exc.request_id
    raise RuntimeError("demo filesystem write did not require Human approval")


def run_demo(runtime: Runtime) -> dict[str, Any]:
    runtime_defaults = runtime.config.runtime
    tool_sequence: list[dict[str, Any]] = []
    root = runtime.process.spawn(
        image=runtime_defaults.coding_image_id,
        goal={"text": "Fix failing tests in this repository"},
    )
    log = """
    =========================== FAILURES ===========================
    FAILED tests/test_math.py::test_add - AssertionError: assert 5 == 4
    E   AssertionError: assert 5 == 4
    ==================== 1 failed, 3 passed in 0.12s ====================
    """.strip()
    log_handle = runtime.memory.create_object(
        pid=root,
        object_type=ObjectType.ERROR_TRACE,
        payload={"log": log},
        metadata=ObjectMetadata(title="pytest failure log", tags=["pytest", "failure"]),
    )
    root_proc = runtime.process.get(root)
    assert root_proc.memory_view is not None
    runtime.store.append_process_memory_roots(root, [log_handle])

    worker = runtime.process.fork(
        parent=root,
        goal={"text": "Analyze the pytest failure log"},
        memory_view=MemoryViewSpec(roots=[log_handle], mode=ViewMode.READ_ONLY),
        mode=ForkMode.WORKER,
    )
    parse_tool = runtime.tools.resolve("parse_pytest_log")
    parsed = runtime.tools.call(worker, parse_tool, {"log": log})
    tool_sequence.append(_tool_call_summary("parse_pytest_log", worker, parsed))
    runtime.process.exit(worker, parsed.result_handle)
    worker_result = runtime.process.wait(root, worker)
    if worker_result.result is not None:
        root_proc = runtime.process.get(root)
        if root_proc.memory_view is not None:
            runtime.store.append_process_memory_roots(root, [worker_result.result])

    jit_source = """
export function run(args, libos) {
  const log = String(args.log ?? "");
  const names = [];
  for (const rawLine of log.split("\\n")) {
    const line = rawLine.trim();
    if (line.startsWith("FAILED ")) {
      names.push(line.split(/\\s+/)[1]);
    }
  }
  return { tests: names, count: names.length };
}
""".strip()
    candidate = runtime.tools.propose(
        root,
        {
            "name": "extract_failed_tests",
            "description": "Extract failed pytest node ids.",
            "input_schema": {"type": "object", "properties": {"log": {"type": "string"}}},
            "output_schema": {"type": "object"},
        },
        source_code=jit_source,
        tests=[{"args": {"log": log}, "expected": {"tests": ["tests/test_math.py::test_add"], "count": 1}}],
    )
    validation = runtime.tools.validate(candidate)
    jit_tool = runtime.tools.register(root, candidate) if validation.ok else None
    jit_result = runtime.tools.call(root, jit_tool, {"log": log}) if jit_tool is not None else None
    if jit_result is not None:
        tool_sequence.append(_tool_call_summary("extract_failed_tests", root, jit_result))

    checkpoint = runtime.checkpoint.checkpoint(root, "before high-risk patch application")
    write_args = {
        "path": DEMO_PATCH_PREVIEW_PATH,
        "content": DEMO_PATCH_PREVIEW_CONTENT,
        "overwrite": True,
    }
    denied_without_filesystem = runtime.tools.call(root, "write_text_file", write_args)
    tool_sequence.append(_tool_call_summary("write_text_file", root, denied_without_filesystem))
    if denied_without_filesystem.ok:
        raise RuntimeError("demo expected write_text_file to fail before filesystem write capability was granted")

    filesystem_resource = runtime.filesystem.resource_for(DEMO_PATCH_PREVIEW_PATH)
    approval_request = _request_demo_write_approval(
        runtime,
        pid=root,
        human=runtime_defaults.default_human,
        resource=filesystem_resource,
    )
    pending_approval = runtime.human.get(approval_request)
    approval_preview = runtime.human.canonical_approval_preview(pending_approval)
    runtime.human.approve(
        approval_request,
        {"approved": True, "reason": "demo filesystem write approval"},
        expected_revision=pending_approval.revision,
        preview_sha256=approval_preview.canonical_sha256(),
    )
    approved_call = runtime.tools.call(root, "write_text_file", write_args)
    tool_sequence.append(_tool_call_summary("write_text_file", root, approved_call))
    target = runtime.workspace_root / DEMO_PATCH_PREVIEW_PATH
    target_exists = target.exists()
    target_content_matches = target_exists and target.read_text(encoding="utf-8") == DEMO_PATCH_PREVIEW_CONTENT
    if not approved_call.ok or not target_content_matches:
        raise RuntimeError("demo write_text_file contract failed")

    audit_records = runtime.audit.trace()
    audit_summary = dict(Counter(record.action for record in audit_records))
    report_payload = {
        "summary": (
            "Analyzed a failing pytest log, extracted the failed test, checkpointed before the write, "
            "verified filesystem denial before external-resource authorization, requested human approval for workspace write, "
            "and wrote a patch preview file."
        ),
        "problem": {
            "failed_test": "tests/test_math.py::test_add",
            "assertion": "AssertionError: assert 5 == 4",
            "source": "synthetic pytest failure log",
        },
        "evidence": [
            {"kind": "pytest_log", "oid": log_handle.oid, "title": "pytest failure log"},
            {
                "kind": "worker_parse_result",
                "oid": worker_result.result.oid if worker_result.result else None,
                "payload": parsed.payload,
            },
            {
                "kind": "jit_extract_result",
                "payload": jit_result.payload if jit_result else None,
                "validation_ok": validation.ok,
                "validation_errors": validation.errors,
            },
            {"kind": "filesystem_denial", "payload": denied_without_filesystem.payload, "error": denied_without_filesystem.error},
        ],
        "tool_sequence": tool_sequence,
        "authorization": {
            "filesystem_write_approval_request": approval_request,
            "filesystem_write_resource": filesystem_resource,
            "filesystem_write_granted_by": runtime_defaults.default_human_actor,
            "filesystem_write_denied_before_grant": {
                "ok": denied_without_filesystem.ok,
                "error": denied_without_filesystem.error,
            },
        },
        "external_side_effects": [
            {
                "adapter": "filesystem",
                "action": "write_text",
                "path": DEMO_PATCH_PREVIEW_PATH,
                "bytes_written": approved_call.payload.get("bytes_written") if isinstance(approved_call.payload, dict) else None,
                "audit_action": "primitive.filesystem.write_text",
            }
        ],
        "checkpoint": checkpoint,
        "write_result": _tool_call_summary("write_text_file", root, approved_call),
        "target_file": {
            "path": DEMO_PATCH_PREVIEW_PATH,
            "exists": target_exists,
            "content_matches": target_content_matches,
        },
        "audit_summary": audit_summary,
        "limits": "This demo writes a patch preview only; it is not a production automatic repair system.",
        "next_steps": [
            "Review the patch preview.",
            "Add real repository tests for the suspected math assertion.",
            "Implement policy decisions for side-effect tools before expanding external adapters.",
        ],
    }
    report_handle = runtime.memory.create_object(
        pid=root,
        object_type=ObjectType.SUMMARY,
        payload=report_payload,
        metadata=ObjectMetadata(title="coding-agent demo final report", tags=["demo", "report"]),
    )
    runtime.process.exit(root, report_handle)
    final_audit_records = runtime.audit.trace()
    final_audit_summary = dict(Counter(record.action for record in final_audit_records))
    return {
        "root": root,
        "worker": worker,
        "worker_result_oid": worker_result.result.oid if worker_result.result else None,
        "jit_candidate": candidate,
        "jit_validation_ok": validation.ok,
        "jit_validation_errors": validation.errors,
        "jit_result": jit_result.payload if jit_result else None,
        "approval_request": approval_request,
        "filesystem_write_denial": _tool_call_summary("write_text_file", root, denied_without_filesystem),
        "checkpoint": checkpoint,
        "tool_sequence": tool_sequence,
        "write_result": _tool_call_summary("write_text_file", root, approved_call),
        "write_path": DEMO_PATCH_PREVIEW_PATH,
        "target_file_exists": target_exists,
        "target_file_content_matches": target_content_matches,
        "final_report_oid": report_handle.oid,
        "final_report": report_payload,
        "audit_records": len(final_audit_records),
        "audit_summary": final_audit_summary,
    }


def _tool_call_summary(tool: str, pid: str, result: ToolCallResult) -> dict[str, Any]:
    return {
        "pid": pid,
        "tool": tool,
        "ok": result.ok,
        "tool_id": result.tool_id,
        "call_id": result.call_id,
        "result_oid": result.result_handle.oid if result.result_handle else None,
        "payload": result.payload,
        "error": result.error,
    }


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    cli()

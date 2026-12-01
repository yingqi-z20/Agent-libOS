"""Request-local projection of settled tool receipts for TaskRun prompts."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import Any

from agent_libos.models import MaterializedContext, canonical_task_run_json


# Only the TaskRun manager sets this on locally generated assistant history.
# Explicit messages and provider-hosted text can themselves contain JSON.
TOOL_RECEIPT_MARKER = "_agent_libos_tool_receipt"


class TaskRunReplayProjection:
    """Keep the first complete body visible in this request, in replay order."""

    def __init__(self) -> None:
        self._bodies: set[tuple[str, str, str, int, str]] = set()

    def transcript(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        projected = []
        for message in messages:
            if message.get(TOOL_RECEIPT_MARKER) is not True:
                projected.append(message)
                continue
            selected = dict(message)
            del selected[TOOL_RECEIPT_MARKER]
            receipt = json.loads(selected["content"])
            if self._outcome(receipt):
                selected["content"] = canonical_task_run_json(receipt)
            projected.append(selected)
        return projected

    def _outcome(self, receipt: dict[str, Any]) -> bool:
        if receipt.get("parallel_tool_calls") is not True:
            return self._action_result(receipt.get("action"), receipt.get("result"))

        actions, results = receipt.get("actions"), receipt.get("results")
        if not isinstance(actions, list) or not isinstance(results, list) or len(actions) != len(results):
            return False
        last = (actions[-1], results[-1]) if actions else (
            receipt.get("stopped_action"), receipt.get("stopped_result"),
        )
        changed = False
        if (
            all(isinstance(item, dict) for item in last)
            and "action" in receipt and "result" in receipt
            and canonical_task_run_json([receipt["action"], receipt["result"]])
            == canonical_task_run_json(list(last))
        ):
            del receipt["action"], receipt["result"]
            changed = True
        for action, result in zip(actions, results, strict=True):
            if self._action_result(action, result):
                changed = True
        return changed

    def _action_result(self, action: Any, result: Any) -> bool:
        if not isinstance(action, dict) or not isinstance(result, dict) or result.get("ok") is not True:
            return False
        return self._file_body(action.get("action"), result.get("payload"), action=action)

    @staticmethod
    def _file_identity(tool: Any, payload: Any) -> tuple[str, str, str, int] | None:
        if not isinstance(payload, dict) or "content_ref" in payload:
            return None
        if tool == "read_text_file" and payload.get("truncated") is False:
            size = payload.get("bytes_read")
        elif tool == "write_text_file" and isinstance(payload.get("created"), bool):
            size = payload.get("bytes_written")
        else:
            return None
        path = payload.get("path")
        encoding = payload.get("encoding")
        digest = payload.get("content_sha256")
        if not (
            isinstance(path, str) and path and isinstance(encoding, str) and encoding
            and isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest)
            and type(size) is int and size >= 0
        ):
            return None
        return path, encoding, digest, size

    def _file_body(self, tool: Any, payload: Any, *, action: dict[str, Any] | None = None) -> bool:
        identity = self._file_identity(tool, payload)
        if identity is None:
            return False
        _, encoding, digest, _ = identity
        owner = payload
        write_args = action if tool == "write_text_file" else None
        if payload.get("content") is None and write_args is not None:
            # Large successful writes carry their complete text only in the arguments.
            if write_args.get("encoding", encoding) != encoding:
                return False
            owner = write_args
        content = owner.get("content")
        if not isinstance(content, str) or "content_ref" in owner:
            return False
        version = (*identity, content)
        changed = False
        if version in self._bodies:
            del owner["content"]
            owner["content_ref"] = digest
            changed = True
        else:
            self._bodies.add(version)
        if (
            write_args is not None and owner is not write_args
            and write_args.get("content") == content and "content_ref" not in write_args
        ):
            del write_args["content"]
            write_args["content_ref"] = digest
            changed = True
        return changed

    def materialization(
        self, context: MaterializedContext, *, prompt_layout: str,
    ) -> MaterializedContext:
        """Project selected Object Memory records, before they enter the user message."""
        if context.policy_used == "llm_context_object":
            return self._context_log(context)
        visible = set(context.object_refs)
        rendered = []
        any_changed = False
        for line in context.text.split("\n"):
            if '"tool_name"' in line and line.startswith("{"):
                try:
                    record = json.loads(line)
                except ValueError:
                    record = None
                if (
                    isinstance(record, dict) and isinstance(record.get("object_oid"), str)
                    and record["object_oid"] in visible
                    and record.get("record_type") == "object_memory_object"
                    and self._tool_object(record, use_projection=prompt_layout == "cache_optimized_v2")
                ):
                    line = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                    any_changed = True
            rendered.append(line)
        return replace(context, text="\n".join(rendered)) if any_changed else context

    def _context_log(self, context: MaterializedContext) -> MaterializedContext:
        # LLMContextMemory.render emits pretty-printed entries after a static
        # prefix. Its separator cannot occur literally inside a JSON string.
        separator = "\n\n---\n"
        blocks = context.text.split(separator)
        for index, block in enumerate(blocks):
            if index == 0 or '"tool_name"' not in block:
                continue
            try:
                entry = json.loads(block)
            except ValueError:
                continue
            if not isinstance(entry, dict) or entry.get("kind") != "memory_delta":
                continue
            objects = entry.get("objects")
            if not isinstance(objects, list):
                continue
            changed = False
            for obj in objects:
                if self._tool_object(obj, use_projection=False):
                    changed = True
            if changed:
                blocks[index] = json.dumps(entry, ensure_ascii=False, sort_keys=True, indent=2)
        return replace(context, text=separator.join(blocks))

    def _tool_object(self, obj: Any, *, use_projection: bool) -> bool:
        if not isinstance(obj, dict) or obj.get("type") != "tool_result":
            return False
        wrapper = obj.get("payload")
        if not isinstance(wrapper, dict) or wrapper.get("ok") is False or "failure" in wrapper:
            return False
        # Top-level v2 ToolResult envelopes prefer a built-in model projection.
        # Memory-delta entries carry the original prompt payload in both layouts.
        key = "model_projection" if use_projection and "model_projection" in wrapper else "result"
        return self._file_body(wrapper.get("tool_name"), wrapper.get(key))

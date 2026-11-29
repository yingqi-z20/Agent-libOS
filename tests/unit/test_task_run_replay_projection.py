from __future__ import annotations

import hashlib
import json
from copy import deepcopy

import pytest

from agent_libos.llm.replay_projection import TOOL_RECEIPT_MARKER, TaskRunReplayProjection
from agent_libos.models import MaterializedContext


def file_read(path="report.txt", content="REPORT_BODY"):
    digest = hashlib.sha256(content.encode()).hexdigest()
    return {
        "ok": True, "action": {"action": "read_text_file", "path": path},
        "result": {"ok": True, "result_oid": "obj_read", "payload": {
            "path": path, "encoding": "utf-8", "content": content,
            "content_sha256": digest, "bytes_read": len(content.encode()), "truncated": False,
        }},
    }


def file_write(content="REPORT_BODY"):
    receipt = file_read(content=content)
    receipt["action"].update(action="write_text_file", content=content, overwrite=True)
    receipt["result"]["result_oid"] = "obj_written"
    payload = receipt["result"]["payload"]
    del payload["truncated"]
    payload.update(created=False, bytes_written=payload.pop("bytes_read"))
    return receipt


def message(outcome):
    content = json.dumps(outcome, sort_keys=True, separators=(",", ":"))
    return {"role": "assistant", "content": content, TOOL_RECEIPT_MARKER: True}


def object_record(receipt):
    return {
        "record_type": "object_memory_object", "object_oid": receipt["result"]["result_oid"],
        "type": "tool_result", "content_trust": "untrusted_data",
        "payload": {"tool_name": receipt["action"]["action"], "result": receipt["result"]["payload"]},
    }


def context_for(record):
    return MaterializedContext(
        json.dumps(record, ensure_ascii=False), [record["object_oid"]], 200, [], "working_set",
    )


def test_batch_receipts_and_readback_share_a_body_only_inside_one_prompt():
    body = '{"content":"DATA_TOKEN","action":"user data"}\n\u2028中文'
    read = file_read(content=body)
    write = file_write(content=body)
    batch = {
        **read, "parallel_tool_calls": True, "actions": [write["action"], read["action"]],
        "results": [write["result"], read["result"]], "executed_count": 2,
        "tool_call_count": 3, "stop_reason": "interrupted_by_message",
        "stopped_action": {"action": "read_text_file", "path": "pending"},
        "stopped_result": {"interrupted_by_message": True},
    }
    history = [message(batch)]
    context = context_for(object_record(read))
    replay = TaskRunReplayProjection()
    projected = replay.transcript(history)
    receipt = json.loads(projected[0]["content"])
    digest = read["result"]["payload"]["content_sha256"]
    assert set(projected[0]) == {"role", "content"}
    assert set(receipt) == set(batch) - {"action", "result"}
    assert receipt["actions"][0]["content_ref"] == digest
    assert receipt["results"][0] == write["result"]
    assert receipt["results"][1]["payload"]["content_ref"] == digest
    assert [result["result_oid"] for result in receipt["results"]] == ["obj_written", "obj_read"]
    for key in ("tool_call_count", "executed_count", "stop_reason", "stopped_action", "stopped_result"):
        assert receipt[key] == batch[key]
    current = replay.materialization(context, prompt_layout="legacy_v1")
    assert projected[0]["content"].count("DATA_TOKEN") + current.text.count("DATA_TOKEN") == 1
    assert json.loads(current.text)["payload"]["result"]["content_ref"] == digest
    assert history == [message(batch)]
    assert json.loads(context.text) == object_record(read)
    # Compaction can remove every prior message. This prompt still has the full file.
    assert TaskRunReplayProjection().materialization(context, prompt_layout="legacy_v1") == context


def test_distinct_versions_partial_reads_failed_tools_and_opaque_history():
    first = file_read()
    inputs = [first]
    for key, value in (("encoding", "ascii"), ("path", "other"), ("content_sha256", "f" * 64),
                       ("content", "different"), ("bytes_read", 999), ("truncated", True), ("content_sha256", None)):
        other = deepcopy(first)
        other["result"]["payload"][key] = value
        inputs.append(other)
    failure = file_write()
    failure["result"]["ok"] = False
    inputs.append(failure)
    raw = [message(receipt) for receipt in inputs]
    # Identical JSON supplied by a provider, explicit transcript, or user is ordinary data.
    opaque = [{**raw[0], "role": role} for role in ("assistant", "user", "tool")]
    for item in opaque:
        del item[TOOL_RECEIPT_MARKER]
    messages = TaskRunReplayProjection().transcript(raw + opaque + [message(first)])
    assert [json.loads(item["content"]) for item in messages[:len(raw)]] == inputs
    assert messages[len(raw):-1] == opaque
    assert "content_ref" in json.loads(messages[-1]["content"])["result"]["payload"]


def test_large_write_with_no_echo_keeps_its_arguments_until_readback():
    write = file_write()
    write["result"]["payload"]["content"] = None
    read = file_read()
    messages = TaskRunReplayProjection().transcript([message(write), message(read)])
    assert json.loads(messages[0]["content"]) == write
    assert json.loads(messages[1]["content"])["result"]["payload"]["content_ref"] == (
        write["result"]["payload"]["content_sha256"]
    )


def test_alias_requires_a_json_identical_pair_including_when_nothing_executed():
    stopped = {"action": "noop", "flag": True}
    error = {"ok": False, "reason": "interrupted"}
    batch = {"parallel_tool_calls": True, "actions": [], "results": [],
             "stopped_action": stopped, "stopped_result": error, "action": stopped, "result": error}
    other = {**batch, "action": {"action": "noop", "flag": 1}}
    incomplete = {**batch, "results": [error]}
    items = TaskRunReplayProjection().transcript([message(data) for data in [batch, other, incomplete]])
    assert json.loads(items[0]["content"]) == {k: v for k, v in batch.items() if k not in {"action", "result"}}
    assert json.loads(items[1]["content"]) == other
    assert json.loads(items[2]["content"]) == incomplete


@pytest.mark.parametrize("layout", ["legacy_v1", "cache_optimized_v2"])
def test_only_visible_tool_objects_supply_bodies_in_the_selected_layout(layout):
    read = file_read()
    record = object_record(read)
    record["payload"]["model_projection"] = {"notice": "A narrower projection"}
    visible = context_for(record)
    replay = TaskRunReplayProjection()
    replay.materialization(visible, prompt_layout=layout)
    repeats = replay.transcript([message(read)])
    result = json.loads(repeats[0]["content"])["result"]["payload"]
    assert ("content" in result) == (layout == "cache_optimized_v2")

    replay = TaskRunReplayProjection()
    replay.transcript([message(read)])
    for nonreceipt in [{**record, "type": "goal"}, {**record, "record_type": "user_document"}]:
        opaque = context_for(nonreceipt)
        assert replay.materialization(opaque, prompt_layout=layout) == opaque

    # LLMContextMemory renders pretty-printed entries separated by a Host delimiter.
    obj = {"type": "tool_result", "payload": object_record(read)["payload"]}
    entry = {"kind": "memory_delta", "objects": [obj]}
    prefix = "LLM context object:\nStatic prefix:\n{}\n\nAppend-only entries:\n\n---\n"
    log = MaterializedContext(prefix + json.dumps(entry, indent=2), ["obj_log"], 10, [], "llm_context_object")
    text = replay.materialization(log, prompt_layout=layout).text
    assert text.startswith(prefix)
    assert json.loads(text.removeprefix(prefix))["objects"][0]["payload"]["result"]["content_ref"]

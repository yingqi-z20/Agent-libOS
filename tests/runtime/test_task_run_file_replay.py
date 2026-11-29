import json
from dataclasses import replace

import pytest

from agent_libos import Runtime, TaskRunSpecV1
from agent_libos.config import DEFAULT_CONFIG
from agent_libos.llm.client import LLMCompletion
from agent_libos.llm.replay_projection import TOOL_RECEIPT_MARKER
from agent_libos.models import CapabilityRight, TaskRunRetention
from agent_libos.substrate import LocalResourceProviderSubstrate


class _FileClient:
    def __init__(self, turns):
        self.turns = iter(turns)
        self.messages = []

    def complete_action(self, messages, tools):
        self.messages.append(messages)
        return LLMCompletion(content="", tool_calls=[
            {"id": f"call_{len(self.messages)}_{i}", "name": name, "arguments": json.dumps(args)}
            for i, (name, args) in enumerate(next(self.turns))
        ])


@pytest.mark.parametrize("layout", ["legacy_v1", "cache_optimized_v2"])
def test_receipts_follow_the_file_across_batches_and_a_runtime_reopen(tmp_path, layout):
    config = replace(
        DEFAULT_CONFIG, llm=replace(DEFAULT_CONFIG.llm, prompt_layout=layout),
        task_runs=replace(DEFAULT_CONFIG.task_runs, enabled=True, plaintext_payloads_enabled=True),
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    substrate = LocalResourceProviderSubstrate(workspace)
    db = tmp_path / "state.sqlite"
    body = "ONE_FILE_BODY\n\u2028下一行"
    write = ("write_text_file", {"path": "answer.txt", "content": body})
    read = ("read_text_file", {"path": "answer.txt"})
    first = Runtime.open(db, config=config, substrate=substrate)
    try:
        first.llm.client = _FileClient([[write], [read, read]])
        run = first.task_runs.create(TaskRunSpecV1(
            goal="Write and verify answer.txt", display_title="File readback", image_id="analysis-agent:v0",
            retention=TaskRunRetention.PERMANENT,
        ), client_request_id="file-replay")
        first.filesystem.grant_workspace(run.root_pid, [CapabilityRight.READ], issued_by="test")
        first.filesystem.grant_path_list(run.root_pid, write_files=["answer.txt"], issued_by="test")
        run = first.task_runs.run_until_blocked(
            run.run_id, expected_revision=run.revision, command_id="write-and-read", max_quanta=2,
        )
        point = first.store.get_task_run_resume_point(run.root_pid, complete_only=True)
        durable = json.loads(first.store.get_task_run_payload(point.transcript_payload_id).canonical_json)
        history = durable["transcript_messages"]
        assert len(history) == 2 and all(m[TOOL_RECEIPT_MARKER] for m in history)
        original = json.loads(history[-1]["content"])
        assert original["action"] == original["actions"][-1]
        assert original["result"] == original["results"][-1]
        assert all(r["payload"]["content"] == body for r in original["results"])
        explicit = [{"role": "assistant", "content": history[-1]["content"]}]
        assert first.task_runs._outcome_replay_messages({
            "state": "completed", "result": {"transcript_messages": explicit},
        }) == explicit
        assert not first.task_runs._valid_replay_message(history[-1], allow_local_receipt=False)

        # The previous durable format used bare assistant messages. Accept
        # exactly the same receipts when their locally settled outcomes match.
        legacy = {**durable, "transcript_messages": [
            {k: v for k, v in m.items() if k != TOOL_RECEIPT_MARKER} for m in history
        ]}
        legacy.pop("tool_receipt_origins_recorded")
        assert first.task_runs._history_with_receipt_origins(run.run_id, legacy) == history
        legacy["transcript_messages"][0]["content"] = "opaque provider text"
        assert first.task_runs._history_with_receipt_origins(run.run_id, legacy) == legacy["transcript_messages"]
    finally:
        first.close()

    second = Runtime.open(db, config=config, substrate=substrate)
    try:
        client = _FileClient([[read]])
        second.llm.client = client
        run = second.task_runs.get(run.run_id)
        second.task_runs.run_until_blocked(
            run.run_id, expected_revision=run.revision, command_id="read-after-reopen", max_quanta=1,
        )
        sent, = client.messages
        assert sum(m["content"].count("ONE_FILE_BODY") for m in sent) == 1
        assert all(TOOL_RECEIPT_MARKER not in m for m in sent)
        write_receipt, batch = [json.loads(m["content"]) for m in sent if m["role"] == "assistant"]
        assert write_receipt["result"]["payload"]["content"] == body
        assert batch["executed_count"] == batch["tool_call_count"] == len(batch["results"]) == 2
        assert [r["result_oid"] for r in batch["results"]] == [r["result_oid"] for r in original["results"]]
        assert "action" not in batch and "result" not in batch
        assert all(r["payload"]["content_ref"] == write_receipt["result"]["payload"]["content_sha256"]
                   for r in batch["results"])
    finally:
        second.close()

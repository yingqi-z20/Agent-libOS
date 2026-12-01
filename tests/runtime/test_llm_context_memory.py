from __future__ import annotations
import base64
import asyncio
import contextlib
import hashlib
import secrets
from concurrent.futures import ThreadPoolExecutor
import pytest
import json
import os
import sqlite3
import tempfile
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from agent_libos import Runtime
from agent_libos.config import DEFAULT_CONFIG as SYSTEM_DEFAULT_CONFIG
from agent_libos.llm.client import LLMClient, LLMCompletion
from agent_libos.llm.context_memory import context_object_name
from agent_libos.llm.executor import LLMProcessExecutor
from agent_libos.llm.pending import pending_metadata
from agent_libos.models.exceptions import CapabilityDenied, ValidationError
from agent_libos.models import (
    AgentImage,
    CapabilityRight,
    DataFlowContext,
    DataLabels,
    EventType,
    JIT_MULTIPLEXER_TOOL_NAME,
    JIT_TOOL_EXPOSURE_MULTIPLEXED,
    ObjectMetadata,
    ObjectPatch,
    ObjectRight,
    ObjectType,
    PROMPT_MODE_LIBOS_DEFAULT,
    ProcessMessageKind,
    ProcessStatus,
    ResourceBudget,
    ResourceUsage,
    ResourceUsageReservationStatus,
    SinkTrustLevel,
    SinkTrustRule,
    ViewMode,
)
from tests.support.deno import COUNT_CHARS_SOURCE
from tests.support.fakes import RecordingActionClient
from tests.support.runtime import close_runtime
from tests.support.skills import write_skill_package
from agent_libos.substrate import LocalResourceProviderSubstrate
from agent_libos.tools.base import ToolContext
from agent_libos.tools.builtin import context as context_tool_module
from agent_libos.tools.builtin.context import (
    CompactProcessContextArgs,
    CompactProcessContextTool,
)


# Persistent-context tests repeatedly close and reopen SQLite runtimes. Allow
# the same Windows hosted-runner I/O variance as other non-deadline integration
# suites while retaining the normal timeout everywhere else.
pytestmark = pytest.mark.timeout(300 if os.name == "nt" else 120)


RUNTIME_SESSION_SKILL = 'agent-libos-runtime-session'
CHILD_PROCESSES_SKILL = 'agent-libos-child-processes'
OBJECT_MEMORY_SKILL = 'agent-libos-object-memory'
AUTHORITY_SKILL = 'agent-libos-authority-basics'
HUMAN_COLLABORATION_SKILL = 'agent-libos-human-collaboration'
DEFAULT_CONFIG = replace(
    SYSTEM_DEFAULT_CONFIG,
    llm_context=replace(
        SYSTEM_DEFAULT_CONFIG.llm_context,
        policy='llm_context_object',
    ),
)


@pytest.fixture(autouse=True)
def _enable_persistent_context_for_context_memory_suite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # This module tests the explicitly enabled persistent-context subsystem.
    # Product defaults remain source-only and are covered in the pressure suite.
    import agent_libos.runtime.builder as runtime_builder

    monkeypatch.setattr(runtime_builder, 'DEFAULT_CONFIG', DEFAULT_CONFIG)


def _grant_process_spawn(runtime: Runtime, pid: str) -> None:
    runtime.capability.grant(pid, 'process:spawn', [CapabilityRight.WRITE], issued_by='test')


def _grant_context_compressor_authority(runtime: Runtime, pid: str) -> None:
    _grant_process_spawn(runtime, pid)
    runtime.capability.grant(pid, 'image:context-compressor:v0', [CapabilityRight.READ], issued_by='test')


def _new_llm_executor(runtime: Runtime) -> LLMProcessExecutor:
    return LLMProcessExecutor(
        unit_of_work=runtime.uow,
        process=runtime.process,
        operations=runtime.operations,
        data_flow=runtime.data_flow,
        tools=runtime.tools,
        resources=runtime.resources,
        llms=runtime.llms,
        memory=runtime.memory,
        audit=runtime.audit,
        events=runtime.events,
        images=runtime.images,
        messages=runtime.messages,
        human=runtime.human,
        skills=runtime.skills,
        protected_operations=runtime.protected_operations,
        authority_manifests=runtime.authority_manifests,
        capabilities=runtime.capability,
        config=runtime.config,
    )


class TestLLMContextMemory:

    def test_first_quantum_allows_explicit_view_to_omit_live_goal(self) -> None:
        runtime = Runtime.open('local')
        try:
            goal_sentinel = 'LIVE_GOAL_EXCLUDED_BY_EXPLICIT_VIEW'
            client = RecordingActionClient([
                {'action': 'process_exit', 'payload': {'done': True}},
            ])
            runtime.llm.client = client
            pid = runtime.process.spawn(
                image='base-agent:v0',
                goal=goal_sentinel,
            )
            visible = runtime.memory.create_object(
                pid,
                ObjectType.EVIDENCE,
                {'visible': 'explicit view source'},
            )
            process = runtime.process.get(pid)
            goal_oid = process.goal_oid
            assert goal_oid is not None
            assert runtime.store.get_object(goal_oid) is not None
            process.memory_view = runtime.memory.create_view(
                pid,
                [visible],
                mode=ViewMode.READ_ONLY,
            )
            runtime.store.update_process(process)

            result = runtime.run_process_once(pid)

            assert result['ok'], result
            assert len(client.user_prompts) == 1
            assert goal_sentinel not in client.user_prompts[0]
            request = [
                record
                for record in runtime.audit.trace(actor=pid)
                if record.action == 'llm.request'
            ][-1]
            assert visible.oid in request.input_refs
            assert goal_oid not in request.input_refs
        finally:
            runtime.close()

    def test_tool_result_prompt_projection_removes_redundant_wire_and_provenance_copies(
        self,
    ) -> None:
        runtime = Runtime.open('local')
        try:
            pid = runtime.process.spawn(image='base-agent:v0', goal='project tool evidence')
            patch = 'diff --git a/file b/file\n' + ('x' * 4_096)
            result = {
                'patch': patch,
                'patch_b64': base64.b64encode(patch.encode('utf-8')).decode('ascii'),
                'changed_paths': [
                    {
                        'display': 'src/file.py',
                        'path_b64': base64.b64encode(b'src/file.py').decode('ascii'),
                        'lossy': False,
                    }
                ],
            }
            source_refs = [
                {
                    'oid': f'obj_source_{index:03d}',
                    'version': 1,
                    'content_sha256': f'{index:064x}',
                }
                for index in range(40)
            ]
            payload = {
                'tool_id': 'tool_git_diff',
                'tool_name': 'git_diff',
                'result': result,
                'content': json.dumps(result, sort_keys=True),
                'artifacts': [],
                'metadata': {
                    'data_flow_context': {
                        'labels': {
                            'sensitivity': 'secret',
                            'trust_level': 'untrusted',
                        },
                        'source_refs': source_refs,
                        'materialization_id': 'ctxmat_source',
                    },
                    'call_id': 'call_projection',
                },
            }
            handle = runtime.memory.create_object(
                pid=pid,
                object_type=ObjectType.TOOL_RESULT,
                payload=payload,
                metadata=ObjectMetadata(title='Projected tool result'),
            )
            view = runtime.memory.create_view(pid, [handle], mode=ViewMode.READ_ONLY)

            context = runtime.memory.materialize_context(
                pid,
                view,
                policy='recency_first',
                budget_tokens=100_000,
                charge_resources=False,
            )
            entry = runtime.llm.context_memory._object_entry(handle.oid)
            persisted = runtime.store.get_object(handle.oid)

            assert 'diff --git a/file b/file\\n' in context.text
            assert 'patch_b64' not in context.text
            assert 'path_b64' not in context.text
            assert '"content":' not in context.text
            assert '"artifacts":' not in context.text
            assert 'obj_source_000' not in context.text
            assert '"source_ref_count":40' in context.text
            assert '"sensitivity":"secret"' in context.text
            assert len(context.text) < len(repr(payload)) // 2
            assert context.object_manifest[0]['transform'] == 'tool_result_projection_v1'
            assert entry['transform'] == 'tool_result_projection_v1'
            assert entry['payload']['result']['patch'] == patch
            assert 'patch_b64' not in entry['payload']['result']
            assert persisted is not None
            assert persisted.payload == payload
        finally:
            runtime.close()

    def test_event_cursor_update_serializes_with_child_hierarchical_charge(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        runtime = Runtime.open('local')
        try:
            parent = runtime.process.spawn(image='base-agent:v0', goal='parent')
            _grant_process_spawn(runtime, parent)
            child = runtime.spawn_child_process(parent, 'child')
            event = runtime.events.emit(
                EventType.PROCESS_MESSAGE_NOTICE,
                source=child,
                target=parent,
                payload={'kind': 'race probe'},
            )
            charge_started = threading.Event()
            charge_finished = threading.Event()
            worker: threading.Thread | None = None
            original_get = runtime.llm._process.get

            def charge_child() -> None:
                charge_started.set()
                runtime.resources.charge(
                    child,
                    ResourceUsage(tool_calls=1),
                    source='test.concurrent_child_charge',
                )
                charge_finished.set()

            def get_while_child_charge_waits(pid: str) -> Any:
                nonlocal worker
                current = original_get(pid)
                worker = threading.Thread(target=charge_child, daemon=True)
                worker.start()
                assert charge_started.wait(timeout=2)
                assert not charge_finished.wait(timeout=0.05)
                return current

            monkeypatch.setattr(runtime.llm._process, 'get', get_while_child_charge_waits)

            runtime.llm._advance_event_cursor(parent, event.event_id)
            monkeypatch.setattr(runtime.llm._process, 'get', original_get)

            assert worker is not None
            worker.join(timeout=2)
            assert not worker.is_alive()
            assert charge_finished.is_set()
            assert runtime.process.get(parent).event_cursor == event.event_id
            assert runtime.process.get(parent).resource_usage.tool_calls == 1
        finally:
            runtime.close()

    def test_context_root_update_serializes_with_child_hierarchical_charge(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        runtime = Runtime.open('local')
        try:
            parent = runtime.process.spawn(image='base-agent:v0', goal='parent')
            _grant_process_spawn(runtime, parent)
            child = runtime.spawn_child_process(parent, 'child')
            process = runtime.process.get(parent)
            handle = runtime.llm.context_memory.ensure(
                parent,
                runtime.images[process.image_id],
                process,
                runtime.tools.model_visible_tools(parent),
            )
            charge_started = threading.Event()
            charge_finished = threading.Event()
            worker: threading.Thread | None = None
            original_require = runtime.llm.context_memory._require_process

            def charge_child() -> None:
                charge_started.set()
                runtime.resources.charge(
                    child,
                    ResourceUsage(tool_calls=1),
                    source='test.concurrent_child_charge',
                )
                charge_finished.set()

            def require_while_child_charge_waits(pid: str) -> Any:
                nonlocal worker
                current = original_require(pid)
                worker = threading.Thread(target=charge_child, daemon=True)
                worker.start()
                assert charge_started.wait(timeout=2)
                assert not charge_finished.wait(timeout=0.05)
                return current

            monkeypatch.setattr(
                runtime.llm.context_memory,
                '_require_process',
                require_while_child_charge_waits,
            )

            runtime.llm.context_memory._add_handle_to_view(parent, handle)

            assert worker is not None
            worker.join(timeout=2)
            assert not worker.is_alive()
            assert charge_finished.is_set()
            roots = runtime.process.get(parent).memory_view.roots
            assert handle.oid in {root.oid for root in roots}
            assert runtime.process.get(parent).resource_usage.tool_calls == 1
        finally:
            runtime.close()

    def test_llm_quantum_reads_a_store_bounded_event_window(self, monkeypatch: pytest.MonkeyPatch) -> None:
        config = replace(
            DEFAULT_CONFIG,
            llm_context=replace(
                DEFAULT_CONFIG.llm_context,
                recent_event_limit=3,
                recent_event_scan_limit=3,
            ),
        )
        runtime = Runtime.open('local', config=config)
        try:
            pid = runtime.process.spawn(image='base-agent:v0', goal='bounded events')
            runtime.skills.activate_skill(pid, OBJECT_MEMORY_SKILL, actor=pid)
            runtime.llm.client = RecordingActionClient([
                {'action': 'create_memory_object', 'type': 'observation', 'payload': {'step': 1}},
                {'action': 'create_memory_object', 'type': 'observation', 'payload': {'step': 2}},
            ])
            original_list_events = runtime.store.list_events
            calls: list[tuple[str | None, int | None, str | None]] = []

            def tracked_list_events(
                target: str | None = None,
                limit: int | None = None,
                before_event_id: str | None = None,
                after_event_id: str | None = None,
            ) -> list[Any]:
                calls.append((target, limit, after_event_id))
                return original_list_events(
                    target=target,
                    limit=limit,
                    before_event_id=before_event_id,
                    after_event_id=after_event_id,
                )

            monkeypatch.setattr(runtime.store, 'list_events', tracked_list_events)

            runtime.run_next_process_once()
            first_cursor = runtime.process.get(pid).event_cursor
            assert first_cursor is not None
            runtime.events.emit(
                EventType.EXTERNAL_WRITE,
                source='event-cursor-test',
                target=pid,
                payload={'step': 2},
            )
            runtime.run_next_process_once()

            assert (pid, 3, None) in calls
            assert (pid, 3, first_cursor) in calls
            assert runtime.process.get(pid).event_cursor != first_cursor
        finally:
            runtime.close()

    def test_event_window_larger_than_default_is_fully_captured_before_cursor_advance(self) -> None:
        config = replace(
            DEFAULT_CONFIG,
            llm_context=replace(DEFAULT_CONFIG.llm_context, recent_event_limit=30),
        )
        runtime = Runtime.open('local', config=config)
        try:
            pid = runtime.process.spawn(image='base-agent:v0', goal='capture every event')
            runtime.skills.activate_skill(pid, OBJECT_MEMORY_SKILL, actor=pid)
            emitted = {
                runtime.events.emit(
                    EventType.EXTERNAL_WRITE,
                    source='large-event-window-test',
                    target=pid,
                    payload={'sequence': index},
                ).event_id
                for index in range(25)
            }
            runtime.llm.client = RecordingActionClient([
                {'action': 'create_memory_object', 'type': 'observation', 'payload': {'step': 1}},
            ])

            first = runtime.run_next_process_once()

            assert first['ok']
            context = runtime.store.get_object_by_name(
                context_object_name(pid, config=config),
                namespace=runtime.memory.resolve_namespace(pid),
            )
            assert context is not None
            assert emitted <= set(context.payload['captured']['event_ids'])
        finally:
            runtime.close()

    def test_llm_context_object_policy_and_schema_version_use_active_runtime_config(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        config = replace(
            DEFAULT_CONFIG,
            llm_context=replace(
                DEFAULT_CONFIG.llm_context,
                policy='llm_context_object',
                schema_version=7,
                object_name_prefix='configured_llm_context',
            ),
        )
        runtime = Runtime.open('local', config=config)
        materialized_policies: list[str] = []
        original_prepare = runtime.llm.context_memory.prepare

        def tracked_prepare(*args: Any, **kwargs: Any) -> Any:
            prepared = original_prepare(*args, **kwargs)
            materialized_policies.append(prepared.policy_used)
            return prepared

        monkeypatch.setattr(runtime.llm.context_memory, 'prepare', tracked_prepare)
        try:
            pid = runtime.process.spawn(image='base-agent:v0', goal='use active context config')
            runtime.skills.activate_skill(pid, OBJECT_MEMORY_SKILL, actor=pid)
            runtime.llm.client = RecordingActionClient([
                {'action': 'create_memory_object', 'type': 'observation', 'payload': {'done': True}},
            ])

            result = runtime.run_next_process_once()

            assert result['ok'], result
            context = runtime.store.get_object_by_name(
                context_object_name(pid, config=config),
                namespace=runtime.memory.resolve_namespace(pid),
            )
            assert context is not None
            assert context.payload['schema_version'] == 7
            assert materialized_policies == ['llm_context_object']
        finally:
            runtime.close()

    @pytest.mark.parametrize(
        'payload',
        [
            {'kind': 'llm_context', 'schema_version': True},
            {'kind': 'llm_context', 'schema_version': 1.0},
            {'kind': 'llm_context'},
        ],
        ids=['bool', 'float', 'missing'],
    )
    def test_llm_context_schema_version_requires_an_explicit_integer(
        self,
        payload: dict[str, Any],
    ) -> None:
        runtime = Runtime.open('local')
        try:
            with pytest.raises(ValidationError, match='schema_version mismatch'):
                runtime.llm.context_memory._payload_dict(payload)
        finally:
            runtime.close()

    def test_llm_context_is_process_readable_writable_memory_object(self) -> None:
        runtime = Runtime.open('local')
        try:
            runtime.llm.client = RecordingActionClient([{'action': 'create_memory_object', 'type': 'observation', 'payload': {'seen': 1}}])
            pid = runtime.process.spawn(image='base-agent:v0', goal='create context')
            runtime.skills.activate_skill(pid, OBJECT_MEMORY_SKILL, actor=pid)
            runtime.run_next_process_once()
            name = context_object_name(pid)
            obj = runtime.store.get_object_by_name(name, namespace=runtime.memory.resolve_namespace(pid))
            assert obj is not None
            assert obj is not None
            assert not obj.immutable
            assert obj.payload['kind'] == 'llm_context'
            assert runtime.capability.check(pid, f'object:{obj.oid}', ObjectRight.READ)
            assert runtime.capability.check(pid, f'object:{obj.oid}', ObjectRight.WRITE)
            process = runtime.process.get(pid)
            assert obj.oid in [handle.oid for handle in process.memory_view.roots]
            read = runtime.tools.call(pid, 'read_memory_object', {'name': name})
            appended = runtime.tools.call(pid, 'append_memory_object', {'name': name, 'entry': {'kind': 'agent_note', 'text': 'keep this in context'}})
            updated = runtime.store.get_object_by_name(name, namespace=runtime.memory.resolve_namespace(pid))
            assert read.ok, read.error
            assert appended.ok, appended.error
            assert updated.payload['entries'][-1]['kind'] == 'agent_note'
        finally:
            runtime.close()

    def test_llm_context_prompt_grows_by_appending_to_preserve_cache_prefix(self) -> None:
        runtime = Runtime.open('local')
        try:
            runtime.llm.client = RecordingActionClient([{'action': 'create_memory_object', 'type': 'observation', 'payload': {'step': 1}}, {'action': 'create_memory_object', 'type': 'observation', 'payload': {'step': 2}}])
            pid = runtime.process.spawn(image='base-agent:v0', goal='append context')
            runtime.skills.activate_skill(pid, OBJECT_MEMORY_SKILL, actor=pid)
            runtime.run_next_process_once()
            runtime.run_next_process_once()
            first, second = runtime.llm.client.user_prompts
            assert 'Cache strategy: append_only_stable_prefix' in first
            assert 'LLM context object' in first
            assert second.startswith(first)
            context = runtime.store.get_object_by_name(context_object_name(pid), namespace=runtime.memory.resolve_namespace(pid))
            kinds = [entry['kind'] for entry in context.payload['entries']]
            assert 'memory_delta' in kinds
            assert len(second) > len(first)
        finally:
            runtime.close()

    def test_process_fencing_churn_does_not_grow_model_context(self) -> None:
        runtime = Runtime.open('local')
        try:
            pid = runtime.process.spawn(image='base-agent:v0', goal='ignore fencing churn')
            process = runtime.process.get(pid)
            image = runtime.images[process.image_id]
            tools = runtime.tools.model_visible_tools(pid)
            memory = runtime.llm.context_memory
            payload = memory._initial_payload(pid, image, process, tools)
            captured = payload['captured']
            entries = payload['entries']

            assert memory._append_process_delta(captured, entries, process, image)
            initial_entry_count = len(entries)
            initial_render = memory.render(payload)
            snapshot = entries[-1]

            fencing_only = replace(
                process,
                state_generation=process.state_generation + 7,
                updated_at='2099-01-01T00:00:00.123456Z',
            )
            assert not memory._append_process_delta(captured, entries, fencing_only, image)
            assert len(entries) == initial_entry_count
            assert memory.render(payload) == initial_render
            assert snapshot['kind'] == 'process_snapshot'
            assert 'state_generation' not in snapshot
            assert 'updated_at' not in snapshot
            assert 'at' in snapshot  # durable evidence envelope
            assert '"at"' not in initial_render  # omitted from the model projection

            semantic_change = replace(
                fencing_only,
                status_message='waiting for user-selected input',
            )
            assert memory._append_process_delta(captured, entries, semantic_change, image)
            delta = entries[-1]
            updated_render = memory.render(payload)
            assert delta['kind'] == 'process_delta'
            assert delta['changed'] == {
                'status_message': 'waiting for user-selected input',
            }
            assert updated_render.startswith(initial_render)
            assert 'state_generation' not in updated_render
            assert '2099-01-01' not in updated_render
        finally:
            runtime.close()

    def test_native_tool_delta_hashes_large_schema_without_inlining_it(self) -> None:
        runtime = Runtime.open('local')
        try:
            pid = runtime.process.spawn(image='base-agent:v0', goal='compact tool changes')
            process = runtime.process.get(pid)
            image = runtime.images[process.image_id]
            memory = runtime.llm.context_memory
            payload = memory._initial_payload(pid, image, process, [])
            baseline = memory.render(payload)
            schema_sentinel = 'HUGE_NATIVE_SCHEMA_SENTINEL_' * 2_000
            tools = [
                {
                    'name': 'large_native_tool',
                    'spec_json': json.dumps(
                        {
                            'name': 'large_native_tool',
                            'version': '9.4.1',
                            'description': schema_sentinel,
                            'policy': {'raw_policy': schema_sentinel},
                            'input_schema': {
                                'type': 'object',
                                'properties': {
                                    'value': {
                                        'type': 'string',
                                        'description': schema_sentinel,
                                    }
                                },
                            },
                        }
                    ),
                }
            ]

            assert memory._append_tool_delta(payload['captured'], payload['entries'], tools)
            delta = payload['entries'][-1]
            rendered = memory.render(payload)
            identity = delta['upserted'][0]

            assert delta['kind'] == 'tool_table_delta'
            assert delta['tool_count'] == 1
            assert set(identity) == {'name', 'version', 'schema_sha256'}
            assert identity['name'] == 'large_native_tool'
            assert identity['version'] == '9.4.1'
            assert len(identity['schema_sha256']) == 64
            assert schema_sentinel not in rendered
            assert rendered.startswith(baseline)
            assert len(rendered) - len(baseline) < 1_000
        finally:
            runtime.close()

    def test_llm_context_records_capability_changes_as_compact_deltas(self) -> None:
        runtime = Runtime.open('local')
        try:
            runtime.llm.client = RecordingActionClient([
                {'action': 'get_current_time'},
                {'action': 'get_current_time'},
                {'action': 'get_current_time'},
            ])
            pid = runtime.process.spawn(image='base-agent:v0', goal='track capability changes')
            runtime.skills.activate_skill(pid, RUNTIME_SESSION_SKILL, actor=pid)

            assert runtime.run_next_process_once()['ok']
            added = runtime.capability.grant(
                pid,
                'test:context-delta',
                [CapabilityRight.READ],
                issued_by='test',
            )
            assert runtime.run_next_process_once()['ok']
            runtime.capability.revoke(
                added.cap_id,
                revoked_by='test',
                require_authority=False,
            )
            assert runtime.run_next_process_once()['ok']

            context = runtime.store.get_object_by_name(
                context_object_name(pid),
                namespace=runtime.memory.resolve_namespace(pid),
            )
            assert context is not None
            snapshots = [
                entry
                for entry in context.payload['entries']
                if entry.get('kind') == 'capabilities_snapshot'
            ]
            deltas = [
                entry
                for entry in context.payload['entries']
                if entry.get('kind') == 'capabilities_delta'
            ]

            assert len(snapshots) == 1
            assert any(
                row.get('cap_id') == added.cap_id
                for entry in deltas
                for row in entry['upserted']
            )
            assert any(added.cap_id in entry['removed_capability_ids'] for entry in deltas)
        finally:
            runtime.close()

    def test_llm_prompt_exposes_requestable_manifest_ceiling_without_granting_it(self) -> None:
        runtime = Runtime.open('local')
        try:
            runtime.llm.client = RecordingActionClient([
                {'action': 'get_current_time'},
            ])
            resource = 'filesystem:workspace:task-inputs/*'
            pid = runtime.process.spawn(
                image='coding-agent:v0',
                goal='plan scoped reads before acting',
                authority_manifest={
                    'authorized_capabilities': [
                        {
                            'resource': runtime.config.runtime.default_human_resource,
                            'rights': [CapabilityRight.WRITE.value],
                        }
                    ],
                    'approval_policy': {
                        'requestable_capabilities': [
                            {
                                'resource': resource,
                                'rights': [CapabilityRight.READ.value],
                                'delegable': False,
                            }
                        ]
                    },
                },
            )
            runtime.skills.activate_skill(pid, RUNTIME_SESSION_SKILL, actor=pid)

            result = runtime.run_next_process_once()

            assert result['ok']
            prompt = runtime.llm.client.user_prompts[0]
            assert 'Permission-request ceilings (not capability grants)' in prompt
            assert resource in prompt
            assert 'Plan coherent requests' in prompt
            assert not runtime.capability.check(pid, resource, CapabilityRight.READ)
        finally:
            runtime.close()

    def test_llm_context_records_tool_projection_changes_as_compact_deltas(self) -> None:
        runtime = Runtime.open('local')
        try:
            runtime.llm.client = RecordingActionClient([
                {'action': 'list_capabilities'},
                {'action': 'list_capabilities'},
            ])
            pid = runtime.process.spawn(image='base-agent:v0', goal='track tool projection changes')
            runtime.skills.activate_skill(pid, AUTHORITY_SKILL, actor=pid)

            assert runtime.run_next_process_once()['ok']
            runtime.skills.activate_skill(
                pid,
                'agent-libos-runtime-session',
                actor=pid,
            )
            assert runtime.run_next_process_once()['ok']

            context = runtime.store.get_object_by_name(
                context_object_name(pid),
                namespace=runtime.memory.resolve_namespace(pid),
            )
            assert context is not None
            tool_entries = [
                entry
                for entry in context.payload['entries']
                if entry.get('kind') in {'tool_table_snapshot', 'tool_table_delta'}
            ]

            assert [entry['kind'] for entry in tool_entries] == ['tool_table_delta']
            assert any(
                row.get('name') == 'get_current_time'
                for row in tool_entries[0]['upserted']
            )
            assert tool_entries[0]['tool_count'] == len(
                runtime.tools.model_visible_tools(pid)
            )
            assert all(
                set(row) == {'name', 'version', 'schema_sha256'}
                for row in tool_entries[0]['upserted']
            )
        finally:
            runtime.close()

    def test_llm_context_compacts_repetitive_evidence_events_without_losing_ids(self) -> None:
        runtime = Runtime.open('local')
        try:
            runtime.llm.client = RecordingActionClient([
                {'action': 'get_current_time'},
                {'action': 'get_current_time'},
            ])
            pid = runtime.process.spawn(image='base-agent:v0', goal='compact evidence events')
            runtime.skills.activate_skill(pid, RUNTIME_SESSION_SKILL, actor=pid)
            assert runtime.run_next_process_once()['ok']

            resource_event = runtime.events.emit(
                EventType.RESOURCE_CHARGED,
                source='test',
                target=pid,
                payload={'pid': pid, 'usage': {'tool_calls': 3, 'llm_calls': 1}, 'context': {'large': 'x' * 2000}},
            )
            context_event = runtime.events.emit(
                EventType.OBJECT_UPDATED,
                source=pid,
                target=pid,
                payload={'oid': 'oid_context', 'name': context_object_name(pid), 'version': 9},
            )
            allowed_flow_event = runtime.events.emit(
                EventType.DATA_FLOW_DECISION,
                source=pid,
                target=pid,
                payload={'decision_id': 'flow_allow', 'outcome': 'allow', 'source_refs': [{'payload': 'x' * 2000}]},
            )
            denied_flow_event = runtime.events.emit(
                EventType.DATA_FLOW_DECISION,
                source=pid,
                target=pid,
                payload={
                    'decision_id': 'flow_deny',
                    'direction': 'egress',
                    'outcome': 'deny',
                    'reason': 'sink is not trusted',
                    'sink': 'llm:test',
                    'labels': {'sensitivity': 'normal'},
                    'source_refs': [{'payload': 'DENIED_PAYLOAD_SENTINEL'}],
                    'payload_sha256': 'f' * 64,
                },
            )
            useful_event = runtime.events.emit(
                EventType.EXTERNAL_WRITE,
                source='test',
                target=pid,
                payload={'path': 'triage_summary.md', 'bytes_written': 42},
            )

            assert runtime.run_next_process_once()['ok']

            context = runtime.store.get_object_by_name(
                context_object_name(pid),
                namespace=runtime.memory.resolve_namespace(pid),
            )
            assert context is not None
            expected_ids = {
                resource_event.event_id,
                context_event.event_id,
                allowed_flow_event.event_id,
                denied_flow_event.event_id,
                useful_event.event_id,
            }
            assert expected_ids <= set(context.payload['captured']['event_ids'])
            event_entry = next(
                entry
                for entry in reversed(context.payload['entries'])
                if entry.get('kind') == 'events_delta'
                and any(event['event_id'] == useful_event.event_id for event in entry['events'])
            )
            visible_by_id = {event['event_id']: event for event in event_entry['events']}

            assert resource_event.event_id not in visible_by_id
            assert context_event.event_id not in visible_by_id
            assert allowed_flow_event.event_id not in visible_by_id
            assert visible_by_id[useful_event.event_id]['payload']['path'] == 'triage_summary.md'
            assert visible_by_id[denied_flow_event.event_id]['payload'] == {
                'decision_id': 'flow_deny',
                'direction': 'egress',
                'outcome': 'deny',
                'reason': 'sink is not trusted',
                'sink': 'llm:test',
                'labels': {'sensitivity': 'normal'},
            }
            assert event_entry['omitted_evidence_event_counts']['resource_charged'] >= 1
            assert event_entry['omitted_evidence_event_counts']['llm_context_object_updated'] >= 1
            assert event_entry['omitted_evidence_event_counts']['allowed_data_flow_decision'] == 1
            assert event_entry['resource_usage_delta']['tool_calls'] >= 3
            assert 'DENIED_PAYLOAD_SENTINEL' not in json.dumps(event_entry)
        finally:
            runtime.close()

    def test_llm_context_updates_and_compaction_preserve_highest_historical_labels(self) -> None:
        runtime = Runtime.open('local')
        try:
            runtime.llm.client = RecordingActionClient([
                {'action': 'create_memory_object', 'type': 'observation', 'payload': {'step': 1}},
                {'action': 'create_memory_object', 'type': 'observation', 'payload': {'step': 2}},
            ])
            runtime.data_flow.register_sink_trust(
                SinkTrustRule(
                    pattern='llm:default',
                    trust_level=SinkTrustLevel.TRUSTED,
                    max_sensitivity='secret',
                    tenants=('tenant-a',),
                    identity_sha256=runtime.llms.profile_identity_sha256('default'),
                ),
                actor='test',
                require_capability=False,
            )
            pid = runtime.process.spawn(image='base-agent:v0', goal='preserve context labels')
            runtime.skills.activate_skill(pid, OBJECT_MEMORY_SKILL, actor=pid)
            tenant_a = runtime.memory.create_object(
                pid,
                ObjectType.EVIDENCE,
                {'secret': 'tenant-a'},
                metadata=ObjectMetadata(sensitivity='secret', tenant='tenant-a'),
            )
            process = runtime.process.get(pid)
            process.memory_view = runtime.memory.create_view(pid, [tenant_a], mode=ViewMode.READ_ONLY)
            runtime.store.update_process(process)

            first = runtime.run_next_process_once()
            assert first['ok'], first
            context = runtime.store.get_object_by_name(
                context_object_name(pid),
                namespace=runtime.memory.resolve_namespace(pid),
            )
            assert context is not None
            assert context.metadata.sensitivity == 'secret'
            assert context.metadata.tenant == 'tenant-a'
            assert context.payload['label_history']['sensitivity'] == 'secret'

            runtime.llm.context_memory.replace_with_compacted_summary(
                pid,
                context_oid=context.oid,
                expected_version=context.version,
                summary=_compact_summary('retain classified context'),
                compaction_method='test_compaction',
                preserve_recent_entries=1,
                source_tokens=1000,
                target_tokens=512,
                compressor_pids=[],
            )
            compacted = runtime.store.get_object(context.oid)
            assert compacted is not None
            assert compacted.metadata.sensitivity == 'secret'
            assert compacted.metadata.tenant == 'tenant-a'
            assert compacted.payload['label_history']['sensitivity'] == 'secret'

            later_normal = runtime.memory.create_object(
                pid,
                ObjectType.EVIDENCE,
                {'value': 'later normal context'},
                metadata=ObjectMetadata(sensitivity='normal', tenant='tenant-a'),
            )
            process = runtime.process.get(pid)
            process.memory_view = runtime.memory.create_view(pid, [later_normal], mode=ViewMode.READ_ONLY)
            runtime.store.update_process(process)

            second = runtime.run_next_process_once()
            assert second['ok'], second
            updated = runtime.store.get_object(context.oid)
            assert updated is not None
            assert updated.metadata.sensitivity == 'secret'
            assert updated.metadata.tenant == 'tenant-a'
            assert updated.payload['label_history']['tenant'] == 'tenant-a'
        finally:
            runtime.close()

    def test_llm_message_event_labels_gate_provider_egress(self) -> None:
        runtime = Runtime.open('local')
        try:
            client = RecordingActionClient([
                {
                    'action': 'create_memory_object',
                    'type': 'observation',
                    'payload': {'received': True},
                }
            ])
            runtime.llm.client = client
            denied_pid = runtime.process.spawn(
                image='base-agent:v0',
                goal='deny a secret message event',
            )
            runtime.skills.activate_skill(denied_pid, OBJECT_MEMORY_SKILL, actor=denied_pid)
            denied_source = runtime.memory.create_object(
                denied_pid,
                ObjectType.EVIDENCE,
                {'secret': 'MESSAGE_EVENT_SECRET_SENTINEL'},
                metadata=ObjectMetadata(sensitivity='secret'),
            )
            runtime.messages.post(
                sender='human:test',
                recipient_pid=denied_pid,
                subject='MESSAGE_EVENT_SECRET_SENTINEL',
                source_oids=[denied_source.oid],
            )

            denied = runtime.run_process_once(denied_pid)

            assert not denied['ok']
            assert 'data-flow denied egress' in denied['error']
            assert client.user_prompts == []
            denied_decisions = runtime.store.list_data_flow_decisions(
                pid=denied_pid,
                outcome='deny',
            )
            assert denied_decisions
            assert denied_decisions[-1].labels.sensitivity.value == 'secret'
            assert denied_decisions[-1].sink == 'llm:default'
            assert any(
                record.action == 'data_flow.egress'
                and record.target == 'llm:default'
                and record.decision.get('outcome') == 'deny'
                for record in runtime.audit.trace()
            )
            assert any(
                event.type == EventType.DATA_FLOW_DECISION
                and event.payload.get('outcome') == 'deny'
                for event in runtime.events.list(
                    target='data_flow_sink:llm:default',
                )
            )

            runtime.data_flow.register_sink_trust(
                SinkTrustRule(
                    pattern='llm:default',
                    trust_level=SinkTrustLevel.TRUSTED,
                    max_sensitivity='secret',
                    identity_sha256=runtime.llms.profile_identity_sha256('default'),
                ),
                actor='test',
                require_capability=False,
            )
            allowed_pid = runtime.process.spawn(
                image='base-agent:v0',
                goal='allow a secret message event',
            )
            runtime.skills.activate_skill(allowed_pid, OBJECT_MEMORY_SKILL, actor=allowed_pid)
            allowed_source = runtime.memory.create_object(
                allowed_pid,
                ObjectType.EVIDENCE,
                {'secret': 'MESSAGE_EVENT_SECRET_SENTINEL'},
                metadata=ObjectMetadata(sensitivity='secret'),
            )
            runtime.messages.post(
                sender='human:test',
                recipient_pid=allowed_pid,
                subject='MESSAGE_EVENT_SECRET_SENTINEL',
                source_oids=[allowed_source.oid],
            )

            allowed = runtime.run_process_once(allowed_pid)

            assert allowed['ok'], allowed
            assert len(client.user_prompts) == 1
            # Event labels still gate egress, but process-message metadata stays
            # behind the mediated read boundary even for a trusted provider.
            assert 'MESSAGE_EVENT_SECRET_SENTINEL' not in client.user_prompts[0]
            context = runtime.store.get_object_by_name(
                context_object_name(allowed_pid),
                namespace=runtime.memory.resolve_namespace(allowed_pid),
            )
            assert context is not None
            assert context.metadata.sensitivity == 'secret'
            assert context.payload['label_history']['sensitivity'] == 'secret'
            message_event_entry = next(
                entry
                for entry in context.payload['entries']
                if entry.get('kind') == 'events_delta'
                and entry.get('omitted_evidence_event_counts', {}).get(
                    'delegated_process_message_posted'
                )
            )
            assert message_event_entry['projection_summary']['omitted_event_count'] >= 1
            assert 'MESSAGE_EVENT_SECRET_SENTINEL' not in json.dumps(context.payload)
        finally:
            runtime.close()

    def test_source_only_event_labels_gate_provider_egress(self) -> None:
        runtime = Runtime.open('local', config=SYSTEM_DEFAULT_CONFIG)
        try:
            assert runtime.config.llm_context.policy == 'source_only'
            client = RecordingActionClient(
                [
                    {
                        'action': 'create_memory_object',
                        'type': 'observation',
                        'payload': {'should_not_run': True},
                    }
                ]
            )
            runtime.llm.client = client
            pid = runtime.process.spawn(
                image='base-agent:v0',
                goal='deny a secret event under the product default',
            )
            runtime.skills.activate_skill(pid, OBJECT_MEMORY_SKILL, actor=pid)
            runtime.memory.create_object(
                pid,
                ObjectType.EVIDENCE,
                {'secret': 'SOURCE_ONLY_EVENT_SECRET_SENTINEL'},
                metadata=ObjectMetadata(
                    sensitivity='secret',
                    trust_level='untrusted',
                ),
                name='source.only.secret.event.marker',
            )

            denied = runtime.run_process_once(pid)

            assert not denied['ok']
            assert 'data-flow denied egress' in denied['error']
            assert client.user_prompts == []
            decisions = runtime.store.list_data_flow_decisions(
                pid=pid,
                outcome='deny',
            )
            assert decisions
            assert decisions[-1].labels.sensitivity.value == 'secret'
            assert decisions[-1].labels.trust_level.value == 'untrusted'
            assert any(
                record.action == 'data_flow.egress'
                and record.target == 'llm:default'
                and record.decision.get('outcome') == 'deny'
                for record in runtime.audit.trace()
            )
            assert any(
                event.type == EventType.DATA_FLOW_DECISION
                and event.payload.get('outcome') == 'deny'
                for event in runtime.events.list(
                    target='data_flow_sink:llm:default',
                )
            )
            assert runtime.store.get_object_by_name(
                context_object_name(pid, config=SYSTEM_DEFAULT_CONFIG),
                namespace=runtime.memory.resolve_namespace(pid),
            ) is None
        finally:
            runtime.close()

    def test_source_only_normal_event_still_reaches_provider(self) -> None:
        runtime = Runtime.open('local', config=SYSTEM_DEFAULT_CONFIG)
        try:
            assert runtime.config.llm_context.policy == 'source_only'
            client = RecordingActionClient(
                [{'action': 'process_exit', 'payload': {'done': True}}]
            )
            runtime.llm.client = client
            pid = runtime.process.spawn(
                image='base-agent:v0',
                goal='allow a normal event under the product default',
            )
            runtime.memory.create_object(
                pid,
                ObjectType.EVIDENCE,
                {'value': 'normal'},
                metadata=ObjectMetadata(sensitivity='normal'),
                name='source.only.normal.event.marker',
            )

            allowed = runtime.run_process_once(pid)

            assert allowed['ok'], allowed
            assert len(client.user_prompts) == 1
            assert 'source.only.normal.event.marker' in client.user_prompts[0]
        finally:
            runtime.close()

    @pytest.mark.parametrize(
        'malformed_labels',
        [
            None,
            {},
            [],
            'secret',
            {'not_a_label': 'secret'},
            {'tenant': 'tenant-a'},
            {
                **DataLabels().to_dict(),
                'unexpected': 'secret',
            },
        ],
    )
    def test_malformed_event_labels_fail_closed_before_provider_egress(
        self,
        malformed_labels: Any,
    ) -> None:
        runtime = Runtime.open('local', config=SYSTEM_DEFAULT_CONFIG)
        try:
            client = RecordingActionClient(
                [{'action': 'process_exit', 'payload': {'done': True}}]
            )
            runtime.llm.client = client
            pid = runtime.process.spawn(
                image='base-agent:v0',
                goal='reject malformed trusted event labels',
            )
            runtime.events.emit(
                EventType.OBJECT_CREATED,
                source='test',
                target=pid,
                payload={
                    'name': 'malformed.event.label.marker',
                    'data_labels': malformed_labels,
                },
            )

            with pytest.raises(
                ValidationError,
                match='malformed trusted data_labels',
            ):
                runtime.run_process_once(pid)
            assert client.user_prompts == []
        finally:
            runtime.close()

    @pytest.mark.real_deno
    @pytest.mark.parametrize(
        'jit_name',
        ['data_labels', 'sensitivity', 'tenant'],
    )
    @pytest.mark.parametrize(
        ('config', 'persistent_context'),
        [
            pytest.param(SYSTEM_DEFAULT_CONFIG, False, id='source-only'),
            pytest.param(DEFAULT_CONFIG, True, id='persistent-context'),
        ],
    )
    def test_multiplexed_jit_name_redaction_cannot_strip_trusted_event_labels(
        self,
        config: Any,
        persistent_context: bool,
        jit_name: str,
    ) -> None:
        runtime = Runtime.open('local', config=config)
        try:
            assert runtime.config.llm_context.policy == (
                'llm_context_object' if persistent_context else 'source_only'
            )
            if persistent_context:
                runtime.data_flow.register_sink_trust(
                    SinkTrustRule(
                        pattern='llm:default',
                        trust_level=SinkTrustLevel.TRUSTED,
                        max_sensitivity='secret',
                        tenants=('tenant-a',),
                        principals=('principal-a',),
                        identity_sha256=runtime.llms.profile_identity_sha256(
                            'default'
                        ),
                    ),
                    actor='test',
                    require_capability=False,
                )
            _register_multiplexed_image(
                runtime,
                prompt_mode=PROMPT_MODE_LIBOS_DEFAULT,
                default_tools=[
                    'process_exit',
                    'append_memory_object',
                    'create_memory_namespace',
                    'create_memory_object',
                    'list_memory_namespace',
                    'read_memory_object',
                ],
            )
            pid = runtime.process.spawn(
                image='multiplexed-jit:v0',
                goal='do not release a classified event',
            )
            runtime.skills.activate_skill(pid, OBJECT_MEMORY_SKILL, actor=pid)
            # In multiplexed mode this legitimate JIT name is redacted from
            # presentation data. It must never rewrite the trusted security key
            # before data-flow labels are recovered.
            _register_count_tool(runtime, pid, jit_name)
            client = RecordingActionClient(
                [
                    {
                        'action': 'create_memory_object',
                        'type': 'observation',
                        'payload': {'processed': True},
                    }
                ]
            )
            runtime.llm.client = client
            runtime.memory.create_object(
                pid,
                ObjectType.EVIDENCE,
                {'secret': 'MULTIPLEXED_EVENT_LABEL_SENTINEL'},
                metadata=ObjectMetadata(
                    sensitivity='secret',
                    trust_level='untrusted',
                    tenant='tenant-a',
                    principal='principal-a',
                ),
                name='multiplexed.secret.event.marker',
            )

            result = runtime.run_process_once(pid)

            decisions = runtime.store.list_data_flow_decisions(pid=pid)
            assert decisions
            assert decisions[-1].labels.sensitivity.value == 'secret'
            assert decisions[-1].labels.tenant == 'tenant-a'
            assert decisions[-1].labels.principal == 'principal-a'
            context = runtime.store.get_object_by_name(
                context_object_name(pid, config=config),
                namespace=runtime.memory.resolve_namespace(pid),
            )
            if persistent_context:
                assert result['ok'], result
                assert len(client.user_prompts) == 1
                assert decisions[-1].outcome.value == 'allow'
                assert context is not None
                assert context.metadata.sensitivity == 'secret'
                assert context.metadata.tenant == 'tenant-a'
                assert context.metadata.principal == 'principal-a'
                assert context.payload['label_history']['sensitivity'] == 'secret'
            else:
                assert not result['ok']
                assert 'data-flow denied egress' in result['error']
                assert client.user_prompts == []
                assert decisions[-1].outcome.value == 'deny'
                assert context is None
        finally:
            runtime.close()

    @pytest.mark.parametrize("publisher", ["create", "update", "append"])
    def test_secret_off_view_object_event_labels_gate_provider_egress(
        self,
        publisher: str,
    ) -> None:
        runtime = Runtime.open("local")
        try:
            client = RecordingActionClient(
                [
                    {
                        "action": "create_memory_object",
                        "type": "observation",
                        "payload": {"should_not_run": True},
                    }
                ]
            )
            runtime.llm.client = client
            pid = runtime.process.spawn(
                image="base-agent:v0",
                goal=f"deny a secret {publisher} Object event",
            )
            name = f"secret.{publisher}.event.marker"
            handle = runtime.memory.create_object(
                pid,
                ObjectType.EVIDENCE,
                {"entries": []},
                metadata=ObjectMetadata(
                    sensitivity="secret",
                    trust_level="untrusted",
                    tenant="tenant-a",
                    principal="principal-a",
                ),
                name=name,
                immutable=False,
            )
            if publisher != "create":
                process = runtime.process.get(pid)
                process.event_cursor = runtime.store.list_events(target=pid)[-1].event_id
                runtime.store.update_process(process)
                if publisher == "update":
                    runtime.memory.update_object(
                        pid,
                        handle,
                        ObjectPatch(name=f"{name}.updated"),
                    )
                else:
                    runtime.memory.append_object_by_name(
                        pid,
                        name,
                        {"marker": "classified append"},
                    )

            object_event = runtime.store.list_events(target=pid)[-1]
            assert object_event.type in {EventType.OBJECT_CREATED, EventType.OBJECT_UPDATED}
            assert object_event.payload["data_labels"] == {
                "sensitivity": "secret",
                "trust_level": "untrusted",
                "integrity": "unknown",
                "origin": "local",
                "tenant": "tenant-a",
                "principal": "principal-a",
                "declassification_authority": None,
            }

            denied = runtime.run_process_once(pid)

            assert not denied["ok"]
            assert "data-flow denied egress" in denied["error"]
            assert client.user_prompts == []
            decisions = runtime.store.list_data_flow_decisions(pid=pid, outcome="deny")
            assert decisions
            assert decisions[-1].labels.sensitivity.value == "secret"
            assert decisions[-1].labels.tenant == "tenant-a"
            assert decisions[-1].labels.principal == "principal-a"
        finally:
            runtime.close()

    def test_normal_off_view_object_event_still_reaches_provider(self) -> None:
        runtime = Runtime.open("local")
        try:
            client = RecordingActionClient(
                [{"action": "process_exit", "payload": {"done": True}}]
            )
            runtime.llm.client = client
            pid = runtime.process.spawn(
                image="base-agent:v0",
                goal="allow a normal Object event",
            )
            runtime.memory.create_object(
                pid,
                ObjectType.EVIDENCE,
                {"value": "normal"},
                metadata=ObjectMetadata(sensitivity="normal"),
                name="normal.object.event.marker",
            )

            allowed = runtime.run_process_once(pid)

            assert allowed["ok"], allowed
            assert len(client.user_prompts) == 1
            assert "normal.object.event.marker" in client.user_prompts[0]
        finally:
            runtime.close()

    def test_llm_context_label_high_water_survives_persistent_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db = f'{temp_dir}/runtime.sqlite'
            runtime = Runtime.open(db)
            try:
                runtime.llm.client = RecordingActionClient([
                    {'action': 'create_memory_object', 'type': 'observation', 'payload': {'step': 1}},
                ])
                runtime.data_flow.register_sink_trust(
                    SinkTrustRule(
                        pattern='llm:default',
                        trust_level=SinkTrustLevel.TRUSTED,
                        max_sensitivity='secret',
                        tenants=('tenant-a',),
                        principals=('analyst-a',),
                        identity_sha256=runtime.llms.profile_identity_sha256('default'),
                    ),
                    actor='test',
                    require_capability=False,
                )
                pid = runtime.process.spawn(
                    image='base-agent:v0',
                    goal='persist context label high water',
                )
                runtime.skills.activate_skill(pid, OBJECT_MEMORY_SKILL, actor=pid)
                source = runtime.memory.create_object(
                    pid,
                    ObjectType.EVIDENCE,
                    {'secret': 'persistent-context-sentinel'},
                    metadata=ObjectMetadata(
                        sensitivity='secret',
                        tenant='tenant-a',
                        principal='analyst-a',
                    ),
                )
                process = runtime.process.get(pid)
                process.memory_view = runtime.memory.create_view(
                    pid,
                    [source],
                    mode=ViewMode.READ_ONLY,
                )
                runtime.store.update_process(process)

                first = runtime.run_next_process_once()
                assert first['ok'], first
                before = runtime.store.get_object_by_name(
                    context_object_name(pid),
                    namespace=runtime.memory.resolve_namespace(pid),
                )
                assert before is not None
                assert before.metadata.sensitivity == 'secret'
                assert before.metadata.tenant == 'tenant-a'
                assert before.metadata.principal == 'analyst-a'
                assert before.payload['label_history']['sensitivity'] == 'secret'
                before_oid = before.oid
            finally:
                runtime.close()

            reopened = Runtime.open(db)
            try:
                process = reopened.process.get(pid)
                handle = reopened.llm.context_memory.ensure(
                    pid,
                    reopened.images[process.image_id],
                    process,
                    reopened.tools.visible_tools(pid),
                )
                restored = reopened.memory.get_object(pid, handle)

                assert restored.oid != before_oid
                assert restored.metadata.sensitivity == 'secret'
                assert restored.metadata.tenant == 'tenant-a'
                assert restored.metadata.principal == 'analyst-a'
                assert restored.payload['label_history']['sensitivity'] == 'secret'
                assert restored.payload['label_history']['tenant'] == 'tenant-a'
                assert restored.payload['label_history']['principal'] == 'analyst-a'

                later_normal = reopened.memory.create_object(
                    pid,
                    ObjectType.EVIDENCE,
                    {'value': 'later normal context'},
                    metadata=ObjectMetadata(
                        sensitivity='normal',
                        tenant='tenant-a',
                        principal='analyst-a',
                    ),
                )
                process = reopened.process.get(pid)
                process.memory_view = reopened.memory.create_view(
                    pid,
                    [later_normal],
                    mode=ViewMode.READ_ONLY,
                )
                reopened.store.update_process(process)
                reopened.llm.client = RecordingActionClient([
                    {
                        'action': 'create_memory_object',
                        'type': 'observation',
                        'payload': {'step': 2},
                    },
                ])

                second = reopened.run_process_once(pid)
                assert second['ok'], second
                updated = reopened.store.get_object(restored.oid)
                assert updated is not None
                assert updated.metadata.sensitivity == 'secret'
                assert updated.metadata.tenant == 'tenant-a'
                assert updated.metadata.principal == 'analyst-a'
            finally:
                reopened.close()


    def test_context_label_history_reopen_does_not_rewrite_existing_high_water(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db = f'{temp_dir}/runtime.sqlite'
            runtime = Runtime.open(db)
            try:
                pid = runtime.process.spawn(
                    image='base-agent:v0',
                    goal='keep watermark update stable',
                )
                runtime.memory.create_object(
                    pid,
                    ObjectType.PROCESS_STATE,
                    {'kind': 'llm_context', 'entries': []},
                    metadata=ObjectMetadata(sensitivity='secret'),
                    name=context_object_name(pid),
                    immutable=False,
                )
                runtime.store.merge_llm_context_label_history(
                    pid,
                    DataLabels(sensitivity='secret'),
                )
                before = runtime.store.select_table_rows(
                    'llm_context_generations',
                    'pid = ?',
                    (pid,),
                )[0]['updated_at']
            finally:
                runtime.close()

            reopened = Runtime.open(db)
            try:
                after = reopened.store.select_table_rows(
                    'llm_context_generations',
                    'pid = ?',
                    (pid,),
                )[0]['updated_at']
                assert after == before
            finally:
                reopened.close()

    def test_conditional_llm_release_replays_exact_prepared_request_once(self) -> None:
        runtime = Runtime.open('local')
        try:
            client = RecordingActionClient([
                {'action': 'process_exit', 'payload': {'done': True}},
            ])
            runtime.llm.client = client
            runtime.data_flow.register_sink_trust(
                SinkTrustRule(
                    pattern='llm:default',
                    trust_level=SinkTrustLevel.CONDITIONAL,
                    max_sensitivity='secret',
                    identity_sha256=runtime.llms.profile_identity_sha256('default'),
                ),
                actor='test.host',
                require_capability=False,
            )
            pid = runtime.process.spawn(
                image='base-agent:v0',
                goal='resume exact conditional LLM request',
            )
            source = runtime.memory.create_object(
                pid,
                ObjectType.EVIDENCE,
                {'secret': 'CONDITIONAL_LLM_RELEASE_SENTINEL'},
                metadata=ObjectMetadata(sensitivity='secret'),
            )
            process = runtime.process.get(pid)
            process.memory_view = runtime.memory.create_view(
                pid,
                [source],
                mode=ViewMode.READ_ONLY,
            )
            runtime.store.update_process(process)

            waiting = runtime.run_next_process_once()

            assert waiting['waiting_human']
            assert client.user_prompts == []
            durable = runtime.store.get_llm_pending_action(pid)
            assert durable is not None
            assert durable['wait_type'] == 'llm_release'
            request_id = waiting['request_id']
            runtime.human.drain_terminal_queue(auto_approve=True)

            replacement = runtime.memory.create_object(
                pid,
                ObjectType.EVIDENCE,
                {'value': 'MUST_NOT_REBUILD_APPROVED_LLM_REQUEST'},
            )
            process = runtime.process.get(pid)
            process.memory_view = runtime.memory.create_view(
                pid,
                [replacement],
                mode=ViewMode.READ_ONLY,
            )
            runtime.store.update_process(process)

            resumed = runtime.run_next_process_once()

            assert resumed['ok'], resumed
            assert resumed['resumed_after_human']
            assert resumed['action']['action'] == 'process_exit'
            assert len(client.user_prompts) == 1
            assert 'MUST_NOT_REBUILD_APPROVED_LLM_REQUEST' not in client.user_prompts[0]
            assert runtime.human.get(request_id).status.value == 'approved'
            assert runtime.human.pending() == []
            completed = runtime.store.get_llm_pending_action(pid)
            assert completed is not None and completed['status'] == 'completed'
            assert len([
                record
                for record in runtime.audit.trace()
                if record.action == 'llm.release_waiting_human'
            ]) == 1
        finally:
            runtime.close()

    def test_rejected_conditional_llm_release_pauses_without_reprompting(self) -> None:
        runtime = Runtime.open('local')
        try:
            client = RecordingActionClient([
                {'action': 'process_exit', 'payload': {'must_not_run': True}},
            ])
            runtime.llm.client = client
            runtime.data_flow.register_sink_trust(
                SinkTrustRule(
                    pattern='llm:default',
                    trust_level=SinkTrustLevel.CONDITIONAL,
                    max_sensitivity='secret',
                    identity_sha256=runtime.llms.profile_identity_sha256('default'),
                ),
                actor='test.host',
                require_capability=False,
            )
            pid = runtime.process.spawn(
                image='base-agent:v0',
                goal='do not recreate a rejected conditional LLM request',
            )
            source = runtime.memory.create_object(
                pid,
                ObjectType.EVIDENCE,
                {'secret': 'REJECTED_LLM_RELEASE_SENTINEL'},
                metadata=ObjectMetadata(sensitivity='secret'),
            )
            process = runtime.process.get(pid)
            process.memory_view = runtime.memory.create_view(
                pid,
                [source],
                mode=ViewMode.READ_ONLY,
            )
            runtime.store.update_process(process)

            waiting = runtime.run_next_process_once()
            request_id = waiting['request_id']
            runtime.human.reject(request_id, {'approved': False, 'reason': 'test rejection'})

            rejected = runtime.run_next_process_once()

            assert rejected['llm_release_rejected'] is True
            assert rejected['request_id'] == request_id
            assert runtime.process.get(pid).status == ProcessStatus.PAUSED
            assert runtime.run_next_process_once() is None
            assert runtime.human.pending() == []
            assert client.user_prompts == []
            assert len([
                record
                for record in runtime.audit.trace()
                if record.action == 'llm.release_waiting_human'
            ]) == 1
        finally:
            runtime.close()

    def test_parent_cannot_resume_child_after_conditional_llm_release_rejection(self) -> None:
        runtime = Runtime.open('local')
        try:
            client = RecordingActionClient([
                {'action': 'process_exit', 'payload': {'must_not_run': True}},
            ])
            runtime.llm.client = client
            runtime.data_flow.register_sink_trust(
                SinkTrustRule(
                    pattern='llm:default',
                    trust_level=SinkTrustLevel.CONDITIONAL,
                    max_sensitivity='secret',
                    identity_sha256=runtime.llms.profile_identity_sha256('default'),
                ),
                actor='test.host',
                require_capability=False,
            )
            parent = runtime.process.spawn(image='base-agent:v0', goal='manage child')
            _grant_process_spawn(runtime, parent)
            child = runtime.spawn_child_process(
                parent,
                'require Host resume after rejected LLM release',
            )
            source = runtime.memory.create_object(
                child,
                ObjectType.EVIDENCE,
                {'secret': 'REJECTED_CHILD_LLM_RELEASE_SENTINEL'},
                metadata=ObjectMetadata(sensitivity='secret'),
            )
            process = runtime.process.get(child)
            process.memory_view = runtime.memory.create_view(
                child,
                [source],
                mode=ViewMode.READ_ONLY,
            )
            runtime.store.update_process(process)

            waiting = runtime.run_process_once(child)
            request_id = waiting['request_id']
            runtime.human.reject(request_id, {'approved': False, 'reason': 'test rejection'})
            rejected = runtime.run_process_once(child)

            assert rejected['llm_release_rejected'] is True
            assert runtime.process.get(child).status == ProcessStatus.PAUSED

            gated_message = runtime.process.get(child).status_message
            model_pause = runtime.tools.call(
                parent,
                'signal_child_process',
                {
                    'child_pid': child,
                    'signal': 'pause',
                    'reason': 'model must not replace the Host-only gate',
                },
            )

            assert model_pause.ok, model_pause.error
            assert runtime.process.get(child).status_message == gated_message

            model_resume = runtime.tools.call(
                parent,
                'signal_child_process',
                {'child_pid': child, 'signal': 'resume'},
            )

            assert not model_resume.ok
            assert (model_resume.error or '').startswith(
                'execution_error: ProcessError (correlation_id=corr_'
            )
            assert model_resume.payload['error']['code'] == 'execution_error'
            assert model_resume.payload['error']['type'] == 'ProcessError'
            assert model_resume.payload['error']['safe_message'] == model_resume.error
            assert 'Host resume' not in (model_resume.error or '')
            assert runtime.process.get(child).status == ProcessStatus.PAUSED
            assert runtime.run_process_once(child)['skipped'] is True
            assert runtime.human.pending() == []
            assert client.user_prompts == []
            assert len([
                record
                for record in runtime.audit.trace()
                if record.action == 'llm.release_waiting_human'
            ]) == 1

            runtime.process.resume(child)
            renewed = runtime.run_process_once(child)

            assert renewed['waiting_human'] is True
            assert renewed['request_id'] != request_id
            assert len([
                record
                for record in runtime.audit.trace()
                if record.action == 'llm.release_waiting_human'
            ]) == 2
        finally:
            runtime.close()

    def test_conditional_llm_release_opt_out_does_not_persist_prepared_prompt(self) -> None:
        sentinel = 'CONDITIONAL_LLM_RELEASE_NO_RETENTION_SENTINEL'
        with tempfile.TemporaryDirectory() as temp_dir:
            db = f'{temp_dir}/runtime.sqlite'
            config = replace(
                DEFAULT_CONFIG,
                llm=replace(DEFAULT_CONFIG.llm, persist_full_io=False),
            )
            runtime = Runtime.open(db, config=config)
            try:
                client = RecordingActionClient([
                    {'action': 'process_exit', 'payload': {'done': True}},
                ])
                runtime.llm.client = client
                runtime.data_flow.register_sink_trust(
                    SinkTrustRule(
                        pattern='llm:default',
                        trust_level=SinkTrustLevel.CONDITIONAL,
                        max_sensitivity='secret',
                        identity_sha256=runtime.llms.profile_identity_sha256('default'),
                    ),
                    actor='test.host',
                    require_capability=False,
                )
                pid = runtime.process.spawn(
                    image='base-agent:v0',
                    goal='do not retain a conditional LLM prompt',
                )
                source = runtime.memory.create_object(
                    pid,
                    ObjectType.EVIDENCE,
                    {'secret': sentinel},
                    metadata=ObjectMetadata(sensitivity='secret'),
                )
                process = runtime.process.get(pid)
                process.memory_view = runtime.memory.create_view(
                    pid,
                    [source],
                    mode=ViewMode.READ_ONLY,
                )
                runtime.store.update_process(process)

                waiting = runtime.run_next_process_once()

                assert waiting['waiting_human']
                assert client.user_prompts == []
                rows = runtime.store.select_table_rows(
                    'llm_pending_actions',
                    'pid = ?',
                    (pid,),
                )
                assert len(rows) == 1
                assert sentinel not in rows[0]['action_json']
                durable = runtime.store.get_llm_pending_action(pid)
                assert durable is not None
                assert durable['action']['kind'] == 'llm_release_request_redacted'
                assert durable['action']['prepared_request_sha256']
                assert 'request_messages' not in durable['action']
                assert 'egress_payload' not in durable['action']
                assert runtime.process.get(pid).resource_usage.llm_calls == 0
                assert runtime.uow.resources.list_resource_usage_reservations(
                    pid=pid
                ) == []

                runtime.human.drain_terminal_queue(auto_approve=True)
                resumed = runtime.run_next_process_once()

                assert resumed['ok'], resumed
                assert resumed['resumed_after_human']
                assert len(client.user_prompts) == 1
                assert sentinel in client.user_prompts[0]
                assert runtime.process.get(pid).resource_usage.llm_calls == 1
                reservations = (
                    runtime.uow.resources.list_resource_usage_reservations(pid=pid)
                )
                assert len(reservations) == 1
                assert (
                    reservations[0].status
                    is ResourceUsageReservationStatus.SETTLED
                )
                completed = runtime.store.get_llm_pending_action(pid)
                assert completed is not None and completed['status'] == 'completed'
                assert sentinel not in json.dumps(completed['action'], sort_keys=True)
            finally:
                runtime.close()

    def test_redacted_conditional_llm_release_fails_closed_after_reopen(self) -> None:
        sentinel = 'CONDITIONAL_LLM_RELEASE_REOPEN_SENTINEL'
        with tempfile.TemporaryDirectory() as temp_dir:
            db = f'{temp_dir}/runtime.sqlite'
            config = replace(
                DEFAULT_CONFIG,
                llm=replace(DEFAULT_CONFIG.llm, persist_full_io=False),
            )
            runtime = Runtime.open(db, config=config)
            try:
                runtime.llm.client = RecordingActionClient([
                    {'action': 'process_exit', 'payload': {'must_not_run': True}},
                ])
                runtime.data_flow.register_sink_trust(
                    SinkTrustRule(
                        pattern='llm:default',
                        trust_level=SinkTrustLevel.CONDITIONAL,
                        max_sensitivity='secret',
                        identity_sha256=runtime.llms.profile_identity_sha256('default'),
                    ),
                    actor='test.host',
                    require_capability=False,
                )
                pid = runtime.process.spawn(
                    image='base-agent:v0',
                    goal='fail a redacted release closed after reopen',
                )
                source = runtime.memory.create_object(
                    pid,
                    ObjectType.EVIDENCE,
                    {'secret': sentinel},
                    metadata=ObjectMetadata(sensitivity='secret'),
                )
                process = runtime.process.get(pid)
                process.memory_view = runtime.memory.create_view(
                    pid,
                    [source],
                    mode=ViewMode.READ_ONLY,
                )
                runtime.store.update_process(process)
                waiting = runtime.run_next_process_once()
                request_id = waiting['request_id']
            finally:
                runtime.close()

            reopened = Runtime.open(db, config=config)
            try:
                client = RecordingActionClient([
                    {'action': 'process_exit', 'payload': {'must_not_run': True}},
                ])
                reopened.llm.client = client

                assert client.user_prompts == []
                assert reopened.process.get(pid).status == ProcessStatus.FAILED
                assert reopened.human.get(request_id).status.value == 'cancelled'
                pending = reopened.store.get_llm_pending_action(pid)
                assert pending is not None and pending['status'] == 'resuming'
                assert any(
                    record.action == 'llm.release_resume_payload_unavailable'
                    and record.target == f'human_request:{request_id}'
                    and record.decision.get('replayed') is False
                    for record in reopened.audit.trace()
                )
                assert any(
                    event.type == EventType.PROCESS_EXITED
                    and event.source == pid
                    and event.payload.get('status') == ProcessStatus.FAILED.value
                    for event in reopened.events.list()
                )
            finally:
                reopened.close()

    def test_llm_context_rendered_prompt_is_charged_to_materialization_budget_before_model_call(self) -> None:
        runtime = Runtime.open('local')
        try:
            runtime.llm.client = RecordingActionClient([{'action': 'process_exit', 'payload': {'should_not_run': True}}])
            pid = runtime.process.spawn(
                image='base-agent:v0',
                goal='budget context before model call',
                resource_budget=ResourceBudget(
                    max_context_materialization_tokens=100_000,
                    max_context_materialization_total_tokens=1,
                ),
            )

            result = runtime.run_next_process_once()

            assert result['resource_limit_exceeded']
            assert runtime.llm.client.tool_batches == []
            assert runtime.process.get(pid).status == ProcessStatus.KILLED
        finally:
            runtime.close()

    def test_llm_prompt_lists_only_process_visible_tools(self) -> None:
        runtime = Runtime.open('local')
        try:
            client = RecordingActionClient([{'action': 'process_exit', 'payload': {'done': True}}])
            runtime.llm.client = client
            pid = runtime.process.spawn(image='base-agent:v0', goal='exit')
            runtime.run_next_process_once()
            tool_names = {tool['function']['name'] for tool in runtime.llm.client.tool_batches[0]}
            assert 'process_exit' in tool_names
            assert 'read_text_file' not in tool_names
            assert 'read_text_file' not in runtime.llm.client.user_prompts[0]
        finally:
            runtime.close()

    @pytest.mark.real_deno
    def test_multiplexed_jit_tool_call_dispatches_real_jit_tool(self) -> None:
        runtime = Runtime.open('local')
        try:
            _register_multiplexed_image(runtime)
            pid = runtime.process.spawn(image='multiplexed-jit:v0', goal='count with a JIT tool')
            _register_count_tool(runtime, pid, 'count_chars')
            runtime.llm.client = RecordingActionClient([
                {
                    'action': JIT_MULTIPLEXER_TOOL_NAME,
                    'tool_name': 'count_chars',
                    'arguments': {'text': 'hello'},
                }
            ])

            result = runtime.run_next_process_once()
            tool_names = {tool['function']['name'] for tool in runtime.llm.client.tool_batches[0]}

            assert result['ok'], result
            assert result['action']['action'] == 'count_chars'
            assert result['result']['payload'] == {'count': 5}
            assert JIT_MULTIPLEXER_TOOL_NAME in tool_names
            assert 'count_chars' not in tool_names
        finally:
            runtime.close()

    @pytest.mark.real_deno
    def test_multiplexed_jit_direct_name_and_bad_args_are_repairable(self) -> None:
        config = replace(DEFAULT_CONFIG, llm=replace(DEFAULT_CONFIG.llm, action_repair_attempts=3))
        runtime = Runtime.open('local', config=config)
        try:
            _register_multiplexed_image(runtime)
            pid = runtime.process.spawn(image='multiplexed-jit:v0', goal='repair bad JIT action')
            _register_count_tool(
                runtime,
                pid,
                'strict_count',
                input_schema={
                    'type': 'object',
                    'properties': {'text': {'type': 'string'}},
                    'required': ['text'],
                    'additionalProperties': False,
                },
            )
            runtime.llm.client = RecordingActionClient([
                {'action': 'strict_count', 'text': 'hello'},
                {
                    'action': JIT_MULTIPLEXER_TOOL_NAME,
                    'tool_name': 'strict_count',
                    'arguments': {'extra': 'rejected'},
                },
                {'action': 'process_exit', 'payload': {'done': True}},
            ])

            result = runtime.run_next_process_once()

            assert result['ok'], result
            assert result['action']['action'] == 'process_exit'
            repairs = [record for record in runtime.audit.trace() if record.action == 'llm.action_repair_requested']
            assert any('strict_count' in str(record.decision) for record in repairs)
            assert any('Additional properties' in str(record.decision) for record in repairs)
            assert not any(
                record.action == 'tool.call' and record.decision.get('tool') == 'strict_count'
                for record in runtime.audit.trace()
            )
        finally:
            runtime.close()

    @pytest.mark.real_deno
    def test_multiplexed_prompt_context_hides_jit_catalog(self) -> None:
        runtime = Runtime.open('local')
        try:
            _register_multiplexed_image(runtime, prompt_mode=PROMPT_MODE_LIBOS_DEFAULT)
            pid = runtime.process.spawn(image='multiplexed-jit:v0', goal='hide catalog')
            _register_count_tool(runtime, pid, 'secret_count')
            runtime.events.emit(
                EventType.TOOL_COMPLETED,
                source='tool:secret_count',
                target=pid,
                payload={'secret_count': {'action': 'secret_count'}},
            )
            runtime.llm.client = RecordingActionClient([{'action': 'process_exit', 'payload': {'done': True}}])

            runtime.run_next_process_once()

            prompt = runtime.llm.client.user_prompts[0]
            tool_names = {tool['function']['name'] for tool in runtime.llm.client.tool_batches[0]}
            assert JIT_MULTIPLEXER_TOOL_NAME in prompt
            assert 'secret_count' not in prompt
            assert JIT_MULTIPLEXER_TOOL_NAME in tool_names
            assert 'secret_count' not in tool_names
            assert JIT_MULTIPLEXER_TOOL_NAME in runtime.tools.model_tool_names(pid)
            assert 'secret_count' not in runtime.tools.model_tool_names(pid)
        finally:
            runtime.close()

    @pytest.mark.real_deno
    def test_multiplexed_prompt_context_hides_skill_jit_catalog(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            skill_dir = write_skill_package(
                Path(temp_dir),
                'secret-jit-skill',
                jit_tools=[
                    {
                        'name': 'skill_secret_count',
                        'description': 'Count text characters.',
                        'source_path': 'scripts/skill_secret_count.ts',
                        'input_schema': {'type': 'object'},
                        'output_schema': {'type': 'object'},
                        'tests': [{'args': {'text': 'abc'}, 'expected': {'count': 3}}],
                    }
                ],
                scripts={
                    'scripts/skill_secret_count.ts': COUNT_CHARS_SOURCE
                },
                body='Use this skill without relying on an automatic JIT catalog.\n',
            )
            runtime = Runtime.open('local')
            try:
                _register_multiplexed_image(runtime, prompt_mode=PROMPT_MODE_LIBOS_DEFAULT)
                pid = runtime.process.spawn(image='multiplexed-jit:v0', goal='hide skill catalog')
                runtime.skills.register_skill_from_path(skill_dir, actor='cli', require_capability=False)
                runtime.capability.grant(pid, 'skill:secret-jit-skill', [CapabilityRight.EXECUTE], issued_by='test')
                runtime.skills.activate_skill(pid, 'secret-jit-skill', actor=pid)
                runtime.llm.client = RecordingActionClient([{'action': 'process_exit', 'payload': {'done': True}}])

                runtime.run_next_process_once()

                prompt = runtime.llm.client.user_prompts[0]
                assert JIT_MULTIPLEXER_TOOL_NAME in prompt
                assert 'skill_secret_count' not in prompt
                assert 'tool_secret' not in prompt
                assert 'secret-jit-skill' in prompt
            finally:
                runtime.close()

    def test_llm_context_appends_updated_object_version(self) -> None:
        runtime = Runtime.open('local')
        try:
            runtime.llm.client = RecordingActionClient([
                {'action': 'create_memory_object', 'type': 'observation', 'payload': {'step': 1}},
                {'action': 'process_exit', 'payload': {'done': True}},
            ])
            pid = runtime.process.spawn(image='base-agent:v0', goal='track object updates')
            runtime.skills.activate_skill(pid, OBJECT_MEMORY_SKILL, actor=pid)
            handle = runtime.memory.create_object(
                pid=pid,
                object_type=ObjectType.OBSERVATION,
                payload={'value': 'old-object-token'},
                immutable=False,
                name='changing-observation',
            )
            process = runtime.process.get(pid)
            process.memory_view = runtime.memory.create_view(pid, [handle], mode=ViewMode.READ_ONLY)
            runtime.store.update_process(process)

            runtime.run_next_process_once()
            runtime.memory.update_object(pid, handle, ObjectPatch(payload={'value': 'new-object-token'}))
            runtime.run_next_process_once()

            first, second = runtime.llm.client.user_prompts
            assert 'old-object-token' in first
            assert 'new-object-token' in second
            assert second.startswith(first)
        finally:
            runtime.close()

    def test_parallel_tool_calls_disabled_single_call_uses_single_action_path(self) -> None:
        runtime = Runtime.open('local')
        try:
            runtime.llm.client = MultiToolActionClient([
                [{'action': 'process_exit', 'payload': {'done': True}}],
            ])
            pid = runtime.process.spawn(image='base-agent:v0', goal='parallel disabled')

            result = runtime.run_next_process_once()

            assert result['ok']
            assert result['action']['action'] == 'process_exit'
            assert 'parallel_tool_calls' not in result
            assert runtime.process.get(pid).status == ProcessStatus.EXITED
            assert not any(record.action == 'llm.action_batch' for record in runtime.audit.trace())
        finally:
            runtime.close()

    def test_parallel_tool_calls_disabled_still_dispatches_every_returned_call_in_order(self) -> None:
        # Some providers ignore ``parallel_tool_calls=false``. A model-selected
        # call must never be silently discarded: the response is dispatched as
        # one ordered batch through the governed sequential path.
        runtime = Runtime.open('local')
        try:
            runtime.llm.client = MultiToolActionClient([
                [
                    {'action': 'create_memory_object', 'type': 'observation', 'payload': {'step': 1}},
                    {'action': 'process_exit', 'payload': {'done': True}},
                ]
            ])
            pid = runtime.process.spawn(image='base-agent:v0', goal='parallel disabled')
            runtime.skills.activate_skill(pid, OBJECT_MEMORY_SKILL, actor=pid)

            result = runtime.run_next_process_once()

            assert result['ok']
            assert result['parallel_tool_calls'] is True
            assert result['executed_count'] == 2
            assert [action['action'] for action in result['actions']] == ['create_memory_object', 'process_exit']
            assert runtime.process.get(pid).status == ProcessStatus.EXITED
            tool_calls = [
                record.decision.get('tool')
                for record in runtime.audit.trace()
                if record.action == 'tool.call'
            ]
            assert tool_calls[:2] == ['create_memory_object', 'process_exit']
            llm_call = runtime.store.list_llm_calls(pid)[0]
            assert llm_call.request_options['openai_parallel_tool_calls_enabled'] is False
            batches = [record for record in runtime.audit.trace() if record.action == 'llm.action_batch']
            assert len(batches) == 1
            assert batches[0].decision['requested_count'] == 2
            assert batches[0].decision['executed_count'] == 2
        finally:
            runtime.close()

    def test_parallel_tool_calls_disabled_invalid_extra_call_repairs_before_dispatch(self) -> None:
        config = replace(DEFAULT_CONFIG, llm=replace(DEFAULT_CONFIG.llm, action_repair_attempts=2))
        runtime = Runtime.open('local', config=config)
        try:
            runtime.llm.client = MultiToolActionClient([
                [
                    {'action': 'process_exit', 'payload': {'should_not_run': True}},
                    {'action': 'create_memory_object', 'type': 'observation', 'payload': {'hidden': True}},
                ],
                [{'action': 'process_exit', 'payload': {'done': True}}],
            ])
            pid = runtime.process.spawn(image='base-agent:v0', goal='repair hidden batch member')

            result = runtime.run_next_process_once()

            assert result['ok']
            assert result['action']['action'] == 'process_exit'
            assert len(runtime.llm.client.user_prompts) == 2
            repairs = [record for record in runtime.audit.trace() if record.action == 'llm.action_repair_requested']
            assert len(repairs) == 1
            assert 'create_memory_object' in repairs[0].decision['error']
            assert 'one or more' in runtime.llm.client.user_prompts[1]
            exits = [
                record for record in runtime.audit.trace()
                if record.action == 'tool.call' and record.decision.get('tool') == 'process_exit'
            ]
            assert len(exits) == 1
        finally:
            runtime.close()

    def test_parallel_tool_calls_execute_batch_in_order_and_record_observability(self) -> None:
        config = replace(DEFAULT_CONFIG, llm=replace(DEFAULT_CONFIG.llm, parallel_tool_calls=True))
        runtime = Runtime.open('local', config=config)
        try:
            runtime.llm.client = MultiToolActionClient([
                [
                    {'action': 'create_memory_object', 'type': 'observation', 'payload': {'step': 1}},
                    {'action': 'process_exit', 'payload': {'done': True}},
                ]
            ])
            pid = runtime.process.spawn(image='base-agent:v0', goal='parallel enabled')
            runtime.skills.activate_skill(pid, OBJECT_MEMORY_SKILL, actor=pid)

            result = runtime.run_next_process_once()

            assert result['ok']
            assert result['parallel_tool_calls'] is True
            assert result['executed_count'] == 2
            assert [action['action'] for action in result['actions']] == ['create_memory_object', 'process_exit']
            assert runtime.process.get(pid).status == ProcessStatus.EXITED
            tool_calls = [
                record.decision.get('tool')
                for record in runtime.audit.trace()
                if record.action == 'tool.call'
            ]
            assert tool_calls[:2] == ['create_memory_object', 'process_exit']
            llm_call = runtime.store.list_llm_calls(pid)[0]
            assert llm_call.request_options['openai_parallel_tool_calls_enabled'] is True
            assert llm_call.tool_calls[0]['name'] == 'create_memory_object'
            assert llm_call.observability['tool_calls']['sha256']
            llm_operation = next(
                operation
                for operation in runtime.store.list_operations(pid=pid)
                if operation.name == 'llm.action_selection'
            )
            tool_operations = [
                operation
                for operation in runtime.store.list_operations(root_operation_id=llm_operation.operation_id)
                if operation.kind.value == 'tool_call'
            ]
            assert {operation.name for operation in tool_operations} == {
                'tool.create_memory_object',
                'tool.process_exit',
            }
            assert {operation.parent_operation_id for operation in tool_operations} == {llm_operation.operation_id}
            batches = [record for record in runtime.audit.trace() if record.action == 'llm.action_batch']
            assert len(batches) == 1
            assert batches[0].decision['executed_count'] == 2
            assert batches[0].decision['stop_reason'] == 'process_terminal'
        finally:
            runtime.close()

    def test_parallel_tool_calls_invalid_batch_repairs_before_dispatch(self) -> None:
        config = replace(
            DEFAULT_CONFIG,
            llm=replace(DEFAULT_CONFIG.llm, parallel_tool_calls=True, action_repair_attempts=2),
        )
        runtime = Runtime.open('local', config=config)
        try:
            runtime.llm.client = MultiToolActionClient([
                [
                    {'action': 'create_memory_object', 'type': 'observation', 'payload': {'should_not_run': True}},
                    {'action': 'missing_tool', 'payload': {'bad': True}},
                ],
                [{'action': 'process_exit', 'payload': {'done': True}}],
            ])
            pid = runtime.process.spawn(image='base-agent:v0', goal='repair invalid batch')
            runtime.skills.activate_skill(pid, OBJECT_MEMORY_SKILL, actor=pid)

            result = runtime.run_next_process_once()

            assert result['ok']
            assert result['action']['action'] == 'process_exit'
            assert len(runtime.llm.client.user_prompts) == 2
            assert not any(
                record.action == 'tool.call' and record.decision.get('tool') == 'create_memory_object'
                for record in runtime.audit.trace()
            )
            repairs = [record for record in runtime.audit.trace() if record.action == 'llm.action_repair_requested']
            assert len(repairs) == 1
            assert 'missing_tool' in repairs[0].decision['error']
        finally:
            runtime.close()

    def test_batch_observing_new_project_guidance_waits_for_a_fresh_model_call(self, tmp_path: Path) -> None:
        config = replace(DEFAULT_CONFIG, llm=replace(DEFAULT_CONFIG.llm, parallel_tool_calls=True))
        runtime = Runtime.open(':memory:', config=config, substrate=LocalResourceProviderSubstrate(tmp_path))
        try:
            (tmp_path / 'pkg').mkdir()
            (tmp_path / 'pkg/AGENTS.md').write_text('Use the scoped build target.', encoding='utf-8')
            (tmp_path / 'pkg/input.txt').write_text('input', encoding='utf-8')
            write = {'action': 'write_text_file', 'path': 'pkg/output.txt', 'content': 'output',
                     'expected_content_sha256': 'missing'}
            client = MultiToolActionClient([
                [{'action': 'read_file_lines', 'path': 'pkg/input.txt'}, write],
                [write],
            ])
            runtime.llm.client = client
            pid = runtime.process.spawn(image=config.runtime.coding_image_id, goal='Read then write')
            runtime.filesystem.grant_workspace(pid, ['read', 'write'], issued_by='host')
            for skill in ('agent-libos-coding-workspace', 'agent-libos-workspace-editing'):
                runtime.skills.activate_skill(pid, skill, actor=pid)

            result = runtime.run_process_once(pid)
            assert result['stop_reason'] == 'project_guidance_changed'
            assert result['executed_count'] == 1
            assert not (tmp_path / 'pkg/output.txt').exists()
            assert 'Use the scoped build target.' not in client.user_prompts[0]
            assert runtime.run_process_once(pid)['ok']
            assert 'Use the scoped build target.' in client.user_prompts[1]
            assert (tmp_path / 'pkg/output.txt').read_text() == 'output'
        finally:
            runtime.close()

    def test_scoped_write_waits_for_a_delivered_excerpt_under_a_small_budget(self, tmp_path: Path) -> None:
        runtime = Runtime.open(':memory:', config=SYSTEM_DEFAULT_CONFIG, substrate=LocalResourceProviderSubstrate(tmp_path))
        try:
            (tmp_path / 'pkg').mkdir()
            (tmp_path / 'pkg/AGENTS.md').write_text('Run the scoped check.\n' * 512, encoding='utf-8')
            write = {'action': 'write_text_file', 'path': 'pkg/output.txt', 'content': 'output',
                     'expected_content_sha256': 'missing'}
            runtime.llm.client = client = MultiToolActionClient([[write], [write]])
            pid = runtime.process.spawn(image=runtime.config.runtime.coding_image_id, goal='Write the output',
                                        resource_budget=ResourceBudget(max_context_materialization_tokens=400))
            runtime.filesystem.grant_workspace(pid, ['read', 'write'], issued_by='host')
            runtime.skills.activate_skill(pid, 'agent-libos-workspace-editing', actor=pid)
            runtime.run_process_once(pid)
            assert not (tmp_path / 'pkg/output.txt').exists()
            assert 'Run the scoped check.' not in client.user_prompts[0]

            runtime.run_process_once(pid)
            assert 'Run the scoped check.' in client.user_prompts[1]
            assert client.user_prompts[1].count('Run the scoped check.') < 512
            assert (tmp_path / 'pkg/output.txt').read_text() == 'output'
        finally:
            runtime.close()

    def test_minimal_scoped_excerpt_reports_insufficient_context_and_recovers(self, tmp_path):
        runtime = Runtime.open(':memory:', config=SYSTEM_DEFAULT_CONFIG, substrate=LocalResourceProviderSubstrate(tmp_path))
        try:
            (tmp_path / "pkg").mkdir()
            (tmp_path / "pkg/AGENTS.md").write_text("Review the scoped instructions.\n" * 80)
            pid = runtime.process.spawn(image=runtime.config.runtime.coding_image_id, goal="Write a file",
                                        resource_budget=ResourceBudget(max_context_materialization_tokens=100))
            runtime.filesystem.grant_workspace(pid, ["read", "write"], issued_by="host")
            runtime.skills.activate_skill(pid, "agent-libos-workspace-editing", actor=pid)
            args = {"path": "pkg/out", "content": "done", "expected_content_sha256": "missing"}
            assert not runtime.tools.call(pid, "write_text_file", args).ok
            runtime.llm.client = client = RecordingActionClient([{"action": "discover_skills", "query": "coding"}] * 2)
            assert runtime.run_process_once(pid)["ok"]
            assert "Review the scoped instructions." not in client.user_prompts[0]
            denied = runtime.tools.call(pid, "write_text_file", args)
            assert not denied.ok and "ProjectGuidanceContextTooSmall" in denied.error
            assert not (tmp_path / "pkg/out").exists()
            process = runtime.process.get(pid)
            process.resource_budget = replace(process.resource_budget, max_context_materialization_tokens=400)
            runtime.store.update_process(process)
            assert runtime.run_process_once(pid)["ok"]
            assert "Review the scoped instructions." in client.user_prompts[1]
            assert runtime.tools.call(pid, "write_text_file", args).ok
        finally:
            runtime.close()

    @pytest.mark.parametrize("layout", ["legacy_v1", "cache_optimized_v2"])
    def test_context_log_uses_the_selected_scoped_excerpt(self, tmp_path, monkeypatch, layout):
        config = replace(DEFAULT_CONFIG, llm=replace(DEFAULT_CONFIG.llm, prompt_layout=layout))
        runtime = Runtime.open(":memory:", config=config, substrate=LocalResourceProviderSubstrate(tmp_path))
        try:
            (tmp_path / "pkg").mkdir()
            text = "Review this scoped guide.\n" * 256
            (tmp_path / "pkg/AGENTS.md").write_text(text)
            pid = runtime.process.spawn(image=config.runtime.coding_image_id, goal="Read the scoped guide")
            runtime.filesystem.grant_workspace(pid, ["read"], issued_by="host")
            assert runtime.coding_guidance.target(pid, "pkg/out", cwd=".")
            oid, = runtime.coding_guidance.pending_review(pid)
            runtime.llm.client = client = RecordingActionClient([{"action": "discover_skills", "query": "coding"}])
            # Constrain the source selection while leaving room for the append-only context log.
            monkeypatch.setattr(runtime.llm, "_materialization_budget_tokens", lambda *args, **kwargs: 400)
            assert runtime.run_process_once(pid)["ok"]
            manifest, = runtime.store.list_context_materialization_manifests(pid=pid)
            entry, = (item for item in manifest.objects if item["oid"] == oid)
            assert entry["transform"] == "project_guidance_excerpt" and entry["tokens"] <= 400
            assert 0 < entry["excerpt_chars"] < len(text)
            excerpt = text[:entry["excerpt_chars"]]
            assert client.user_prompts[0].count("Review this scoped guide.") == excerpt.count("Review this scoped guide.")
            assert not runtime.coding_guidance.pending_review(pid)
        finally:
            runtime.close()

    @pytest.mark.parametrize(("approve", "retain", "changed"), [
        (True, True, False), (True, True, True), (True, False, False), (False, True, False),
    ], ids=["approved-reopen", "changed-reopen", "approved-volatile", "rejected"])
    def test_scoped_guidance_delivery_after_conditional_release(self, tmp_path, approve, retain, changed):
        workspace = tmp_path / "repo"
        workspace.mkdir()
        db = tmp_path / "runtime.sqlite"
        substrate = LocalResourceProviderSubstrate(workspace)
        config = replace(SYSTEM_DEFAULT_CONFIG, llm=replace(SYSTEM_DEFAULT_CONFIG.llm, persist_full_io=retain))
        runtime = Runtime.open(db, config=config, substrate=substrate)
        try:
            (workspace / "pkg").mkdir()
            guide = "Use the scoped check."
            (workspace / "pkg/AGENTS.md").write_text(guide)
            pid = runtime.process.spawn(image=runtime.config.runtime.coding_image_id, goal="Review the project")
            runtime.filesystem.grant_workspace(pid, ["read", "write"], issued_by="host")
            runtime.skills.activate_skill(pid, "agent-libos-workspace-editing", actor=pid)
            assert runtime.coding_guidance.target(pid, "pkg/out", cwd=".")
            pending = runtime.coding_guidance.pending_review(pid)
            assert len(pending) == 1
            secret = runtime.memory.create_object(pid, ObjectType.EVIDENCE, {"item": "conditional input"},
                                                  metadata=ObjectMetadata(sensitivity="secret"))
            runtime.process.add_handle_to_process_view(pid, secret)
            runtime.data_flow.register_sink_trust(
                SinkTrustRule(pattern="llm:default", trust_level=SinkTrustLevel.CONDITIONAL, max_sensitivity="secret",
                              identity_sha256=runtime.llms.profile_identity_sha256("default")),
                actor="test.host", require_capability=False,
            )
            runtime.llm.client = client = RecordingActionClient([{"action": "discover_skills", "query": "coding"}])
            waiting = runtime.run_process_once(pid)
            assert waiting["waiting_human"] and client.user_prompts == []
            assert runtime.coding_guidance.pending_review(pid) == pending
            if approve:
                runtime.human.drain_terminal_queue(auto_approve=True)
                if retain:
                    runtime.close()
                    if changed:
                        (workspace / "pkg/AGENTS.md").write_text("A different scoped check.")
                    runtime = Runtime.open(db, config=config, substrate=substrate)
                    runtime.llm.client = client
            else:
                runtime.human.reject(waiting["request_id"], {"approved": False})
            result = runtime.run_process_once(pid)
            if approve:
                assert result["resumed_after_human"] and guide in client.user_prompts[0]
                assert not runtime.coding_guidance.pending_review(pid)
                written = runtime.tools.call(pid, "write_text_file", {
                    "path": "pkg/out", "content": "done", "expected_content_sha256": "missing",
                })
                if changed:
                    assert not written.ok and "ReviewNewProjectGuidanceBeforeWriting" in written.error
                    assert not (workspace / "pkg/out").exists()
                else:
                    assert written.ok, written.error
            else:
                assert result["llm_release_rejected"] and client.user_prompts == []
                assert runtime.coding_guidance.pending_review(pid) == pending
            assert bool(runtime.store.list_audit(actor=pid, action="primitive.llm.complete")) == approve
        finally:
            runtime.close()

    def test_parallel_tool_calls_stop_after_process_exit(self) -> None:
        config = replace(DEFAULT_CONFIG, llm=replace(DEFAULT_CONFIG.llm, parallel_tool_calls=True))
        runtime = Runtime.open('local', config=config)
        try:
            runtime.llm.client = MultiToolActionClient([
                [
                    {'action': 'process_exit', 'payload': {'done': True}},
                    {'action': 'create_memory_object', 'type': 'observation', 'payload': {'should_not_run': True}},
                ]
            ])
            pid = runtime.process.spawn(image='base-agent:v0', goal='stop after exit')
            runtime.skills.activate_skill(pid, OBJECT_MEMORY_SKILL, actor=pid)

            result = runtime.run_next_process_once()

            assert result['ok']
            assert result['executed_count'] == 1
            assert result['action']['action'] == 'process_exit'
            assert runtime.process.get(pid).status == ProcessStatus.EXITED
            assert not any(
                record.action == 'tool.call' and record.decision.get('tool') == 'create_memory_object'
                for record in runtime.audit.trace()
            )
            batch = [record for record in runtime.audit.trace() if record.action == 'llm.action_batch'][0]
            assert batch.decision['stop_reason'] == 'process_terminal'
        finally:
            runtime.close()

    def test_parallel_tool_calls_stop_after_exec_process_contract_change(self) -> None:
        config = replace(DEFAULT_CONFIG, llm=replace(DEFAULT_CONFIG.llm, parallel_tool_calls=True))
        runtime = Runtime.open('local', config=config)
        try:
            source_image_id = 'exec-contract-source:v0'
            base_image = runtime.images['base-agent:v0']
            runtime.register_image(
                replace(
                    base_image,
                    image_id=source_image_id,
                    name='exec-contract-source',
                    default_tools=[
                        *base_image.default_tools,
                        'commit_checkpoint_to_image',
                    ],
                ),
                actor='test',
            )
            runtime.llm.client = MultiToolActionClient([
                [
                    {
                        'action': 'exec_process',
                        'image': 'base-agent:v0',
                        'goal': 'continue under the replacement image contract',
                    },
                    {'action': 'get_current_time', 'timezone': 'UTC'},
                ]
            ])
            pid = runtime.process.spawn(image=source_image_id, goal='replace this contract')
            runtime.capability.grant(
                pid,
                'image:base-agent:v0',
                [CapabilityRight.READ],
                issued_by='test',
            )
            runtime.skills.activate_skill(
                pid,
                'agent-libos-agent-images',
                actor=pid,
            )
            runtime.skills.activate_skill(
                pid,
                'agent-libos-runtime-session',
                actor=pid,
            )

            result = runtime.run_next_process_once()

            assert result['ok']
            assert result['parallel_tool_calls'] is True
            assert result['executed_count'] == 1
            assert result['action']['action'] == 'exec_process'
            assert result['stop_reason'] == 'process_exec'
            assert runtime.process.get(pid).status == ProcessStatus.RUNNABLE
            assert not any(
                record.action == 'tool.call'
                and record.decision.get('tool') == 'get_current_time'
                for record in runtime.audit.trace()
            )
            batch = [
                record
                for record in runtime.audit.trace()
                if record.action == 'llm.action_batch'
            ][0]
            assert batch.decision['stop_reason'] == 'process_exec'
        finally:
            runtime.close()

    def test_parallel_tool_calls_interrupt_notice_is_not_counted_as_executed(self) -> None:
        config = replace(DEFAULT_CONFIG, llm=replace(DEFAULT_CONFIG.llm, parallel_tool_calls=True))
        runtime = Runtime.open('local', config=config)
        try:
            runtime.llm.client = MultiToolActionClient([
                [
                    {'action': 'get_current_time', 'timezone': 'UTC'},
                    {'action': 'process_exit', 'payload': {'should_not_run': True}},
                ]
            ])
            pid = runtime.process.spawn(image='base-agent:v0', goal='parallel interrupt')
            runtime.skills.activate_skill(pid, RUNTIME_SESSION_SKILL, actor=pid)
            runtime.messages.post(
                sender='test',
                recipient_pid=pid,
                kind=ProcessMessageKind.INTERRUPT,
                subject='urgent',
            )

            result = runtime.run_process_once(pid)

            assert result['ok']
            assert result['parallel_tool_calls'] is True
            assert result['executed_count'] == 0
            assert result['actions'] == []
            assert result['results'] == []
            assert result['stop_reason'] == 'interrupted_by_message'
            assert result['action']['action'] == 'get_current_time'
            assert result['result']['interrupted_by_message']
            assert result['stopped_action']['action'] == 'get_current_time'
            assert result['stopped_result']['interrupted_by_message']
            assert not any(record.action == 'primitive.clock.now' for record in runtime.audit.trace())
            assert not any(record.action == 'tool.call' for record in runtime.audit.trace())
            batch = [record for record in runtime.audit.trace() if record.action == 'llm.action_batch'][0]
            assert batch.decision['executed_count'] == 0
            assert batch.decision['stop_reason'] == 'interrupted_by_message'
        finally:
            runtime.close()

    def test_parallel_tool_calls_tool_failure_keeps_quantum_ok(self) -> None:
        config = replace(DEFAULT_CONFIG, llm=replace(DEFAULT_CONFIG.llm, parallel_tool_calls=True))
        runtime = Runtime.open('local', config=config)
        try:
            runtime.llm.client = MultiToolActionClient([
                [
                    {'action': 'get_current_time', 'timezone': 'Mars/Olympus'},
                    {'action': 'process_exit', 'payload': {'should_not_run': True}},
                ]
            ])
            pid = runtime.process.spawn(image='base-agent:v0', goal='parallel tool failure')
            runtime.skills.activate_skill(pid, RUNTIME_SESSION_SKILL, actor=pid)

            result = runtime.run_process_once(pid)

            assert result['ok']
            assert result['parallel_tool_calls'] is True
            assert result['executed_count'] == 1
            assert result['action']['action'] == 'get_current_time'
            assert result['result']['ok'] is False
            assert (result['result']['error'] or '').startswith(
                'validation_error: ValidationError (correlation_id=corr_'
            )
            assert 'unknown timezone' not in (result['result']['error'] or '')
            assert result['stop_reason'] == 'tool_failed'
            assert runtime.process.get(pid).status == ProcessStatus.RUNNABLE
            assert not any(
                record.action == 'tool.call' and record.decision.get('tool') == 'process_exit'
                for record in runtime.audit.trace()
            )
        finally:
            runtime.close()

    def test_parallel_tool_calls_message_wait_stops_batch_and_resumes_pending_action(self) -> None:
        config = replace(DEFAULT_CONFIG, llm=replace(DEFAULT_CONFIG.llm, parallel_tool_calls=True))
        runtime = Runtime.open('local', config=config)
        try:
            runtime.llm.client = MultiToolActionClient([
                [
                    {'action': 'create_memory_object', 'type': 'observation', 'payload': {'step': 'before-wait'}},
                    {'action': 'receive_process_messages', 'channel': 'control', 'correlation_id': 'job-1'},
                    {'action': 'process_exit', 'payload': {'should_not_run': True}},
                ]
            ])
            parent = runtime.process.spawn(image='base-agent:v0', goal='parent')
            _grant_process_spawn(runtime, parent)
            child = runtime.spawn_child_process(parent, 'parallel message wait')
            runtime.skills.activate_skill(child, CHILD_PROCESSES_SKILL, actor=child)
            runtime.skills.activate_skill(child, OBJECT_MEMORY_SKILL, actor=child)

            waiting = runtime.run_process_once(child)

            assert waiting['waiting_message']
            assert waiting['parallel_tool_calls'] is True
            assert waiting['executed_count'] == 1
            assert waiting['completed_actions'][0]['action'] == 'create_memory_object'
            assert runtime.process.get(child).status == ProcessStatus.WAITING_EVENT
            pending = runtime.store.get_llm_pending_action(child)
            assert pending is not None
            waiting_llm_operation = pending['llm_operation_id']
            waiting_tool_operation = pending['tool_operation_id']
            assert waiting_llm_operation
            assert waiting_tool_operation
            assert not any(
                record.action == 'tool.call' and record.decision.get('tool') == 'process_exit'
                for record in runtime.audit.trace()
            )

            matching = runtime.messages.send_from_process(
                parent,
                child,
                channel='control',
                correlation_id='job-1',
                subject='resume',
                payload={'ready': True},
            )
            resumed = runtime.run_process_once(child)

            assert resumed['ok']
            assert resumed['resumed_after_message']
            assert resumed['action']['action'] == 'receive_process_messages'
            assert resumed['result']['payload']['messages'][0]['message_id'] == matching.message_id
            assert len(runtime.llm.client.user_prompts) == 1
            assert runtime.store.get_operation(waiting_llm_operation).outcome.value == 'succeeded'
            assert runtime.store.get_operation(waiting_tool_operation).outcome.value == 'succeeded'
            assert len([
                operation
                for operation in runtime.store.list_operations(pid=child)
                if operation.name == 'tool.receive_process_messages'
            ]) == 1
            assert not any(
                record.action == 'tool.call' and record.decision.get('tool') == 'process_exit'
                for record in runtime.audit.trace()
            )
        finally:
            runtime.close()

    def test_parallel_tool_calls_child_wait_stops_batch_and_resumes_pending_action(self) -> None:
        config = replace(DEFAULT_CONFIG, llm=replace(DEFAULT_CONFIG.llm, parallel_tool_calls=True))
        runtime = Runtime.open('local', config=config)
        try:
            parent = runtime.process.spawn(image='base-agent:v0', goal='parallel child wait')
            _grant_process_spawn(runtime, parent)
            child = runtime.spawn_child_process(parent, 'still running')
            runtime.skills.activate_skill(parent, CHILD_PROCESSES_SKILL, actor=parent)
            runtime.skills.activate_skill(parent, OBJECT_MEMORY_SKILL, actor=parent)
            runtime.llm.client = MultiToolActionClient([
                [
                    {'action': 'create_memory_object', 'type': 'observation', 'payload': {'step': 'before-wait'}},
                    {'action': 'wait_child_process', 'child_pid': child},
                    {'action': 'process_exit', 'payload': {'should_not_run': True}},
                ]
            ])

            waiting = runtime.run_process_once(parent)

            assert waiting['waiting_event']
            assert waiting['parallel_tool_calls'] is True
            assert waiting['executed_count'] == 1
            assert waiting['completed_actions'][0]['action'] == 'create_memory_object'
            assert runtime.process.get(parent).status == ProcessStatus.WAITING_EVENT
            pending = runtime.store.get_llm_pending_action(parent)
            assert pending is not None
            waiting_llm_operation = pending['llm_operation_id']
            waiting_tool_operation = pending['tool_operation_id']
            assert waiting_llm_operation
            assert waiting_tool_operation
            assert not any(
                record.action == 'tool.call' and record.decision.get('tool') == 'process_exit'
                for record in runtime.audit.trace()
            )

            runtime.process.exit(child, message='done')
            resumed = runtime.run_process_once(parent)

            assert resumed['ok']
            assert resumed['action']['action'] == 'wait_child_process'
            assert len(runtime.llm.client.user_prompts) == 1
            assert runtime.store.get_operation(waiting_llm_operation).outcome.value == 'succeeded'
            assert runtime.store.get_operation(waiting_tool_operation).outcome.value == 'succeeded'
            assert len([
                operation
                for operation in runtime.store.list_operations(pid=parent)
                if operation.name == 'tool.wait_child_process'
            ]) == 1
            assert not any(
                record.action == 'tool.call' and record.decision.get('tool') == 'process_exit'
                for record in runtime.audit.trace()
            )
        finally:
            runtime.close()

    def test_parallel_tool_calls_human_wait_stops_batch_and_resumes_pending_action(self) -> None:
        config = replace(DEFAULT_CONFIG, llm=replace(DEFAULT_CONFIG.llm, parallel_tool_calls=True))
        runtime = Runtime.open('local', config=config)
        try:
            runtime.llm.client = MultiToolActionClient([
                [
                    {'action': 'create_memory_object', 'type': 'observation', 'payload': {'step': 'before-human'}},
                    {'action': 'ask_human', 'question': 'Continue?'},
                    {'action': 'process_exit', 'payload': {'should_not_run': True}},
                ]
            ])
            pid = runtime.process.spawn(
                image='base-agent:v0',
                goal='parallel human wait',
                authority_manifest={
                    'authorized_capabilities': [
                        {'resource': 'human:owner', 'rights': ['write']},
                    ],
                },
            )
            runtime.skills.activate_skill(pid, OBJECT_MEMORY_SKILL, actor=pid)
            runtime.skills.activate_skill(pid, HUMAN_COLLABORATION_SKILL, actor=pid)

            waiting = runtime.run_process_once(pid)

            assert waiting['waiting_human']
            assert waiting['parallel_tool_calls'] is True
            assert waiting['executed_count'] == 1
            assert waiting['completed_actions'][0]['action'] == 'create_memory_object'
            assert runtime.process.get(pid).status == ProcessStatus.WAITING_HUMAN
            assert not any(
                record.action == 'tool.call' and record.decision.get('tool') == 'process_exit'
                for record in runtime.audit.trace()
            )

            request_id = waiting['request_id']
            runtime.human.drain_terminal_queue(auto_answer='yes')
            resumed = runtime.run_process_once(pid)

            assert resumed['ok']
            assert resumed['resumed_after_human']
            assert resumed['action']['action'] == 'ask_human'
            assert resumed['result']['payload']['request_id'] == request_id
            assert resumed['result']['payload']['answer'] == 'yes'
            assert len(runtime.llm.client.user_prompts) == 1
            assert not any(
                record.action == 'tool.call' and record.decision.get('tool') == 'process_exit'
                for record in runtime.audit.trace()
            )
        finally:
            runtime.close()

    def test_llm_executor_fails_closed_when_process_image_is_missing(self) -> None:
        runtime = Runtime.open('local')
        try:
            runtime.llm.client = ExplodingClient()
            pid = runtime.process.spawn(image='base-agent:v0', goal='missing image')
            process = runtime.process.get(pid)
            process.image_id = 'missing-image:v0'
            runtime.store.update_process(process)

            result = runtime.run_process_once(pid)

            assert not result['ok']
            assert 'agent image not found' in result['error']
            assert runtime.process.get(pid).status == ProcessStatus.FAILED
            assert 'llm.image_missing' in [record.action for record in runtime.audit.trace()]
        finally:
            runtime.close()

    def test_llm_retries_malformed_empty_tool_name_once(self) -> None:
        runtime = Runtime.open('local')
        try:
            secret = 'SECRET_REPAIR_ARGUMENT_SHOULD_NOT_APPEAR'
            runtime.llm.client = RecordingActionClient([{'action': '', 'path': '.', 'token': secret}, {'action': 'process_exit', 'payload': {'done': True}}])
            pid = runtime.process.spawn(image='base-agent:v0', goal='recover malformed action')
            result = runtime.run_next_process_once()
            assert result['ok']
            assert result['action']['action'] == 'process_exit'
            assert len(runtime.llm.client.user_prompts) == 2
            assert 'could not be dispatched' in runtime.llm.client.user_prompts[1]
            repairs = [record for record in runtime.audit.trace() if record.action == 'llm.action_repair_requested']
            assert len(repairs) == 1
            assert repairs[0].decision is not None
            preview = repairs[0].decision['tool_calls_preview'][0]
            assert preview['name'] == ''
            assert '"path"' in preview['arguments_preview']
            assert secret not in preview['arguments_preview']
            assert preview['arguments_redacted']
            assert preview['arguments_sha256']
            assert preview['arguments_bytes'] > 0
            process = runtime.process.get(pid)
            assert process.resource_usage.llm_calls == 2
            assert process.resource_usage.llm_total_tokens == 0
            reservations = runtime.uow.resources.list_resource_usage_reservations(
                pid=pid
            )
            assert len(reservations) == 2
            assert all(
                reservation.status is ResourceUsageReservationStatus.SETTLED
                for reservation in reservations
            )
        finally:
            runtime.close()

    def test_llm_call_records_persist_full_io_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db = f'{temp_dir}/runtime.sqlite'
            runtime = Runtime.open(db)
            try:
                runtime.llm.client = MetadataActionClient(
                    usage_extra={
                        'prompt_tokens_details': {
                            'cached_tokens': 8,
                            'cache_write_tokens': 3,
                        }
                    }
                )
                pid = runtime.process.spawn(image='base-agent:v0', goal='persist full llm calls by default')
                runtime.run_next_process_once()
                calls = runtime.store.list_llm_calls(pid)
                assert len(calls) == 1
                call = calls[0]
                assert call.pid == pid
                assert call.purpose == 'action_selection'
                assert call.status == 'ok'
                assert call.api == 'chat'
                assert call.model == 'test-model'
                assert call.request_id == 'req_123'
                assert call.response_id == 'resp_123'
                assert call.response_content == 'visible assistant text'
                assert call.usage['total_tokens'] == 17
                assert call.usage['cache_read_tokens'] == 8
                assert call.usage['cache_write_tokens'] == 3
                assert call.messages[1]['content']
                assert 'persist full llm calls by default' in call.messages[1]['content']
                assert any((tool['function']['name'] == 'process_exit' for tool in call.tools))
                assert call.tool_calls[0]['name'] == 'process_exit'
                assert call.tool_calls[0]['arguments'] == json.dumps({'payload': {'done': True}})
                assert call.raw_response['id'] == 'raw_resp'
                assert call.reasoning['kind'] == 'provider_trace'
                assert call.reasoning['coverage'] == 'custom_client_incomplete'
                assert call.reasoning['selected_attempt'] == 1
                assert call.reasoning['attempts'][0]['reasoning']['blocks'][0]['text'] == 'selected process_exit'
                assert call.request_options['provider_trace_summary'] == {
                    'schema_version': 1,
                    'coverage': 'custom_client_incomplete',
                    'attempt_count': 1,
                    'recorded_attempt_count': 1,
                    'selected_attempt': 1,
                    'status_counts': {'ok': 1, 'error': 0},
                    'limited': False,
                    'omitted_attempts': 0,
                }
                assert call.observability['response_content']['sha256']
                serialized = json.dumps(call.__dict__, sort_keys=True)
                assert 'persist full llm calls by default' in serialized
            finally:
                runtime.close()
            reopened = Runtime.open(db)
            try:
                persisted = reopened.store.list_llm_calls()
                assert len(persisted) == 1
                assert persisted[0].usage['prompt_tokens'] == 13
                assert persisted[0].usage['cache_read_tokens'] == 8
                assert persisted[0].usage['cache_write_tokens'] == 3
                assert 'persist full llm calls by default' in persisted[0].messages[1]['content']
                assert persisted[0].raw_response['provider'] == 'fake'
                assert persisted[0].observability['messages']['bytes'] > 0
            finally:
                reopened.close()

    def test_llm_client_subclass_is_not_trusted_as_complete_attempt_observer(self) -> None:
        class CustomLLMClient(LLMClient):
            pass

        client = CustomLLMClient(model='custom', api_key='key', api_mode='chat')
        completion = LLMCompletion(
            content='done',
            tool_calls=[],
            reasoning={'summary': 'adapter-visible'},
            provider_trace={
                'kind': 'provider_trace',
                'schema_version': 1,
                'coverage': 'complete',
                'selected_attempt': None,
                'limited': False,
                'omitted_attempts': 0,
                'attempts': [],
            },
        )

        trace = LLMProcessExecutor._provider_trace_for_completion(
            SimpleNamespace(client=client),
            completion,
        )

        assert trace['coverage'] == 'custom_client_incomplete'
        assert trace['selected_attempt'] == 1
        assert trace['attempts'][0]['api'] == 'custom'

    def test_llm_call_records_can_opt_out_of_full_io_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db = f'{temp_dir}/runtime.sqlite'
            config = replace(DEFAULT_CONFIG, llm=replace(DEFAULT_CONFIG.llm, persist_full_io=False))
            runtime = Runtime.open(db, config=config)
            try:
                success_secret = 'PROVIDER_SUCCESS_PREVIEW_SECRET'
                usage_secret = 'PROVIDER_USAGE_EXTRA_SECRET'
                runtime.llm.client = MetadataActionClient(
                    content=success_secret,
                    usage_extra={
                        'provider_extra': usage_secret,
                        'input_tokens': True,
                        'output_tokens': -1,
                        'prompt_tokens_details': {
                            'cached_tokens': 0,
                            'cache_write_tokens': 7,
                        },
                    },
                )
                pid = runtime.process.spawn(image='base-agent:v0', goal='do not persist full llm calls')
                runtime.run_next_process_once()

                call = runtime.store.list_llm_calls(pid)[0]
                retention_key = '$agent_libos_payload_retention'
                assert json.loads(call.response_content)[retention_key]['sha256']
                assert call.messages[retention_key]['sha256']
                assert call.tools[retention_key]['sha256']
                assert call.tool_calls[retention_key]['sha256']
                assert call.raw_response[retention_key]['sha256']
                assert call.reasoning[retention_key]['sha256']
                assert set(call.observability) == {retention_key}
                assert call.observability[retention_key]['tier'] == 'summary'
                assert call.usage == {
                    'prompt_tokens': 13,
                    'completion_tokens': 4,
                    'total_tokens': 17,
                    'cache_read_tokens': 0,
                    'cache_write_tokens': 7,
                }
                assert call.request_options['invalid_usage_fields'] == [
                    'input_tokens',
                    'output_tokens',
                ]
                serialized = json.dumps(call.__dict__, sort_keys=True)
                assert 'do not persist full llm calls' not in serialized
                assert '"payload": {"done": true}' not in serialized
                assert 'visible assistant text' not in serialized
                assert 'process_exit' not in serialized
                assert '"raw_resp"' not in serialized
                assert 'selected process_exit' not in serialized
                assert 'preview' not in serialized

                process = runtime.process.get(pid)
                assert process.outcome is not None
                assert process.outcome.result_oid is not None
                result_object = runtime.store.get_object(process.outcome.result_oid)
                assert result_object is not None
                durable_sinks = json.dumps(
                    {
                        'audit': [record.__dict__ for record in runtime.audit.trace()],
                        'events': [event.__dict__ for event in runtime.store.list_events()],
                        'result': result_object.__dict__,
                    },
                    sort_keys=True,
                    default=str,
                )
                assert success_secret not in durable_sinks
                assert usage_secret not in durable_sinks
            finally:
                close_runtime(runtime)

            with contextlib.closing(sqlite3.connect(db)) as connection:
                database_dump = '\n'.join(connection.iterdump())
            assert success_secret not in database_dump
            assert usage_secret not in database_dump

            reopened = Runtime.open(db, config=config)
            try:
                persisted = reopened.store.list_llm_calls(pid)[0]
                assert persisted.messages[retention_key]['sha256']
                assert persisted.raw_response[retention_key]['sha256']
                assert persisted.usage['cache_read_tokens'] == 0
                assert persisted.usage['cache_write_tokens'] == 7
            finally:
                close_runtime(reopened)

    def test_full_snapshot_executor_disables_configured_responses_state_chain_observably(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db = f'{temp_dir}/runtime.sqlite'
            config = replace(
                DEFAULT_CONFIG,
                llm=replace(
                    DEFAULT_CONFIG.llm,
                    store=True,
                    responses_previous_response_id=True,
                    safety_identifier='safe-session',
                    prompt_cache_key='cache-secret',
                    prompt_cache_retention='24h',
                ),
            )
            client = LLMClient(
                model='gpt-test',
                api_key='key',
                api_mode='responses',
                store=True,
                responses_previous_response_id=True,
                safety_identifier='safe-session',
                prompt_cache_key='cache-secret',
                prompt_cache_retention='24h',
                defaults=config.llm,
            )
            fake = FakeAsyncOpenAIResponses(
                [
                    _responses_tool_call(
                        'resp_first',
                        'create_memory_object',
                        {'type': 'note', 'name': 'step', 'payload': {'ok': True}},
                    ),
                    _responses_tool_call('resp_second', 'process_exit', {'payload': {'done': True}}),
                ]
            )
            client._async_client = fake
            runtime = Runtime.open(db, config=config)
            try:
                runtime.llm.client = client
                pid = runtime.process.spawn(image='base-agent:v0', goal='chain responses state')
                runtime.skills.activate_skill(pid, OBJECT_MEMORY_SKILL, actor=pid)
                first = runtime.run_next_process_once()
                second = runtime.run_next_process_once()

                assert first['action']['action'] == 'create_memory_object'
                assert second['action']['action'] == 'process_exit'
                assert 'previous_response_id' not in fake.responses.payloads[0]
                assert 'previous_response_id' not in fake.responses.payloads[1]
                assert not any(
                    item.get('type') == 'function_call_output'
                    for item in fake.responses.payloads[1]['input']
                )
                assert fake.responses.payloads[0]['safety_identifier'] == 'safe-session'
                assert fake.responses.payloads[0]['prompt_cache_key'] == 'cache-secret'
                assert fake.responses.payloads[0]['prompt_cache_retention'] == '24h'

                calls = runtime.store.list_llm_calls(pid)
                assert [call.response_id for call in calls] == ['resp_first', 'resp_second']
                assert all(call.reasoning['coverage'] == 'complete' for call in calls)
                assert all(call.reasoning['selected_attempt'] == 1 for call in calls)
                assert all(
                    call.request_options['provider_trace_summary']['attempt_count'] == 1
                    for call in calls
                )
                assert all(
                    call.request_options[
                        'openai_responses_previous_response_id_configured'
                    ]
                    is True
                    for call in calls
                )
                assert all(
                    call.request_options[
                        'openai_responses_previous_response_id_enabled'
                    ]
                    is False
                    for call in calls
                )
                assert all(
                    call.request_options[
                        'openai_responses_previous_response_id_disabled_reason'
                    ]
                    == 'full_snapshot_executor_replay'
                    for call in calls
                )
                assert all(
                    call.request_options['openai_provider_chain_capable'] is True
                    and call.request_options['openai_provider_chain_eligible'] is False
                    and call.request_options['openai_previous_response_id'] is None
                    for call in calls
                )
                assert runtime.store.list_llm_tool_outputs(
                    pid=pid,
                    response_id='resp_first',
                ) == []
                assert calls[0].request_options['openai_prompt_cache_key_configured'] is True
                assert calls[0].request_options['openai_safety_identifier_configured'] is True
                assert calls[0].request_options['openai_prompt_cache_key_sent'] is True
                assert calls[0].request_options['openai_safety_identifier_sent'] is True
                assert calls[0].request_options[
                    'openai_prompt_cache_retention_configured'
                ] == '24h'
                assert calls[0].request_options['openai_prompt_cache_retention'] == '24h'
                assert calls[0].request_options[
                    'openai_compatibility_removed_options'
                ] == []
                assert calls[0].request_options['openai_tool_schema']['strict'] > 0
                serialized_options = json.dumps([call.request_options for call in calls], sort_keys=True)
                assert 'cache-secret' not in serialized_options
                assert 'safe-session' not in serialized_options
            finally:
                runtime.close()

    def test_openai_responses_state_chain_stays_stateless_without_credential_fingerprint(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("AGENT_LIBOS_TEST_MISSING_PROVIDER_KEY", raising=False)
        config = replace(
            DEFAULT_CONFIG,
            llm=replace(DEFAULT_CONFIG.llm, store=True, responses_previous_response_id=True),
        )
        client = LLMClient(
            model="gpt-test",
            api_key=None,
            api_key_env="AGENT_LIBOS_TEST_MISSING_PROVIDER_KEY",
            api_mode="responses",
            store=True,
            responses_previous_response_id=True,
            defaults=config.llm,
        )
        fake = FakeAsyncOpenAIResponses(
            [
                _responses_tool_call(
                    "resp_unverified_first",
                    "create_memory_object",
                    {"type": "note", "name": "step", "payload": {"ok": True}},
                ),
                _responses_tool_call(
                    "resp_unverified_second",
                    "process_exit",
                    {"payload": {"done": True}},
                ),
            ]
        )
        client._async_client = fake
        runtime = Runtime.open("local", config=config)
        try:
            runtime.llm.client = client
            pid = runtime.process.spawn(
                image="base-agent:v0",
                goal="keep unverified provider response state stateless",
            )
            runtime.skills.activate_skill(pid, OBJECT_MEMORY_SKILL, actor=pid)

            first = runtime.run_next_process_once()
            second = runtime.run_next_process_once()

            assert first["action"]["action"] == "create_memory_object"
            assert second["action"]["action"] == "process_exit"
            assert len(fake.responses.payloads) == 2
            assert all(
                "previous_response_id" not in payload
                for payload in fake.responses.payloads
            )
            assert not any(
                item.get("type") == "function_call_output"
                for item in fake.responses.payloads[1]["input"]
            )
            calls = runtime.store.list_llm_calls(pid)
            assert [
                call.request_options["openai_provider_chain_eligible"]
                for call in calls
            ] == [False, False]
            assert all(
                call.request_options["openai_provider_chain_fingerprint"] is None
                for call in calls
            )
            assert calls[1].request_options["openai_previous_response_id"] is None
        finally:
            runtime.close()

    def test_openai_responses_state_chain_resets_when_sink_registry_changes_before_dispatch(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        config = replace(
            DEFAULT_CONFIG,
            llm=replace(DEFAULT_CONFIG.llm, store=True, responses_previous_response_id=True),
        )
        client = LLMClient(
            model='gpt-test',
            api_key='key',
            api_mode='responses',
            store=True,
            responses_previous_response_id=True,
            defaults=config.llm,
        )
        fake = FakeAsyncOpenAIResponses(
            [
                _responses_tool_call(
                    'resp_before_registry_change',
                    'create_memory_object',
                    {'type': 'note', 'name': 'registry-step', 'payload': {'ok': True}},
                ),
                _responses_tool_call(
                    'resp_after_registry_change',
                    'process_exit',
                    {'payload': {'done': True}},
                ),
            ]
        )
        client._async_client = fake
        runtime = Runtime.open('local', config=config)
        try:
            runtime.llm.client = client
            runtime.data_flow.register_sink_trust(
                SinkTrustRule(
                    pattern='llm:default',
                    trust_level=SinkTrustLevel.TRUSTED,
                    max_sensitivity='normal',
                    identity_sha256=runtime.llms.profile_identity_sha256('default'),
                ),
                actor='test',
                require_capability=False,
            )
            pid = runtime.process.spawn(image='base-agent:v0', goal='reset raced response chain')
            runtime.skills.activate_skill(pid, OBJECT_MEMORY_SKILL, actor=pid)
            first = runtime.run_next_process_once()
            assert first['action']['action'] == 'create_memory_object'

            original_start = runtime.protected_operations.start
            replaced = False

            def replace_registry_before_start(
                contract: Any,
                invocation: Any,
                *,
                provider: Any,
            ) -> Any:
                nonlocal replaced
                contract_name = contract if isinstance(contract, str) else contract.name
                if contract_name == 'primitive.llm.complete' and not replaced:
                    active = runtime.data_flow.inspect_sink_trust('llm:default')
                    assert active is not None
                    runtime.data_flow.register_sink_trust(
                        active.rule,
                        actor='test',
                        replace=True,
                        require_capability=False,
                    )
                    replaced = True
                return original_start(contract, invocation, provider=provider)

            monkeypatch.setattr(runtime.protected_operations, 'start', replace_registry_before_start)
            second = runtime.run_next_process_once()

            assert replaced
            assert second['action']['action'] == 'process_exit'
            assert len(fake.responses.payloads) == 2
            assert 'previous_response_id' not in fake.responses.payloads[1]
            assert not any(
                item.get('type') == 'function_call_output'
                for item in fake.responses.payloads[1]['input']
            )
            calls = runtime.store.list_llm_calls(pid)
            assert [call.status for call in calls] == ['ok', 'ok']
            assert calls[1].request_options['openai_previous_response_id'] is None
            assert (
                calls[0].request_options['data_flow_provider_chain_fingerprint']
                != calls[1].request_options['data_flow_provider_chain_fingerprint']
            )
        finally:
            runtime.close()

    def test_full_snapshot_executor_does_not_replay_parallel_tool_outputs(self) -> None:
        config = replace(
            DEFAULT_CONFIG,
            llm=replace(
                DEFAULT_CONFIG.llm,
                store=True,
                responses_previous_response_id=True,
                parallel_tool_calls=True,
            ),
        )
        client = LLMClient(
            model='gpt-test',
            api_key='key',
            api_mode='responses',
            store=True,
            responses_previous_response_id=True,
            parallel_tool_calls=True,
            defaults=config.llm,
        )
        fake = FakeAsyncOpenAIResponses(
            [
                _responses_parallel_tool_calls(
                    'resp_parallel',
                    [
                        ('read_process_messages', {'ack': False}),
                        ('read_process_messages', {'ack': False}),
                    ],
                ),
                _responses_tool_call('resp_after_parallel', 'process_exit', {'payload': {'done': True}}),
            ]
        )
        client._async_client = fake
        runtime = Runtime.open('local', config=config)
        try:
            runtime.llm.client = client
            pid = runtime.process.spawn(image='base-agent:v0', goal='persist every parallel output')
            runtime.skills.activate_skill(pid, CHILD_PROCESSES_SKILL, actor=pid)

            first = runtime.run_next_process_once()
            second = runtime.run_next_process_once()

            assert first['parallel_tool_calls']
            assert first['executed_count'] == 2
            assert second['action']['action'] == 'process_exit'
            assert 'previous_response_id' not in fake.responses.payloads[1]
            assert not any(
                item.get('type') == 'function_call_output'
                for item in fake.responses.payloads[1]['input']
            )
            assert runtime.store.list_llm_tool_outputs(
                pid=pid,
                response_id='resp_parallel',
            ) == []
        finally:
            runtime.close()

    @pytest.mark.parametrize(
        ("second_model", "second_api_key"),
        [("gpt-next", "key"), ("gpt-test", "different-key")],
    )
    def test_openai_responses_state_chain_resets_when_provider_identity_changes(
        self,
        second_model: str,
        second_api_key: str,
    ) -> None:
        config = replace(
            DEFAULT_CONFIG,
            llm=replace(DEFAULT_CONFIG.llm, store=True, responses_previous_response_id=True),
        )
        first_client = LLMClient(
            model="gpt-test",
            api_key="key",
            api_mode="responses",
            store=True,
            responses_previous_response_id=True,
            defaults=config.llm,
        )
        first_fake = FakeAsyncOpenAIResponses(
            [
                _responses_tool_call(
                    "resp_provider_a",
                    "create_memory_object",
                    {"type": "note", "name": "provider-step", "payload": {"ok": True}},
                )
            ]
        )
        first_client._async_client = first_fake
        runtime = Runtime.open("local", config=config)
        try:
            runtime.llm.client = first_client
            pid = runtime.process.spawn(image="base-agent:v0", goal="reset provider response chain")
            runtime.skills.activate_skill(pid, OBJECT_MEMORY_SKILL, actor=pid)
            first = runtime.run_next_process_once()
            assert first["action"]["action"] == "create_memory_object"

            second_client = LLMClient(
                model=second_model,
                api_key=second_api_key,
                api_mode="responses",
                store=True,
                responses_previous_response_id=True,
                defaults=config.llm,
            )
            second_fake = FakeAsyncOpenAIResponses(
                [_responses_tool_call("resp_provider_b", "process_exit", {"payload": {"done": True}})]
            )
            second_client._async_client = second_fake
            runtime.llm.client = second_client

            second = runtime.run_next_process_once()

            assert second["action"]["action"] == "process_exit"
            assert "previous_response_id" not in second_fake.responses.payloads[0]
            assert not any(
                item.get("type") == "function_call_output"
                for item in second_fake.responses.payloads[0]["input"]
            )
            calls = runtime.store.list_llm_calls(pid)
            assert (
                calls[0].request_options["openai_provider_chain_fingerprint"]
                != calls[1].request_options["openai_provider_chain_fingerprint"]
            )
            serialized_options = json.dumps([call.request_options for call in calls], sort_keys=True)
            assert '"key"' not in serialized_options
            assert '"different-key"' not in serialized_options
        finally:
            runtime.close()

    def test_openai_provider_fingerprint_preserves_case_sensitive_base_url_path(self) -> None:
        upper = LLMClient(
            model='gpt-test',
            api_key='key',
            api_mode='responses',
            base_url='https://gateway.example/v1/TenantA',
            store=True,
            responses_previous_response_id=True,
            allow_custom_base_url=True,
            defaults=DEFAULT_CONFIG.llm,
        )
        lower = LLMClient(
            model='gpt-test',
            api_key='key',
            api_mode='responses',
            base_url='https://gateway.example/v1/tenanta',
            store=True,
            responses_previous_response_id=True,
            allow_custom_base_url=True,
            defaults=DEFAULT_CONFIG.llm,
        )

        assert (
            LLMProcessExecutor._openai_provider_chain_fingerprint(upper)
            != LLMProcessExecutor._openai_provider_chain_fingerprint(lower)
        )

    def test_openai_responses_state_chain_resets_when_parallel_output_is_incomplete(self) -> None:
        config = replace(
            DEFAULT_CONFIG,
            llm=replace(
                DEFAULT_CONFIG.llm,
                store=True,
                responses_previous_response_id=True,
                parallel_tool_calls=True,
            ),
        )
        client = LLMClient(
            model='gpt-test',
            api_key='key',
            api_mode='responses',
            store=True,
            responses_previous_response_id=True,
            parallel_tool_calls=True,
            defaults=config.llm,
        )
        fake = FakeAsyncOpenAIResponses(
            [
                _responses_parallel_tool_calls(
                    'resp_incomplete',
                    [
                        ('read_process_messages', {'ack': False}),
                        ('create_memory_object', {'type': 'not-a-real-object-type', 'payload': {}}),
                        ('read_process_messages', {'ack': False}),
                    ],
                ),
                _responses_tool_call('resp_after_incomplete', 'process_exit', {'payload': {'done': True}}),
            ]
        )
        client._async_client = fake
        runtime = Runtime.open('local', config=config)
        try:
            runtime.llm.client = client
            pid = runtime.process.spawn(image='base-agent:v0', goal='reset incomplete parallel response chain')
            runtime.skills.activate_skill(pid, CHILD_PROCESSES_SKILL, actor=pid)
            runtime.skills.activate_skill(pid, OBJECT_MEMORY_SKILL, actor=pid)

            first = runtime.run_next_process_once()
            second = runtime.run_next_process_once()

            assert first['parallel_tool_calls']
            assert first['stop_reason'] == 'tool_failed'
            assert first['executed_count'] == 2
            assert second['action']['action'] == 'process_exit'
            assert 'previous_response_id' not in fake.responses.payloads[1]
            assert not any(
                item.get('type') == 'function_call_output'
                for item in fake.responses.payloads[1]['input']
            )
            assert runtime.store.list_llm_tool_outputs(
                pid=pid,
                response_id='resp_incomplete',
            ) == []
        finally:
            runtime.close()

    def test_openai_responses_state_chain_resets_when_full_io_persistence_is_disabled(self) -> None:
        config = replace(
            DEFAULT_CONFIG,
            llm=replace(
                DEFAULT_CONFIG.llm,
                store=True,
                responses_previous_response_id=True,
                persist_full_io=False,
            ),
        )
        client = LLMClient(
            model='gpt-test',
            api_key='key',
            api_mode='responses',
            store=True,
            responses_previous_response_id=True,
            defaults=config.llm,
        )
        fake = FakeAsyncOpenAIResponses(
            [
                _responses_tool_call('resp_redacted', 'read_process_messages', {'ack': False}),
                _responses_tool_call('resp_after_redacted', 'process_exit', {'payload': {'done': True}}),
            ]
        )
        client._async_client = fake
        runtime = Runtime.open('local', config=config)
        try:
            runtime.llm.client = client
            pid = runtime.process.spawn(image='base-agent:v0', goal='do not persist output in redacted mode')
            runtime.skills.activate_skill(pid, CHILD_PROCESSES_SKILL, actor=pid)

            first = runtime.run_next_process_once()
            second = runtime.run_next_process_once()

            assert first['result']['ok']
            assert second['action']['action'] == 'process_exit'
            assert 'previous_response_id' not in fake.responses.payloads[1]
            assert runtime.store.list_llm_tool_outputs(pid=pid, response_id='resp_redacted') == []
            first_call = runtime.store.list_llm_calls(pid)[0]
            assert first_call.request_options[
                'openai_responses_previous_response_id_enabled'
            ] is False
            assert first_call.request_options['openai_response_tool_call_count'] == 1
            assert 'openai_response_tool_calls' not in first_call.request_options
            serialized = json.dumps(first_call.__dict__, sort_keys=True)
            assert 'call_resp_redacted' not in serialized
            assert 'read_process_messages' not in serialized
        finally:
            runtime.close()

    def test_openai_responses_json_action_chain_stays_stateless_when_full_io_persistence_is_disabled(
        self,
    ) -> None:
        config = replace(
            DEFAULT_CONFIG,
            llm=replace(
                DEFAULT_CONFIG.llm,
                store=True,
                responses_previous_response_id=True,
                persist_full_io=False,
                fallback_json_actions=True,
            ),
        )
        client = LLMClient(
            model='gpt-test',
            api_key='key',
            api_mode='responses',
            store=True,
            responses_previous_response_id=True,
            defaults=config.llm,
        )
        fake = FakeAsyncOpenAIResponses(
            [
                _responses_text_action(
                    'resp_text_redacted',
                    {
                        'action': 'create_memory_object',
                        'type': 'note',
                        'name': 'text-step',
                        'payload': {'ok': True},
                    },
                ),
                _responses_text_action(
                    'resp_text_after_redacted',
                    {'action': 'process_exit', 'payload': {'done': True}},
                ),
            ]
        )
        client._async_client = fake
        runtime = Runtime.open('local', config=config)
        try:
            runtime.llm.client = client
            pid = runtime.process.spawn(
                image='base-agent:v0',
                goal='keep text responses stateless under retention opt-out',
            )
            runtime.skills.activate_skill(pid, OBJECT_MEMORY_SKILL, actor=pid)

            first = runtime.run_next_process_once()
            second = runtime.run_next_process_once()

            assert first['action']['action'] == 'create_memory_object'
            assert second['action']['action'] == 'process_exit'
            assert 'previous_response_id' not in fake.responses.payloads[0]
            assert 'previous_response_id' not in fake.responses.payloads[1]
            calls = runtime.store.list_llm_calls(pid)
            assert len(calls) == 2
            assert all(
                call.request_options['openai_previous_response_id'] is None
                for call in calls
            )
            assert all(
                call.request_options['openai_response_tool_call_count'] == 0
                for call in calls
            )
            assert all(
                'openai_response_tool_calls' not in call.request_options
                for call in calls
            )
        finally:
            runtime.close()

    def test_full_snapshot_executor_wait_resume_stays_stateless_after_reopen(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db = f'{temp_dir}/runtime.sqlite'
            config = replace(
                DEFAULT_CONFIG,
                llm=replace(DEFAULT_CONFIG.llm, store=True, responses_previous_response_id=True),
            )
            first_client = LLMClient(
                model='gpt-test',
                api_key='key',
                api_mode='responses',
                store=True,
                responses_previous_response_id=True,
                defaults=config.llm,
            )
            first_fake = FakeAsyncOpenAIResponses(
                [_responses_tool_call('resp_wait', 'receive_process_messages', {'channel': 'resume-chain'})]
            )
            first_client._async_client = first_fake
            runtime = Runtime.open(db, config=config)
            try:
                runtime.llm.client = first_client
                pid = runtime.process.spawn(image='base-agent:v0', goal='resume response chain after reopen')
                runtime.skills.activate_skill(pid, CHILD_PROCESSES_SKILL, actor=pid)
                waiting = runtime.run_next_process_once()
                assert waiting['waiting_message']
            finally:
                runtime.close()

            second_client = LLMClient(
                model='gpt-test',
                api_key='key',
                api_mode='responses',
                store=True,
                responses_previous_response_id=True,
                defaults=config.llm,
            )
            second_fake = FakeAsyncOpenAIResponses(
                [_responses_tool_call('resp_after_wait', 'process_exit', {'payload': {'done': True}})]
            )
            second_client._async_client = second_fake
            reopened = Runtime.open(db, config=config)
            try:
                reopened.llm.client = second_client
                reopened_process = reopened.process.get(pid)
                assert CHILD_PROCESSES_SKILL in reopened_process.loaded_skills
                assert 'receive_process_messages' in reopened_process.model_tool_table
                message = reopened.human.send_process_message(
                    pid,
                    'resume response chain',
                    subject='resume',
                    channel='resume-chain',
                )
                resumed = reopened.run_next_process_once()
                completed = reopened.run_next_process_once()

                assert resumed['resumed_after_message']
                assert resumed['result']['payload']['messages'][0]['message_id'] == message.message_id
                assert completed['action']['action'] == 'process_exit'
                assert 'previous_response_id' not in second_fake.responses.payloads[0]
                assert not any(
                    item.get('type') == 'function_call_output'
                    for item in second_fake.responses.payloads[0]['input']
                )
                call = reopened.store.list_llm_calls(pid)[-1]
                assert call.request_options[
                    'openai_responses_previous_response_id_disabled_reason'
                ] == 'full_snapshot_executor_replay'
            finally:
                reopened.close()

    def test_pending_message_resume_is_claimed_once_across_executor_instances(self) -> None:
        runtime = Runtime.open('local')
        try:
            pid = runtime.process.spawn(image='base-agent:v0', goal='claim pending action once')
            runtime.store.upsert_llm_pending_action(
                pid,
                {
                    'wait_type': 'message',
                    'filters': {'channel': 'claim-once'},
                    'action': {'action': 'receive_process_messages', 'channel': 'claim-once'},
                    'data_flow_context': DataFlowContext().to_dict(),
                    'content_preview': '',
                    'tool_call_count': 1,
                    'status': 'pending',
                },
            )
            first = _new_llm_executor(runtime)
            second = _new_llm_executor(runtime)
            runtime.human.send_process_message(pid, 'ready', subject='resume', channel='claim-once')
            dispatch_count = 0

            async def fake_dispatch(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
                nonlocal dispatch_count
                dispatch_count += 1
                await asyncio.sleep(0)
                return {'ok': True, 'tool_id': 'receive', 'result_oid': None, 'payload': {}, 'error': None}

            first.adispatch = fake_dispatch  # type: ignore[method-assign]
            second.adispatch = fake_dispatch  # type: ignore[method-assign]

            async def resume_both() -> list[dict[str, Any]]:
                return list(
                    await asyncio.gather(
                        first._resume_pending_message_action(pid),
                        second._resume_pending_message_action(pid),
                    )
                )

            results = asyncio.run(resume_both())

            assert dispatch_count == 1
            assert sum(bool(result.get('resumed_after_message')) for result in results) == 1
            assert sum(bool(result.get('pending_action_resuming')) for result in results) == 1
            assert runtime.store.get_llm_pending_action(pid)['status'] == 'completed'
        finally:
            runtime.close()

    def test_pending_claim_token_prevents_aba_claim_of_new_wait_generation(self) -> None:
        runtime = Runtime.open('local')
        try:
            pid = runtime.process.spawn(image='base-agent:v0', goal='pending claim generation')
            first = {
                'wait_type': 'human',
                'request_id': 'human_first',
                'resume_token': 'wait_first',
                'action': {'action': 'ask_human', 'question': 'first?'},
                'data_flow_context': DataFlowContext().to_dict(),
                'content_preview': '',
                'tool_call_count': 1,
                'status': 'pending',
            }
            runtime.store.upsert_llm_pending_action(pid, first)
            assert runtime.store.claim_llm_pending_action(pid, resume_token='wait_first') is not None

            second = {
                **first,
                'request_id': 'human_second',
                'resume_token': 'wait_second',
                'action': {'action': 'ask_human', 'question': 'second?'},
            }
            runtime.store.upsert_llm_pending_action(pid, second)

            assert runtime.store.claim_llm_pending_action(pid, resume_token='wait_first') is None
            claimed = runtime.store.claim_llm_pending_action(pid, resume_token='wait_second')
            assert claimed is not None
            assert claimed['request_id'] == 'human_second'
            assert claimed['resume_token'] == 'wait_second'
        finally:
            runtime.close()

    def test_checkpoint_restore_rehydrates_restored_pending_action_in_current_executor(self) -> None:
        runtime = Runtime.open('local')
        try:
            runtime.llm.client = RecordingActionClient(
                [{'action': 'receive_process_messages', 'channel': 'restore-pending'}]
            )
            pid = runtime.process.spawn(image='base-agent:v0', goal='restore pending LLM action')
            runtime.skills.activate_skill(pid, CHILD_PROCESSES_SKILL, actor=pid)
            waiting = runtime.run_next_process_once()
            assert waiting['waiting_message']
            checkpoint_id = runtime.checkpoint.create(pid, 'pending message action', actor=pid)

            runtime.human.send_process_message(
                pid,
                'first delivery',
                subject='resume',
                channel='restore-pending',
            )
            first_resume = runtime.run_next_process_once()
            assert first_resume['resumed_after_message']
            assert runtime.store.get_llm_pending_action(pid)['status'] == 'completed'

            runtime.checkpoint.restore('cli', checkpoint_id, require_capability=False)
            restored_process = runtime.process.get(pid)
            assert CHILD_PROCESSES_SKILL in restored_process.loaded_skills
            assert 'receive_process_messages' in restored_process.model_tool_table
            runtime.human.send_process_message(
                pid,
                'delivery after restore',
                subject='resume',
                channel='restore-pending',
            )
            restored_resume = runtime.run_next_process_once()

            assert restored_resume['resumed_after_message']
            assert restored_resume['result']['payload']['messages'][0]['body'] == 'delivery after restore'
        finally:
            runtime.close()

    def test_reopen_fails_process_closed_for_interrupted_pending_resume(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db = f'{temp_dir}/runtime.sqlite'
            runtime = Runtime.open(db)
            try:
                pid = runtime.process.spawn(image='base-agent:v0', goal='do not replay interrupted action')
                runtime.store.upsert_llm_pending_action(
                    pid,
                    {
                        'wait_type': 'human',
                        'request_id': 'human_interrupted',
                        'action': {'action': 'write_text_file', 'path': 'agent_outputs/no-replay.txt', 'content': 'x'},
                        'data_flow_context': DataFlowContext().to_dict(),
                        'content_preview': '',
                        'tool_call_count': 1,
                        'status': 'resuming',
                    },
                )
            finally:
                runtime.close()

            reopened = Runtime.open(db)
            try:
                assert reopened.process.get(pid).status == ProcessStatus.FAILED
                assert reopened.store.get_llm_pending_action(pid)['status'] == 'resuming'
                assert any(
                    record.action == 'llm.pending_action_resume_interrupted'
                    and record.target == f'process:{pid}'
                    for record in reopened.audit.trace()
                )
                assert not reopened.llm.pending.has_memory(pid, "human")
            finally:
                reopened.close()

    def test_pending_resume_claim_prevents_replay_after_effect_before_clear(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db = f'{temp_dir}/runtime.sqlite'
            runtime = Runtime.open(db)
            try:
                runtime.llm.client = RecordingActionClient(
                    [{'action': 'receive_process_messages', 'channel': 'crash-window'}]
                )
                pid = runtime.process.spawn(image='base-agent:v0', goal='close replay crash window')
                runtime.skills.activate_skill(pid, CHILD_PROCESSES_SKILL, actor=pid)
                waiting = runtime.run_next_process_once()
                assert waiting['waiting_message']
                message = runtime.human.send_process_message(
                    pid,
                    'effect happens once',
                    subject='resume',
                    channel='crash-window',
                )

                def crash_before_clear(_pid: str, _resume_token: str) -> None:
                    raise RuntimeError('simulated crash after tool effect')

                runtime.llm._clear_pending_action = crash_before_clear  # type: ignore[method-assign]
                with pytest.raises(RuntimeError, match='simulated crash'):
                    runtime.run_process_once(pid)

                pending = runtime.store.get_llm_pending_action(pid)
                assert pending['status'] == 'resuming'
                assert runtime.store.get_process_message(message.message_id).status.value == 'acked'
                assert runtime.process.get(pid).status == ProcessStatus.FAILED
                assert any(
                    record.action == 'llm.pending_action_resume_interrupted'
                    and record.target == f'process:{pid}'
                    for record in runtime.audit.trace()
                )
            finally:
                runtime.close()

            reopened = Runtime.open(db)
            try:
                reopened_process = reopened.process.get(pid)
                assert reopened_process.status == ProcessStatus.FAILED
                assert CHILD_PROCESSES_SKILL in reopened_process.loaded_skills
                assert 'receive_process_messages' in reopened_process.model_tool_table
                assert reopened.store.get_llm_pending_action(pid)['status'] == 'resuming'
                assert not reopened.llm.pending.has_memory(pid, "message")
            finally:
                reopened.close()

    def test_openai_responses_state_chain_resets_after_context_compaction(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db = f'{temp_dir}/runtime.sqlite'
            config = replace(
                DEFAULT_CONFIG,
                llm=replace(DEFAULT_CONFIG.llm, store=True, responses_previous_response_id=True),
            )
            client = LLMClient(
                model='gpt-test',
                api_key='key',
                api_mode='responses',
                store=True,
                responses_previous_response_id=True,
                defaults=config.llm,
            )
            fake = FakeAsyncOpenAIResponses(
                [
                    _responses_tool_call(
                        'resp_before_compact',
                        'create_memory_object',
                        {'type': 'note', 'name': 'step', 'payload': {'ok': True}},
                    ),
                    _responses_tool_call('resp_after_compact', 'process_exit', {'payload': {'done': True}}),
                ]
            )
            client._async_client = fake
            runtime = Runtime.open(db, config=config)
            try:
                runtime.llm.client = client
                pid = runtime.process.spawn(image='base-agent:v0', goal='chain reset after compaction')
                runtime.skills.activate_skill(pid, OBJECT_MEMORY_SKILL, actor=pid)
                first = runtime.run_next_process_once()
                context_obj = runtime.store.get_object_by_name(
                    context_object_name(pid),
                    namespace=runtime.memory.resolve_namespace(pid),
                )
                assert first['action']['action'] == 'create_memory_object'
                assert context_obj is not None

                runtime.llm.context_memory.replace_with_compacted_summary(
                    pid,
                    context_oid=context_obj.oid,
                    expected_version=context_obj.version,
                    summary=_compact_summary('chain reset after compaction'),
                    compaction_method='test_compaction',
                    preserve_recent_entries=0,
                    source_tokens=100,
                    target_tokens=10,
                    compressor_pids=[pid],
                )
                second = runtime.run_next_process_once()

                assert second['action']['action'] == 'process_exit'
                assert 'previous_response_id' not in fake.responses.payloads[0]
                assert 'previous_response_id' not in fake.responses.payloads[1]
                calls = runtime.store.list_llm_calls(pid)
                assert calls[0].request_options['openai_previous_response_id'] is None
                assert calls[1].request_options['openai_previous_response_id'] is None
                assert (
                    calls[0].request_options['openai_response_scope_fingerprint']
                    != calls[1].request_options['openai_response_scope_fingerprint']
                )
            finally:
                runtime.close()

    def test_empty_tool_calls_without_auto_wait_still_fail_action_selection(self) -> None:
        config = replace(DEFAULT_CONFIG, llm=replace(DEFAULT_CONFIG.llm, action_repair_attempts=1))
        runtime = Runtime.open('local', config=config)
        try:
            runtime.llm.client = TextOnlyActionClient(['I will wait for more instructions.'])
            pid = runtime.process.spawn(image='base-agent:v0', goal='empty tool calls disabled')

            result = runtime.run_next_process_once()

            assert not result['ok']
            assert 'no valid native tool call found' in result['error']
            call = runtime.store.list_llm_calls(pid)[0]
            assert call.request_options['fallback_json_actions_enabled'] is False
            assert call.request_options['fallback_json_action_used'] is False
            assert runtime.process.get(pid).status == ProcessStatus.FAILED
            assert not any(record.action == 'llm.empty_tool_calls_auto_wait' for record in runtime.audit.trace())
            call = runtime.store.list_llm_calls(pid)[0]
            assert call.tool_calls == []
            assert call.request_options['agent_libos_auto_wait_on_empty_tool_calls_enabled'] is False
        finally:
            runtime.close()

    def test_text_json_action_is_not_executed_without_profile_opt_in(self) -> None:
        config = replace(
            DEFAULT_CONFIG,
            llm=replace(DEFAULT_CONFIG.llm, action_repair_attempts=1),
        )
        runtime = Runtime.open('local', config=config)
        try:
            runtime.llm.client = TextOnlyActionClient(
                ['{"action":"process_exit","payload":{"done":true}}']
            )
            pid = runtime.process.spawn(
                image='base-agent:v0',
                goal='native tools only',
            )

            result = runtime.run_next_process_once()

            assert not result['ok']
            assert 'no valid native tool call found' in result['error']
            assert runtime.process.get(pid).status == ProcessStatus.FAILED
            call = runtime.store.list_llm_calls(pid)[0]
            assert call.request_options['fallback_json_actions_enabled'] is False
            assert call.request_options['fallback_json_action_used'] is False
        finally:
            runtime.close()

    def test_empty_tool_calls_auto_waits_for_any_process_message(self) -> None:
        config = replace(
            DEFAULT_CONFIG,
            llm=replace(
                DEFAULT_CONFIG.llm,
                auto_wait_on_empty_tool_calls=True,
                action_repair_attempts=1,
            ),
        )
        runtime = Runtime.open('local', config=config)
        try:
            runtime.llm.client = TextOnlyActionClient(['Waiting for the next message.'])
            pid = runtime.process.spawn(image='base-agent:v0', goal='empty tool calls auto wait')
            process_before = runtime.process.get(pid)
            full_tool_table_before = dict(process_before.tool_table)
            model_tool_table_before = dict(process_before.model_tool_table)
            non_object_authority_before = {
                capability.cap_id
                for capability in runtime.capability.capabilities_for(pid)
                if not capability.resource.startswith('object:')
            }
            assert 'receive_process_messages' in full_tool_table_before

            result = runtime.run_next_process_once()

            assert result['waiting_message']
            assert result['filters'] == {
                'kind': None,
                'sender': None,
                'channel': None,
                'correlation_id': None,
                'reply_to': None,
                'message_ids': None,
            }
            assert runtime.process.get(pid).status == ProcessStatus.WAITING_EVENT
            pending = runtime.store.get_llm_pending_action(pid)
            assert pending['wait_type'] == 'message'
            assert pending['action'] == {'action': 'receive_process_messages'}
            assert pending_metadata(pending) == {
                'kind': 'host_generated_action',
                'schema_version': 1,
                'source': 'llm.empty_tool_calls_auto_wait',
                'tool_name': 'receive_process_messages',
            }
            process_after = runtime.process.get(pid)
            assert process_after.tool_table == full_tool_table_before
            assert process_after.model_tool_table == model_tool_table_before
            assert {
                capability.cap_id
                for capability in runtime.capability.capabilities_for(pid)
                if not capability.resource.startswith('object:')
            } == non_object_authority_before
            call = runtime.store.list_llm_calls(pid)[0]
            assert call.tool_calls == []
            assert call.request_options['agent_libos_auto_wait_on_empty_tool_calls_enabled'] is True
            auto_waits = [record for record in runtime.audit.trace() if record.action == 'llm.empty_tool_calls_auto_wait']
            assert auto_waits[0].decision['action'] == {'action': 'receive_process_messages'}
        finally:
            runtime.close()

    def test_empty_tool_calls_auto_wait_reads_existing_unread_message(self) -> None:
        config = replace(
            DEFAULT_CONFIG,
            llm=replace(
                DEFAULT_CONFIG.llm,
                auto_wait_on_empty_tool_calls=True,
                action_repair_attempts=1,
            ),
        )
        runtime = Runtime.open('local', config=config)
        try:
            runtime.llm.client = TextOnlyActionClient(['Waiting for any message.'])
            pid = runtime.process.spawn(image='base-agent:v0', goal='read queued message')
            queued = runtime.human.send_process_message(pid, 'queued input', subject='queued')

            result = runtime.run_next_process_once()

            assert result['ok']
            assert result['action']['action'] == 'receive_process_messages'
            assert result['result']['payload']['messages'][0]['message_id'] == queued.message_id
            assert result['result']['payload']['acked_message_ids'] == [queued.message_id]
            assert runtime.messages.unread(pid) == []
            assert runtime.process.get(pid).status == ProcessStatus.RUNNABLE
        finally:
            runtime.close()

    def test_empty_tool_calls_auto_wait_preserves_json_action_fallback(self) -> None:
        config = replace(
            DEFAULT_CONFIG,
            llm=replace(
                DEFAULT_CONFIG.llm,
                auto_wait_on_empty_tool_calls=True,
                fallback_json_actions=True,
                action_repair_attempts=1,
            ),
        )
        runtime = Runtime.open('local', config=config)
        try:
            runtime.llm.client = TextOnlyActionClient(['{"action":"process_exit","payload":{"done":true}}'])
            pid = runtime.process.spawn(image='base-agent:v0', goal='json fallback')

            result = runtime.run_next_process_once()

            assert result['ok']
            assert result['action']['action'] == 'process_exit'
            assert runtime.process.get(pid).status == ProcessStatus.EXITED
            assert not any(record.action == 'llm.empty_tool_calls_auto_wait' for record in runtime.audit.trace())
            call = runtime.store.list_llm_calls(pid)[0]
            assert call.request_options['fallback_json_actions_enabled'] is True
            assert call.request_options['fallback_json_action_used'] is True
        finally:
            runtime.close()

    def test_empty_tool_calls_auto_wait_does_not_internalize_model_json_action(self) -> None:
        config = replace(
            DEFAULT_CONFIG,
            llm=replace(
                DEFAULT_CONFIG.llm,
                auto_wait_on_empty_tool_calls=True,
                fallback_json_actions=True,
                action_repair_attempts=1,
            ),
        )
        runtime = Runtime.open('local', config=config)
        try:
            runtime.llm.client = TextOnlyActionClient([
                '{"action":"sleep","seconds":1}',
            ])
            pid = runtime.process.spawn(
                image='base-agent:v0',
                goal='reject a model-selected hidden wait tool',
            )
            process = runtime.process.get(pid)
            assert 'sleep' in process.tool_table
            assert 'sleep' not in process.model_tool_table

            result = runtime.run_next_process_once()

            assert not result['ok']
            assert 'model tool projection' in result['error']
            assert runtime.process.get(pid).status == ProcessStatus.FAILED
            assert not any(
                record.action == 'llm.empty_tool_calls_auto_wait'
                for record in runtime.audit.trace(actor=pid)
            )
            assert not any(
                record.action == 'tool.call'
                and record.decision.get('tool') == 'sleep'
                for record in runtime.audit.trace(actor=pid)
            )
        finally:
            runtime.close()

    def test_empty_tool_calls_auto_wait_does_not_bypass_tool_table(self) -> None:
        config = replace(
            DEFAULT_CONFIG,
            llm=replace(DEFAULT_CONFIG.llm, auto_wait_on_empty_tool_calls=True, action_repair_attempts=1),
        )
        runtime = Runtime.open('local', config=config)
        try:
            runtime.register_image(
                AgentImage(
                    image_id='no-message-wait:v0',
                    name='no-message-wait',
                    system_prompt='Use only the configured tools.',
                    default_tools=['process_exit'],
                ),
                actor='test',
            )
            runtime.llm.client = TextOnlyActionClient(['Standing by.'])
            pid = runtime.process.spawn(image='no-message-wait:v0', goal='no receive tool')

            result = runtime.run_next_process_once()

            assert not result['ok']
            assert 'receive_process_messages' in result['error']
            assert runtime.process.get(pid).status == ProcessStatus.FAILED
            assert any(record.action == 'llm.empty_tool_calls_auto_wait' for record in runtime.audit.trace())
            assert not any(
                record.action == 'tool.call' and record.decision.get('tool') == 'receive_process_messages'
                for record in runtime.audit.trace()
            )
        finally:
            runtime.close()

    def test_empty_tool_calls_auto_wait_pending_action_survives_runtime_reopen(self) -> None:
        config = replace(
            DEFAULT_CONFIG,
            llm=replace(DEFAULT_CONFIG.llm, auto_wait_on_empty_tool_calls=True, action_repair_attempts=1),
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            db = f'{temp_dir}/runtime.sqlite'
            runtime = Runtime.open(db, config=config)
            try:
                runtime.llm.client = TextOnlyActionClient(['Waiting across restart.'])
                pid = runtime.process.spawn(image='base-agent:v0', goal='persist auto wait')
                process = runtime.process.get(pid)
                assert 'receive_process_messages' in process.tool_table
                waiting = runtime.run_next_process_once()
                assert waiting['waiting_message']
                durable_pending = runtime.store.get_llm_pending_action(pid)
                assert durable_pending['wait_type'] == 'message'
                assert pending_metadata(durable_pending)['source'] == (
                    'llm.empty_tool_calls_auto_wait'
                )
            finally:
                runtime.close()

            reopened = Runtime.open(db, config=config)
            try:
                reopened.llm.client = ExplodingClient()
                reopened_process = reopened.process.get(pid)
                assert 'receive_process_messages' in reopened_process.tool_table
                message = reopened.human.send_process_message(pid, 'resume now', subject='resume')
                resumed = reopened.run_next_process_once()

                assert resumed['resumed_after_message']
                assert resumed['action']['action'] == 'receive_process_messages'
                assert resumed['result']['payload']['messages'][0]['message_id'] == message.message_id
                assert reopened.store.get_llm_pending_action(pid)['status'] == 'completed'
                completed_action = next(
                    record
                    for record in reversed(reopened.audit.trace(actor=pid))
                    if record.action == 'llm.action'
                )
                assert completed_action.decision['action_source'] == (
                    'host_empty_tool_calls_auto_wait'
                )
            finally:
                reopened.close()

    def test_pending_human_llm_action_survives_runtime_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db = f'{temp_dir}/runtime.sqlite'
            path = 'agent_outputs/pending_llm_action_reopen.txt'
            runtime = Runtime.open(db)
            try:
                runtime.llm.client = RecordingActionClient([
                    {'action': 'write_text_file', 'path': path, 'content': 'persisted approval action'},
                ])
                pid = runtime.process.spawn(image='review-agent:v0', goal='write after approval')
                runtime.skills.activate_skill(
                    pid,
                    'agent-libos-workspace-editing',
                    actor=pid,
                )
                runtime.capability.set_permission_policy(
                    subject=pid,
                    resource=runtime.filesystem.resource_for(path),
                    rights=[CapabilityRight.WRITE],
                    policy='ask_each_time',
                    issued_by='test',
                )
                waiting = runtime.run_next_process_once()
                assert waiting['waiting_human']
                assert runtime.store.get_llm_pending_action(pid)['wait_type'] == 'human'
            finally:
                runtime.close()

            reopened = Runtime.open(db)
            try:
                reopened.llm.client = ExplodingClient()
                reopened.human.drain_terminal_queue(auto_approve=True)
                resumed = reopened.run_next_process_once()

                assert resumed['resumed_after_human']
                assert resumed['action']['action'] == 'write_text_file'
                assert resumed['result']['ok']
                assert (reopened.workspace_root / path).read_text(encoding='utf-8') == 'persisted approval action'
                assert reopened.store.get_llm_pending_action(pid)['status'] == 'completed'
            finally:
                reopened.close()

    def test_compact_process_context_waits_for_compressor_child_and_replaces_context(self) -> None:
        runtime = Runtime.open('local')
        try:
            runtime.llm.client = RecordingActionClient([
                {
                    'action': 'compact_process_context',
                    'force': True,
                    'target_tokens': 512,
                    'max_chunks': 1,
                    'preserve_recent_entries': 1,
                },
                {'action': 'process_exit', 'payload': _compact_summary('compressed state')},
            ])
            pid = runtime.process.spawn(image='base-agent:v0', goal='compact current context')
            runtime.skills.activate_skill(pid, RUNTIME_SESSION_SKILL, actor=pid)
            _grant_context_compressor_authority(runtime, pid)

            results = runtime.run_until_idle(
                max_quanta=3,
                cancel_inflight_on_budget_exhaustion=False,
            )

            completed = _last_action_result(results, 'compact_process_context')
            assert completed['result']['ok']
            output = completed['result']['payload']
            assert output['compacted'] is True
            assert len(output['compressor_pids']) == 1
            child = runtime.process.get(output['compressor_pids'][0])
            assert child.image_id == 'context-compressor:v0'
            assert set(child.tool_table) == {'process_exit'}

            context = runtime.store.get_object_by_name(context_object_name(pid), namespace=runtime.memory.resolve_namespace(pid))
            assert context is not None
            assert context.version == output['new_version']
            compacted_entry = context.payload['entries'][0]
            assert compacted_entry['kind'] == 'context_compacted'
            assert compacted_entry['summary']['goal'] == 'compressed state'
            assert compacted_entry['compaction_method'] == 'agent_image_child'
            assert compacted_entry['compaction_metadata']['compressor_image_id'] == 'context-compressor:v0'
            assert compacted_entry['compaction_metadata']['tool_name'] == 'compact_process_context'
            assert 'compacted' in context.metadata.tags
            assert 'compaction_method:agent_image_child' in context.metadata.tags
            assert any(isinstance(result, dict) and result.get('waiting_event') for result in results)
            child_tool_names = {tool['function']['name'] for tool in runtime.llm.client.tool_batches[1]}
            assert child_tool_names == {'process_exit'}
        finally:
            runtime.close()

    def test_compact_process_context_skips_small_context_without_force(self) -> None:
        runtime = Runtime.open('local')
        try:
            runtime.llm.client = RecordingActionClient([
                {
                    'action': 'compact_process_context',
                    'target_tokens': 64_000,
                    'force': False,
                }
            ])
            pid = runtime.process.spawn(image='base-agent:v0', goal='small context')
            runtime.skills.activate_skill(pid, RUNTIME_SESSION_SKILL, actor=pid)

            result = runtime.run_next_process_once()

            assert result['action']['action'] == 'compact_process_context'
            assert result['result']['ok']
            output = result['result']['payload']
            assert output['compacted'] is False
            assert output['reason'] == 'context_under_target'
            assert runtime.process.list_children(pid) == []
            context = runtime.store.get_object_by_name(context_object_name(pid), namespace=runtime.memory.resolve_namespace(pid))
            assert context is not None
            assert not any(entry.get('kind') == 'context_compacted' for entry in context.payload['entries'])
        finally:
            runtime.close()

    @pytest.mark.parametrize(
        ("failure_type", "expected_code"),
        (
            (RuntimeError, "execution_error"),
            (ValidationError, "validation_error"),
            (CapabilityDenied, "permission_denied"),
        ),
    )
    def test_compact_process_context_failure_is_correlated_and_text_free(
        self,
        monkeypatch: pytest.MonkeyPatch,
        failure_type: type[Exception],
        expected_code: str,
    ) -> None:
        runtime = Runtime.open('local')
        try:
            pid = runtime.process.spawn(
                image='base-agent:v0',
                goal='sanitize context compaction failure',
            )
            runtime.skills.activate_skill(pid, RUNTIME_SESSION_SKILL, actor=pid)
            _grant_context_compressor_authority(runtime, pid)
            _seed_context_entries(runtime, pid, count=2)
            failure_text = secrets.token_urlsafe(48)
            failure = failure_type(failure_text)

            def fail_spawn(*_args: object, **_kwargs: object) -> str:
                raise failure

            monkeypatch.setattr(context_tool_module, '_spawn_stage', fail_spawn)

            result = runtime.tools.call(
                pid,
                'compact_process_context',
                {'force': True, 'target_tokens': 512, 'max_chunks': 1},
            )

            assert result.ok is False
            job = runtime.store.get_object_by_name(
                f'context_compaction_job:{pid}',
                namespace=runtime.memory.resolve_namespace(pid),
            )
            assert job is not None
            assert job.payload['status'] == 'failed'
            assert 'completed_at' not in job.payload
            assert 'result' not in job.payload
            public = job.payload['error_details']
            assert public['code'] == expected_code
            assert public['error_type'] == failure_type.__name__
            assert public['correlation_id'].startswith('corr_')
            assert job.payload['error'] == (
                f"{expected_code}: {failure_type.__name__} "
                f"(correlation_id={public['correlation_id']})"
            )
            assert result.error == job.payload['error']
            assert job.payload['internal_error'] == {
                'error_type': failure_type.__name__,
                'correlation_id': public['correlation_id'],
                'exception_text': {
                    'bytes': len(failure_text.encode('utf-8')),
                    'sha256': hashlib.sha256(
                        failure_text.encode('utf-8')
                    ).hexdigest(),
                },
            }

            durable_sinks = json.dumps(
                {
                    'job': job.payload,
                    'tool_result': {
                        'error': result.error,
                        'payload': result.payload,
                    },
                    'audit': [record.decision for record in runtime.audit.trace()],
                    'events': [event.payload for event in runtime.events.list()],
                },
                sort_keys=True,
                default=str,
            )
            assert failure_text not in durable_sinks
        finally:
            runtime.close()

    @pytest.mark.parametrize(
        ("failure_type", "expected_code"),
        (
            (KeyboardInterrupt, "interrupted"),
            (asyncio.CancelledError, "cancelled"),
        ),
    )
    def test_compact_process_context_control_failure_remains_control_flow(
        self,
        monkeypatch: pytest.MonkeyPatch,
        failure_type: type[BaseException],
        expected_code: str,
    ) -> None:
        runtime = Runtime.open('local')
        try:
            pid = runtime.process.spawn(
                image='base-agent:v0',
                goal='preserve context compaction cancellation',
            )
            _seed_context_entries(runtime, pid, count=2)
            failure_text = secrets.token_urlsafe(48)
            failure = failure_type(failure_text)

            def fail_spawn(*_args: object, **_kwargs: object) -> str:
                raise failure

            monkeypatch.setattr(context_tool_module, '_spawn_stage', fail_spawn)
            tool = CompactProcessContextTool()
            args = CompactProcessContextArgs(
                force=True,
                target_tokens=512,
                max_chunks=1,
            )
            context = ToolContext(
                trace_id='trace_context_control_failure',
                call_id='call_context_control_failure',
                pid=pid,
                runtime=runtime,
            )

            with pytest.raises(failure_type) as caught:
                tool.run(args, context)

            assert caught.value is failure
            assert caught.value.__cause__ is None
            assert caught.value.__context__ is None
            job = runtime.store.get_object_by_name(
                f'context_compaction_job:{pid}',
                namespace=runtime.memory.resolve_namespace(pid),
            )
            assert job is not None
            assert job.payload['status'] == 'failed'
            assert 'completed_at' not in job.payload
            assert 'result' not in job.payload
            public = job.payload['error_details']
            assert public['code'] == expected_code
            assert public['error_type'] == failure_type.__name__
            assert str(caught.value) == job.payload['error']
            assert job.payload['internal_error']['correlation_id'] == (
                public['correlation_id']
            )
            assert job.payload['internal_error']['exception_text'] == {
                'bytes': len(failure_text.encode('utf-8')),
                'sha256': hashlib.sha256(failure_text.encode('utf-8')).hexdigest(),
            }
            durable_sinks = json.dumps(
                {
                    'job': job.payload,
                    'exception': {
                        'text': str(caught.value),
                        'repr': repr(caught.value),
                    },
                    'audit': [record.decision for record in runtime.audit.trace()],
                    'events': [event.payload for event in runtime.events.list()],
                },
                sort_keys=True,
                default=str,
            )
            assert failure_text not in durable_sinks
        finally:
            runtime.close()

    def test_compact_process_context_replace_failure_is_text_free_and_terminal(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        runtime = Runtime.open('local')
        try:
            pid = runtime.process.spawn(
                image='base-agent:v0',
                goal='sanitize context replacement failure',
            )
            runtime.skills.activate_skill(pid, RUNTIME_SESSION_SKILL, actor=pid)
            _grant_context_compressor_authority(runtime, pid)
            context = _seed_context_entries(runtime, pid, count=2)
            failure_text = secrets.token_urlsafe(48)
            failure = RuntimeError(failure_text)

            monkeypatch.setattr(
                context_tool_module,
                '_spawn_stage',
                lambda *_args, **_kwargs: 'pid_compactor_fixture',
            )
            monkeypatch.setattr(
                runtime.process,
                'wait',
                lambda *_args, **_kwargs: SimpleNamespace(
                    status=ProcessStatus.EXITED,
                    result=object(),
                ),
            )
            monkeypatch.setattr(
                context_tool_module,
                '_read_child_summary',
                lambda *_args, **_kwargs: _compact_summary('fixture summary'),
            )

            def fail_replace(*_args: object, **_kwargs: object) -> dict[str, Any]:
                raise failure

            monkeypatch.setattr(
                runtime.llm.context_memory,
                'replace_with_compacted_summary',
                fail_replace,
            )

            result = runtime.tools.call(
                pid,
                'compact_process_context',
                {'force': True, 'target_tokens': 512, 'max_chunks': 1},
            )

            assert result.ok is False
            job = runtime.store.get_object_by_name(
                f'context_compaction_job:{pid}',
                namespace=runtime.memory.resolve_namespace(pid),
            )
            assert job is not None
            assert job.payload['status'] == 'failed'
            assert job.payload['error'] == result.error
            assert job.payload['error_details']['code'] == 'execution_error'
            assert job.payload['error_details']['error_type'] == 'RuntimeError'
            assert job.payload['internal_error']['correlation_id'] == (
                job.payload['error_details']['correlation_id']
            )
            assert job.payload['internal_error']['exception_text'] == {
                'bytes': len(failure_text.encode('utf-8')),
                'sha256': hashlib.sha256(failure_text.encode('utf-8')).hexdigest(),
            }
            after = runtime.store.get_object(context.oid)
            assert after is not None
            assert not any(
                entry.get('kind') == 'context_compacted'
                for entry in after.payload['entries']
            )
            durable_sinks = json.dumps(
                {
                    'job': job.payload,
                    'tool_result': {
                        'error': result.error,
                        'payload': result.payload,
                    },
                    'audit': [record.decision for record in runtime.audit.trace()],
                    'events': [event.payload for event in runtime.events.list()],
                },
                sort_keys=True,
                default=str,
            )
            assert failure_text not in durable_sinks
        finally:
            runtime.close()

    def test_compact_process_context_invalid_child_output_does_not_replace_context(self) -> None:
        runtime = Runtime.open('local')
        try:
            runtime.llm.client = RecordingActionClient([
                {
                    'action': 'compact_process_context',
                    'force': True,
                    'target_tokens': 512,
                    'max_chunks': 1,
                },
                {'action': 'process_exit', 'payload': {'goal': 'missing required fields'}},
            ])
            pid = runtime.process.spawn(image='base-agent:v0', goal='invalid compressor output')
            runtime.skills.activate_skill(pid, RUNTIME_SESSION_SKILL, actor=pid)
            _grant_context_compressor_authority(runtime, pid)

            waiting = runtime.run_next_process_once()
            assert waiting['waiting_event']
            before = runtime.store.get_object_by_name(context_object_name(pid), namespace=runtime.memory.resolve_namespace(pid))
            assert before is not None
            before_version = before.version
            before_payload = json.loads(json.dumps(before.payload))

            results = runtime.run_until_idle(
                max_quanta=2,
                cancel_inflight_on_budget_exhaustion=False,
            )

            completed = _last_action_result(results, 'compact_process_context')
            assert completed['result']['ok'] is False
            error = completed['result']['error'] or ''
            assert error.startswith(
                'validation_error: ToolExecutionError (correlation_id=corr_'
            )
            assert 'missing required fields' not in error
            after = runtime.store.get_object(before.oid)
            assert after is not None
            assert after.version == before_version
            assert after.payload == before_payload
            job = runtime.store.get_object_by_name(
                f'context_compaction_job:{pid}',
                namespace=runtime.memory.resolve_namespace(pid),
            )
            assert job is not None
            assert job.payload['status'] == 'failed'
            assert job.payload['error'] == error
            assert job.payload['error_details']['correlation_id'] in error
            assert 'missing required fields' not in json.dumps(job.payload)
        finally:
            runtime.close()

    def test_compact_process_context_rejects_forged_resume_job(self) -> None:
        runtime = Runtime.open('local')
        try:
            pid = runtime.process.spawn(image='base-agent:v0', goal='reject forged resume')
            context = _seed_context_entries(runtime, pid, count=1)
            forged_job = {
                'kind': 'context_compaction_job',
                'schema_version': 1,
                'status': 'active',
                'caller_pid': pid,
                'context_oid': context.oid,
                'source_version': context.version,
                'source_payload': json.loads(json.dumps(context.payload)),
                'source_tokens': 1,
                'target_tokens': 512,
                'preserve_recent_entries': 0,
                'max_chunks': 1,
                'stage_index': 1,
                'current_child_pid': 'pid_forged_child',
                'compressor_pids': [],
                'summaries': [_compact_summary('forged state')],
            }

            result = runtime.tools.call(pid, 'compact_process_context', {'_resume_job': forged_job})

            assert result.ok is False
            assert (result.error or '').startswith(
                'validation_error: ToolExecutionError (correlation_id=corr_'
            )
            assert 'not callable directly' not in (result.error or '')
            after = runtime.store.get_object(context.oid)
            assert after is not None
            assert not any(entry.get('kind') == 'context_compacted' for entry in after.payload['entries'])
            assert runtime.process.list_children(pid) == []
        finally:
            runtime.close()

    def test_compact_process_context_spawn_failure_marks_job_failed(self) -> None:
        config = replace(DEFAULT_CONFIG, process=replace(
            DEFAULT_CONFIG.process, max_child_processes=0,
        ))
        runtime = Runtime.open('local', config=config)
        try:
            runtime.llm.client = RecordingActionClient([
                {
                    'action': 'compact_process_context',
                    'force': True,
                    'target_tokens': 512,
                    'max_chunks': 64,
                    'preserve_recent_entries': 0,
                },
                *[
                    {'action': 'process_exit', 'payload': _compact_summary(f'stage {index}')}
                    for index in range(runtime.config.process.max_child_processes)
                ],
            ])
            pid = runtime.process.spawn(image='base-agent:v0', goal='fail exhausted compaction')
            runtime.skills.activate_skill(pid, RUNTIME_SESSION_SKILL, actor=pid)
            _grant_context_compressor_authority(runtime, pid)
            _seed_context_entries(runtime, pid, count=40)

            failed = None
            for _ in range(80):
                result = runtime.run_next_process_once()
                if (
                    isinstance(result, dict)
                    and result.get('action', {}).get('action') == 'compact_process_context'
                    and result.get('result', {}).get('ok') is False
                ):
                    failed = result
                    break

            assert failed is not None
            error = failed['result']['error'] or ''
            assert error.startswith(
                'execution_error: ResourceLimitExceeded (correlation_id=corr_'
            )
            assert 'exhausted child process budget' not in error
            job = runtime.store.get_object_by_name(
                f'context_compaction_job:{pid}',
                namespace=runtime.memory.resolve_namespace(pid),
            )
            assert job is not None
            assert job.payload['status'] == 'failed'
            assert job.payload['error'] == error
            assert job.payload['error_details']['correlation_id'] in error
            assert job.payload['internal_error']['error_type'] == (
                'ResourceLimitExceeded'
            )
            assert 'exhausted child process budget' not in json.dumps(job.payload)
            assert len(runtime.process.list_children(pid)) == runtime.config.process.max_child_processes
        finally:
            runtime.close()

    def test_compact_process_context_version_race_does_not_overwrite_new_context(self) -> None:
        runtime = Runtime.open('local')
        try:
            runtime.llm.client = RecordingActionClient([
                {
                    'action': 'compact_process_context',
                    'force': True,
                    'target_tokens': 512,
                    'max_chunks': 1,
                },
                {'action': 'process_exit', 'payload': _compact_summary('stale summary')},
            ])
            pid = runtime.process.spawn(image='base-agent:v0', goal='race context')
            runtime.skills.activate_skill(pid, RUNTIME_SESSION_SKILL, actor=pid)
            _grant_context_compressor_authority(runtime, pid)

            waiting = runtime.run_next_process_once()
            assert waiting['waiting_event']
            context = runtime.store.get_object_by_name(context_object_name(pid), namespace=runtime.memory.resolve_namespace(pid))
            assert context is not None
            handle = runtime.memory.handle_for_name(
                pid,
                context_object_name(pid),
                rights={ObjectRight.READ.value, ObjectRight.WRITE.value},
            )
            changed_payload = json.loads(json.dumps(context.payload))
            changed_payload['entries'].append({'kind': 'external_update', 'value': 'must survive'})
            runtime.memory.update_object(pid, handle, ObjectPatch(payload=changed_payload))

            results = runtime.run_until_idle(
                max_quanta=2,
                cancel_inflight_on_budget_exhaustion=False,
            )

            completed = _last_action_result(results, 'compact_process_context')
            assert completed['result']['ok'] is False
            error = completed['result']['error'] or ''
            assert error.startswith(
                'validation_error: ToolExecutionError (correlation_id=corr_'
            )
            assert 'changed during compaction' not in error
            after = runtime.store.get_object(context.oid)
            assert after is not None
            assert after.payload['entries'][-1] == {'kind': 'external_update', 'value': 'must survive'}
            assert not any(entry.get('kind') == 'context_compacted' for entry in after.payload['entries'])
            job = runtime.store.get_object_by_name(
                f'context_compaction_job:{pid}',
                namespace=runtime.memory.resolve_namespace(pid),
            )
            assert job is not None
            assert job.payload['status'] == 'failed'
            assert job.payload['error'] == error
            assert job.payload['error_details']['correlation_id'] in error
            assert 'changed during compaction' not in json.dumps(job.payload)
        finally:
            runtime.close()

    def test_replace_with_compacted_summary_matching_version_commits(self) -> None:
        runtime = Runtime.open('local')
        try:
            pid = runtime.process.spawn(image='base-agent:v0', goal='compact matching context version')
            context = _seed_context_entries(runtime, pid, count=3)

            result = runtime.llm.context_memory.replace_with_compacted_summary(
                pid,
                context_oid=context.oid,
                expected_version=context.version,
                summary=_compact_summary('matching version summary'),
                compaction_method='test_compaction',
                preserve_recent_entries=1,
                source_tokens=1000,
                target_tokens=2_000,
                compressor_pids=[],
            )

            after = runtime.store.get_object(context.oid)
            assert after is not None
            assert result['old_version'] == context.version
            assert result['new_version'] == context.version + 1
            assert after.version == context.version + 1
            assert after.payload['entries'][0]['kind'] == 'context_compacted'
            assert after.payload['entries'][0]['summary']['goal'] == 'matching version summary'
            assert after.payload['entries'][-1] == {'kind': 'seed_entry', 'index': 2}
            client = RecordingActionClient([{'action': 'process_exit', 'payload': {'done': True}}])
            runtime.llm.client = client
            assert runtime.run_process_once(pid)['ok']
            manifest = runtime.store.list_context_materialization_manifests(pid=pid)[0]
            context_entry = next(item for item in manifest.objects if item['oid'] == after.oid)
            assert context_entry['version'] == manifest.context_version
            assert context_entry['version'] > after.version
            assert context_entry['transform'] == 'compacted'
            assert manifest.compaction['transform'] == 'compacted'
            refreshed_prompt = client.user_prompts[0]
            assert '"kind": "process_snapshot"' in refreshed_prompt
            assert '"kind": "capabilities_snapshot"' in refreshed_prompt
            assert '"kind": "tool_table_snapshot"' in refreshed_prompt
        finally:
            runtime.close()

    def test_latest_validated_compaction_is_generation_bound_and_detached(self) -> None:
        runtime = Runtime.open('local')
        try:
            pid = runtime.process.spawn(
                image='base-agent:v0',
                goal='read a validated durable compaction projection',
            )
            context = _seed_context_entries(runtime, pid, count=3)
            expected_summary = _compact_summary('preserve early durable fact')
            runtime.llm.context_memory.replace_with_compacted_summary(
                pid,
                context_oid=context.oid,
                expected_version=context.version,
                summary=expected_summary,
                compaction_method='test_compaction',
                preserve_recent_entries=1,
                source_tokens=1000,
                target_tokens=512,
                compressor_pids=[],
            )

            projection = runtime.llm.context_memory.latest_validated_compaction(pid)

            assert projection is not None
            assert projection['context_oid'] == context.oid
            assert projection['context_version'] == context.version + 1
            assert projection['context_generation'] == projection['compacted_at']
            assert projection['source_version'] == context.version
            assert projection['source_entry_count'] == len(context.payload['entries'])
            assert projection['summary'] == expected_summary
            assert projection['data_labels']['sensitivity'] == context.metadata.sensitivity
            assert projection['data_labels']['trust_level'] == context.metadata.trust_level
            assert len(projection['summary_sha256']) == 64
            projection['summary']['goal'] = 'caller mutation must not alias storage'
            repeated = runtime.llm.context_memory.latest_validated_compaction(pid)
            assert repeated is not None
            assert repeated['summary']['goal'] == 'preserve early durable fact'

            runtime.store.set_llm_context_generation(pid, 'drifted-generation')
            assert runtime.llm.context_memory.latest_validated_compaction(pid) is None
        finally:
            runtime.close()

    def test_replace_with_compacted_summary_final_version_cas_preserves_concurrent_append(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        runtime = Runtime.open('local')
        try:
            pid = runtime.process.spawn(image='base-agent:v0', goal='race final context version check')
            context = _seed_context_entries(runtime, pid, count=3)
            generation_before = runtime.store.get_llm_context_generation(pid)
            original_build = runtime.llm.context_memory._build_compacted_payload
            entry_version_checked = threading.Barrier(2)
            allow_replace = threading.Barrier(2)

            def blocked_build(**kwargs: Any) -> tuple[dict[str, Any], int, int]:
                entry_version_checked.wait(timeout=5)
                allow_replace.wait(timeout=5)
                return original_build(**kwargs)

            monkeypatch.setattr(runtime.llm.context_memory, '_build_compacted_payload', blocked_build)
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(
                    runtime.llm.context_memory.replace_with_compacted_summary,
                    pid,
                    context_oid=context.oid,
                    expected_version=context.version,
                    summary=_compact_summary('stale summary after entry check'),
                    compaction_method='test_compaction',
                    preserve_recent_entries=0,
                    source_tokens=1000,
                    target_tokens=512,
                    compressor_pids=[],
                )
                entry_version_checked.wait(timeout=5)
                try:
                    runtime.memory.append_object_by_name(
                        pid,
                        context_object_name(pid),
                        {'kind': 'external_update', 'value': 'must survive final CAS'},
                    )
                finally:
                    allow_replace.wait(timeout=5)
                with pytest.raises(ValidationError, match='changed during compaction'):
                    future.result(timeout=5)

            after = runtime.store.get_object(context.oid)
            assert after is not None
            assert after.version == context.version + 1
            assert after.payload['entries'][-1] == {
                'kind': 'external_update',
                'value': 'must survive final CAS',
            }
            assert not any(entry.get('kind') == 'context_compacted' for entry in after.payload['entries'])
            assert runtime.store.get_llm_context_generation(pid) != generation_before
        finally:
            runtime.close()

    def test_compact_process_context_uses_multiple_chunks(self) -> None:
        config = replace(DEFAULT_CONFIG, llm_context=replace(
            DEFAULT_CONFIG.llm_context, compaction_chunk_target_tokens=256,
        ))
        runtime = Runtime.open('local', config=config)
        try:
            cumulative = _compact_summary('stage one and two')
            cumulative['completed'] = ['stage one']
            runtime.llm.client = RecordingActionClient([
                {
                    'action': 'compact_process_context',
                    'force': True,
                    'target_tokens': 512,
                    'max_chunks': 2,
                    'preserve_recent_entries': 0,
                },
                {'action': 'process_exit', 'payload': _compact_summary('stage one')},
                {'action': 'process_exit', 'payload': cumulative},
            ])
            pid = runtime.process.spawn(image='base-agent:v0', goal='multi chunk context')
            runtime.skills.activate_skill(pid, RUNTIME_SESSION_SKILL, actor=pid)
            _grant_context_compressor_authority(runtime, pid)

            results = runtime.run_until_idle(
                max_quanta=5,
                cancel_inflight_on_budget_exhaustion=False,
            )

            completed = _last_action_result(results, 'compact_process_context')
            assert completed['result']['ok']
            output = completed['result']['payload']
            assert output['compacted'] is True
            assert len(output['compressor_pids']) == 2
            context = runtime.store.get_object_by_name(context_object_name(pid), namespace=runtime.memory.resolve_namespace(pid))
            assert context is not None
            summary_goal = context.payload['entries'][0]['summary']['goal']
            assert summary_goal == 'stage one and two'
            assert context.payload['entries'][0]['summary']['completed'] == ['stage one']
            assert context.payload['entries'][0]['compaction_metadata']['stage_count'] == 2

            second_child = runtime.process.get(output['compressor_pids'][1])
            assert second_child.goal_oid is not None
            second_goal = runtime.store.get_object(second_child.goal_oid)
            assert second_goal is not None
            assert second_goal.payload['previous_summary']['goal'] == 'stage one'

            job = runtime.store.get_object_by_name(
                f'context_compaction_job:{pid}',
                namespace=runtime.memory.resolve_namespace(pid),
            )
            assert job is not None
            assert job.payload['stage_index'] == 2
            assert job.payload['summaries'] == [cumulative]
        finally:
            runtime.close()

    def test_pending_context_compaction_survives_runtime_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db = f'{temp_dir}/runtime.sqlite'
            runtime = Runtime.open(db)
            try:
                runtime.llm.client = RecordingActionClient([
                    {
                        'action': 'compact_process_context',
                        'force': True,
                        'target_tokens': 512,
                        'max_chunks': 8,
                    }
                ])
                pid = runtime.process.spawn(image='base-agent:v0', goal='reopen compaction')
                runtime.skills.activate_skill(pid, RUNTIME_SESSION_SKILL, actor=pid)
                _grant_context_compressor_authority(runtime, pid)
                waiting = runtime.run_next_process_once()
                assert waiting['waiting_event']
                assert runtime.store.get_llm_pending_action(pid)['wait_type'] == 'child'
            finally:
                close_runtime(runtime)

            # Recovery must use the persisted plan even if the Host changes
            # the token target while the first compressor is pending.
            reopened = Runtime.open(db, config=replace(
                DEFAULT_CONFIG, llm_context=replace(
                    DEFAULT_CONFIG.llm_context, compaction_chunk_target_tokens=1,
                ),
            ))
            try:
                reopened.llm.client = RecordingActionClient([
                    {'action': 'process_exit', 'payload': _compact_summary('reopened state')},
                ])
                reopened_process = reopened.process.get(pid)
                assert RUNTIME_SESSION_SKILL in reopened_process.loaded_skills
                assert 'compact_process_context' in reopened_process.model_tool_table
                results = reopened.run_until_idle(
                    max_quanta=2,
                    cancel_inflight_on_budget_exhaustion=False,
                )
                completed = _last_action_result(results, 'compact_process_context')
                assert completed['result']['ok']
                context = reopened.store.get_object_by_name(context_object_name(pid), namespace=reopened.memory.resolve_namespace(pid))
                assert context is not None
                assert context.payload['entries'][0]['summary']['goal'] == 'reopened state'
                assert context.payload['entries'][0]['compaction_metadata']['stage_count'] == 1
                assert reopened.store.get_llm_pending_action(pid)['status'] == 'completed'
            finally:
                close_runtime(reopened)

    @pytest.mark.parametrize('prompt_layout', ['legacy_v1', 'cache_optimized_v2'])
    def test_repeated_small_compactions_fit_a_three_child_budget(self, prompt_layout: str) -> None:
        config = replace(
            DEFAULT_CONFIG,
            llm=replace(DEFAULT_CONFIG.llm, prompt_layout=prompt_layout),
            scheduler=replace(DEFAULT_CONFIG.scheduler, drain_window_s=0.0),
        )
        runtime = Runtime.open('local', config=config)
        try:
            pid = runtime.process.spawn(
                image='base-agent:v0', goal='maintain cumulative work across compactions',
                resource_budget=ResourceBudget(max_child_processes=3),
            )
            runtime.skills.activate_skill(pid, RUNTIME_SESSION_SKILL, actor=pid)
            _grant_context_compressor_authority(runtime, pid)
            _seed_context_entries(runtime, pid, count=40)
            for index in range(3):
                summary = _compact_summary('maintain cumulative work across compactions')
                summary['completed'] = [f'milestone {step}' for step in range(index + 1)]
                runtime.llm.client = RecordingActionClient([
                    {'action': 'compact_process_context', 'force': True},
                    {'action': 'process_exit', 'payload': summary},
                ])
                # Bound new admissions while letting the final compaction
                # quantum settle, even when the Host has no drain grace period.
                results = runtime.run_until_idle(
                    max_quanta=3,
                    cancel_inflight_on_budget_exhaustion=False,
                )
                completed = _last_action_result(results, 'compact_process_context')
                assert completed['result']['ok'] is True, completed
                assert len(completed['result']['payload']['compressor_pids']) == 1
                certificate = runtime.llm.context_memory.latest_validated_compaction(pid)
                assert certificate is not None
                assert certificate['summary'] == summary
            assert len(runtime.process.list_children(pid)) == 3
            assert runtime.process.get(pid).status == ProcessStatus.RUNNABLE
        finally:
            runtime.close()

    def test_compaction_tail_fits_rendered_target_and_keeps_latest_entry(self) -> None:
        from agent_libos.utils.ids import estimate_tokens

        runtime = Runtime.open('local')
        try:
            pid = runtime.process.spawn(image='base-agent:v0', goal='bound verbose history')
            context = _seed_context_entries(runtime, pid, count=0)
            payload = json.loads(json.dumps(context.payload))
            latest = {'kind': 'decision', 'text': 'verify the zero-quantity regression next'}
            payload['entries'].extend([
                {'kind': 'old_fact', 'text': 'already summarized'},
                {'kind': 'tool_output', 'text': 'verbose output ' * 4_000},
                latest,
            ])
            handle = runtime.memory.handle_for_name(
                pid, context_object_name(pid), rights={'read', 'write'},
            )
            updated = runtime.memory.update_object(pid, handle, ObjectPatch(payload=payload))
            context = runtime.memory.get_object(pid, updated)
            summary = _compact_summary('bound verbose history')
            summary['constraints'] = ['zero-quantity lines remain valid', 'keep the public signature']
            result = runtime.llm.context_memory.replace_with_compacted_summary(
                pid, context_oid=context.oid, expected_version=context.version,
                summary=summary, compaction_method='test_compaction',
                preserve_recent_entries=128, source_tokens=estimate_tokens(payload),
                target_tokens=2_000, compressor_pids=[],
            )
            after = runtime.store.get_object(context.oid)
            assert after is not None
            assert after.payload['entries'][1:] == [latest]
            assert result['preserved_recent_entries'] == 1
            assert result['compacted_tokens'] == estimate_tokens(runtime.llm.context_memory.render(after.payload))
            assert result['compacted_tokens'] <= 2_000
            assert after.payload['entries'][0]['summary'] == summary
        finally:
            runtime.close()

    def test_repeated_compaction_does_not_retain_older_summaries(self) -> None:
        from agent_libos.utils.ids import estimate_tokens

        runtime = Runtime.open('local')
        try:
            pid = runtime.process.spawn(image='base-agent:v0', goal='keep bounded cumulative context')
            context = _seed_context_entries(runtime, pid, count=0)
            for index in range(12):
                summary = _compact_summary(f'cumulative milestone {index}')
                runtime.llm.context_memory.replace_with_compacted_summary(
                    pid, context_oid=context.oid, expected_version=context.version,
                    summary=summary, compaction_method='test_compaction',
                    preserve_recent_entries=128, source_tokens=estimate_tokens(context.payload),
                    target_tokens=2_000, compressor_pids=[],
                )
                context = runtime.store.get_object(context.oid)
                assert context is not None
                entries = context.payload['entries']
                assert sum(entry.get('kind') == 'context_compacted' for entry in entries) == 1
                assert entries[0]['summary'] == summary
                assert estimate_tokens(runtime.llm.context_memory.render(context.payload)) <= 2_000
        finally:
            runtime.close()

    def test_reopen_after_compressor_exit_reruns_missing_result_stage(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db = f'{temp_dir}/runtime.sqlite'
            config = replace(DEFAULT_CONFIG, llm=replace(DEFAULT_CONFIG.llm, persist_full_io=False))
            runtime = Runtime.open(db, config=config)
            try:
                runtime.llm.client = RecordingActionClient([
                    {
                        'action': 'compact_process_context',
                        'force': True,
                        'target_tokens': 512,
                        'max_chunks': 1,
                    },
                    {'action': 'process_exit', 'payload': _compact_summary('lost result')},
                ])
                pid = runtime.process.spawn(image='base-agent:v0', goal='rerun missing child result')
                runtime.skills.activate_skill(pid, RUNTIME_SESSION_SKILL, actor=pid)
                _grant_context_compressor_authority(runtime, pid)
                waiting = runtime.run_next_process_once()
                child_pid = waiting['child_pid']
                child_exit = runtime.run_process_once(child_pid)
                assert child_exit['result']['ok']
                result_oid = child_exit['result']['payload']['result_oid']
                assert runtime.store.get_llm_pending_action(pid)['status'] == 'pending'
            finally:
                close_runtime(runtime)

            conn = sqlite3.connect(db)
            try:
                conn.execute(
                    "UPDATE objects SET payload_json = ? WHERE oid = ?",
                    (json.dumps({"storage": "runtime_memory", "present": True}), result_oid),
                )
                conn.commit()
            finally:
                conn.close()

            reopened = Runtime.open(db, config=config)
            try:
                reopened.llm.client = RecordingActionClient([
                    {'action': 'process_exit', 'payload': _compact_summary('rerun result')},
                ])
                reopened_process = reopened.process.get(pid)
                assert RUNTIME_SESSION_SKILL in reopened_process.loaded_skills
                assert 'compact_process_context' in reopened_process.model_tool_table
                results = reopened.run_until_idle(
                    max_quanta=3,
                    cancel_inflight_on_budget_exhaustion=False,
                )
                completed = _last_action_result(results, 'compact_process_context')
                assert completed['result']['ok']
                output = completed['result']['payload']
                assert len(output['compressor_pids']) == 2
                context = reopened.store.get_object_by_name(context_object_name(pid), namespace=reopened.memory.resolve_namespace(pid))
                assert context is not None
                assert context.payload['entries'][0]['summary']['goal'] == 'rerun result'
                assert context.payload['entries'][0]['compaction_metadata']['discarded_compressor_pids']
            finally:
                close_runtime(reopened)

def _register_multiplexed_image(
    runtime: Runtime,
    *,
    prompt_mode: str | None = None,
    default_tools: list[str] | None = None,
) -> None:
    runtime.register_image(
        AgentImage(
            image_id='multiplexed-jit:v0',
            name='multiplexed-jit',
            system_prompt='Use run_jit_tool for JIT tools.',
            prompt_mode=prompt_mode or 'image_only',
            default_tools=default_tools or ['process_exit'],
            jit_tool_exposure=JIT_TOOL_EXPOSURE_MULTIPLEXED,
        ),
        actor='test',
    )


def _register_count_tool(
    runtime: Runtime,
    pid: str,
    name: str,
    *,
    input_schema: dict[str, Any] | None = None,
) -> None:
    candidate = runtime.tools.propose(
        pid,
        {
            'name': name,
            'description': 'Count characters in text.',
            'input_schema': input_schema
            or {'type': 'object', 'properties': {'text': {'type': 'string'}}},
            'output_schema': {'type': 'object'},
        },
        source_code=COUNT_CHARS_SOURCE,
        tests=[{'args': {'text': 'abc'}, 'expected': {'count': 3}}],
    )
    assert runtime.tools.validate(candidate).ok
    runtime.tools.register(pid, candidate)


class MetadataActionClient:
    def __init__(
        self,
        *,
        content: str = 'visible assistant text',
        usage_extra: dict[str, Any] | None = None,
    ) -> None:
        self.content = content
        self.usage_extra = dict(usage_extra or {})

    def complete_action(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMCompletion:
        return LLMCompletion(content=self.content, tool_calls=[{'id': 'tool_123', 'name': 'process_exit', 'arguments': json.dumps({'payload': {'done': True}})}], raw=SimpleNamespace(id='raw_resp', provider='fake'), api='chat', response_id='resp_123', request_id='req_123', model='test-model', usage={'prompt_tokens': 13, 'completion_tokens': 4, 'total_tokens': 17, **self.usage_extra}, reasoning={'summary': 'selected process_exit'})


class TextOnlyActionClient:
    def __init__(self, contents: list[str]) -> None:
        self.contents = list(contents)
        self.user_prompts: list[str] = []
        self.tool_batches: list[list[dict[str, Any]]] = []

    def complete_action(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMCompletion:
        if not self.contents:
            raise AssertionError('no text-only response remains')
        self.user_prompts.append(str(messages[-1]['content']))
        self.tool_batches.append(tools)
        index = len(self.user_prompts)
        return LLMCompletion(
            content=self.contents.pop(0),
            tool_calls=[],
            api='chat',
            response_id=f'text_only_resp_{index}',
            request_id=f'text_only_req_{index}',
            model='text-only-test-model',
            usage={'prompt_tokens': 5, 'completion_tokens': 3, 'total_tokens': 8},
        )


class MultiToolActionClient:
    def __init__(self, batches: list[list[dict[str, Any]]]) -> None:
        self.batches = list(batches)
        self.user_prompts: list[str] = []
        self.tool_batches: list[list[dict[str, Any]]] = []

    def complete_action(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMCompletion:
        self.user_prompts.append(str(messages[-1]["content"]))
        self.tool_batches.append(tools)
        batch = self.batches.pop(0)
        tool_calls = []
        for index, action in enumerate(batch, start=1):
            name = str(action["action"])
            args = {key: value for key, value in action.items() if key != "action"}
            tool_calls.append(
                {
                    "id": f"parallel_{len(self.user_prompts)}_{index}",
                    "name": name,
                    "arguments": json.dumps(args),
                }
            )
        return LLMCompletion(
            content="",
            tool_calls=tool_calls,
            api="chat",
            response_id=f"resp_parallel_{len(self.user_prompts)}",
            request_id=f"req_parallel_{len(self.user_prompts)}",
            model="test-model",
            usage={"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        )


class ExplodingClient:

    def complete_action(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMCompletion:
        raise AssertionError('LLM client should not be called when the process image is missing')


class FakeAsyncOpenAIResponses:
    def __init__(self, responses: list[Any]):
        self.responses = SequencedResponses(responses)


class SequencedResponses:
    def __init__(self, responses: list[Any]):
        self.responses = list(responses)
        self.payloads: list[dict[str, Any]] = []

    async def create(self, **payload: Any) -> Any:
        self.payloads.append(payload)
        return self.responses.pop(0)


def _responses_tool_call(response_id: str, name: str, arguments: dict[str, Any]) -> Any:
    return SimpleNamespace(
        id=response_id,
        _request_id=f'req_{response_id}',
        model='gpt-test',
        usage=SimpleNamespace(input_tokens=5, output_tokens=2, total_tokens=7),
        output_text='',
        output=[
            SimpleNamespace(
                type='function_call',
                id=f'fc_{response_id}',
                call_id=f'call_{response_id}',
                name=name,
                arguments=json.dumps(arguments),
            )
        ],
    )


def _responses_text_action(response_id: str, action: dict[str, Any]) -> Any:
    return SimpleNamespace(
        id=response_id,
        _request_id=f'req_{response_id}',
        model='gpt-test',
        usage=SimpleNamespace(input_tokens=5, output_tokens=2, total_tokens=7),
        output_text=json.dumps(action),
        output=[],
    )


def _responses_parallel_tool_calls(
    response_id: str,
    calls: list[tuple[str, dict[str, Any]]],
) -> Any:
    return SimpleNamespace(
        id=response_id,
        _request_id=f'req_{response_id}',
        model='gpt-test',
        usage=SimpleNamespace(input_tokens=5, output_tokens=2, total_tokens=7),
        output_text='',
        output=[
            SimpleNamespace(
                type='function_call',
                id=f'fc_{response_id}_{index}',
                call_id=f'call_{response_id}_{index}',
                name=name,
                arguments=json.dumps(arguments),
            )
            for index, (name, arguments) in enumerate(calls, start=1)
        ],
    )


def _compact_summary(goal: str) -> dict[str, Any]:
    return {
        'goal': goal,
        'constraints': ['preserve exact ids'],
        'user_preferences': [],
        'completed': [],
        'pending': ['continue from compacted state'],
        'key_references': {},
        'recent_decisions': [],
        'risks': [],
        'uncertainties': [],
        'next_steps': ['resume caller process'],
    }


def _last_action_result(results: list[Any], action: str) -> dict[str, Any]:
    for result in reversed(results):
        if isinstance(result, dict) and result.get('action', {}).get('action') == action:
            return result
    raise AssertionError(f'action result not found: {action}')


def _seed_context_entries(runtime: Runtime, pid: str, *, count: int) -> Any:
    process = runtime.process.get(pid)
    handle = runtime.llm.context_memory.ensure(
        pid,
        runtime.images[process.image_id],
        process,
        runtime.tools.visible_tools(pid),
    )
    context = runtime.memory.get_object(pid, handle)
    payload = json.loads(json.dumps(context.payload))
    payload['entries'].extend({'kind': 'seed_entry', 'index': index} for index in range(count))
    write_handle = runtime.memory.handle_for_name(
        pid,
        context_object_name(pid),
        rights={ObjectRight.READ.value, ObjectRight.WRITE.value},
    )
    updated = runtime.memory.update_object(pid, write_handle, ObjectPatch(payload=payload))
    return runtime.memory.get_object(pid, updated)

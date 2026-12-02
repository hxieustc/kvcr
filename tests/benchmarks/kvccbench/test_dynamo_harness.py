# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import ast
import asyncio
import ctypes
import hashlib
import importlib
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest

from benchmarks.kvccbench.kvccbench.config import resolve_config
from benchmarks.kvccbench.kvccbench.routers.common.errors import (
    HarnessFailure,
    close_all,
)
from benchmarks.kvccbench.kvccbench.routers.common.evidence import (
    parse_probe_records,
    validate_transfer_evidence,
)
from benchmarks.kvccbench.kvccbench.routers.common.prompts import (
    eviction_prompt_token_ids,
    eviction_variant_count,
)
from benchmarks.kvccbench.kvccbench.routers.common.runtime import (
    validate_runtime_checkout,
)
from benchmarks.kvccbench.kvccbench.routers.dynamo.request_ops import (
    generate,
    wait_for_router_plan,
)
from benchmarks.kvccbench.kvccbench.routers.dynamo.router import build_router
from benchmarks.kvccbench.kvccbench.routers.dynamo.router_ops import (
    compute_router_block_hashes,
)
from benchmarks.kvccbench.kvccbench.routers.dynamo.runtime import (
    WORKER_ENTRYPOINT,
    DynamoEnvironment,
    DynamoHarnessConfig,
    WorkerProcess,
    make_worker_command,
    make_worker_environment,
    start_worker,
)
from benchmarks.kvccbench.kvccbench.transfer.protocol import (
    PROBE_PREFIX,
)

CANONICAL_WORKER_ENTRYPOINT = WORKER_ENTRYPOINT.with_name("worker") / "entrypoint.py"


def test_obsolete_dynamo_facades_are_removed() -> None:
    package_dir = Path(__file__).parents[3] / "benchmarks/kvccbench/kvccbench"

    assert not (package_dir / "dynamo_harness.py").exists()
    assert not (package_dir / "dynamo_execution.py").exists()


def _config(tmp_path: Path) -> DynamoHarnessConfig:
    benchmark = resolve_config(
        cli={
            "vllm_dir": str(Path(__file__).parents[3]),
            "osl": 8,
        },
        environ={},
    )
    return DynamoHarnessConfig.from_benchmark(benchmark, tmp_path)


def _offload_key(block_hash: int) -> str:
    return block_hash.to_bytes(32, "big").hex() + "00000000"


def test_dynamo_prompt_module_reexports_shared_cache_shaping_helpers() -> None:
    from benchmarks.kvccbench.kvccbench.routers.common import prompts as shared
    from benchmarks.kvccbench.kvccbench.routers.dynamo import prompts

    assert prompts.eviction_prompt_token_ids is shared.eviction_prompt_token_ids
    assert prompts.eviction_variant_count is shared.eviction_variant_count
    assert prompts.tokenize_fill_prompts is shared.tokenize_fill_prompts
    assert eviction_prompt_token_ids is prompts.eviction_prompt_token_ids
    assert eviction_variant_count is prompts.eviction_variant_count


def test_dynamo_evidence_module_reexports_shared_transfer_validation_helpers() -> None:
    from benchmarks.kvccbench.kvccbench.routers.common import evidence as shared
    from benchmarks.kvccbench.kvccbench.routers.dynamo import evidence

    assert evidence.TransferEvidence is shared.TransferEvidence
    assert evidence.parse_probe_records is shared.parse_probe_records
    assert evidence.validate_transfer_evidence is shared.validate_transfer_evidence
    assert parse_probe_records is evidence.parse_probe_records
    assert validate_transfer_evidence is evidence.validate_transfer_evidence


def test_dynamo_runtime_module_owns_worker_config_helpers() -> None:
    from benchmarks.kvccbench.kvccbench.routers.dynamo import runtime

    assert runtime.DynamoHarnessConfig.__module__.endswith(".routers.dynamo.runtime")
    assert runtime.DynamoEnvironment.__module__.endswith(".routers.dynamo.runtime")
    assert runtime.make_worker_command.__module__.endswith(".routers.dynamo.runtime")
    assert runtime.make_worker_environment.__module__.endswith(
        ".routers.dynamo.runtime"
    )
    assert runtime.validate_runtime_checkout.__module__.endswith(
        ".routers.common.runtime"
    )
    assert DynamoHarnessConfig is runtime.DynamoHarnessConfig
    assert DynamoEnvironment is runtime.DynamoEnvironment
    assert make_worker_command is runtime.make_worker_command
    assert make_worker_environment is runtime.make_worker_environment
    assert validate_runtime_checkout is runtime.validate_runtime_checkout
    assert WORKER_ENTRYPOINT == runtime.WORKER_ENTRYPOINT


def test_dynamo_runtime_module_owns_worker_process_helpers() -> None:
    from benchmarks.kvccbench.kvccbench.routers.dynamo import runtime

    assert runtime.WorkerProcess.__module__.endswith(".routers.dynamo.runtime")
    assert runtime.start_worker.__module__.endswith(".routers.dynamo.runtime")
    assert runtime._process_group_exists.__module__.endswith(".routers.dynamo.runtime")
    assert WorkerProcess is runtime.WorkerProcess
    assert start_worker is runtime.start_worker


def test_dynamo_router_module_owns_router_lifecycle_helpers() -> None:
    from benchmarks.kvccbench.kvccbench.routers.dynamo import router

    assert router.RouterContext.__module__.endswith(".routers.dynamo.router")
    assert router.build_router.__module__.endswith(".routers.dynamo.router")
    assert router._close_loop.__module__.endswith(".routers.dynamo.router")
    assert router._drain_loop.__module__.endswith(".routers.dynamo.router")
    assert build_router is router.build_router


def test_dynamo_errors_module_reexports_shared_failure_and_cleanup_helpers() -> None:
    from benchmarks.kvccbench.kvccbench.routers.common import errors as shared
    from benchmarks.kvccbench.kvccbench.routers.dynamo import errors

    assert errors.HarnessFailure is shared.HarnessFailure
    assert errors.close_all is shared.close_all
    assert HarnessFailure is errors.HarnessFailure
    assert close_all is errors.close_all


def test_dynamo_router_ops_module_owns_query_helpers() -> None:
    from benchmarks.kvccbench.kvccbench.routers.dynamo import router_ops

    assert router_ops.worker_ids.__module__.endswith(".routers.dynamo.router_ops")
    assert router_ops.endpoint_instance_ids.__module__.endswith(
        ".routers.dynamo.router_ops"
    )
    assert router_ops.clear_worker_cache.__module__.endswith(
        ".routers.dynamo.router_ops"
    )
    assert router_ops.overlap_scores.__module__.endswith(".routers.dynamo.router_ops")
    assert router_ops.worker_overlap.__module__.endswith(".routers.dynamo.router_ops")
    assert router_ops.compute_router_block_hashes.__module__.endswith(
        ".routers.dynamo.router_ops"
    )
    assert compute_router_block_hashes is router_ops.compute_router_block_hashes


def test_dynamo_request_ops_module_owns_request_and_polling_helpers() -> None:
    from benchmarks.kvccbench.kvccbench.routers.dynamo import request_ops

    assert request_ops.wait_for_endpoint_instance_ids.__module__.endswith(
        ".routers.dynamo.request_ops"
    )
    assert request_ops.wait_for_worker_ids.__module__.endswith(
        ".routers.dynamo.request_ops"
    )
    assert request_ops.wait_for_host_only.__module__.endswith(
        ".routers.dynamo.request_ops"
    )
    assert request_ops.wait_for_host_only_candidate.__module__.endswith(
        ".routers.dynamo.request_ops"
    )
    assert request_ops.generate.__module__.endswith(".routers.dynamo.request_ops")
    assert request_ops.wait_for_operation.__module__.endswith(".transfer.operations")
    assert request_ops.wait_for_router_plan.__module__.endswith(
        ".routers.dynamo.request_ops"
    )
    assert generate is request_ops.generate
    assert wait_for_router_plan is request_ops.wait_for_router_plan


def test_production_modules_do_not_import_dynamo_harness_facade() -> None:
    package_root = Path(__file__).parents[3] / "benchmarks/kvccbench/kvccbench"
    offenders: list[str] = []
    for path in sorted(package_root.rglob("*.py")):
        if path.name == "dynamo_harness.py":
            continue
        tree = ast.parse(path.read_text())
        imports_facade = any(
            (
                isinstance(node, ast.ImportFrom)
                and node.module == "benchmarks.kvccbench.kvccbench.dynamo_harness"
            )
            or (
                isinstance(node, ast.Import)
                and any(
                    alias.name == "benchmarks.kvccbench.kvccbench.dynamo_harness"
                    for alias in node.names
                )
            )
            for node in ast.walk(tree)
        )
        if imports_facade:
            offenders.append(str(path.relative_to(package_root)))

    assert offenders == []


def test_non_facade_tests_use_native_dynamo_imports() -> None:
    test_root = Path(__file__).parent
    offenders: list[str] = []
    for path in sorted(test_root.glob("test_*.py")):
        if path.name == "test_dynamo_harness.py":
            continue
        tree = ast.parse(path.read_text())
        imports_facade = any(
            (
                isinstance(node, ast.ImportFrom)
                and node.module == "benchmarks.kvccbench.kvccbench.dynamo_harness"
            )
            or (
                isinstance(node, ast.Import)
                and any(
                    alias.name == "benchmarks.kvccbench.kvccbench.dynamo_harness"
                    for alias in node.names
                )
            )
            for node in ast.walk(tree)
        )
        if imports_facade:
            offenders.append(path.name)

    assert offenders == []


def test_production_modules_do_not_import_dynamo_execution_facade() -> None:
    package_root = Path(__file__).parents[3] / "benchmarks/kvccbench/kvccbench"
    offenders: list[str] = []
    for path in sorted(package_root.rglob("*.py")):
        if path.name == "dynamo_execution.py":
            continue
        tree = ast.parse(path.read_text())
        imports_facade = any(
            (
                isinstance(node, ast.ImportFrom)
                and node.module == "benchmarks.kvccbench.kvccbench.dynamo_execution"
            )
            or (
                isinstance(node, ast.Import)
                and any(
                    alias.name == "benchmarks.kvccbench.kvccbench.dynamo_execution"
                    for alias in node.names
                )
            )
            for node in ast.walk(tree)
        )
        if imports_facade:
            offenders.append(str(path.relative_to(package_root)))

    assert offenders == []


@pytest.mark.parametrize("worker_count", [2, 3, 4, 5])
def test_harness_config_scales_worker_resources(
    tmp_path: Path,
    worker_count: int,
) -> None:
    benchmark = resolve_config(
        cli={
            "vllm_dir": str(Path(__file__).parents[3]),
            "osl": 8,
            "num_workers": worker_count,
            "worker_gpus": ",".join(map(str, range(worker_count))),
        },
        environ={},
    )

    harness = DynamoHarnessConfig.from_benchmark(benchmark, tmp_path)

    assert harness.gpu_indices == tuple(range(worker_count))
    assert harness.control_ports == tuple(
        23280 + index for index in range(worker_count)
    )
    assert len(set(harness.all_ports)) == len(harness.all_ports)
    assert harness.max_model_len >= 17 * 16 + 8


def test_worker_environment_uses_dynamic_peer_observability(
    tmp_path: Path,
) -> None:
    benchmark = resolve_config(
        cli={
            "vllm_dir": str(Path(__file__).parents[3]),
            "osl": 8,
            "num_workers": 3,
            "worker_gpus": "0,1,2",
        },
        environ={},
    )
    harness = DynamoHarnessConfig.from_benchmark(benchmark, tmp_path)

    environment = make_worker_environment(
        harness,
        2,
        "ignored",
        environ={},
    )

    assert environment["KVCC_TEST_WORKER"] == "worker-2"
    assert environment["KVCC_TEST_REMOTE_WORKER"] == "dynamic"
    assert environment["KVCC_TEST_REMOTE_CONTROL_ENDPOINT"] == "dynamic"


def test_router_block_hashes_match_prompt_geometry() -> None:
    hashes = compute_router_block_hashes(list(range(272)), 16)

    assert len(hashes) == 17
    assert all(isinstance(block_hash, int) for block_hash in hashes)


def test_eviction_prompts_preserve_length_and_change_hash_chain() -> None:
    prompt = tuple(range(1000, 1272))

    first = eviction_prompt_token_ids(prompt, 0)
    second = eviction_prompt_token_ids(prompt, 1)

    assert len(first) == len(prompt)
    assert len(second) == len(prompt)
    assert first[1:] == prompt[1:]
    assert second[1:] == prompt[1:]
    assert len({prompt[0], first[0], second[0]}) == 3


@pytest.mark.parametrize(
    ("prompt_blocks", "expected"),
    [(4, 5), (8, 3), (12, 2), (16, 2)],
)
def test_eviction_variants_fill_gpu_cache(
    prompt_blocks: int,
    expected: int,
) -> None:
    assert (
        eviction_variant_count(
            num_gpu_blocks=19,
            prompt_blocks=prompt_blocks,
        )
        == expected
    )


def test_generate_forwards_sampling_seed() -> None:
    calls: list[dict] = []

    class Router:
        async def generate(self, **kwargs):
            calls.append(kwargs)

            async def stream():
                yield {"token_ids": [7]}

            return stream()

    context = SimpleNamespace(
        router=Router(),
        run=lambda coroutine, timeout_s: asyncio.run(coroutine),
    )
    config = SimpleNamespace(model="model", max_output_tokens=1)

    output, _, _, _ = generate(config, context, [1, 2], 3, seed=42)

    assert output == (7,)
    assert calls[0]["sampling_options"] == {
        "temperature": 0.0,
        "seed": 42,
    }
    assert calls[0]["extra_args"]["sampling_options"] == {
        "temperature": 0.0,
        "seed": 42,
    }


def test_router_probe_reports_hint_and_resolved_sampling_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from benchmarks.kvccbench.kvccbench.worker import entrypoint as worker_entrypoint

    emitted: list[tuple[str, dict]] = []
    params = SimpleNamespace(temperature=0.0, seed=42)
    handlers = SimpleNamespace(build_sampling_params=lambda *_args, **_kwargs: params)
    monkeypatch.setenv("KVCC_TEST_WORKER", "worker-0")
    monkeypatch.setattr(
        worker_entrypoint,
        "emit_router_message",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        worker_entrypoint,
        "emit",
        lambda operation, **fields: emitted.append((operation, fields)),
    )

    worker_entrypoint.install_router_decision_probe(handlers)
    plan = {
        "source_control_endpoint": "tcp://127.0.0.1:23280",
        "block_hashes": [11, 12],
    }
    result = handlers.build_sampling_params(
        {
            "extra_args": {"kvccbench_request_id": "request-7"},
            "kv_hint": {
                "actions": [
                    {
                        "action_type": "kv.fetch",
                        "payload": plan,
                    }
                ]
            },
        }
    )

    assert result is params
    assert emitted[-1] == (
        "resolved_sampling_params",
        {"temperature": 0.0, "seed": 42},
    )
    assert emitted[-2] == (
        "router_decision",
        {
            "benchmark_request_id": "request-7",
            "plan": plan,
            "no_plan_reason": None,
        },
    )


def test_wait_for_router_plan_uses_observed_router_hashes() -> None:
    requested_plan = {
        "source_control_endpoint": "tcp://127.0.0.1:23280",
        "block_hashes": [1, 2],
        "target_cached_prefix_blocks": 0,
    }
    observed_plan = {
        **requested_plan,
        "block_hashes": [11, 12],
    }

    class Process:
        @staticmethod
        def poll():
            return None

    worker = SimpleNamespace(
        process=Process(),
        label="worker-1",
        log_text=lambda: (
            f"{PROBE_PREFIX}"
            '{"benchmark_request_id":"request-7",'
            '"operation":"router_decision",'
            f'"plan":{__import__("json").dumps(observed_plan)}}}'
        ),
        tail=lambda: "",
    )

    assert (
        wait_for_router_plan(
            worker,
            benchmark_request_id="request-7",
            source_endpoint="tcp://127.0.0.1:23280",
            expected_blocks=2,
            timeout_s=0.1,
        )
        == observed_plan
    )


def test_dynamo_environment_refreshes_discovery_files(tmp_path: Path) -> None:
    environment = DynamoEnvironment(tmp_path / "discovery")
    environment.start()
    try:
        entry = environment.root / "v1" / "event_channels" / "worker"
        entry.parent.mkdir(parents=True)
        entry.write_text("registered")
        old_timestamp = time.time() - 60
        entry.touch()
        os.utime(entry, (old_timestamp, old_timestamp))

        environment._refresh_files_once()

        assert entry.stat().st_mtime > old_timestamp
    finally:
        environment.close()


def test_build_router_uses_current_kv_router_config_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeKvRouterConfig:
        def __init__(self, **kwargs) -> None:
            if "router_hints" in kwargs:
                raise TypeError("unexpected keyword argument 'router_hints'")
            captured["config_kwargs"] = kwargs

    class FakeKvRouter:
        def __init__(self, *, endpoint, block_size, kv_router_config) -> None:
            captured["endpoint"] = endpoint
            captured["block_size"] = block_size
            captured["kv_router_config"] = kv_router_config

    class FakeDistributedRuntime:
        def __init__(
            self,
            loop,
            discovery_router,
            request_plane,
            *,
            event_plane,
        ) -> None:
            captured["runtime_args"] = (
                discovery_router,
                request_plane,
                event_plane,
            )

        def endpoint(self, name):
            return f"endpoint:{name}"

        def shutdown(self):
            captured["shutdown"] = True

    fake_dynamo = ModuleType("dynamo")
    fake_llm = cast(Any, ModuleType("dynamo.llm"))
    fake_llm.KvRouter = FakeKvRouter
    fake_llm.KvRouterConfig = FakeKvRouterConfig
    fake_runtime = cast(Any, ModuleType("dynamo.runtime"))
    fake_runtime.DistributedRuntime = FakeDistributedRuntime
    monkeypatch.setitem(sys.modules, "dynamo", fake_dynamo)
    monkeypatch.setitem(sys.modules, "dynamo.llm", fake_llm)
    monkeypatch.setitem(sys.modules, "dynamo.runtime", fake_runtime)

    router = build_router(block_size=16)
    try:
        assert captured["endpoint"] == "endpoint:dynamo.backend.generate"
        assert captured["block_size"] == 16
        assert captured["config_kwargs"] == {
            "use_kv_events": True,
            "router_assume_kv_reuse": False,
        }
    finally:
        router.close()
    assert captured["shutdown"] is True


def test_parse_probe_records_accepts_engine_prefix_and_ignores_noise() -> None:
    text = (
        "noise\n"
        f'{PROBE_PREFIX}{{"operation": "deliver", "worker": "B"}}\n'
        f"(EngineCore pid=7) {PROBE_PREFIX}"
        '{"operation": "poll_completed", "worker": "B"}\n'
        f"{PROBE_PREFIX}not-json\n"
    )

    assert [record["operation"] for record in parse_probe_records(text)] == [
        "deliver",
        "poll_completed",
    ]


def test_parse_probe_records_accepts_concatenated_log_records() -> None:
    text = (
        f"(EngineCore pid=7) {PROBE_PREFIX}"
        '{"operation": "deliver", "worker": "B"}'
        "(EngineCore pid=7) KVCCBENCH_ZMQ_MESSAGE "
        '{"direction": "send"}\n'
    )

    assert parse_probe_records(text) == [
        {"operation": "deliver", "worker": "B"},
    ]


def test_validate_transfer_evidence_requires_native_plan_and_checksums() -> None:
    key_11 = _offload_key(11)
    key_12 = _offload_key(12)
    plan = {
        "source_control_endpoint": "tcp://127.0.0.1:23280",
        "block_hashes": [11, 12],
        "target_cached_prefix_blocks": 0,
    }
    source = [
        {"operation": "source_checksum", "key": key_11, "size": 4, "sha256": "one"},
        {"operation": "source_checksum", "key": key_12, "size": 4, "sha256": "two"},
    ]
    target = [
        {"operation": "router_decision", "plan": plan},
        {
            "operation": "prefetch",
            "keys": [],
            "src": "tcp://127.0.0.1:23280",
            "mode": "copy",
            "request_id": "request-1",
            "hints": {"block_hashes": [11, 12]},
        },
        {
            "operation": "deliver",
            "op_handle": "op-1",
            "request_id": "request-1",
            "blocks": [
                {"key": key_11, "size": 4},
                {"key": key_12, "size": 4},
            ],
        },
        {
            "operation": "poll_completed",
            "results": [
                {
                    "op_handle": "op-1",
                    "entries": {key_11: True, key_12: True},
                }
            ],
        },
        {
            "operation": "destination_checksum",
            "key": key_11,
            "size": 4,
            "sha256": "one",
        },
        {
            "operation": "destination_checksum",
            "key": key_12,
            "size": 4,
            "sha256": "two",
        },
    ]

    evidence = validate_transfer_evidence(
        source,
        target,
        source_worker_id=101,
        target_worker_id=202,
        source_endpoint="tcp://127.0.0.1:23280",
    )

    assert evidence.request_id == "request-1"
    assert evidence.planned_blocks == 2
    assert evidence.completed_blocks == 2
    assert evidence.transferred_bytes == 8
    assert evidence.checksums_match is True

    routerless_evidence = validate_transfer_evidence(
        source,
        target[1:],
        source_worker_id=101,
        target_worker_id=202,
        source_endpoint="tcp://127.0.0.1:23280",
        expected_plan=plan,
    )
    assert routerless_evidence.plan == plan


def test_validate_transfer_evidence_can_skip_checksums() -> None:
    key = _offload_key(11)
    plan = {
        "source_control_endpoint": "tcp://127.0.0.1:23280",
        "block_hashes": [11],
        "target_cached_prefix_blocks": 0,
    }
    target = [
        {
            "operation": "prefetch",
            "keys": [],
            "src": "tcp://127.0.0.1:23280",
            "mode": "copy",
            "request_id": "request-1",
            "hints": {"block_hashes": [11]},
        },
        {
            "operation": "deliver",
            "op_handle": "op-1",
            "request_id": "request-1",
            "blocks": [{"key": key, "size": 4}],
        },
        {
            "operation": "poll_completed",
            "results": [{"op_handle": "op-1", "entries": {key: True}}],
        },
    ]

    evidence = validate_transfer_evidence(
        [],
        target,
        source_worker_id=101,
        target_worker_id=202,
        source_endpoint="tcp://127.0.0.1:23280",
        expected_plan=plan,
        checksum="off",
    )

    assert evidence.checksums_match is None
    assert evidence.completed_blocks == 1


def test_validate_transfer_evidence_can_sample_checksums() -> None:
    key_11 = _offload_key(11)
    key_12 = _offload_key(12)
    plan = {
        "source_control_endpoint": "tcp://127.0.0.1:23280",
        "block_hashes": [11, 12],
        "target_cached_prefix_blocks": 0,
    }
    source = [
        {"operation": "source_checksum", "key": key_11, "size": 4, "sha256": "one"},
        {"operation": "source_checksum", "key": key_12, "size": 4, "sha256": "two"},
    ]
    target: list[dict[str, Any]] = [
        {
            "operation": "prefetch",
            "keys": [],
            "src": "tcp://127.0.0.1:23280",
            "mode": "copy",
            "request_id": "request-1",
            "hints": {"block_hashes": [11, 12]},
        },
        {
            "operation": "deliver",
            "op_handle": "op-1",
            "request_id": "request-1",
            "blocks": [
                {"key": key_11, "size": 4},
                {"key": key_12, "size": 4},
            ],
        },
        {
            "operation": "poll_completed",
            "results": [
                {
                    "op_handle": "op-1",
                    "entries": {key_11: True, key_12: True},
                }
            ],
        },
        {
            "operation": "destination_checksum",
            "key": key_11,
            "size": 4,
            "sha256": "one",
        },
        {
            "operation": "destination_checksum",
            "key": key_12,
            "size": 4,
            "sha256": "wrong-but-unsampled",
        },
    ]

    evidence = validate_transfer_evidence(
        source,
        target,
        source_worker_id=101,
        target_worker_id=202,
        source_endpoint="tcp://127.0.0.1:23280",
        expected_plan=plan,
        checksum="sample",
        checksum_sample_blocks=1,
    )

    assert evidence.checksums_match is True

    target[-2]["sha256"] = "wrong-sampled"
    with pytest.raises(HarnessFailure, match="checksum"):
        validate_transfer_evidence(
            source,
            target,
            source_worker_id=101,
            target_worker_id=202,
            source_endpoint="tcp://127.0.0.1:23280",
            expected_plan=plan,
            checksum="sample",
            checksum_sample_blocks=1,
        )


def test_validate_transfer_evidence_selects_matching_concurrent_plan() -> None:
    first_key = _offload_key(11)
    second_key = _offload_key(22)
    first_plan = {
        "source_control_endpoint": "tcp://127.0.0.1:23280",
        "block_hashes": [11],
        "target_cached_prefix_blocks": 0,
    }
    second_plan = {
        "source_control_endpoint": "tcp://127.0.0.1:23281",
        "block_hashes": [22],
        "target_cached_prefix_blocks": 0,
    }
    source = [
        {
            "operation": "source_checksum",
            "key": first_key,
            "size": 4,
            "sha256": "first",
        },
        {
            "operation": "source_checksum",
            "key": second_key,
            "size": 4,
            "sha256": "second",
        },
    ]
    target = [
        {
            "operation": "prefetch",
            "keys": [],
            "src": first_plan["source_control_endpoint"],
            "mode": "copy",
            "request_id": "first",
            "hints": {"block_hashes": [11]},
        },
        {
            "operation": "deliver",
            "op_handle": "first-op",
            "request_id": "first",
            "blocks": [{"key": first_key, "size": 4}],
        },
        {
            "operation": "poll_completed",
            "results": [{"op_handle": "first-op", "entries": {first_key: True}}],
        },
        {
            "operation": "destination_checksum",
            "key": first_key,
            "size": 4,
            "sha256": "first",
        },
        {
            "operation": "prefetch",
            "keys": [],
            "src": second_plan["source_control_endpoint"],
            "mode": "copy",
            "request_id": "second",
            "hints": {"block_hashes": [22]},
        },
        {
            "operation": "deliver",
            "op_handle": "second-op",
            "request_id": "second",
            "blocks": [{"key": second_key, "size": 4}],
        },
        {
            "operation": "poll_completed",
            "results": [{"op_handle": "second-op", "entries": {second_key: True}}],
        },
        {
            "operation": "destination_checksum",
            "key": second_key,
            "size": 4,
            "sha256": "second",
        },
    ]

    evidence = validate_transfer_evidence(
        source,
        target,
        source_worker_id=0,
        target_worker_id=1,
        source_endpoint=str(first_plan["source_control_endpoint"]),
        expected_plan=first_plan,
    )

    assert evidence.request_id == "first"
    assert evidence.plan == first_plan


@pytest.mark.parametrize(
    "mutation, expected",
    [
        (
            lambda rows: rows.__setitem__(
                0, {"operation": "router_decision", "plan": None}
            ),
            "native router plan",
        ),
        (lambda rows: rows[-1].__setitem__("sha256", "wrong"), "checksum"),
        (
            lambda rows: rows[3]["results"][0]["entries"].__setitem__(
                next(iter(rows[3]["results"][0]["entries"])), False
            ),
            "completion",
        ),
        (
            lambda rows: (
                rows[0]["plan"].__setitem__("block_hashes", [2]),
                rows[1]["hints"].__setitem__("block_hashes", [2]),
            ),
            "delivered block keys",
        ),
    ],
)
def test_validate_transfer_evidence_fails_closed(
    mutation,
    expected: str,
) -> None:
    key = _offload_key(1)
    source = [{"operation": "source_checksum", "key": key, "size": 4, "sha256": "same"}]
    target = [
        {
            "operation": "router_decision",
            "plan": {
                "source_control_endpoint": "tcp://127.0.0.1:1",
                "block_hashes": [1],
                "target_cached_prefix_blocks": 0,
            },
        },
        {
            "operation": "prefetch",
            "keys": [],
            "src": "tcp://127.0.0.1:1",
            "mode": "copy",
            "request_id": "r",
            "hints": {"block_hashes": [1]},
        },
        {
            "operation": "deliver",
            "op_handle": "op",
            "request_id": "r",
            "blocks": [{"key": key, "size": 4}],
        },
        {
            "operation": "poll_completed",
            "results": [{"op_handle": "op", "entries": {key: True}}],
        },
        {"operation": "destination_checksum", "key": key, "size": 4, "sha256": "same"},
    ]
    mutation(target)

    with pytest.raises(HarnessFailure, match=expected):
        validate_transfer_evidence(
            source,
            target,
            source_worker_id=1,
            target_worker_id=2,
            source_endpoint="tcp://127.0.0.1:1",
        )


def test_close_all_attempts_every_resource_and_reports_context() -> None:
    calls: list[str] = []

    class Resource:
        def __init__(self, name: str, fail: bool = False) -> None:
            self.name = name
            self.fail = fail

        def close(self) -> None:
            calls.append(self.name)
            if self.fail:
                raise RuntimeError(f"{self.name} failed")

    resources = [Resource("router"), Resource("worker-a", True), Resource("worker-b")]

    with pytest.raises(HarnessFailure, match="worker-a failed"):
        close_all(resources)

    assert calls == ["worker-b", "worker-a", "router"]


def test_runtime_checkout_must_exist(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="KVCR bench checkout"):
        validate_runtime_checkout(tmp_path / "missing")


@pytest.mark.parametrize("num_gpu_blocks", [19, 20])
def test_harness_uses_configured_model_and_g1_limits(
    tmp_path: Path,
    num_gpu_blocks: int,
) -> None:
    checkout = tmp_path / "runtime"
    (checkout / "benchmarks" / "kvccbench" / "kvccbench").mkdir(parents=True)
    config = resolve_config(
        cli={"vllm_dir": str(checkout), "isl": 272, "osl": 8},
        environ={},
    )
    config = replace(
        config,
        model=replace(config.model, max_model_len=288),
        cache=replace(config.cache, num_gpu_blocks_override=num_gpu_blocks),
    )

    harness = DynamoHarnessConfig.from_benchmark(config, tmp_path / "logs")
    command = make_worker_command(harness, 0)
    environment = make_worker_environment(harness, 0, "A", environ={})

    assert harness.vllm_dir == checkout.resolve()
    assert harness.control_ports == (23280, 23281)
    assert harness.num_gpu_blocks == num_gpu_blocks
    assert harness.max_model_len == 288
    assert command[0] == sys.executable
    assert command[1].endswith("worker_entrypoint.py")
    assert Path(command[1]).is_file()
    assert command[command.index("--model") + 1] == config.model.name
    assert command[command.index("--max-model-len") + 1] == "288"
    assert command[command.index("--num-gpu-blocks-override") + 1] == str(
        num_gpu_blocks
    )
    transfer = json.loads(command[command.index("--kv-transfer-config") + 1])
    tier = transfer["kv_connector_extra_config"]["secondary_tiers"][0]
    assert tier["type"] == "kvcr"
    assert tier["control_ports"] == [harness.control_ports[0]]
    assert "control_port" not in tier
    assert tier["opportunistic_query"] is False
    assert tier["operation_timeout_ms"] == 30000
    assert "early_remote_pin" not in tier
    assert environment["CUDA_VISIBLE_DEVICES"] == "0"
    assert environment["KVCCBENCH_CHECKSUM"] == "off"
    assert environment["KVCCBENCH_CHECKSUM_SAMPLE_BLOCKS"] == "1"
    assert environment["KVCCBENCH_PHASE_TIMESTAMPS"] == "1"
    assert environment["FLASHINFER_WORKSPACE_BASE"] == str(
        harness.logs_dir / "cache" / "worker-0"
    )
    assert "XDG_CACHE_HOME" not in environment
    assert str(checkout.resolve()) in environment["PYTHONPATH"]
    assert environment["DYN_SYSTEM_PORT"] != environment["DYN_FORWARDPASS_METRIC_PORT"]


def test_start_worker_uses_shared_log_capture(tmp_path: Path, monkeypatch) -> None:
    from benchmarks.kvccbench.kvccbench.routers.dynamo import runtime

    config = _config(tmp_path)
    process = SimpleNamespace(pid=123)
    calls: list[tuple[list[str], dict]] = []

    class FakeCapture:
        def read_text(self) -> str:
            return "captured output"

    capture = FakeCapture()

    def fake_start_logged_process(command, **kwargs):
        calls.append((command, kwargs))
        return process, capture

    monkeypatch.setattr(
        runtime,
        "start_logged_process",
        fake_start_logged_process,
    )

    worker = start_worker(config, 0, "A", verbose=True)

    assert calls == [
        (
            make_worker_command(config, 0),
            {
                "cwd": config.vllm_dir,
                "env": make_worker_environment(config, 0, "A"),
                "log_path": config.logs_dir / "worker-0.log",
                "worker_index": 0,
                "verbose": True,
            },
        )
    ]
    assert worker.process is process
    assert worker.logs is capture
    assert worker.label == "worker-0"
    assert worker.log_text() == "captured output"


def test_worker_close_stops_process_before_logs_and_preserves_failures(
    monkeypatch,
) -> None:
    from benchmarks.kvccbench.kvccbench.routers.dynamo import runtime

    events: list[str] = []

    class FakeProcess:
        pid = 123

        def __init__(self, *, fail: bool = False) -> None:
            self.fail = fail

        def poll(self):
            return None

        def wait(self, timeout):
            events.append("process wait")
            if self.fail:
                raise RuntimeError("process cleanup failed")

    class FakeCapture:
        def __init__(self, *, fail: bool = False) -> None:
            self.fail = fail

        def close(self):
            events.append("logs close")
            if self.fail:
                raise RuntimeError("log cleanup failed")

    monkeypatch.setattr(
        runtime.os,
        "killpg",
        lambda *_args: events.append("process signal"),
    )
    monkeypatch.setattr(runtime, "_process_group_exists", lambda _pid: False)
    worker = WorkerProcess(
        process=FakeProcess(),
        logs=FakeCapture(),
        label="A",
    )

    worker.close()

    assert events == ["process signal", "process wait", "logs close"]
    events.clear()

    worker = WorkerProcess(
        process=FakeProcess(fail=True),
        logs=FakeCapture(fail=True),
        label="A",
    )

    with pytest.raises(RuntimeError) as combined_info:
        worker.close()

    assert events == ["process signal", "process wait", "logs close"]
    process_error = combined_info.value.__cause__
    assert isinstance(process_error, RuntimeError)
    assert str(process_error) == "process cleanup failed"
    assert isinstance(process_error.__cause__, RuntimeError)
    assert str(process_error.__cause__) == "log cleanup failed"
    events.clear()

    worker = WorkerProcess(
        process=FakeProcess(fail=True),
        logs=FakeCapture(fail=True),
        label="A",
    )

    with pytest.raises(HarnessFailure) as exc_info:
        close_all([worker])

    assert events == ["process signal", "process wait", "logs close"]
    assert "process cleanup failed" in str(exc_info.value)
    assert "log cleanup failed" in str(exc_info.value)


def test_worker_entrypoint_does_not_import_full_harness() -> None:
    tree = ast.parse(CANONICAL_WORKER_ENTRYPOINT.read_text())
    imported_modules = {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    }

    assert "dynamo_harness" not in imported_modules


def test_worker_entrypoint_preserves_reference_fork_bridge_names() -> None:
    assert WORKER_ENTRYPOINT.name == "worker_entrypoint.py"
    assert WORKER_ENTRYPOINT.is_file()
    assert CANONICAL_WORKER_ENTRYPOINT.is_file()
    tree = ast.parse(CANONICAL_WORKER_ENTRYPOINT.read_text())
    function_names = {
        node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
    }
    imported_modules = {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    }

    assert "metadata_bridged_init" in function_names
    assert "fork_bridged_factory" in function_names
    assert "benchmarks.kvccbench.kvccbench.worker.helpers" in imported_modules
    assert WORKER_ENTRYPOINT.with_name("sitecustomize.py").is_file()


def test_worker_entrypoint_imports_current_kvcr_contracts() -> None:
    tree = ast.parse(CANONICAL_WORKER_ENTRYPOINT.read_text())
    imported_modules = {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    }

    assert "kvcr.config" in imported_modules
    assert "kvcr.types" in imported_modules
    assert "kvcr.runtime.control_channels" in imported_modules
    assert "vllm.v1.kv_offload.tiering.kvcc" not in imported_modules
    assert "vllm.v1.kv_offload.tiering.pinning" not in imported_modules


def test_observable_kvcr_forwards_current_callbacks_and_observes_immediate_pin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(WORKER_ENTRYPOINT.parent))
    worker_entrypoint = importlib.import_module("worker_entrypoint")
    monkeypatch.setenv("KVCCBENCH_CHECKSUM", "full")
    captured: dict[str, object] = {}

    def capture_base_init(
        self, config, bindings, backend_configs, guard_config=None
    ) -> None:
        captured["config"] = config
        captured["bindings"] = bindings
        captured["backend_configs"] = backend_configs
        captured["guard_config"] = guard_config

    monkeypatch.setattr(worker_entrypoint.KVCR, "__init__", capture_base_init)
    emitted: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(
        worker_entrypoint,
        "emit",
        lambda operation, **fields: emitted.append((operation, fields)),
    )
    monkeypatch.setattr(
        worker_entrypoint,
        "descriptor_checksum",
        lambda descriptor: "source-digest",
    )
    monkeypatch.setattr(
        worker_entrypoint,
        "descriptors_size",
        lambda descriptors: sum(descriptor.size for descriptor in descriptors),
    )
    key = worker_entrypoint.BlockKey(b"source-key")
    primary_descriptor = SimpleNamespace(size=4096)
    scale_descriptor = SimpleNamespace(size=2048)
    descriptors = [primary_descriptor, scale_descriptor]

    def unpin(pin_handle):
        return pin_handle == "pin-1"

    def cancel_pending(pending):
        return None

    def stats_factory():
        return None

    pin_request_id = worker_entrypoint.PinRequestId(1)
    bindings = worker_entrypoint.KVCRBindings(
        request_pin=lambda keys: pin_request_id,
        poll_pin_results=lambda: [(pin_request_id, ("pin-1", {key: descriptors}))],
        release_pin=unpin,
        cancel_pin_request=cancel_pending,
        stats_factory=stats_factory,
    )
    config = worker_entrypoint.KVCRConfig(
        pool_layouts=[("primary", 4096), ("scale", 2048)],
        nixl_agent_name="worker-a",
    )
    backend_configs = worker_entrypoint.KVCRBackendConfigs()

    worker_entrypoint.ObservableKVCR(
        config,
        bindings,
        backend_configs,
    )

    observed_bindings = cast(Any, captured["bindings"])
    assert captured["config"] is config
    assert captured["backend_configs"] is backend_configs
    assert captured["guard_config"] is None
    assert observed_bindings is not bindings
    assert observed_bindings.request_pin is bindings.request_pin
    assert observed_bindings.release_pin is unpin
    assert observed_bindings.cancel_pin_request is cancel_pending
    assert observed_bindings.stats_factory is stats_factory

    assert observed_bindings.poll_pin_results() == [
        (pin_request_id, ("pin-1", {key: descriptors}))
    ]
    assert emitted[-1] == (
        "source_checksum",
        {
            "key": key.hex(),
            "size": 6144,
            "sha256": "source-digest",
        },
    )


def test_observable_kvcr_observes_deferred_pin_before_forwarding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(WORKER_ENTRYPOINT.parent))
    worker_entrypoint = importlib.import_module("worker_entrypoint")
    monkeypatch.setenv("KVCCBENCH_CHECKSUM", "full")
    monkeypatch.setattr(
        worker_entrypoint.KVCR,
        "__init__",
        lambda *args, **kwargs: None,
    )
    emitted: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(
        worker_entrypoint,
        "emit",
        lambda operation, **fields: emitted.append((operation, fields)),
    )
    monkeypatch.setattr(
        worker_entrypoint,
        "descriptor_checksum",
        lambda descriptor: "deferred-digest",
    )
    monkeypatch.setattr(
        worker_entrypoint,
        "descriptors_size",
        lambda descriptors: sum(descriptor.size for descriptor in descriptors),
    )
    pin_request_id = worker_entrypoint.PinRequestId(7)
    key = worker_entrypoint.BlockKey(b"deferred-key")
    missing_key = worker_entrypoint.BlockKey(b"missing-key")
    descriptor = SimpleNamespace(size=2048)
    result = "pin-7", {key: [descriptor], missing_key: None}
    bindings = worker_entrypoint.KVCRBindings(
        request_pin=lambda keys: pin_request_id,
        poll_pin_results=lambda: [(pin_request_id, result)],
        release_pin=lambda pin_handle: True,
    )
    captured: dict[str, object] = {}

    def capture_base_init(
        self, config, bindings, backend_configs, guard_config=None
    ) -> None:
        captured["bindings"] = bindings

    monkeypatch.setattr(worker_entrypoint.KVCR, "__init__", capture_base_init)
    worker_entrypoint.ObservableKVCR(
        worker_entrypoint.KVCRConfig(
            pool_layouts=[("", 2048)], nixl_agent_name="worker-a"
        ),
        bindings,
        worker_entrypoint.KVCRBackendConfigs(),
    )

    observed_bindings = cast(Any, captured["bindings"])
    assert observed_bindings.poll_pin_results() == [(pin_request_id, result)]

    assert emitted[-1] == (
        "source_checksum",
        {
            "key": key.hex(),
            "size": 2048,
            "sha256": "deferred-digest",
        },
    )


def test_memory_refs_resolve_against_framework_regions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(WORKER_ENTRYPOINT.parent))
    worker_entrypoint = importlib.import_module("worker_entrypoint")
    buffer = ctypes.create_string_buffer(b"abcdefgh")
    base = ctypes.addressof(buffer)
    monkeypatch.setattr(
        worker_entrypoint,
        "_FRAMEWORK_REGIONS",
        [worker_entrypoint.RegionDescriptor(addr=base, size=4, count=2)],
    )
    ref = worker_entrypoint.MemoryRef(end_point_name="worker-a", element_index=1)

    assert worker_entrypoint.resolve_memory_ref(ref) == (base + 4, 4)
    assert worker_entrypoint.descriptors_size([ref]) == 4
    assert (
        worker_entrypoint.descriptor_checksum([ref])
        == hashlib.sha256(b"efgh").hexdigest()
    )
    with pytest.raises(RuntimeError, match="cannot resolve"):
        worker_entrypoint.resolve_memory_ref(
            worker_entrypoint.MemoryRef(end_point_name="worker-a", element_index=2)
        )


def test_observable_kvcr_skips_source_and_destination_checksums_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(WORKER_ENTRYPOINT.parent))
    worker_entrypoint = importlib.import_module("worker_entrypoint")
    monkeypatch.setenv("KVCCBENCH_CHECKSUM", "off")
    monkeypatch.setattr(
        worker_entrypoint.KVCR,
        "__init__",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        worker_entrypoint.KVCR,
        "poll_completed",
        lambda self: [("op-1", {worker_entrypoint.BlockKey(b"key-a"): True})],
    )
    emitted: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(
        worker_entrypoint,
        "emit",
        lambda operation, **fields: emitted.append((operation, fields)),
    )
    monkeypatch.setattr(
        worker_entrypoint,
        "descriptor_checksum",
        lambda descriptor: "digest",
    )
    monkeypatch.setattr(
        worker_entrypoint,
        "descriptors_size",
        lambda descriptors: sum(descriptor.size for descriptor in descriptors),
    )
    key = worker_entrypoint.BlockKey(b"key-a")
    descriptor = SimpleNamespace(size=4096)
    pin_request_id = worker_entrypoint.PinRequestId(1)
    bindings = worker_entrypoint.KVCRBindings(
        request_pin=lambda keys: pin_request_id,
        poll_pin_results=lambda: [(pin_request_id, ("pin-1", {key: [descriptor]}))],
        release_pin=lambda pin_handle: True,
    )
    observed = worker_entrypoint.ObservableKVCR(
        worker_entrypoint.KVCRConfig(
            pool_layouts=[("", 4096)], nixl_agent_name="worker-a"
        ),
        bindings,
        worker_entrypoint.KVCRBackendConfigs(),
    )

    observed._checksum_pinning.poll_pin_results()
    observed._destination_descriptors = {"op-1": {key: [descriptor]}}
    assert list(observed.poll_completed()) == [("op-1", {key: True})]

    assert "source_checksum" not in {operation for operation, _ in emitted}
    assert "destination_checksum" not in {operation for operation, _ in emitted}
    assert "poll_completed" in {operation for operation, _ in emitted}


def test_observable_kvcr_samples_checksums_by_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(WORKER_ENTRYPOINT.parent))
    worker_entrypoint = importlib.import_module("worker_entrypoint")
    monkeypatch.setenv("KVCCBENCH_CHECKSUM", "sample")
    monkeypatch.setenv("KVCCBENCH_CHECKSUM_SAMPLE_BLOCKS", "1")
    monkeypatch.setattr(
        worker_entrypoint.KVCR,
        "__init__",
        lambda *args, **kwargs: None,
    )
    emitted: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(
        worker_entrypoint,
        "emit",
        lambda operation, **fields: emitted.append((operation, fields)),
    )
    monkeypatch.setattr(
        worker_entrypoint,
        "descriptor_checksum",
        lambda descriptors: descriptors[0].digest,
    )
    monkeypatch.setattr(
        worker_entrypoint,
        "descriptors_size",
        lambda descriptors: sum(descriptor.size for descriptor in descriptors),
    )
    low_key = worker_entrypoint.BlockKey(b"key-a")
    high_key = worker_entrypoint.BlockKey(b"key-b")
    low_descriptor = SimpleNamespace(size=1024, digest="low")
    high_descriptor = SimpleNamespace(size=1024, digest="high")
    pin_request_id = worker_entrypoint.PinRequestId(2)
    bindings = worker_entrypoint.KVCRBindings(
        request_pin=lambda keys: pin_request_id,
        poll_pin_results=lambda: [
            (
                pin_request_id,
                ("pin-2", {high_key: [high_descriptor], low_key: [low_descriptor]}),
            )
        ],
        release_pin=lambda pin_handle: True,
    )

    observed = worker_entrypoint.ObservableKVCR(
        worker_entrypoint.KVCRConfig(
            pool_layouts=[("", 1024)], nixl_agent_name="worker-a"
        ),
        bindings,
        worker_entrypoint.KVCRBackendConfigs(),
    )
    observed._checksum_pinning.poll_pin_results()

    checksum_events = [
        fields for operation, fields in emitted if operation == "source_checksum"
    ]
    assert checksum_events == [{"key": low_key.hex(), "size": 1024, "sha256": "low"}]

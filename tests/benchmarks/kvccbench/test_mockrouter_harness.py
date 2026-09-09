# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import ast
import json
import socketserver
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.kvccbench.kvccbench.config import resolve_config
from benchmarks.kvccbench.kvccbench.routers.common.errors import (
    HarnessFailure,
    close_all,
)
from benchmarks.kvccbench.kvccbench.routers.common.evidence import TransferEvidence
from benchmarks.kvccbench.kvccbench.routers.mockrouter import (
    dependencies as mockrouter_dependencies,
)
from benchmarks.kvccbench.kvccbench.routers.mockrouter import (
    execution_router as mockrouter_router,
)
from benchmarks.kvccbench.kvccbench.routers.mockrouter import (
    worker as mockrouter_worker,
)
from benchmarks.kvccbench.kvccbench.routers.mockrouter.execution_router import (
    BENCHMARK_MODULE_DIR,
    AgentClient,
    MockRouterExecutionRouter,
    MockRouterHarnessConfig,
    MockRouterHarnessFailure,
    make_router_hint,
    make_worker_command,
    make_worker_environment,
    wait_for_host_only_prompt,
)
from benchmarks.kvccbench.kvccbench.run.execution import PreparedRequest
from benchmarks.kvccbench.kvccbench.run.scenario import (
    build_scenario_requests,
    validate_scenario_config,
)
from benchmarks.kvccbench.kvccbench.run.workload import NormalizedRequest
from benchmarks.kvccbench.kvccbench.transfer.failures import (
    TransferExecutionFailure,
)


def test_mockrouter_router_module_owns_native_router_implementation() -> None:
    from benchmarks.kvccbench.kvccbench.routers.mockrouter import (
        MockRouterExecutionRouter as ExportedRouter,
    )
    from benchmarks.kvccbench.kvccbench.routers.mockrouter.execution_router import (
        MockRouterExecutionRouter as NativeRouter,
    )

    assert NativeRouter.__name__ == "MockRouterExecutionRouter"
    assert NativeRouter.__module__.endswith(".routers.mockrouter.execution_router")
    assert ExportedRouter is NativeRouter


def test_mockrouter_harness_tests_use_native_filename() -> None:
    assert Path(__file__).name == "test_mockrouter_harness.py"


def test_obsolete_routerless_facades_are_removed() -> None:
    package_dir = Path(__file__).parents[3] / "benchmarks/kvccbench/kvccbench"

    assert not (package_dir / "routerless_agent.py").exists()
    assert not (package_dir / "routerless_events.py").exists()
    assert not (package_dir / "routerless_harness.py").exists()


def test_mockrouter_router_does_not_import_dynamo_utilities() -> None:
    mockrouter_dir = (
        Path(__file__).parents[3] / "benchmarks/kvccbench/kvccbench/routers/mockrouter"
    )
    forbidden_prefix = "benchmarks.kvccbench.kvccbench.routers.dynamo"
    offenders: list[tuple[str, str]] = []
    for path in sorted(mockrouter_dir.glob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith(forbidden_prefix):
                    offenders.append((path.name, node.module))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(forbidden_prefix):
                        offenders.append((path.name, alias.name))

    assert offenders == []


def test_mockrouter_runtime_module_owns_worker_helpers() -> None:
    from benchmarks.kvccbench.kvccbench.routers.mockrouter import runtime

    assert runtime.RouterlessHarnessConfig is runtime.MockRouterHarnessConfig
    assert runtime.RouterlessHarnessFailure is runtime.MockRouterHarnessFailure
    assert runtime.RouterlessWorker is runtime.MockRouterWorker
    assert runtime.start_routerless_worker is runtime.start_mockrouter_worker
    assert runtime.RouterlessHarnessConfig.__module__.endswith(
        ".routers.mockrouter.config"
    )


def test_mockrouter_config_module_owns_harness_config() -> None:
    from benchmarks.kvccbench.kvccbench.routers.mockrouter import config, runtime

    assert config.MockRouterHarnessConfig.__module__.endswith(
        ".routers.mockrouter.config"
    )
    assert runtime.MockRouterHarnessConfig is config.MockRouterHarnessConfig
    assert runtime.BENCHMARK_MODULE_DIR == config.BENCHMARK_MODULE_DIR


def test_mockrouter_worker_module_owns_worker_lifecycle_helpers() -> None:
    from benchmarks.kvccbench.kvccbench.routers.mockrouter import runtime, worker

    assert worker.MockRouterWorker.__module__.endswith(".routers.mockrouter.worker")
    assert worker.make_worker_command.__module__.endswith(".routers.mockrouter.worker")
    assert worker.make_worker_environment.__module__.endswith(
        ".routers.mockrouter.worker"
    )
    assert worker.start_mockrouter_worker.__module__.endswith(
        ".routers.mockrouter.worker"
    )
    assert worker.wait_for_agent.__module__.endswith(".routers.mockrouter.worker")
    assert runtime.MockRouterWorker is worker.MockRouterWorker
    assert runtime.make_worker_command is worker.make_worker_command
    assert runtime.make_worker_environment is worker.make_worker_environment
    assert runtime.start_mockrouter_worker is worker.start_mockrouter_worker
    assert runtime.wait_for_agent is worker.wait_for_agent


def test_mockrouter_residency_module_owns_host_only_polling() -> None:
    from benchmarks.kvccbench.kvccbench.routers.mockrouter import residency, runtime

    assert residency.select_host_only_candidate.__module__.endswith(
        ".routers.mockrouter.residency"
    )
    assert residency.wait_for_host_only_prompt.__module__.endswith(
        ".routers.mockrouter.residency"
    )
    assert residency.drain_kv_events.__module__.endswith(
        ".routers.mockrouter.residency"
    )
    assert runtime.select_host_only_candidate is residency.select_host_only_candidate
    assert runtime.wait_for_host_only_prompt is residency.wait_for_host_only_prompt
    assert runtime.drain_kv_events is residency.drain_kv_events
    assert runtime._drain_kv_events is residency.drain_kv_events


def test_mockrouter_plan_module_owns_router_hint_builder() -> None:
    from benchmarks.kvccbench.kvccbench.routers.mockrouter import plan, runtime

    assert plan.make_router_hint.__module__.endswith(".routers.mockrouter.plan")
    assert runtime.make_router_hint is plan.make_router_hint


def test_mockrouter_response_module_owns_generation_response_validation() -> None:
    from benchmarks.kvccbench.kvccbench.routers.mockrouter import response, runtime

    assert response.validate_generation_response.__module__.endswith(
        ".routers.mockrouter.response"
    )
    assert runtime.validate_generation_response is response.validate_generation_response
    assert (
        runtime._validate_generation_response is response.validate_generation_response
    )


def test_mockrouter_generation_module_owns_agent_generate_rpc() -> None:
    from benchmarks.kvccbench.kvccbench.routers.mockrouter import generation

    calls: list[tuple[str, str, dict[str, object]]] = []
    response = {
        "input": {"text": "prompt", "token_ids": [1, 2]},
        "output": {"text": "answer", "token_ids": [3]},
        "token_timestamps_ns": [10],
        "generation_start_ns": 5,
    }

    class Client:
        def request(self, operation: str, request_id: str, **fields: object):
            calls.append((operation, request_id, fields))
            return response

    class Worker:
        client = Client()

    config = SimpleNamespace(max_output_tokens=7)
    validated: list[dict[str, object]] = []
    kv_transfer_params = {
        "kv_hint": make_router_hint("request-0", "tcp://127.0.0.1:23280", (99,))
    }

    assert generation.generate.__module__.endswith(".routers.mockrouter.generation")
    assert (
        generation.generate(
            Worker(),
            config,
            lambda value: validated.append(value),
            request_id="request-0",
            input_text="prompt",
            token_ids=[1, 2],
            seed=11,
            kv_transfer_params=kv_transfer_params,
        )
        is response
    )
    assert calls == [
        (
            "generate",
            "request-0",
            {
                "input_text": "prompt",
                "token_ids": [1, 2],
                "max_tokens": 7,
                "temperature": 0.0,
                "ignore_eos": True,
                "seed": 11,
                "kv_transfer_params": kv_transfer_params,
            },
        )
    ]
    assert validated == [response]


def test_mockrouter_preparation_module_owns_prepare_workflow() -> None:
    from benchmarks.kvccbench.kvccbench.routers.mockrouter import (
        execution_router,
        preparation,
    )

    assert preparation.MockRouterPreparationContext.__module__.endswith(
        ".routers.mockrouter.preparation"
    )
    assert preparation.prepare_request.__module__.endswith(
        ".routers.mockrouter.preparation"
    )
    assert preparation.validate_prepared_batch.__module__.endswith(
        ".routers.mockrouter.preparation"
    )
    assert (
        execution_router.MockRouterPreparationContext
        is preparation.MockRouterPreparationContext
    )
    assert execution_router.prepare_request is preparation.prepare_request
    assert (
        execution_router.validate_prepared_batch is preparation.validate_prepared_batch
    )


def test_mockrouter_prepared_execution_module_owns_prepared_path() -> None:
    from benchmarks.kvccbench.kvccbench.routers.mockrouter import (
        execution_router,
        prepared_execution,
    )

    assert prepared_execution.MockRouterPreparedExecutionContext.__module__.endswith(
        ".routers.mockrouter.prepared_execution"
    )
    assert prepared_execution.execute_prepared_request.__module__.endswith(
        ".routers.mockrouter.prepared_execution"
    )
    assert (
        execution_router.MockRouterPreparedExecutionContext
        is prepared_execution.MockRouterPreparedExecutionContext
    )
    assert (
        execution_router.execute_prepared_request
        is prepared_execution.execute_prepared_request
    )


def test_mockrouter_legacy_execution_module_owns_legacy_path() -> None:
    from benchmarks.kvccbench.kvccbench.routers.mockrouter import (
        execution_router,
        legacy_execution,
    )

    assert legacy_execution.MockRouterLegacyExecutionContext.__module__.endswith(
        ".routers.mockrouter.legacy_execution"
    )
    assert legacy_execution.execute_legacy_request.__module__.endswith(
        ".routers.mockrouter.legacy_execution"
    )
    assert (
        execution_router.MockRouterLegacyExecutionContext
        is legacy_execution.MockRouterLegacyExecutionContext
    )
    assert (
        execution_router.execute_legacy_request
        is legacy_execution.execute_legacy_request
    )


def test_mockrouter_client_module_owns_agent_rpc_contract() -> None:
    from benchmarks.kvccbench.kvccbench.routers.mockrouter import (
        client,
        errors,
        runtime,
    )

    assert client.AgentClient.__module__.endswith(".routers.mockrouter.client")
    assert errors.MockRouterHarnessFailure.__module__.endswith(
        ".routers.mockrouter.errors"
    )
    assert runtime.AgentClient is client.AgentClient
    assert runtime.MockRouterHarnessFailure is errors.MockRouterHarnessFailure


def test_mockrouter_native_router_imports_native_runtime_names() -> None:
    router_path = (
        Path(__file__).parents[3]
        / "benchmarks/kvccbench/kvccbench/routers/mockrouter/execution_router.py"
    )
    tree = ast.parse(router_path.read_text())
    legacy_names: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.module != "benchmarks.kvccbench.kvccbench.routers.mockrouter.runtime":
            continue
        for alias in node.names:
            if alias.name.startswith("Routerless") or alias.name.startswith(
                "start_routerless"
            ):
                legacy_names.append(alias.name)

    assert legacy_names == []


def test_mockrouter_native_router_does_not_import_runtime_aggregate() -> None:
    router_path = (
        Path(__file__).parents[3]
        / "benchmarks/kvccbench/kvccbench/routers/mockrouter/execution_router.py"
    )
    tree = ast.parse(router_path.read_text())
    runtime_imports = [
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module == "benchmarks.kvccbench.kvccbench.routers.mockrouter.runtime"
    ]

    assert runtime_imports == []


def test_mockrouter_dependencies_module_owns_router_dependency_bundle() -> None:
    from benchmarks.kvccbench.kvccbench.routers.mockrouter import (
        dependencies,
        execution_router,
    )

    assert dependencies.MockRouterDependencies.__module__.endswith(
        ".routers.mockrouter.dependencies"
    )
    assert dependencies.default_mockrouter_dependencies.__module__.endswith(
        ".routers.mockrouter.dependencies"
    )
    assert (
        execution_router.MockRouterDependencies is dependencies.MockRouterDependencies
    )
    assert (
        execution_router.default_mockrouter_dependencies
        is dependencies.default_mockrouter_dependencies
    )


def test_mockrouter_harness_tests_use_native_top_level_imports() -> None:
    tree = ast.parse(Path(__file__).read_text())
    legacy_imports: list[str] = []
    native_imports: list[str] = []
    for node in tree.body:
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.module == "benchmarks.kvccbench.kvccbench.routerless_harness":
            legacy_imports.append(node.module)
        if node.module == "benchmarks.kvccbench.kvccbench":
            legacy_imports.extend(
                f"{node.module}.{alias.name}"
                for alias in node.names
                if alias.name == "routerless_harness"
            )
        if (
            node.module
            == "benchmarks.kvccbench.kvccbench.routers.mockrouter.execution_router"
        ):
            native_imports.append(node.module)

    assert legacy_imports == []
    assert native_imports


def _config(tmp_path: Path) -> MockRouterHarnessConfig:
    benchmark = resolve_config(
        cli={
            "vllm_dir": str(Path(__file__).parents[3]),
            "osl": 8,
        },
        environ={},
    )
    return MockRouterHarnessConfig.from_benchmark(benchmark, tmp_path)


def _validated_scenario_config(config):
    return validate_scenario_config(
        replace(
            config,
            cache=replace(config.cache, num_gpu_blocks_override=513),
            workload=replace(
                config.workload,
                isl=272,
                shared_prefix_ratio=0.0,
                concurrency=min(config.workload.concurrency, len(config.workers)),
                preparation_batch_size=len(config.workers),
            ),
        )
    )


@pytest.mark.parametrize("worker_count", [2, 3, 4, 5])
def test_mockrouter_config_scales_worker_resources(
    tmp_path: Path,
    worker_count: int,
) -> None:
    benchmark = resolve_config(
        cli={
            "vllm_dir": str(Path(__file__).parents[3]),
            "isl": 272,
            "osl": 8,
            "num_workers": worker_count,
            "worker_gpus": ",".join(map(str, range(worker_count))),
        },
        environ={},
    )
    benchmark = validate_scenario_config(
        replace(
            benchmark,
            model=replace(benchmark.model, max_model_len=288),
            cache=replace(benchmark.cache, num_gpu_blocks_override=19),
            workload=replace(
                benchmark.workload,
                concurrency=2,
                preparation_batch_size=2,
                shared_prefix_ratio=0.0,
            ),
        )
    )

    harness = MockRouterHarnessConfig.from_benchmark(benchmark, tmp_path)

    assert harness.gpu_indices == tuple(range(worker_count))
    assert harness.control_ports == tuple(
        23280 + index for index in range(worker_count)
    )
    assert len(set(harness.all_ports)) == len(harness.all_ports)
    assert harness.num_gpu_blocks == 19
    assert harness.max_model_len == 288


@pytest.mark.parametrize("num_gpu_blocks", [19, 20])
def test_mockrouter_harness_uses_configured_model_and_g1_limits(
    tmp_path: Path,
    num_gpu_blocks: int,
) -> None:
    benchmark = resolve_config(
        cli={
            "vllm_dir": str(Path(__file__).parents[3]),
            "isl": 272,
            "osl": 8,
        },
        environ={},
    )
    benchmark = replace(
        benchmark,
        model=replace(benchmark.model, max_model_len=288),
        cache=replace(
            benchmark.cache,
            num_gpu_blocks_override=num_gpu_blocks,
        ),
    )

    harness = MockRouterHarnessConfig.from_benchmark(benchmark, tmp_path)
    command = make_worker_command(harness, 0)

    assert harness.max_model_len == 288
    assert harness.num_gpu_blocks == num_gpu_blocks
    assert command[command.index("--max-model-len") + 1] == "288"
    assert command[command.index("--num-gpu-blocks-override") + 1] == str(
        num_gpu_blocks
    )


def test_mockrouter_environment_uses_dynamic_peer_observability(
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
    harness = MockRouterHarnessConfig.from_benchmark(benchmark, tmp_path)

    environment = make_worker_environment(
        harness,
        2,
        "ignored",
        environ={},
    )

    assert environment["KVCC_TEST_WORKER"] == "worker-2"
    assert environment["KVCC_TEST_REMOTE_WORKER"] == "dynamic"
    assert environment["KVCC_TEST_REMOTE_CONTROL_ENDPOINT"] == "dynamic"


def test_host_only_waiter_returns_configured_prefix() -> None:
    hashes = tuple(range(17))
    subscriber = SimpleNamespace(
        poll=lambda timeout_ms: None,
        state=SimpleNamespace(
            host_only_prompt_hashes=lambda token_ids: hashes,
        ),
    )
    worker = SimpleNamespace(
        label="worker-0",
        process=SimpleNamespace(poll=lambda: None),
    )

    result = wait_for_host_only_prompt(
        subscriber,
        tuple(range(272)),
        worker,
        expected_blocks=16,
        timeout_s=0.01,
    )

    assert result == hashes[:16]


def test_mockrouter_config_assigns_distinct_agent_event_and_control_ports(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)

    assert config.agent_ports == (23380, 23381)
    assert config.kv_event_ports == (23480, 23481)
    assert config.control_ports == (23280, 23281)
    all_ports = config.agent_ports + config.kv_event_ports + config.control_ports
    assert len(set(all_ports)) == 6


def test_worker_command_runs_direct_agent_with_self_describing_events(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)

    command = make_worker_command(config, 0)

    assert command[:3] == [
        str(config.python),
        "-m",
        "benchmarks.kvccbench.kvccbench.routers.mockrouter.agent",
    ]
    assert command[command.index("--agent-port") + 1] == "23380"
    transfer = json.loads(command[command.index("--kv-transfer-config") + 1])
    extra = transfer["kv_connector_extra_config"]
    assert extra["self_describing_kv_events"] is True
    tier = extra["secondary_tiers"][0]
    assert tier["type"] == "kvcr"
    assert tier["control_ports"] == [config.control_ports[0]]
    assert "control_port" not in tier
    assert tier["router_capabilities"] == ["router_hint"]
    assert tier["opportunistic_query"] is False
    assert tier["operation_timeout_ms"] == 30000
    assert "early_remote_pin" not in tier
    events = json.loads(command[command.index("--kv-events-config") + 1])
    assert events["endpoint"] == "tcp://*:23480"
    assert not any("dynamo" in argument.lower() for argument in command)


def test_worker_environment_contains_no_dynamo_runtime_configuration(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    environment = make_worker_environment(
        config,
        1,
        "B",
        environ={"PATH": "/bin", "DYN_DISCOVERY_BACKEND": "etcd"},
    )

    assert environment["CUDA_VISIBLE_DEVICES"] == "1"
    assert environment["KVCC_TEST_WORKER"] == "worker-1"
    assert environment["KVCCBENCH_CHECKSUM"] == "off"
    assert environment["KVCCBENCH_CHECKSUM_SAMPLE_BLOCKS"] == "1"
    assert environment["KVCCBENCH_PHASE_TIMESTAMPS"] == "1"
    assert environment["VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES"] == "1"
    assert environment["VLLM_NO_USAGE_STATS"] == "1"
    assert environment["FLASHINFER_WORKSPACE_BASE"] == str(
        config.logs_dir / "cache" / "worker-1"
    )
    assert "XDG_CACHE_HOME" not in environment
    python_paths = environment["PYTHONPATH"].split(":")
    assert python_paths[0] == str(BENCHMARK_MODULE_DIR)
    assert python_paths[1] == str(config.vllm_dir)
    assert not any(name.startswith("DYN_") for name in environment)
    assert "NATS_SERVER" not in environment


def test_start_mockrouter_worker_uses_shared_log_capture(
    tmp_path: Path,
    monkeypatch,
) -> None:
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
        mockrouter_worker,
        "start_logged_process",
        fake_start_logged_process,
    )

    worker = mockrouter_worker.start_mockrouter_worker(
        config,
        0,
        "A",
        verbose=True,
    )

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


def test_mockrouter_worker_close_orders_cleanup_and_preserves_failures() -> None:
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

    class FakeClient:
        def request(self, operation, request_id):
            events.append("client shutdown")

    worker = mockrouter_router.MockRouterWorker(
        process=FakeProcess(),
        logs=FakeCapture(),
        label="A",
        client=FakeClient(),
    )

    worker.close()

    assert events == ["client shutdown", "process wait", "logs close"]
    events.clear()

    worker = mockrouter_router.MockRouterWorker(
        process=FakeProcess(fail=True),
        logs=FakeCapture(fail=True),
        label="A",
        client=FakeClient(),
    )

    with pytest.raises(RuntimeError) as combined_info:
        worker.close()

    assert events == ["client shutdown", "process wait", "logs close"]
    process_error = combined_info.value.__cause__
    assert isinstance(process_error, RuntimeError)
    assert str(process_error) == "process cleanup failed"
    assert isinstance(process_error.__cause__, RuntimeError)
    assert str(process_error.__cause__) == "log cleanup failed"
    events.clear()

    worker = mockrouter_router.MockRouterWorker(
        process=FakeProcess(fail=True),
        logs=FakeCapture(fail=True),
        label="A",
        client=FakeClient(),
    )

    with pytest.raises(HarnessFailure) as exc_info:
        close_all([worker])

    assert events == ["client shutdown", "process wait", "logs close"]
    assert "process cleanup failed" in str(exc_info.value)
    assert "log cleanup failed" in str(exc_info.value)


def test_make_router_hint_matches_current_kvcc_contract() -> None:
    assert make_router_hint("request-0", "tcp://127.0.0.1:23280", (11, 22, 33)) == {
        "protocol_version": "0.1",
        "message_id": "request-0",
        "actions": [
            {
                "action_id": "a1",
                "action_type": "kv.fetch",
                "action_version": "1.0",
                "payload": {
                    "source_control_endpoint": "tcp://127.0.0.1:23280",
                    "block_hashes": [11, 22, 33],
                },
            }
        ],
    }

    with pytest.raises(ValueError, match="block hash"):
        make_router_hint("request-0", "tcp://127.0.0.1:23280", ())
    with pytest.raises(ValueError, match="endpoint"):
        make_router_hint("request-0", "", (11,))


def test_agent_client_validates_correlated_json_response() -> None:
    class Handler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            request = json.loads(self.rfile.readline())
            response = {
                "ok": True,
                "request_id": request["request_id"],
                "status": "ready",
            }
            self.wfile.write((json.dumps(response) + "\n").encode())

    with socketserver.TCPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.handle_request)
        thread.start()
        client = AgentClient("127.0.0.1", server.server_address[1], timeout_s=1)

        assert client.request("health", "health-0")["status"] == "ready"

        thread.join()


def test_agent_client_rejects_mismatched_response_id() -> None:
    class Handler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            self.rfile.readline()
            self.wfile.write(b'{"ok":true,"request_id":"wrong","status":"ready"}\n')

    with socketserver.TCPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.handle_request)
        thread.start()
        client = AgentClient("127.0.0.1", server.server_address[1], timeout_s=1)

        with pytest.raises(MockRouterHarnessFailure, match="request ID"):
            client.request("health", "health-0")

        thread.join()


@pytest.mark.parametrize(
    ("verbosity", "stream_logs"),
    [(0, False), (1, True), (2, True)],
)
@pytest.mark.parametrize(
    "failure_mode",
    ["none", "validation", "evidence", "interrupt", "generate"],
)
def test_mockrouter_router_builds_hint_and_uses_direct_target_agent(
    tmp_path: Path,
    monkeypatch,
    verbosity: int,
    stream_logs: bool,
    failure_mode: str,
) -> None:
    key_a = "01" * 32
    key_b = "02" * 32
    planned_hashes = (
        72_340_172_838_076_673,
        144_680_345_676_153_346,
    )
    config = resolve_config(
        cli={
            "vllm_dir": str(Path(__file__).parents[3]),
            "output_dir": str(tmp_path),
            "osl": 2,
            "num_requests": 1,
        },
        environ={},
    )
    request = NormalizedRequest(
        schema_version=1,
        request_id="request-0",
        session_id="client-0",
        arrival_time_ms=0.0,
        isl=4,
        osl=2,
        logical_hash_ids=("a", "b"),
        prompt_token_ids=(1, 2, 3, 4),
        target_worker_policy="fixed_pair",
        remote_g2_ratio=1.0,
        sampling_seed=0,
        replay_policy="concurrency",
        client_slot=0,
        temperature=0.0,
        ignore_eos=True,
        max_tokens=2,
    )
    workers = []
    launches = []

    class RecordingProgress:
        def __init__(self) -> None:
            self.stages: list[tuple[object, object]] = []

        def milestone(self, stage, message, **fields):
            self.stages.append((stage, message))

    class FakeClient:
        def __init__(self, index: int) -> None:
            self.index = index
            self.calls: list[tuple[object, object, dict[str, object]]] = []

        def request(self, operation, request_id, **fields):
            self.calls.append((operation, request_id, fields))
            if operation == "health":
                return {"ok": True, "request_id": request_id, "status": "ready"}
            if (
                failure_mode == "generate"
                and self.index == 1
                and request_id == request.request_id
            ):
                raise MockRouterHarnessFailure("target socket failed")
            return {
                "ok": True,
                "request_id": request_id,
                "input": {
                    "text": fields["input_text"],
                    "token_ids": fields["token_ids"],
                },
                "output": {"text": "answer", "token_ids": [7, 8]},
                "finish_reason": "length",
                "token_timestamps_ns": [120, 150],
                "generation_start_ns": 100,
            }

    class FakeWorker:
        def __init__(self, index: int) -> None:
            self.client = FakeClient(index)
            self.process = SimpleNamespace(poll=lambda: None)
            self.label = "A" if index == 0 else "B"
            self.closed = False
            workers.append(self)

        def log_text(self):
            if self.label == "B" and failure_mode == "evidence":
                raise OSError("target log unavailable")
            if self.label == "B" and failure_mode == "interrupt":
                raise KeyboardInterrupt
            if self.label == "B" and failure_mode == "generate":
                return "pretransfer"
            return "target" if self.label == "B" else "source"

        def close(self):
            self.closed = True

    class FakeSubscriber:
        def __init__(self, endpoint: str) -> None:
            self.endpoint = endpoint
            self.state = SimpleNamespace(
                is_resident=lambda *_: False,
                prefix_hit_blocks=lambda block_hashes: (0, 0),
            )
            self.closed = False

        def poll(self, timeout_ms: int) -> bool:
            return False

        def close(self):
            self.closed = True

    def start_worker(_config, index, label, *, verbose=False):
        launches.append((index, label, verbose))
        return FakeWorker(index)

    monkeypatch.setattr(
        mockrouter_dependencies, "start_mockrouter_worker", start_worker
    )
    monkeypatch.setattr(mockrouter_dependencies, "KVEventSubscriber", FakeSubscriber)
    monkeypatch.setattr(mockrouter_dependencies, "wait_for_agent", lambda worker: None)
    monkeypatch.setattr(
        mockrouter_dependencies,
        "select_host_only_candidate",
        lambda subscriber, candidates, worker: (0, planned_hashes),
    )
    monkeypatch.setattr(
        mockrouter_dependencies,
        "wait_for_operation",
        lambda *args, **kwargs: [
            {"operation": "deliver", "ts_ns": 10, "wall_time_ns": 1_000},
            {
                "operation": "poll_completed",
                "ts_ns": 25,
                "wall_time_ns": 1_020,
            },
        ],
    )
    failure_records = [
        {
            "operation": "deliver",
            "op_handle": "op-1",
            "blocks": [
                {"key": key_a, "size": 4},
                {"key": key_b, "size": 6},
            ],
            "ts_ns": 10,
            "wall_time_ns": 1_000,
        },
        {
            "operation": "poll_completed",
            "results": [
                {
                    "op_handle": "op-1",
                    "entries": {key_a: True, key_b: False},
                }
            ],
            "ts_ns": 25,
            "wall_time_ns": 1_020,
        },
    ]
    monkeypatch.setattr(
        mockrouter_dependencies,
        "parse_probe_records",
        lambda text: failure_records if text == "target" else [],
    )

    def validate(*args, expected_plan, **kwargs):
        assert expected_plan == {
            "source_control_endpoint": "tcp://127.0.0.1:23280",
            "block_hashes": list(planned_hashes),
        }
        if failure_mode not in {"none", "generate"}:
            raise HarnessFailure("partial transfer validation failed")
        return TransferEvidence("request-0", 2, 2, 16, True, expected_plan)

    monkeypatch.setattr(mockrouter_dependencies, "validate_transfer_evidence", validate)
    monkeypatch.setattr(
        mockrouter_dependencies,
        "tokenize_fill_prompts",
        lambda model: (list(range(32)), list(range(32, 64))),
    )
    monkeypatch.setattr(mockrouter_dependencies, "FILL_PROMPTS", ("first", "second"))

    progress = RecordingProgress()
    router = MockRouterExecutionRouter(
        config,
        SimpleNamespace(workers_dir=tmp_path / "workers"),
        verbosity=verbosity,
        progress=progress,
    )
    if failure_mode == "generate":
        with pytest.raises(MockRouterHarnessFailure, match="target socket failed"):
            router.execute(request)
        return
    if failure_mode != "none":
        with pytest.raises(
            TransferExecutionFailure,
            match="partial transfer validation failed",
        ) as raised:
            router.execute(request)
        if failure_mode == "interrupt":
            assert raised.value.transfer_metric is None
            assert raised.value.evidence_interrupted is True
            return
        if failure_mode == "evidence":
            assert raised.value.transfer_metric is None
            assert isinstance(raised.value.evidence_error, OSError)
            assert str(raised.value.evidence_error) == "target log unavailable"
            return
        metric = raised.value.transfer_metric
        assert metric.status == "failed"
        assert metric.remote_blocks_planned == 2
        assert metric.remote_blocks_completed == 1
        assert metric.transfer_bytes == 4
        assert metric.completion_latency_ns == 15
        return

    result = router.execute(request)

    assert router.verbosity == verbosity
    assert launches == [(0, "A", stream_logs), (1, "B", stream_logs)]
    target_generate = [
        call for call in workers[1].client.calls if call[0] == "generate"
    ][0]
    assert target_generate[2]["kv_transfer_params"] == {
        "kv_hint": make_router_hint(
            "request-0",
            "tcp://127.0.0.1:23280",
            planned_hashes,
        )
    }
    assert result.baseline_output_ids == (7, 8)
    assert result.remote_output_ids == (7, 8)
    assert result.prompt_text == "first"
    assert result.cacheable_prompt_blocks == 2
    assert result.g1_hit_blocks == 0
    assert result.local_g2_hit_blocks == 0
    assert result.completion_latency_ns == 15
    assert result.transfer_start_wall_time_ns == 1_000
    assert result.transfer_completion_wall_time_ns == 1_020
    assert [stage for stage, _ in progress.stages] == [
        "setup",
        "source-startup",
        "source-startup",
        "source-cache",
        "source-cache",
        "target-startup",
        "target-startup",
        "target-cache",
        "execution",
        "execution",
    ]

    router.close()
    assert all(worker.closed for worker in workers)


def test_mockrouter_router_polls_target_events_before_cold_check(
    tmp_path: Path,
    monkeypatch,
) -> None:
    config = resolve_config(
        cli={"vllm_dir": str(Path(__file__).parents[3]), "osl": 2},
        environ={},
    )
    request = NormalizedRequest(
        schema_version=1,
        request_id="request-0",
        session_id="client-0",
        arrival_time_ms=0.0,
        isl=32,
        osl=2,
        logical_hash_ids=("a", "b"),
        prompt_token_ids=tuple(range(32)),
        target_worker_policy="fixed_pair",
        remote_g2_ratio=1.0,
        sampling_seed=0,
        replay_policy="concurrency",
        client_slot=0,
        temperature=0.0,
        ignore_eos=True,
        max_tokens=2,
    )
    event_order: list[str] = []

    class FakeClient:
        def request(self, operation, request_id, **fields):
            return {
                "ok": True,
                "request_id": request_id,
                "input": {
                    "text": fields.get("input_text", ""),
                    "token_ids": fields.get("token_ids", []),
                },
                "output": {"text": "answer", "token_ids": [7, 8]},
                "finish_reason": "length",
                "token_timestamps_ns": [120, 150],
                "generation_start_ns": 100,
            }

    class FakeWorker:
        def __init__(self, label: str) -> None:
            self.label = label
            self.client = FakeClient()
            self.process = SimpleNamespace(poll=lambda: None)

    class TargetState:
        def __init__(self) -> None:
            self.populated = False

        def prefix_hit_blocks(self, block_hashes):
            event_order.append("prefix")
            assert self.populated
            return 1, 0

        def is_resident(self, block_hash, medium):
            event_order.append("residency")
            assert self.populated
            return block_hash == 11 and medium == "GPU"

    class FakeSubscriber:
        instances = 0

        def __init__(self, endpoint: str) -> None:
            self.is_target = self.instances == 1
            FakeSubscriber.instances += 1
            self.state = TargetState() if self.is_target else SimpleNamespace()
            self.poll_count = 0

        def poll(self, timeout_ms: int) -> bool:
            event_order.append("poll")
            self.poll_count += 1
            if self.is_target and self.poll_count == 1:
                self.state.populated = True
                return True
            return False

    workers = iter((FakeWorker("A"), FakeWorker("B")))
    monkeypatch.setattr(
        mockrouter_dependencies,
        "start_mockrouter_worker",
        lambda *args, **kwargs: next(workers),
    )
    monkeypatch.setattr(mockrouter_dependencies, "KVEventSubscriber", FakeSubscriber)
    monkeypatch.setattr(mockrouter_dependencies, "wait_for_agent", lambda worker: None)
    monkeypatch.setattr(
        mockrouter_dependencies,
        "select_host_only_candidate",
        lambda *args: (0, (11, 22)),
    )
    monkeypatch.setattr(
        mockrouter_dependencies,
        "tokenize_fill_prompts",
        lambda model: (list(range(32)),),
    )
    monkeypatch.setattr(mockrouter_dependencies, "FILL_PROMPTS", ("first",))

    router = MockRouterExecutionRouter(
        config,
        SimpleNamespace(workers_dir=tmp_path / "workers"),
    )

    with pytest.raises(MockRouterHarnessFailure, match="target is not cold"):
        router.execute(request)

    assert event_order[:3] == ["poll", "poll", "prefix"]


def test_mockrouter_router_reuses_four_worker_pool(
    tmp_path: Path,
    monkeypatch,
) -> None:
    config = resolve_config(
        cli={
            "vllm_dir": str(Path(__file__).parents[3]),
            "osl": 2,
            "num_workers": 4,
            "worker_gpus": "0,1,2,3",
            "num_requests": 2,
            "warmup_requests": 0,
            "remote_g2_ratio": 0.5,
        },
        environ={},
    )
    config = _validated_scenario_config(config)
    requests = build_scenario_requests(config, range(1000, 2000))
    starts: list[int] = []
    subscribers = []
    workers = []

    class State:
        def chain_is_host_only(self, block_hashes):
            return len(block_hashes) == 16

        def chain_is_cold(self, block_hashes):
            return True

        def prefix_hit_blocks(self, block_hashes):
            return 0, 0

    class Subscriber:
        def __init__(self, endpoint):
            self.endpoint = endpoint
            self.state = State()
            self.closed = 0
            subscribers.append(self)

        def poll(self, timeout_ms):
            return False

        def close(self):
            self.closed += 1

    class Client:
        def __init__(self, worker_id):
            self.worker_id = worker_id
            self.calls = []

        def request(self, operation, request_id, **fields):
            self.calls.append((operation, request_id, fields))
            if operation == "health":
                return {"ok": True, "request_id": request_id}
            return {
                "ok": True,
                "request_id": request_id,
                "input": {
                    "text": fields["input_text"],
                    "token_ids": fields["token_ids"],
                },
                "output": {"text": "answer", "token_ids": [7, 8]},
                "finish_reason": "length",
                "token_timestamps_ns": [120, 150],
                "generation_start_ns": 100,
            }

    class Worker:
        def __init__(self, worker_id):
            self.worker_id = worker_id
            self.label = f"worker-{worker_id}"
            self.client = Client(worker_id)
            self.process = SimpleNamespace(poll=lambda: None)
            self.closed = 0
            workers.append(self)

        def log_text(self):
            return ""

        def close(self):
            self.closed += 1

    def start_worker(_config, worker_id, label, *, verbose=False):
        starts.append(worker_id)
        return Worker(worker_id)

    monkeypatch.setattr(mockrouter_dependencies, "KVEventSubscriber", Subscriber)
    monkeypatch.setattr(
        mockrouter_dependencies,
        "start_mockrouter_worker",
        start_worker,
    )
    monkeypatch.setattr(mockrouter_dependencies, "wait_for_agent", lambda worker: None)
    monkeypatch.setattr(
        mockrouter_dependencies,
        "wait_for_host_only_prompt",
        lambda subscriber, token_ids, worker, expected_blocks: tuple(
            range(expected_blocks)
        ),
    )
    monkeypatch.setattr(
        mockrouter_dependencies,
        "wait_for_operation",
        lambda *args, **kwargs: [
            {"operation": "deliver", "ts_ns": 10, "wall_time_ns": 1_000},
            {
                "operation": "poll_completed",
                "ts_ns": 25,
                "wall_time_ns": 1_020,
            },
        ],
    )
    monkeypatch.setattr(mockrouter_dependencies, "parse_probe_records", lambda text: [])
    monkeypatch.setattr(
        mockrouter_dependencies,
        "validate_transfer_evidence",
        lambda *args, expected_plan, **kwargs: TransferEvidence(
            "request",
            8,
            8,
            64,
            True,
            expected_plan,
        ),
    )

    router = MockRouterExecutionRouter(
        config,
        SimpleNamespace(workers_dir=tmp_path / "workers"),
    )
    router.start()
    router.start()
    prepared = tuple(router.prepare(request) for request in requests)
    router.validate_prepared_batch(prepared)
    results = tuple(router.execute(request) for request in prepared)

    assert starts == [0, 1, 2, 3]
    assert len(subscribers) == 4
    assert all(result.evidence is not None for result in results)
    assert all(len(result.prepared.remote_block_hashes) == 8 for result in results)
    assert router.is_healthy()

    router.close()
    router.close()
    assert all(worker.closed == 1 for worker in workers)
    assert all(subscriber.closed == 1 for subscriber in subscribers)


def test_mockrouter_preparation_shapes_assignment_local_prefix(
    tmp_path: Path,
) -> None:
    from benchmarks.kvccbench.kvccbench.routers.mockrouter.preparation import (
        MockRouterPreparationContext,
        prepare_request,
    )

    benchmark = _validated_scenario_config(
        resolve_config(
            cli={
                "vllm_dir": str(Path(__file__).parents[3]),
                "num_requests": 1,
                "warmup_requests": 0,
                "remote_g2_ratio": 0.0,
            },
            environ={},
        )
    )
    benchmark = replace(
        benchmark,
        workload=replace(
            benchmark.workload,
            assignment_enabled=True,
            assignment_source_worker_id=0,
            assignment_target_worker_id=1,
            assignment_local_tier="g1",
            assignment_local_blocks=4,
            assignment_remote_blocks=8,
        ),
    )
    request = build_scenario_requests(benchmark, range(1000, 2000))[0]
    harness_config = MockRouterHarnessConfig.from_benchmark(
        benchmark,
        tmp_path / "workers",
    )
    full_hashes = tuple(range(benchmark.workload.cacheable_prompt_blocks))
    generate_calls: list[tuple[int, str, list[int]]] = []

    class Worker:
        def __init__(self, worker_id: int) -> None:
            self.worker_id = worker_id

    class State:
        def chain_is_cold(self, block_hashes):
            return True

        def prefix_hit_blocks(self, block_hashes):
            return benchmark.workload.assignment_local_blocks, 0

    class Subscriber:
        state = State()

    workers = {worker_id: Worker(worker_id) for worker_id in (0, 1)}
    events = {worker_id: Subscriber() for worker_id in (0, 1)}

    def generate(worker, _config, _validate, *, request_id, token_ids, **_kwargs):
        generate_calls.append((worker.worker_id, request_id, token_ids))
        return {
            "input": {"text": "prompt", "token_ids": token_ids},
            "output": {"text": "answer", "token_ids": [7, 8]},
        }

    deps = replace(
        mockrouter_dependencies.default_mockrouter_dependencies(),
        generate=generate,
        wait_for_host_only_prompt=lambda *_args: full_hashes,
        drain_kv_events=lambda *_args: None,
    )
    context = MockRouterPreparationContext(
        config=harness_config,
        benchmark_config=benchmark,
        workers=workers,
        events=events,
        deps=deps,
    )

    prepared = prepare_request(context, request)

    local_generate = [
        call for call in generate_calls if call[0] == request.schedule.target_worker_id
    ][0]
    assert local_generate[1] == f"local-{request.request_id}"
    assert local_generate[2] == list(
        request.prompt_token_ids[
            : benchmark.workload.assignment_local_blocks * benchmark.model.block_size
        ]
    )
    assert prepared.remote_block_hashes == full_hashes[4:12]


def test_mockrouter_local_g2_eviction_count_covers_g1_capacity() -> None:
    from benchmarks.kvccbench.kvccbench.routers.mockrouter.preparation import (
        local_g2_eviction_variants,
    )

    assert local_g2_eviction_variants(g1_capacity_blocks=67, local_blocks=32) == 3
    assert local_g2_eviction_variants(g1_capacity_blocks=259, local_blocks=128) == 3
    assert local_g2_eviction_variants(g1_capacity_blocks=67, local_blocks=64) == 2


def test_mockrouter_health_checks_use_unique_request_ids(tmp_path: Path) -> None:
    config = _validated_scenario_config(
        resolve_config(
            cli={
                "vllm_dir": str(Path(__file__).parents[3]),
                "num_requests": 1,
                "warmup_requests": 0,
            },
            environ={},
        )
    )

    class DuplicateRejectingClient:
        def __init__(self) -> None:
            self.request_ids: set[str] = {"health-worker-0"}

        def request(self, operation, request_id, **fields):
            if operation != "health":
                raise AssertionError(operation)
            if request_id in self.request_ids:
                raise MockRouterHarnessFailure(f"duplicate request_id: {request_id}")
            self.request_ids.add(request_id)
            return {"ok": True, "request_id": request_id, "status": "ready"}

    router = MockRouterExecutionRouter(
        config,
        SimpleNamespace(workers_dir=tmp_path / "workers"),
    )
    client = DuplicateRejectingClient()
    router._started = True
    router.workers = {
        0: SimpleNamespace(
            process=SimpleNamespace(poll=lambda: None),
            client=client,
        )
    }

    assert router.is_healthy()
    assert router.is_healthy()
    assert len(client.request_ids) == 3


def test_mockrouter_zero_ratio_omits_kv_hint(
    tmp_path: Path,
    monkeypatch,
) -> None:
    config = resolve_config(
        cli={
            "vllm_dir": str(Path(__file__).parents[3]),
            "osl": 2,
            "num_requests": 1,
            "warmup_requests": 0,
            "remote_g2_ratio": 0.0,
        },
        environ={},
    )
    config = _validated_scenario_config(config)
    request = build_scenario_requests(config, range(1000, 2000))[0]

    class State:
        def chain_is_host_only(self, block_hashes):
            return True

        def chain_is_cold(self, block_hashes):
            return True

        def prefix_hit_blocks(self, block_hashes):
            return 0, 0

    class Subscriber:
        def __init__(self, endpoint):
            self.state = State()

        def poll(self, timeout_ms):
            return False

        def close(self):
            return None

    class Worker:
        def __init__(self, worker_id):
            self.label = f"worker-{worker_id}"
            self.process = SimpleNamespace(poll=lambda: None)
            self.calls = []
            self.client = SimpleNamespace(request=self._request)

        def _request(self, operation, request_id, **fields):
            self.calls.append((operation, fields))
            if operation == "health":
                return {"ok": True, "request_id": request_id}
            return {
                "ok": True,
                "request_id": request_id,
                "input": {
                    "text": fields["input_text"],
                    "token_ids": fields["token_ids"],
                },
                "output": {"text": "answer", "token_ids": [7, 8]},
                "finish_reason": "length",
                "token_timestamps_ns": [120, 150],
                "generation_start_ns": 100,
            }

        def close(self):
            return None

    workers = [Worker(0), Worker(1)]
    monkeypatch.setattr(mockrouter_dependencies, "KVEventSubscriber", Subscriber)
    monkeypatch.setattr(
        mockrouter_dependencies,
        "start_mockrouter_worker",
        lambda _config, index, label, **kwargs: workers[index],
    )
    monkeypatch.setattr(mockrouter_dependencies, "wait_for_agent", lambda worker: None)
    monkeypatch.setattr(
        mockrouter_dependencies,
        "wait_for_host_only_prompt",
        lambda *args, **kwargs: tuple(range(16)),
    )

    router = MockRouterExecutionRouter(
        config,
        SimpleNamespace(workers_dir=tmp_path / "workers"),
    )
    prepared = router.prepare(request)
    result = router.execute(prepared)

    target = workers[request.schedule.target_worker_id]
    generate_fields = [
        fields for operation, fields in target.calls if operation == "generate"
    ][0]
    assert "kv_transfer_params" not in generate_fields
    assert result.evidence is None


def test_mockrouter_serializes_shared_subscriber_polling(tmp_path: Path) -> None:
    config = _validated_scenario_config(
        resolve_config(
            cli={
                "vllm_dir": str(Path(__file__).parents[3]),
                "osl": 2,
                "num_requests": 1,
                "warmup_requests": 0,
                "remote_g2_ratio": 0.0,
            },
            environ={},
        )
    )
    request = build_scenario_requests(config, range(1000, 2000))[0]
    prepared = PreparedRequest(
        scenario=request,
        prompt_token_ids=request.prompt_token_ids,
        prompt_text="prompt",
        baseline_output_ids=(7, 8),
        baseline_output_text="baseline",
        full_block_hashes=tuple(range(16)),
        remote_block_hashes=(),
        source_control_endpoint="tcp://127.0.0.1:23280",
        preparation_latency_ns=10,
    )

    class Subscriber:
        def __init__(self):
            self.active = 0
            self.maximum_active = 0
            self.lock = threading.Lock()
            self.state = SimpleNamespace(prefix_hit_blocks=lambda hashes: (0, 0))

        def poll(self, timeout_ms):
            with self.lock:
                self.active += 1
                self.maximum_active = max(self.maximum_active, self.active)
            time.sleep(0.01)
            with self.lock:
                self.active -= 1
            return False

    subscriber = Subscriber()
    router = MockRouterExecutionRouter(
        config,
        SimpleNamespace(workers_dir=tmp_path / "workers"),
    )
    router._started = True
    router.workers = {1: SimpleNamespace()}
    router.events = {1: subscriber}
    router.deps = replace(
        router.deps,
        generate=lambda *args, **kwargs: {
            "output": {"token_ids": [7, 8], "text": "measured"},
            "finish_reason": "length",
            "token_timestamps_ns": [120, 150],
            "generation_start_ns": 100,
        },
    )

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = tuple(
            future.result()
            for future in (
                executor.submit(router.execute, prepared),
                executor.submit(router.execute, prepared),
            )
        )

    assert len(results) == 2
    assert subscriber.maximum_active == 1

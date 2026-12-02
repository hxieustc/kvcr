# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import json
import os
import subprocess
import time
from contextlib import suppress
from dataclasses import dataclass

from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.client import AgentClient
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.config import (
    BENCHMARK_MODULE_DIR,
    MockRouterHarnessConfig,
)
from benchmarks.kvcrbench.kvcrbench.routers.mockrouter.errors import (
    MockRouterHarnessFailure,
)
from benchmarks.kvcrbench.kvcrbench.worker.helpers import apply_worker_cache_environment
from benchmarks.kvcrbench.kvcrbench.worker.logging import (
    WorkerLogCapture,
    start_logged_process,
)


@dataclass
class MockRouterWorker:
    process: subprocess.Popen[bytes]
    logs: WorkerLogCapture
    label: str
    client: AgentClient

    def log_text(self) -> str:
        return self.logs.read_text()

    def tail(self, lines: int = 80) -> str:
        return "\n".join(self.log_text().splitlines()[-lines:])

    def close(self) -> None:
        with suppress(Exception):
            self.client.request("shutdown", f"shutdown-{self.label}")
        cleanup_error: BaseException | None = None
        log_cleanup_error: BaseException | None = None
        try:
            if self.process.poll() is None:
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(self.process.pid, 15)
                    try:
                        self.process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        with suppress(ProcessLookupError):
                            os.killpg(self.process.pid, 9)
                        self.process.wait(timeout=10)
        except BaseException as error:
            cleanup_error = error
        finally:
            try:
                self.logs.close()
            except BaseException as error:
                log_cleanup_error = error
        if cleanup_error is not None:
            if log_cleanup_error is not None:
                combined_error = RuntimeError(
                    f"process cleanup failed: {cleanup_error}; "
                    f"log cleanup failed: {log_cleanup_error}"
                )
                cleanup_error.__cause__ = log_cleanup_error
                raise combined_error from cleanup_error
            raise cleanup_error
        if log_cleanup_error is not None:
            raise log_cleanup_error


def start_mockrouter_worker(
    config: MockRouterHarnessConfig,
    worker_index: int,
    label: str,
    *,
    verbose: bool = False,
) -> MockRouterWorker:
    process, logs = start_logged_process(
        make_worker_command(config, worker_index),
        cwd=config.vllm_dir,
        env=make_worker_environment(config, worker_index, label),
        log_path=config.logs_dir / f"worker-{worker_index}.log",
        worker_index=worker_index,
        verbose=verbose,
    )
    return MockRouterWorker(
        process=process,
        logs=logs,
        label=f"worker-{worker_index}",
        client=AgentClient("127.0.0.1", config.agent_ports[worker_index]),
    )


def wait_for_agent(worker: MockRouterWorker, timeout_s: float = 240.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_error: BaseException | None = None
    while time.monotonic() < deadline:
        if worker.process.poll() is not None:
            raise MockRouterHarnessFailure(
                f"worker {worker.label} exited with {worker.process.returncode}:\n"
                f"{worker.tail()}"
            )
        try:
            worker.client.request("health", f"health-{worker.label}")
            return
        except MockRouterHarnessFailure as error:
            last_error = error
            time.sleep(0.5)
    raise MockRouterHarnessFailure(
        f"worker {worker.label} did not become ready: {last_error}\n{worker.tail()}"
    )


def make_worker_command(
    config: MockRouterHarnessConfig,
    worker_index: int,
) -> list[str]:
    kv_transfer_config = {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "cpu_bytes_to_use": config.cpu_bytes_to_use,
            "spec_name": "TieringOffloadingSpec",
            "enable_external_pinning": True,
            "self_describing_kv_events": True,
            "secondary_tiers": [
                {
                    "type": "kvcr",
                    "router_capabilities": ["router_hint"],
                    "control_host": "0.0.0.0",
                    "control_ports": [config.control_ports[worker_index]],
                    "control_advertise_host": "127.0.0.1",
                    "operation_timeout_ms": config.operation_timeout_ms,
                    # KVCR requires abandon_timeout_ms >= 2 * operation_timeout_ms.
                    "abandon_timeout_ms": 2 * config.operation_timeout_ms,
                    "eager_ctrl_connect": config.eager_ctrl_connect,
                    "opportunistic_query": config.opportunistic_query,
                }
            ],
        },
    }
    kv_events_config = {
        "publisher": "zmq",
        "topic": "kv-events",
        "endpoint": f"tcp://*:{config.kv_event_ports[worker_index]}",
        "enable_kv_cache_events": True,
    }
    command = [
        str(config.python),
        "-m",
        "benchmarks.kvcrbench.kvcrbench.routers.mockrouter.agent",
        "--agent-port",
        str(config.agent_ports[worker_index]),
        "--model",
        config.model,
        "--enforce-eager",
        "--max-model-len",
        str(config.max_model_len),
        "--block-size",
        str(config.block_size),
        "--dtype",
        config.dtype,
        "--gpu-memory-utilization",
        str(config.gpu_memory_utilization),
        "--num-gpu-blocks-override",
        str(config.num_gpu_blocks),
        "--kv-transfer-config",
        json.dumps(kv_transfer_config),
        "--kv-events-config",
        json.dumps(kv_events_config),
    ]
    if config.revision is not None:
        command.extend(("--revision", config.revision))
    return command


def make_worker_environment(
    config: MockRouterHarnessConfig,
    worker_index: int,
    worker_name: str,
    *,
    environ: dict[str, str] | None = None,
) -> dict[str, str]:
    env = dict(os.environ if environ is None else environ)
    for name in tuple(env):
        if name.startswith("DYN_") or name == "NATS_SERVER":
            env.pop(name, None)
    env.update(
        {
            "PATH": os.pathsep.join((str(config.python.parent), env.get("PATH", ""))),
            "PYTHONPATH": os.pathsep.join(
                (
                    str(BENCHMARK_MODULE_DIR),
                    str(config.vllm_dir),
                    env.get("PYTHONPATH", ""),
                )
            ),
            "CUDA_VISIBLE_DEVICES": str(config.gpu_indices[worker_index]),
            "KVCR_TEST_WORKER": f"worker-{worker_index}",
            "KVCR_TEST_REMOTE_WORKER": "dynamic",
            "KVCR_TEST_CONTROL_ENDPOINT": (
                f"tcp://127.0.0.1:{config.control_ports[worker_index]}"
            ),
            "KVCR_TEST_REMOTE_CONTROL_ENDPOINT": "dynamic",
            "KVCRBENCH_CHECKSUM": config.checksum,
            "KVCRBENCH_CHECKSUM_SAMPLE_BLOCKS": str(config.checksum_sample_blocks),
            "KVCRBENCH_PHASE_TIMESTAMPS": "1",
            "NCCL_P2P_DISABLE": "1",
            "PYTHONHASHSEED": "0",
            "VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES": "1",
            "VLLM_NO_USAGE_STATS": "1",
            "VLLM_WORKER_MULTIPROC_METHOD": "fork",
        }
    )
    apply_worker_cache_environment(
        env,
        logs_dir=config.logs_dir,
        worker_index=worker_index,
    )
    return env


__all__ = (
    "MockRouterWorker",
    "make_worker_command",
    "make_worker_environment",
    "start_logged_process",
    "start_mockrouter_worker",
    "wait_for_agent",
)

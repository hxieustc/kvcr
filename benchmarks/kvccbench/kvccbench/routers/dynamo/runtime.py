# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import json
import math
import os
import shutil
import signal
import subprocess
import sys
import threading
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from benchmarks.kvccbench.kvccbench.config import KVCCBenchConfig
from benchmarks.kvccbench.kvccbench.routers.common.runtime import (
    validate_runtime_checkout,
)
from benchmarks.kvccbench.kvccbench.worker.helpers import apply_worker_cache_environment
from benchmarks.kvccbench.kvccbench.worker.logging import (
    WorkerLogCapture,
    start_logged_process,
)

WORKER_ENTRYPOINT = Path(__file__).resolve().parents[2] / "worker_entrypoint.py"


@dataclass(frozen=True)
class DynamoHarnessConfig:
    model: str
    python: Path
    vllm_dir: Path
    logs_dir: Path
    gpu_indices: tuple[int, ...]
    kv_event_ports: tuple[int, ...]
    system_ports: tuple[int, ...]
    fpm_ports: tuple[int, ...]
    control_ports: tuple[int, ...]
    block_size: int
    max_model_len: int
    num_gpu_blocks: int
    cpu_bytes_to_use: int
    gpu_memory_utilization: float
    operation_timeout_ms: int
    checksum: str
    checksum_sample_blocks: int
    eager_ctrl_connect: bool
    early_remote_pin: bool
    opportunistic_query: bool
    max_output_tokens: int

    @property
    def all_ports(self) -> tuple[int, ...]:
        return (
            self.kv_event_ports
            + self.system_ports
            + self.fpm_ports
            + self.control_ports
        )

    @classmethod
    def from_benchmark(
        cls,
        config: KVCCBenchConfig,
        logs_dir: str | Path,
    ) -> DynamoHarnessConfig:
        vllm_dir = validate_runtime_checkout(config.run.vllm_dir)
        worker_ids = tuple(worker.id for worker in config.workers)
        if len(worker_ids) < 2:
            raise ValueError("Dynamo run requires at least two workers")
        if worker_ids != tuple(range(len(worker_ids))):
            raise ValueError(
                "Dynamo run requires contiguous worker IDs starting at zero"
            )
        gpu_indices = tuple(worker.gpus[0] for worker in config.workers)
        event_base = config.kvcc.agent_port_base
        system_base = event_base + 100
        fpm_base = event_base + 200
        port_sets = (
            tuple(event_base + worker_id for worker_id in worker_ids),
            tuple(system_base + worker_id for worker_id in worker_ids),
            tuple(fpm_base + worker_id for worker_id in worker_ids),
            tuple(
                config.kvcc.control_port_base + worker_id for worker_id in worker_ids
            ),
        )
        flat_ports = [port for pair in port_sets for port in pair]
        if any(not 1 <= port <= 65535 for port in flat_ports):
            raise ValueError("Dynamo worker ports must be between 1 and 65535")
        if len(flat_ports) != len(set(flat_ports)):
            raise ValueError("Dynamo worker ports must be distinct")
        return cls(
            model=config.model.name,
            python=Path(sys.executable),
            vllm_dir=vllm_dir,
            logs_dir=Path(logs_dir).resolve(),
            gpu_indices=gpu_indices,
            kv_event_ports=port_sets[0],
            system_ports=port_sets[1],
            fpm_ports=port_sets[2],
            control_ports=port_sets[3],
            block_size=config.model.block_size,
            max_model_len=config.model.max_model_len,
            num_gpu_blocks=config.cache.num_gpu_blocks_override,
            cpu_bytes_to_use=config.cache.cpu_bytes_to_use,
            gpu_memory_utilization=config.cache.gpu_memory_utilization,
            operation_timeout_ms=config.kvcc.operation_timeout_ms,
            checksum=config.kvcc.checksum,
            checksum_sample_blocks=config.kvcc.checksum_sample_blocks,
            eager_ctrl_connect=config.kvcc.eager_ctrl_connect,
            early_remote_pin=config.kvcc.early_remote_pin,
            opportunistic_query=config.kvcc.opportunistic_query,
            max_output_tokens=config.workload.osl,
        )


class DynamoEnvironment:
    _NAMES = (
        "NATS_SERVER",
        "DYN_REQUEST_PLANE",
        "DYN_EVENT_PLANE",
        "DYN_DISCOVERY_BACKEND",
        "DYN_FILE_KV",
        "DYN_ROUTER_MIN_INITIAL_WORKERS",
    )

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self._saved: dict[str, str | None] = {}
        self._active = False
        self._keepalive_stop = threading.Event()
        self._keepalive_thread: threading.Thread | None = None

    def _refresh_files_once(self) -> None:
        if not self.root.is_dir():
            return
        for path in self.root.rglob("*"):
            if path.is_file():
                with suppress(OSError):
                    os.utime(path, None)

    def _refresh_loop(self) -> None:
        while not self._keepalive_stop.wait(1.0):
            self._refresh_files_once()

    def start(self) -> None:
        if self._active:
            return
        self._saved = {name: os.environ.get(name) for name in self._NAMES}
        self.root.mkdir(parents=True, exist_ok=False)
        os.environ.update(
            {
                "DYN_REQUEST_PLANE": "tcp",
                "DYN_EVENT_PLANE": "zmq",
                "DYN_DISCOVERY_BACKEND": "file",
                "DYN_FILE_KV": str(self.root),
                "DYN_ROUTER_MIN_INITIAL_WORKERS": "0",
            }
        )
        os.environ.pop("NATS_SERVER", None)
        self._keepalive_stop.clear()
        self._keepalive_thread = threading.Thread(
            target=self._refresh_loop,
            name="kvccbench-dynamo-discovery-keepalive",
            daemon=True,
        )
        self._keepalive_thread.start()
        self._active = True

    def close(self) -> None:
        if not self._active:
            return
        self._keepalive_stop.set()
        if self._keepalive_thread is not None:
            self._keepalive_thread.join(timeout=5.0)
            if self._keepalive_thread.is_alive():
                raise RuntimeError("Dynamo discovery keepalive did not stop")
            self._keepalive_thread = None
        for name, value in self._saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        shutil.rmtree(self.root, ignore_errors=True)
        self._active = False


@dataclass
class WorkerProcess:
    process: subprocess.Popen[bytes]
    logs: WorkerLogCapture
    label: str

    def log_text(self) -> str:
        return self.logs.read_text()

    def tail(self, lines: int = 80) -> str:
        return "\n".join(self.log_text().splitlines()[-lines:])

    def close(self, timeout_s: float = 10.0) -> None:
        cleanup_error: BaseException | None = None
        log_cleanup_error: BaseException | None = None
        try:
            with suppress(ProcessLookupError):
                os.killpg(self.process.pid, signal.SIGTERM)
            if self.process.poll() is None:
                try:
                    self.process.wait(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(self.process.pid, signal.SIGKILL)
                    self.process.wait(timeout=timeout_s)
            if _process_group_exists(self.process.pid):
                with suppress(ProcessLookupError):
                    os.killpg(self.process.pid, signal.SIGKILL)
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


def start_worker(
    config: DynamoHarnessConfig,
    worker_index: int,
    label: str,
    *,
    verbose: bool = False,
) -> WorkerProcess:
    process, logs = start_logged_process(
        make_worker_command(config, worker_index),
        cwd=config.vllm_dir,
        env=make_worker_environment(config, worker_index, label),
        log_path=config.logs_dir / f"worker-{worker_index}.log",
        worker_index=worker_index,
        verbose=verbose,
    )
    return WorkerProcess(process, logs, f"worker-{worker_index}")


def _process_group_exists(process_group_id: int) -> bool:
    try:
        os.killpg(process_group_id, 0)
    except ProcessLookupError:
        return False
    except PermissionError as error:
        raise RuntimeError(
            f"cannot inspect process group {process_group_id}"
        ) from error
    return True


def make_worker_environment(
    config: DynamoHarnessConfig,
    worker_index: int,
    worker_name: str,
    *,
    environ: dict[str, str] | None = None,
) -> dict[str, str]:
    env = dict(os.environ if environ is None else environ)
    existing_path = env.get("PATH", "")
    existing_pythonpath = env.get("PYTHONPATH", "")
    env.update(
        {
            "PATH": os.pathsep.join((str(config.python.parent), existing_path)),
            "PYTHONPATH": os.pathsep.join(
                (
                    str(WORKER_ENTRYPOINT.parent),
                    str(config.vllm_dir),
                    existing_pythonpath,
                )
            ),
            "CUDA_VISIBLE_DEVICES": str(config.gpu_indices[worker_index]),
            "KVCC_TEST_WORKER": f"worker-{worker_index}",
            "KVCC_TEST_REMOTE_WORKER": "dynamic",
            "KVCC_TEST_CONTROL_ENDPOINT": (
                f"tcp://127.0.0.1:{config.control_ports[worker_index]}"
            ),
            "KVCC_TEST_REMOTE_CONTROL_ENDPOINT": "dynamic",
            "KVCCBENCH_CHECKSUM": config.checksum,
            "KVCCBENCH_CHECKSUM_SAMPLE_BLOCKS": str(config.checksum_sample_blocks),
            "KVCCBENCH_PHASE_TIMESTAMPS": "1",
            "DYN_SYSTEM_PORT": str(config.system_ports[worker_index]),
            "DYN_FORWARDPASS_METRIC_PORT": str(config.fpm_ports[worker_index]),
            "NCCL_P2P_DISABLE": "1",
            "PYTHONHASHSEED": "0",
            "VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES": "1",
            "VLLM_WORKER_MULTIPROC_METHOD": "fork",
        }
    )
    apply_worker_cache_environment(
        env,
        logs_dir=config.logs_dir,
        worker_index=worker_index,
    )
    env.pop("NATS_SERVER", None)
    return env


def make_worker_command(
    config: DynamoHarnessConfig,
    worker_index: int,
) -> list[str]:
    kv_transfer_config = {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "cpu_bytes_to_use": config.cpu_bytes_to_use,
            "spec_name": "TieringOffloadingSpec",
            "enable_external_pinning": True,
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
    if (
        config.num_gpu_blocks
        < math.ceil(config.max_output_tokens / config.block_size) + 2
    ):
        raise ValueError("configured G1 capacity is too small for generation")
    return [
        str(config.python),
        str(WORKER_ENTRYPOINT),
        "--model",
        config.model,
        "--enforce-eager",
        "--max-model-len",
        str(config.max_model_len),
        "--block-size",
        str(config.block_size),
        "--gpu-memory-utilization",
        str(config.gpu_memory_utilization),
        "--num-gpu-blocks-override",
        str(config.num_gpu_blocks),
        "--kv-transfer-config",
        json.dumps(kv_transfer_config),
        "--kv-events-config",
        json.dumps(kv_events_config),
    ]


__all__ = (
    "DynamoEnvironment",
    "DynamoHarnessConfig",
    "WORKER_ENTRYPOINT",
    "WorkerProcess",
    "_process_group_exists",
    "make_worker_command",
    "make_worker_environment",
    "start_worker",
    "validate_runtime_checkout",
)

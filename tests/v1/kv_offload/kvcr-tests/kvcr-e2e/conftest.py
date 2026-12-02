# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import logging
import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from helpers import (
    PERF_REGRESSION_THRESHOLD,
    HarnessConfig,
    RouterCtx,
    WorkerHandle,
    build_router,
    resolve_harness_config,
    resolve_kvcr_modes,
    start_worker,
)

OPTION_FIELDS = (
    "model",
    "python",
    "vllm_dir",
    "gpus",
    "kv_event_ports",
    "system_ports",
    "fpm_ports",
    "control_ports",
    "eager_ctrl_connect",
    "max_output_tokens",
    "kvcr_policy",
    "kvcr_cpu_bytes",
    "g3_paths",
    "kvcr_service_socket",
    "perf_baseline",
    "runs",
    "run_name",
    "isl_blocks",
    "block_size",
)

# Reuse KVCR's unit-test fakes (FakeNixlAgent) in the harness tests.
sys.path.append(str(Path(__file__).resolve().parents[4] / "unit"))


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("kvcr-e2e")
    group.addoption("--model", default=None, help="Model path or Hugging Face ID")
    group.addoption("--python", default=None, help="Worker Python executable")
    group.addoption(
        "--vllm-dir",
        default=None,
        help="KVCR checkout used as the worker working directory",
    )
    group.addoption(
        "--gpus",
        default=None,
        help="Two comma-separated GPU indices",
    )
    group.addoption("--kv-event-ports", default=None)
    group.addoption("--system-ports", default=None)
    group.addoption("--fpm-ports", default=None)
    group.addoption("--control-ports", default=None)
    group.addoption(
        "--eager-ctrl-connect",
        choices=("true", "false"),
        default=None,
        help="Enable eager KVCR peer-control connection setup (default: true)",
    )
    group.addoption(
        "--max-output-tokens",
        default="16",
        help="Number of output tokens generated per request (default: 16)",
    )
    group.addoption(
        "--all-kvcr-configs",
        action="store_true",
        help="Run both eager-control modes",
    )
    group.addoption(
        "--partial-submit-load",
        type=float,
        default=0.0,
        metavar="PCT",
        help=(
            "Percentage of shared KVCR blocks withheld by the source "
            "(0.0 = full delivery / skip partial test, "
            "100.0 = withhold all blocks). "
            "Delivered blocks = floor(total * (1 - PCT/100))."
        ),
    )
    group.addoption(
        "--kvcr-policy",
        choices=("fifo", "lru", "g3_fifo", "g3_lru"),
        default=None,
        help="KVCR eviction policy (default: fifo)",
    )
    group.addoption(
        "--kvcr-cpu-bytes",
        default=None,
        help="KVCR CPU bytes to use for host-pinned offload (default: 100000000)",
    )
    group.addoption(
        "--g3-paths",
        default=None,
        help=(
            "Comma-separated paths for the G3 file-backed tier "
            "(e.g. /dev/shm/kvcr-g3); omit to skip the G3 regression test"
        ),
    )
    group.addoption(
        "--kvcr-service-socket",
        default=None,
        help=(
            "Path to the KVCR service socket; enables the hot-restart regression test"
        ),
    )
    group.addoption(
        "--perf-baseline",
        default=None,
        help=(
            "Path to a JSON file for hardware-agnostic performance regression "
            "comparison. Run on the baseline branch first (file is written if "
            "absent); run on the target branch next (file is read and current "
            "measurements must not exceed baseline by more than "
            f"{int(PERF_REGRESSION_THRESHOLD * 100)}%%)."
        ),
    )
    group.addoption(
        "--runs",
        default=None,
        help=(
            "Number of timed runs for performance tests (default: 1). "
            "B's GPU cache is evicted between runs and the average of all "
            "runs is used for assertions and baseline comparison."
        ),
    )
    group.addoption(
        "--run-name",
        default=None,
        help=(
            "Label for this execution in the --perf-baseline JSONL file "
            "(e.g. 'main_branch' or 'feature_lru'). "
            "Stored alongside CLI metadata and raw per-run measurements."
        ),
    )
    group.addoption(
        "--isl-blocks",
        default=None,
        help=(
            "Number of complete KV-cache blocks to share from Worker A to "
            "Worker B via KVCR (default: 10). Fill-prompt length is "
            "isl_blocks * block_size + block_size // 2 tokens. Higher values "
            "increase transfer size and make warm TTFT measurably faster on "
            "large models where prefill cost exceeds ZMQ handshake overhead."
        ),
    )
    group.addoption(
        "--block-size",
        default=None,
        help=(
            "KV-cache block size in tokens (default: 16). Controls the vLLM "
            "worker --block-size flag and the fill-prompt length so that "
            "--isl-blocks always refers to this many vLLM-sized blocks. "
            "Must match the block size vLLM actually uses: Flash Attention "
            "backends enforce 16-token blocks for most models and will "
            "silently ignore other values, causing num_gpu_blocks and "
            "prompt-length calculations to be wrong."
        ),
    )


def pytest_configure(config: pytest.Config) -> None:
    # Default live CLI logging to INFO for this suite so test output is
    # visible without passing --log-cli-level=INFO explicitly.
    plugin = config.pluginmanager.get_plugin("logging-plugin")
    if plugin is not None:
        if not getattr(plugin, "log_cli_level", 0):
            plugin.log_cli_level = logging.INFO
        if not getattr(plugin, "log_cli", False):
            plugin.log_cli = True


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "kvcr_mode" not in metafunc.fixturenames:
        return
    try:
        modes = resolve_kvcr_modes(
            metafunc.config.getoption("--eager-ctrl-connect"),
            metafunc.config.getoption("--all-kvcr-configs"),
        )
    except ValueError as exc:
        raise pytest.UsageError(str(exc)) from exc
    metafunc.parametrize(
        "kvcr_mode",
        modes,
        ids=[f"eager-{eager}" for eager in modes],
        scope="module",
    )


@pytest.fixture(scope="module")
def harness_config(
    request: pytest.FixtureRequest,
    kvcr_mode: bool,
) -> HarnessConfig:
    cli = {
        field: request.config.getoption(f"--{field.replace('_', '-')}")
        for field in OPTION_FIELDS
    }
    cli["eager_ctrl_connect"] = str(kvcr_mode).lower()
    cli["partial_submit_load"] = str(request.config.getoption("--partial-submit-load"))
    try:
        return resolve_harness_config(cli)
    except ValueError as exc:
        raise pytest.UsageError(f"invalid KVCR E2E configuration: {exc}") from exc


@pytest.fixture(scope="module", autouse=True)
def dynamo_env() -> Iterator[None]:
    keys = (
        "NATS_SERVER",
        "DYN_REQUEST_PLANE",
        "DYN_EVENT_PLANE",
        "DYN_DISCOVERY_BACKEND",
        "DYN_FILE_KV",
        "DYN_ROUTER_MIN_INITIAL_WORKERS",
        "DYN_REMOTE_G2_REUSE_ENABLED",
    )
    previous = {key: os.environ.get(key) for key in keys}
    discovery_path = Path(tempfile.mkdtemp(prefix="dynamo_store_kv_", dir="/tmp"))
    try:
        os.environ.pop("NATS_SERVER", None)
        os.environ["DYN_REQUEST_PLANE"] = "tcp"
        os.environ["DYN_EVENT_PLANE"] = "zmq"
        os.environ["DYN_DISCOVERY_BACKEND"] = "file"
        os.environ["DYN_FILE_KV"] = str(discovery_path)
        os.environ["DYN_ROUTER_MIN_INITIAL_WORKERS"] = "0"
        os.environ["DYN_REMOTE_G2_REUSE_ENABLED"] = "1"
        yield
    finally:
        shutil.rmtree(discovery_path, ignore_errors=True)
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@pytest.fixture(scope="module")
def router(dynamo_env, harness_config: HarnessConfig) -> Iterator[RouterCtx]:
    context = build_router(block_size=harness_config.block_size)
    try:
        yield context
    finally:
        context.close()


@pytest.fixture(scope="module")
def start_worker_a(
    router: RouterCtx,
    harness_config: HarnessConfig,
    tmp_path_factory,
) -> Iterator[Callable[[], WorkerHandle]]:
    workers: list[WorkerHandle] = []

    def start() -> WorkerHandle:
        assert not workers, "Worker A can only be started once"
        log_path = tmp_path_factory.mktemp("kvcr_secondary_logs") / "a.log"
        worker = start_worker(harness_config, 0, "A", log_path)
        workers.append(worker)
        print(f"\n[kvcr-secondary] Worker A log: {log_path}", flush=True)
        return worker

    yield start
    for worker in reversed(workers):
        worker.close()


@pytest.fixture(scope="module")
def start_worker_b(
    router: RouterCtx,
    harness_config: HarnessConfig,
    tmp_path_factory,
) -> Iterator[Callable[[], WorkerHandle]]:
    workers: list[WorkerHandle] = []

    def start() -> WorkerHandle:
        assert not workers, "Worker B can only be started once"
        log_path = tmp_path_factory.mktemp("kvcr_secondary_logs") / "b.log"
        worker = start_worker(harness_config, 1, "B", log_path)
        workers.append(worker)
        print(f"\n[kvcr-secondary] Worker B log: {log_path}", flush=True)
        return worker

    yield start
    for worker in reversed(workers):
        worker.close()

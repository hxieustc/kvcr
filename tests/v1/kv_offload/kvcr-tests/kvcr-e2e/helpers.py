# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import asyncio
import concurrent.futures
import dataclasses
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine, Iterable

    from dynamo.llm import KvRouter

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parents[4]
WORKER_ENTRYPOINT = SUITE_DIR / "worker_entrypoint.py"
DEFAULT_MODEL = "Qwen/Qwen3-0.6B-FP8"
DEFAULT_GPU_INDICES = (0, 1)
DEFAULT_KV_EVENT_PORTS = (23080, 23081)
DEFAULT_SYSTEM_PORTS = (23090, 23091)
DEFAULT_FPM_PORTS = (23180, 23181)
DEFAULT_CONTROL_PORTS = (23280, 23281)
BLOCK_SIZE = 16
# LOCAL_SUFFIX_TOKENS is the partial block that B recomputes locally.
# It must be in [1, BLOCK_SIZE) so that exactly isl_blocks complete blocks
# are offloaded to host-pinned memory and transferred via KVCR.
LOCAL_SUFFIX_TOKENS = BLOCK_SIZE // 2  # 8 tokens
# Legacy constant kept for CPU unit tests that reference it directly.
FILL_PROMPT_TOKENS = 58
PROBE_PREFIX = "KVCR_TEST_EVENT "
ROUTER_MESSAGE_PREFIX = "KVCR_ROUTER_MESSAGE "
PEER_MESSAGE_PREFIX = "KVCR_ZMQ_MESSAGE "


@dataclass(frozen=True)
class HarnessConfig:
    model: str
    python: Path
    vllm_dir: Path
    gpu_indices: tuple[int, int]
    kv_event_ports: tuple[int, int]
    system_ports: tuple[int, int]
    fpm_ports: tuple[int, int]
    control_ports: tuple[int, int]
    eager_ctrl_connect: bool
    max_output_tokens: int
    partial_submit_load: float = 0.0
    kvcr_policy: str = "fifo"
    kvcr_cpu_bytes: int = 100_000_000
    g3_paths: tuple[str, ...] = ()
    kvcr_service_socket: str | None = None
    perf_baseline: Path | None = None
    runs: int = 1
    run_name: str = ""
    isl_blocks: int = 10
    block_size: int = 16

    def perf_cli_metadata(self) -> dict[str, Any]:
        """Return the CLI fields relevant to performance baseline entries.

        Add new CLI flags here so they are automatically included in every
        JSONL baseline record without touching the individual test files.
        """
        return {
            "model": self.model,
            "gpus": list(self.gpu_indices),
            "block_size": self.block_size,
            "isl_blocks": self.isl_blocks,
            "runs": self.runs,
            "max_output_tokens": self.max_output_tokens,
            "eager_ctrl_connect": self.eager_ctrl_connect,
            "kvcr_policy": self.kvcr_policy,
        }


def _value(
    cli: Mapping[str, str | None],
    environ: Mapping[str, str],
    field: str,
    env_name: str,
    default: str,
) -> str:
    cli_value = cli.get(field)
    if cli_value is not None:
        return cli_value
    env_value = environ.get(env_name)
    return env_value if env_value else default


def _parse_pair(name: str, raw: str) -> tuple[int, int]:
    parts = [part.strip() for part in raw.split(",")]
    if len(parts) != 2 or any(not part for part in parts):
        raise ValueError(f"{name} must contain exactly two comma-separated values")
    try:
        return int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise ValueError(f"{name} must contain integers") from exc


def _parse_bool(name: str, raw: str) -> bool:
    normalized = raw.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"{name} must be true or false")


def resolve_kvcr_modes(
    eager_ctrl_connect: str | None,
    all_kvcr_configs: bool,
) -> tuple[bool, ...]:
    if all_kvcr_configs:
        if eager_ctrl_connect is not None:
            raise ValueError(
                "--all-kvcr-configs cannot be combined with individual "
                "KVCR mode options"
            )
        return (False, True)
    return (_parse_bool("eager-ctrl-connect", eager_ctrl_connect or "true"),)


def resolve_harness_config(
    cli: Mapping[str, str | None],
    environ: Mapping[str, str] = os.environ,
) -> HarnessConfig:
    model = _value(cli, environ, "model", "KVCR_E2E_MODEL", DEFAULT_MODEL).strip()
    if not model:
        raise ValueError("model must not be empty")

    python = (
        Path(_value(cli, environ, "python", "KVCR_E2E_PYTHON", sys.executable))
        .expanduser()
        .absolute()
    )
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError(f"python must be an executable file: {python}")

    vllm_dir = (
        Path(
            _value(
                cli,
                environ,
                "vllm_dir",
                "KVCR_E2E_VLLM_DIR",
                str(REPO_ROOT),
            )
        )
        .expanduser()
        .resolve()
    )
    if not (vllm_dir / "tests" / "v1" / "kv_offload" / "kvcr-tests").is_dir():
        raise ValueError(
            f"vllm-dir must be a KVCR checkout with the e2e suite: {vllm_dir}"
        )

    gpu_indices = _parse_pair(
        "gpus",
        _value(cli, environ, "gpus", "KVCR_E2E_GPUS", "0,1"),
    )
    if any(index < 0 for index in gpu_indices):
        raise ValueError("GPU indices must be nonnegative")
    if gpu_indices[0] == gpu_indices[1]:
        raise ValueError("GPU indices must be distinct")

    port_fields = {
        "kv_event_ports": (
            "KVCR_E2E_KV_EVENT_PORTS",
            DEFAULT_KV_EVENT_PORTS,
        ),
        "system_ports": ("KVCR_E2E_SYSTEM_PORTS", DEFAULT_SYSTEM_PORTS),
        "fpm_ports": ("KVCR_E2E_FPM_PORTS", DEFAULT_FPM_PORTS),
        "control_ports": ("KVCR_E2E_CONTROL_PORTS", DEFAULT_CONTROL_PORTS),
    }
    parsed_ports = {
        field: _parse_pair(
            field.replace("_", "-"),
            _value(
                cli,
                environ,
                field,
                env_name,
                ",".join(str(port) for port in default),
            ),
        )
        for field, (env_name, default) in port_fields.items()
    }
    ports = [port for pair in parsed_ports.values() for port in pair]
    if any(port < 1 or port > 65535 for port in ports):
        raise ValueError("ports must be between 1 and 65535")
    if len(ports) != len(set(ports)):
        raise ValueError("ports must be unique across all worker endpoints")

    eager_ctrl_connect = _parse_bool(
        "eager-ctrl-connect",
        _value(
            cli,
            environ,
            "eager_ctrl_connect",
            "KVCR_E2E_EAGER_CTRL_CONNECT",
            "true",
        ),
    )
    max_output_tokens_raw = _value(
        cli, environ, "max_output_tokens", "KVCR_E2E_MAX_OUTPUT_TOKENS", "16"
    )
    try:
        max_output_tokens = int(max_output_tokens_raw)
    except ValueError as exc:
        raise ValueError("max-output-tokens must be a positive integer") from exc
    if max_output_tokens < 1:
        raise ValueError("max-output-tokens must be a positive integer")

    partial_submit_load_raw = _value(
        cli, environ, "partial_submit_load", "KVCR_E2E_PARTIAL_SUBMIT_LOAD", "0.0"
    )
    try:
        partial_submit_load = float(partial_submit_load_raw)
    except ValueError as exc:
        raise ValueError("partial-submit-load must be a float") from exc
    if not 0.0 <= partial_submit_load <= 100.0:
        raise ValueError("partial-submit-load must be between 0.0 and 100.0")

    kvcr_policy = _value(
        cli, environ, "kvcr_policy", "KVCR_E2E_KVCR_POLICY", "fifo"
    ).strip()
    if kvcr_policy not in {"fifo", "lru", "g3_fifo", "g3_lru"}:
        raise ValueError("kvcr-policy must be fifo, lru, g3_fifo, or g3_lru")

    kvcr_cpu_bytes_raw = _value(
        cli, environ, "kvcr_cpu_bytes", "KVCR_E2E_KVCR_CPU_BYTES", "100000000"
    )
    try:
        kvcr_cpu_bytes = int(kvcr_cpu_bytes_raw)
    except ValueError as exc:
        raise ValueError("kvcr-cpu-bytes must be a positive integer") from exc
    if kvcr_cpu_bytes < 1:
        raise ValueError("kvcr-cpu-bytes must be positive")

    g3_paths_raw = _value(cli, environ, "g3_paths", "KVCR_E2E_G3_PATHS", "").strip()
    g3_paths: tuple[str, ...] = (
        tuple(p.strip() for p in g3_paths_raw.split(",") if p.strip())
        if g3_paths_raw
        else ()
    )

    kvcr_service_socket = (
        _value(
            cli,
            environ,
            "kvcr_service_socket",
            "KVCR_E2E_KVCR_SERVICE_SOCKET",
            "",
        ).strip()
        or None
    )

    perf_baseline_raw = _value(
        cli, environ, "perf_baseline", "KVCR_E2E_PERF_BASELINE", ""
    ).strip()
    perf_baseline = Path(perf_baseline_raw) if perf_baseline_raw else None

    runs_raw = _value(cli, environ, "runs", "KVCR_E2E_RUNS", "1")
    try:
        runs = int(runs_raw)
    except ValueError as exc:
        raise ValueError("--runs must be a positive integer") from exc
    if runs < 1:
        raise ValueError("--runs must be a positive integer")

    run_name = _value(cli, environ, "run_name", "KVCR_E2E_RUN_NAME", "").strip()

    isl_blocks_raw = _value(cli, environ, "isl_blocks", "KVCR_E2E_ISL_BLOCKS", "10")
    try:
        isl_blocks = int(isl_blocks_raw)
    except ValueError as exc:
        raise ValueError("--isl-blocks must be a positive integer") from exc
    if isl_blocks < 1:
        raise ValueError("--isl-blocks must be a positive integer")

    block_size_raw = _value(cli, environ, "block_size", "KVCR_E2E_BLOCK_SIZE", "16")
    try:
        block_size = int(block_size_raw)
    except ValueError as exc:
        raise ValueError("--block-size must be a positive integer") from exc
    if block_size < 1:
        raise ValueError("--block-size must be a positive integer")

    # Auto-upgrade kvcr_cpu_bytes when the computed minimum exceeds the
    # configured value. Reads model config.json; silently skips if unavailable.
    min_cpu_bytes = _min_kvcr_cpu_bytes(
        model, block_size, isl_blocks, max_output_tokens
    )
    if min_cpu_bytes is not None and kvcr_cpu_bytes < min_cpu_bytes:
        import warnings

        warnings.warn(
            f"--kvcr-cpu-bytes {kvcr_cpu_bytes:,} is too small for "
            f"model={Path(model).name}, block_size={block_size}, "
            f"isl_blocks={isl_blocks}: minimum estimated at "
            f"{min_cpu_bytes:,} bytes "
            f"({min_cpu_bytes // 1_000_000} MB). "
            f"Overriding to {min_cpu_bytes:,}.",
            stacklevel=2,
        )
        kvcr_cpu_bytes = min_cpu_bytes

    return HarnessConfig(
        model=model,
        python=python,
        vllm_dir=vllm_dir,
        gpu_indices=gpu_indices,
        kv_event_ports=parsed_ports["kv_event_ports"],
        system_ports=parsed_ports["system_ports"],
        fpm_ports=parsed_ports["fpm_ports"],
        control_ports=parsed_ports["control_ports"],
        eager_ctrl_connect=eager_ctrl_connect,
        max_output_tokens=max_output_tokens,
        partial_submit_load=partial_submit_load,
        kvcr_policy=kvcr_policy,
        kvcr_cpu_bytes=kvcr_cpu_bytes,
        g3_paths=g3_paths,
        kvcr_service_socket=kvcr_service_socket,
        perf_baseline=perf_baseline,
        runs=runs,
        run_name=run_name,
        isl_blocks=isl_blocks,
        block_size=block_size,
    )


FILL_PROMPTS = [
    (
        "Modern cryptography protects online banking, private messages, and "
        "sensitive stored digital data safely by using mathematical techniques "
        "that make unauthorized access difficult. Public-key systems use "
        "related public and private keys, while symmetric systems use one "
        "shared secret key. Question: Which type of encryption uses a shared "
        "secret key?\nAnswer:"
    ),
    (
        "Plants use sunlight, water, and carbon dioxide during photosynthesis "
        "to make sugars that store chemical energy. Oxygen is released as a "
        "byproduct, and sugars support growth and cellular activity throughout "
        "the plant. Question: Which gas do plants absorb from the atmosphere "
        "during photosynthesis?\nAnswer:"
    ),
    (
        "Earth orbits the Sun once each year, while the Moon orbits Earth "
        "roughly once each month. Gravity keeps these bodies in their paths, "
        "influences ocean tides, and shapes the motion of objects throughout "
        "the solar system. Question: Which body does the Moon orbit?\nAnswer:"
    ),
]

COLD_PROBE_PROMPT = (
    "The water cycle describes how water evaporates from oceans and lakes, "
    "rises into the atmosphere as vapor, forms clouds through condensation, "
    "and returns to Earth as precipitation including rain and snow. "
    "Question: What form does water take when it rises into the atmosphere?"
    "\nAnswer:"
)


def _min_kvcr_cpu_bytes(
    model: str, block_size: int, isl_blocks: int, max_output_tokens: int
) -> int | None:
    """Compute the minimum cpu_bytes_to_use for the host-pinned primary tier.

    Reads the model's config.json to obtain the KV cache architecture
    parameters (layers, KV heads, head dimension, dtype). Returns None if the
    config cannot be read or lacks the required fields.

    Formula:
      kv_bytes_per_block = num_layers * 2 * num_kv_heads * head_dim
                           * dtype_bytes * block_size
      blocks_per_prompt  = ceil((isl_blocks * block_size + block_size // 2
                                 + max_output_tokens) / block_size) + 1
      min_bytes          = 3 * blocks_per_prompt * kv_bytes_per_block

    The 3x multiplier covers the three fill prompts that must all be
    addressable in the primary tier during the fill phase. dtype_bytes
    defaults to 2 (bfloat16) regardless of FP8 quantisation so the
    estimate is slightly conservative.
    """
    config_path = Path(model) / "config.json"
    if not config_path.exists():
        return None
    try:
        cfg = json.loads(config_path.read_text())
    except Exception:
        return None

    num_layers = cfg.get("num_hidden_layers")
    num_kv_heads = cfg.get("num_key_value_heads") or cfg.get("num_attention_heads")
    hidden_size = cfg.get("hidden_size")
    num_attn_heads = cfg.get("num_attention_heads")

    if not all([num_layers, num_kv_heads, hidden_size, num_attn_heads]):
        return None

    # Qwen3 and others declare head_dim explicitly and it is not
    # hidden_size // num_attention_heads.
    head_dim = cfg.get("head_dim") or hidden_size // num_attn_heads
    # Use 2 bytes (bfloat16) as conservative upper bound even for FP8 models.
    dtype_bytes = 2

    kv_bytes_per_block = (
        num_layers * 2 * num_kv_heads * head_dim * dtype_bytes * block_size
    )

    prompt_tokens = isl_blocks * block_size + block_size // 2
    blocks_per_prompt = math.ceil((prompt_tokens + max_output_tokens) / block_size) + 1

    return 3 * blocks_per_prompt * kv_bytes_per_block


def make_fill_token_lists(config: HarnessConfig) -> list[list[int]]:
    """Return 3 synthetic fill-prompt token lists sized for config.isl_blocks.

    Each list has exactly isl_blocks * block_size + block_size // 2 tokens:
    isl_blocks complete KV-cache blocks followed by a half-block local suffix
    that B always recomputes. Both block_size and isl_blocks come from config
    so the mapping stays correct when either is changed via CLI.

    The three lists use distinct token-ID ranges (starting at 1000, 3000, 5000)
    so the router sees no prefix overlap between prompts.
    """
    n = config.isl_blocks * config.block_size + config.block_size // 2
    return [list(range(1000 + i * 2000, 1000 + i * 2000 + n)) for i in range(3)]


def make_cold_token_ids(config: HarnessConfig) -> list[int]:
    """Return a cold-probe token list distinct from all fill prompts.

    Same length as each fill prompt so the cold prefill cost is directly
    comparable to the warm prefill cost in TTFT and budget measurements.
    """
    n = config.isl_blocks * config.block_size + config.block_size // 2
    return list(range(1000 + 3 * 2000, 1000 + 3 * 2000 + n))


def compute_stats(values: list[float]) -> dict[str, float]:
    """Return avg, std, min, max for a list of measurements.

    Uses sample standard deviation (N-1 denominator). Returns std=0 when
    only one value is present.
    """
    n = len(values)
    avg = sum(values) / n
    variance = sum((v - avg) ** 2 for v in values) / max(n - 1, 1)
    return {
        "avg": avg,
        "std": variance**0.5,
        "min": min(values),
        "max": max(values),
    }


PERF_REGRESSION_THRESHOLD = 0.20


def load_perf_entries(path: Path, test: str) -> list[dict]:
    """Return all execution entries for the given test from the JSONL baseline file."""
    if not path.exists():
        return []
    entries = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(entry, dict) and entry.get("test") == test:
            entries.append(entry)
    return entries


def append_perf_execution(
    path: Path,
    test: str,
    run_name: str,
    cli: dict[str, Any],
    raw: dict[str, list[float]],
    averages: dict[str, float],
) -> None:
    """Append one execution record to the JSONL baseline file."""
    entry: dict[str, Any] = {
        "run_name": run_name,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "test": test,
        "cli": cli,
        "raw": raw,
        "averages": averages,
    }
    with path.open("a") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")


def assert_no_perf_regression(
    baseline: dict[str, Any],
    current: dict[str, Any],
    threshold: float = PERF_REGRESSION_THRESHOLD,
) -> None:
    """Compare current averages against baseline averages.

    Both dicts may hold either plain floats or nested stat dicts
    {"avg": float, "std": float, "min": float, "max": float}.
    Only the avg field is used for comparison.
    """

    def _avg(v: Any) -> float:
        return v["avg"] if isinstance(v, dict) else float(v)

    failures = []
    for key, current_val in current.items():
        baseline_val = baseline.get(key)
        if baseline_val is None:
            continue
        b, c = _avg(baseline_val), _avg(current_val)
        if b <= 0:
            continue
        regression = (c - b) / b
        if regression > threshold:
            failures.append(
                f"  {key}: {c:.1f}ms vs baseline {b:.1f}ms "
                f"({regression * 100:+.1f}%, limit +{threshold * 100:.0f}%)"
            )
    if failures:
        raise AssertionError("Performance regression detected:\n" + "\n".join(failures))


def _parse_json_record(payload: str) -> dict | None:
    try:
        record = json.loads(payload)
    except json.JSONDecodeError:
        return None
    return record if isinstance(record, dict) else None


def parse_probe_records(text: str) -> list[dict]:
    records = []
    for line in text.splitlines():
        if line.startswith(PROBE_PREFIX):
            payload = line.removeprefix(PROBE_PREFIX)
        elif line.startswith("(EngineCore pid=") and PROBE_PREFIX in line:
            payload = line.split(PROBE_PREFIX, 1)[1]
        else:
            continue
        record = _parse_json_record(payload)
        if record is not None:
            records.append(record)
    return records


def emit_router_message(
    direction: str,
    message: str,
    **fields: Any,
) -> None:
    record = {"direction": direction, "message": message, **fields}
    print(
        ROUTER_MESSAGE_PREFIX + json.dumps(record, sort_keys=True, default=repr),
        flush=True,
    )


def parse_router_messages(text: str) -> list[dict]:
    records = []
    for line in text.splitlines():
        if not line.startswith(ROUTER_MESSAGE_PREFIX):
            continue
        record = _parse_json_record(line.removeprefix(ROUTER_MESSAGE_PREFIX))
        if record is not None:
            records.append(record)
    return records


def emit_peer_message(**fields: Any) -> None:
    print(
        PEER_MESSAGE_PREFIX + json.dumps(fields, sort_keys=True, default=repr),
        flush=True,
    )


def parse_peer_messages(text: str) -> list[dict]:
    records = []
    for line in text.splitlines():
        if PEER_MESSAGE_PREFIX not in line:
            continue
        payload = line.split(PEER_MESSAGE_PREFIX, 1)[1]
        record = _parse_json_record(payload)
        if record is not None:
            records.append(record)
    return records


@cache
def _load_tokenizer(model: str):
    from transformers import AutoTokenizer  # type: ignore[import]

    return AutoTokenizer.from_pretrained(model)


def tokenize(config: HarnessConfig, text: str) -> list[int]:
    return _load_tokenizer(config.model).encode(text, add_special_tokens=False)


def decode_tokens(config: HarnessConfig, token_ids: list[int]) -> str:
    return _load_tokenizer(config.model).decode(
        token_ids,
        skip_special_tokens=True,
    )


def validate_prompt_geometry(token_lengths: Iterable[int]) -> None:
    minimum = 3 * BLOCK_SIZE
    maximum = FILL_PROMPT_TOKENS + BLOCK_SIZE
    invalid = [
        length for length in token_lengths if length < minimum or length > maximum
    ]
    if invalid:
        raise ValueError(
            "prompt geometry requires every fill prompt to contain at least "
            f"{minimum} tokens and at most {maximum}; got {invalid}"
        )


def print_generation_comparison(
    prompt: str,
    worker_a_output: str,
    worker_b_output: str,
) -> None:
    # Write to sys.__stdout__ to bypass pytest's stdout capture so the
    # result is always visible without -s.
    out = sys.__stdout__ or sys.stdout
    out.write(
        "=== KVCR HUMAN-READABLE RESULT ===\n"
        f"Prompt:\n{prompt}\n"
        f"Worker A output (local baseline):\n{worker_a_output}\n"
        f"Worker B output (remote KV reuse):\n{worker_b_output}\n"
        "=== END KVCR HUMAN-READABLE RESULT ===\n"
    )
    out.flush()


def make_worker_env(
    config: HarnessConfig,
    worker_index: int,
    worker_name: str,
) -> dict[str, str]:
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join((str(config.python.parent), env.get("PATH", "")))
    env["PYTHONPATH"] = os.pathsep.join(
        (str(SUITE_DIR), str(config.vllm_dir), env.get("PYTHONPATH", ""))
    )
    env["CUDA_VISIBLE_DEVICES"] = str(config.gpu_indices[worker_index])
    env["KVCR_TEST_WORKER"] = worker_name
    env["KVCR_TEST_REMOTE_WORKER"] = "B" if worker_name == "A" else "A"
    env["KVCR_TEST_CONTROL_ENDPOINT"] = (
        f"tcp://127.0.0.1:{config.control_ports[worker_index]}"
    )
    env["KVCR_TEST_REMOTE_CONTROL_ENDPOINT"] = (
        f"tcp://127.0.0.1:{config.control_ports[1 - worker_index]}"
    )
    env["NCCL_P2P_DISABLE"] = "1"
    env["VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES"] = "1"
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "fork"
    env["PYTHONHASHSEED"] = "0"
    env.pop("NATS_SERVER", None)
    if config.partial_submit_load > 0 and worker_index == 0:
        env["KVCR_TEST_PARTIAL_LOAD_PCT"] = str(config.partial_submit_load)
    return env


def make_worker_cmd(config: HarnessConfig, worker_index: int) -> list[str]:
    kvcr_tier: dict[str, Any] = {
        "type": "kvcr",
        "router_capabilities": ["router_hint"],
        "control_host": "0.0.0.0",
        "control_ports": [config.control_ports[worker_index]],
        "control_advertise_host": "127.0.0.1",
        "eager_ctrl_connect": config.eager_ctrl_connect,
        "policy": config.kvcr_policy,
    }
    if config.g3_paths:
        # G3 spills from KVCR's own G2, which needs local DRAM slots.
        kvcr_tier["secondary_g2_slots"] = 512
        kvcr_tier["g3"] = {
            # Each worker owns (and locks) its own G3 files.
            "paths": [f"{path}.worker{worker_index}" for path in config.g3_paths],
            # G3Options requires an explicit per-file budget.
            "capacity_bytes_per_file": 1 << 30,
        }
    if config.kvcr_service_socket:
        kvcr_tier["kvcr_service_socket_path"] = config.kvcr_service_socket
        kvcr_tier["compatibility_digest"] = config.model

    kv_transfer_config = {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "cpu_bytes_to_use": config.kvcr_cpu_bytes,
            "spec_name": "TieringOffloadingSpec",
            "self_describing_kv_events": True,
            "secondary_tiers": [kvcr_tier],
        },
    }
    kv_events_config = {
        "publisher": "zmq",
        "topic": "kv-events",
        "endpoint": f"tcp://*:{config.kv_event_ports[worker_index]}",
        "enable_kv_cache_events": True,
    }
    # +1 for the null block vLLM reserves.
    # prompt_tokens = isl_blocks complete blocks + half-block local suffix.
    prompt_tokens = config.isl_blocks * config.block_size + config.block_size // 2
    num_gpu_blocks = (
        math.ceil((prompt_tokens + config.max_output_tokens) / config.block_size) + 1
    )
    max_model_len = (num_gpu_blocks - 1) * config.block_size
    return [
        str(config.python),
        str(WORKER_ENTRYPOINT),
        "--model",
        config.model,
        "--enforce-eager",
        "--max-model-len",
        str(max_model_len),
        "--block-size",
        str(config.block_size),
        "--gpu-memory-utilization",
        "0.1",
        "--num-gpu-blocks-override",
        str(num_gpu_blocks),
        "--kv-transfer-config",
        json.dumps(kv_transfer_config),
        "--kv-events-config",
        json.dumps(kv_events_config),
    ]


@dataclass
class WorkerHandle:
    process: subprocess.Popen
    log_path: Path
    log_file: TextIO
    mirrored_router_messages: int = 0
    mirrored_peer_messages: int = 0

    def log_text(self) -> str:
        self.log_file.flush()
        text = self.log_path.read_text(errors="replace")
        router_messages = [
            line for line in text.splitlines() if line.startswith(ROUTER_MESSAGE_PREFIX)
        ]
        for line in router_messages[self.mirrored_router_messages :]:
            print(line, flush=True)
        self.mirrored_router_messages = len(router_messages)
        peer_messages = [
            line.split(PEER_MESSAGE_PREFIX, 1)[1]
            for line in text.splitlines()
            if PEER_MESSAGE_PREFIX in line
        ]
        for payload in peer_messages[self.mirrored_peer_messages :]:
            print(PEER_MESSAGE_PREFIX + payload, flush=True)
        self.mirrored_peer_messages = len(peer_messages)
        return text

    def tail(self, lines: int = 80) -> str:
        return "\n".join(self.log_text().splitlines()[-lines:])

    def close(self, timeout: float = 20.0) -> None:
        pgid = self.process.pid
        root_wait_timed_out = False
        try:
            with suppress(ProcessLookupError):
                os.killpg(pgid, signal.SIGTERM)
            if self.process.poll() is None:
                try:
                    self.process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    root_wait_timed_out = True
            if _process_group_exists(pgid):
                with suppress(ProcessLookupError):
                    os.killpg(pgid, signal.SIGKILL)
            if root_wait_timed_out:
                self.process.wait(timeout=10)
        finally:
            self.log_file.close()


def _process_group_exists(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError as exc:
        raise RuntimeError(
            f"Cannot verify whether process group {pgid} survived"
        ) from exc
    except OSError as exc:
        raise RuntimeError(f"Failed to probe process group {pgid}") from exc
    return True


async def _drain_loop(runtime: Any | None) -> None:
    loop = asyncio.get_running_loop()
    try:
        current = asyncio.current_task()
        tasks = [
            task
            for task in asyncio.all_tasks()
            if task is not current and not task.done()
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await loop.shutdown_asyncgens()
        if runtime is not None:
            runtime.shutdown()
    finally:
        loop.call_soon(loop.stop)


def _close_loop(
    loop: asyncio.AbstractEventLoop,
    thread: threading.Thread,
    runtime: Any | None,
    timeout: float = 10.0,
) -> None:
    cleanup_error: BaseException | None = None
    try:
        cleanup = asyncio.run_coroutine_threadsafe(_drain_loop(runtime), loop)
        cleanup.result(timeout=timeout)
    except BaseException as exc:
        cleanup_error = exc
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=timeout)
    if thread.is_alive():
        raise RuntimeError("Router event loop thread did not stop") from cleanup_error
    if not loop.is_closed():
        loop.close()
    if cleanup_error is not None:
        raise cleanup_error


def start_worker(
    config: HarnessConfig,
    worker_index: int,
    label: str,
    log_path: Path,
) -> WorkerHandle:
    env = make_worker_env(config, worker_index, label)
    env["DYN_SYSTEM_PORT"] = str(config.system_ports[worker_index])
    env["DYN_FORWARDPASS_METRIC_PORT"] = str(config.fpm_ports[worker_index])
    log_file = log_path.open("w")
    try:
        process = subprocess.Popen(
            make_worker_cmd(config, worker_index),
            cwd=config.vllm_dir,
            env=env,
            stdout=log_file,
            stderr=log_file,
            start_new_session=True,
        )
    except BaseException:
        log_file.close()
        raise
    return WorkerHandle(process, log_path, log_file)


class RouterCtx:
    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        thread: threading.Thread,
        runtime: Any,
        router: KvRouter,
    ) -> None:
        self.loop = loop
        self.thread = thread
        self.runtime = runtime
        self.router = router

    def run(
        self,
        coro: Coroutine[Any, Any, Any],
        timeout: float = 60.0,
    ) -> Any:
        acknowledged = threading.Event()

        async def run_and_acknowledge() -> Any:
            try:
                return await coro
            finally:
                acknowledged.set()

        future = asyncio.run_coroutine_threadsafe(run_and_acknowledge(), self.loop)
        try:
            return future.result(timeout)
        except concurrent.futures.TimeoutError:
            future.cancel()
            acknowledged.wait(timeout=1)
            raise

    def close(self) -> None:
        _close_loop(self.loop, self.thread, self.runtime)


@dataclass
class GenerationHandle:
    future: concurrent.futures.Future
    chunks: list[dict]
    # Populated by start_generation when the first chunk with token_ids arrives.
    _first_chunk_times: list[float] = dataclasses.field(default_factory=list)

    @property
    def first_chunk_time(self) -> float | None:
        return self._first_chunk_times[0] if self._first_chunk_times else None

    def cancel(self) -> None:
        self.future.cancel()


@dataclass
class InteractionTrace:
    next_step: int = 1

    def emit(self, interaction: str, **details: Any) -> None:
        detail_text = " ".join(f"{key}={details[key]}" for key in sorted(details))
        suffix = f": {detail_text}" if detail_text else ""
        print(
            f"[KVCR E2E {self.next_step:02d}] {interaction}{suffix}",
            flush=True,
        )
        self.next_step += 1


def build_router(timeout: float = 60.0, block_size: int = BLOCK_SIZE) -> RouterCtx:
    from dynamo.llm import KvRouter, KvRouterConfig  # type: ignore[import]
    from dynamo.runtime import DistributedRuntime  # type: ignore[import]

    os.environ["DYN_ROUTER_MIN_INITIAL_WORKERS"] = "0"
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    state: dict[str, Any] = {}

    async def boot():
        runtime = DistributedRuntime(
            loop,
            os.environ.get("DYN_DISCOVERY_BACKEND", "file"),
            os.environ.get("DYN_REQUEST_PLANE", "tcp"),
            event_plane=os.environ.get("DYN_EVENT_PLANE", "zmq"),
        )
        state["runtime"] = runtime
        try:
            endpoint = runtime.endpoint("dynamo.backend.generate")
            router = KvRouter(
                endpoint=endpoint,
                block_size=block_size,
                kv_router_config=KvRouterConfig(
                    use_kv_events=True,
                    router_assume_kv_reuse=False,
                ),
            )
            return runtime, router
        except BaseException:
            state["cleanup_in_boot"] = True
            await _drain_loop(runtime)
            raise

    future = asyncio.run_coroutine_threadsafe(boot(), loop)
    thread.start()
    try:
        runtime, router = future.result(timeout=timeout)
    except BaseException as exc:
        future.cancel()
        if state.get("cleanup_in_boot"):
            thread.join(timeout=10)
            if thread.is_alive():
                raise RuntimeError("Router event loop thread did not stop") from exc
            if not loop.is_closed():
                loop.close()
        else:
            _close_loop(loop, thread, state.get("runtime"))
        raise
    return RouterCtx(loop, thread, runtime, router)


def worker_ids(router: RouterCtx, timeout: float = 30.0) -> set[int]:
    async def get_ids() -> set[int]:
        query_tokens = list(range(100, 100 + BLOCK_SIZE))
        emit_router_message("to_router", "worker_ids_query", token_ids=query_tokens)
        rows = await router.router.get_potential_loads(query_tokens)
        ids = {row["worker_id"] for row in rows}
        emit_router_message(
            "from_router",
            "worker_ids",
            worker_ids=sorted(ids),
            rows=rows,
        )
        return ids

    return router.run(get_ids(), timeout=timeout)


async def _query_overlap_scores(router: RouterCtx, token_ids: list[int]) -> dict:
    emit_router_message(
        "to_router",
        "get_overlap_scores",
        token_ids=token_ids,
        include_shared=False,
    )
    scores = await router.router.get_overlap_scores(token_ids, include_shared=False)
    emit_router_message(
        "from_router",
        "overlap_scores",
        token_ids=token_ids,
        scores=scores,
    )
    return scores


def overlap_scores(router: RouterCtx, token_ids: list[int]) -> dict:
    return router.run(_query_overlap_scores(router, token_ids))


def worker_overlap(scores: dict, worker_id: int) -> dict:
    return next(
        row for row in scores.get("workers", []) if row.get("worker_id") == worker_id
    )


def _worker_diagnostics(workers: Iterable[WorkerHandle]) -> str:
    diagnostics = []
    for worker in workers:
        returncode = worker.process.poll()
        status = "running" if returncode is None else f"exited ({returncode})"
        diagnostics.append(
            f"PID {worker.process.pid}: {status}\n{worker.tail(lines=80)}"
        )
    return "\n\n".join(diagnostics)


def wait_for_worker_ids(
    router: RouterCtx,
    count: int,
    workers: Iterable[WorkerHandle],
    timeout: float = 180.0,
) -> set[int]:
    deadline = time.monotonic() + timeout
    last_ids: set[int] = set()
    workers = tuple(workers)
    while time.monotonic() < deadline:
        for worker in workers:
            if worker.process.poll() is not None:
                raise RuntimeError(
                    f"Worker exited with {worker.process.returncode}.\n{worker.tail()}"
                )
        remaining = deadline - time.monotonic()
        try:
            last_ids = worker_ids(router, timeout=min(30.0, remaining))
        except concurrent.futures.TimeoutError:
            break
        if len(last_ids) >= count:
            return last_ids
        time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
    raise TimeoutError(
        f"Only workers {sorted(last_ids)} registered after {timeout}s.\n"
        f"{_worker_diagnostics(workers)}"
    )


def fill_worker(
    config: HarnessConfig,
    router: RouterCtx,
    worker_id: int,
) -> tuple[list[list[int]], dict[tuple[int, ...], list[int]]]:
    token_lists = make_fill_token_lists(config)
    outputs = {}
    for token_ids in token_lists:
        output_ids, _ = generate(
            config,
            router,
            token_ids,
            worker_id,
            max_tokens=config.max_output_tokens,
        )
        outputs[tuple(token_ids)] = output_ids
    return token_lists, outputs


def generate(
    config: HarnessConfig,
    router: RouterCtx,
    token_ids: list[int],
    worker_id: int,
    max_tokens: int = 8,
) -> tuple[list[int], list[dict]]:
    async def run_generation() -> tuple[list[int], list[dict]]:
        chunks: list[dict] = []
        stop_conditions = {"max_tokens": max_tokens, "ignore_eos": True}
        sampling_options = {"temperature": 0.0}
        emit_router_message(
            "to_router",
            "generate",
            token_ids=token_ids,
            worker_id=worker_id,
            stop_conditions=stop_conditions,
            sampling_options=sampling_options,
            response_buffer_size=0,
        )
        try:
            stream = await router.router.generate(
                token_ids=token_ids,
                model=config.model,
                stop_conditions=stop_conditions,
                sampling_options=sampling_options,
                worker_id=worker_id,
                response_buffer_size=0,
            )
            async for chunk in stream:
                chunks.append(chunk)
                emit_router_message(
                    "from_router",
                    "generation_chunk",
                    worker_id=worker_id,
                    chunk=chunk,
                )
        except BaseException as exc:
            emit_router_message(
                "from_router",
                "generation_exception",
                worker_id=worker_id,
                exception_type=type(exc).__name__,
                exception=str(exc),
            )
            raise
        emit_router_message(
            "from_router",
            "generation_complete",
            worker_id=worker_id,
            chunks=chunks,
        )
        output_ids = [
            token
            for chunk in chunks
            if isinstance(chunk, dict)
            for token in chunk.get("token_ids", [])
        ]
        return output_ids, chunks

    return router.run(run_generation(), timeout=180)


def start_generation(
    config: HarnessConfig,
    router: RouterCtx,
    token_ids: list[int],
    worker_id: int,
    max_tokens: int = 8,
) -> GenerationHandle:
    chunks: list[dict] = []
    first_chunk_times: list[float] = []

    async def consume() -> None:
        stop_conditions = {"max_tokens": max_tokens, "ignore_eos": True}
        sampling_options = {"temperature": 0.0}
        emit_router_message(
            "to_router",
            "generate",
            token_ids=token_ids,
            worker_id=worker_id,
            stop_conditions=stop_conditions,
            sampling_options=sampling_options,
            response_buffer_size=0,
        )
        try:
            stream = await router.router.generate(
                token_ids=token_ids,
                model=config.model,
                stop_conditions=stop_conditions,
                sampling_options=sampling_options,
                worker_id=worker_id,
                response_buffer_size=0,
            )
            async for chunk in stream:
                if chunk.get("token_ids") and not first_chunk_times:
                    first_chunk_times.append(time.monotonic())
                chunks.append(chunk)
                emit_router_message(
                    "from_router",
                    "generation_chunk",
                    worker_id=worker_id,
                    chunk=chunk,
                )
        except BaseException as exc:
            emit_router_message(
                "from_router",
                "generation_exception",
                worker_id=worker_id,
                exception_type=type(exc).__name__,
                exception=str(exc),
            )
            raise
        emit_router_message(
            "from_router",
            "generation_complete",
            worker_id=worker_id,
            chunks=chunks,
        )

    future = asyncio.run_coroutine_threadsafe(consume(), router.loop)
    return GenerationHandle(
        future=future,
        chunks=chunks,
        _first_chunk_times=first_chunk_times,
    )


def wait_for_host_pinned(
    router: RouterCtx,
    token_ids: list[int],
    worker_id: int,
    timeout: float = 90.0,
) -> dict:
    async def poll() -> dict:
        deadline = asyncio.get_running_loop().time() + timeout
        scores: dict = {}
        while asyncio.get_running_loop().time() < deadline:
            scores = await _query_overlap_scores(router, token_ids)
            for row in scores.get("workers", []):
                if (
                    row["worker_id"] == worker_id
                    and row.get("host_pinned_extension_blocks", 0) > 0
                ):
                    return row
            await asyncio.sleep(1)
        raise TimeoutError(
            f"Worker {worker_id} did not expose host-pinned extension blocks. "
            f"Last scores: {json.dumps(scores, indent=2)}"
        )

    return router.run(poll(), timeout=timeout + 5)


def is_host_only_overlap(row: dict) -> bool:
    return (
        row.get("device_blocks", 0) == 0
        and row.get("host_pinned_extension_blocks", 0) > 0
    )


def wait_for_host_only_candidate(
    router: RouterCtx,
    candidates: Iterable[list[int]],
    worker_id: int,
    timeout: float = 90.0,
) -> tuple[list[int], dict]:
    candidate_list = list(candidates)

    async def poll() -> tuple[list[int], dict]:
        deadline = asyncio.get_running_loop().time() + timeout
        last_scores: list[dict] = []
        while asyncio.get_running_loop().time() < deadline:
            last_scores = []
            for token_ids in candidate_list:
                scores = await _query_overlap_scores(router, token_ids)
                last_scores.append(scores)
                for row in scores.get("workers", []):
                    if row["worker_id"] == worker_id and is_host_only_overlap(row):
                        return token_ids, row
            await asyncio.sleep(1)
        raise TimeoutError(
            f"Worker {worker_id} did not expose a host-only filled prefix. "
            "Last scores: "
            f"{json.dumps(last_scores, indent=2)}"
        )

    return router.run(poll(), timeout=timeout + 5)


def wait_for_log(
    worker: WorkerHandle,
    patterns: tuple[str, ...],
    timeout: float = 60.0,
) -> str:
    deadline = time.monotonic() + timeout
    text = ""
    while time.monotonic() < deadline:
        if worker.process.poll() is not None:
            raise RuntimeError(
                f"Worker exited with {worker.process.returncode}.\n{worker.tail()}"
            )
        text = worker.log_text()
        if all(pattern in text for pattern in patterns):
            return text
        time.sleep(0.5)
    missing = [pattern for pattern in patterns if pattern not in text]
    raise TimeoutError(f"Missing worker log patterns {missing}.\n{worker.tail()}")


def wait_for_probe(
    worker: WorkerHandle,
    operation: str,
    predicate: Callable[[dict], bool] | None = None,
    timeout: float = 60.0,
    record_offset: int = 0,
) -> list[dict]:
    deadline = time.monotonic() + timeout
    records: list[dict] = []
    while time.monotonic() < deadline:
        if worker.process.poll() is not None:
            raise RuntimeError(
                f"Worker exited with {worker.process.returncode} while waiting "
                f"for probe {operation!r}.\n{worker.tail()}"
            )
        records = parse_probe_records(worker.log_text())
        for record in records[record_offset:]:
            if record.get("operation") != operation:
                continue
            if predicate is None or predicate(record):
                return records
        time.sleep(0.5)
    raise TimeoutError(
        f"Probe {operation!r} did not match after {timeout}s. "
        f"Parsed records: {records!r}.\n{worker.tail()}"
    )

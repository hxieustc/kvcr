# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import concurrent.futures
import ctypes
import dataclasses
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import helpers as harness_helpers
import msgspec
import pytest
import worker_entrypoint as worker_hooks
from _kvcr_test_utils import FakeNixlAgent
from helpers import (
    BLOCK_SIZE,
    FILL_PROMPTS,
    PROBE_PREFIX,
    ROUTER_MESSAGE_PREFIX,
    SUITE_DIR,
    WORKER_ENTRYPOINT,
    InteractionTrace,
    emit_router_message,
    fill_worker,
    is_host_only_overlap,
    make_worker_cmd,
    make_worker_env,
    parse_probe_records,
    parse_router_messages,
    resolve_harness_config,
    tokenize,
)
from vllm.v1.kv_offload.base import OffloadKey

from kvcr import KVCRBindings
from kvcr.config import (
    KVCRBackendConfigs,
    KVCRConfig,
    KVCRGuardConfig,
    LocalDramOptions,
)
from kvcr.runtime import progress as kvcr_progress
from kvcr.runtime.progress import _TransferRef
from kvcr.types import (
    BlockKey,
    MemoryRef,
    OpEntryResult,
    OpEntryStatus,
    PinRequestId,
    RegionDescriptor,
)

TEST_CONFIG = resolve_harness_config(
    {
        "model": "tests/model",
        "gpus": "4,5",
        "kv_event_ports": "24000,24001",
        "system_ports": "24010,24011",
        "fpm_ports": "24020,24021",
        "control_ports": "24030,24031",
    },
    {},
)
WORKERS = ((0, "A", "4"), (1, "B", "5"))


@pytest.fixture(autouse=True)
def _clear_framework_regions():
    worker_hooks._FRAMEWORK_REGIONS.clear()
    yield
    worker_hooks._FRAMEWORK_REGIONS.clear()


def _memory_descriptor(data: bytes) -> tuple[ctypes.Array, MemoryRef]:
    buffer = ctypes.create_string_buffer(data)
    # The first region is the unnamed pool KVCR is configured with.
    regions = worker_hooks._FRAMEWORK_REGIONS
    label = f"test-{len(regions)}" if regions else ""
    worker_hooks._FRAMEWORK_REGIONS.append(
        RegionDescriptor(addr=ctypes.addressof(buffer), size=len(data), label=label)
    )
    return buffer, MemoryRef(
        end_point_name="test-transport", label=label, element_index=0
    )


_DEFAULT_LOCAL_DRAM = ctypes.create_string_buffer(4096)


def _default_backend_configs() -> KVCRBackendConfigs:
    # KVCR requires at least one DRAM backend; provide one local pool.
    return KVCRBackendConfigs(
        framework_regions=list(worker_hooks._FRAMEWORK_REGIONS),
        local_dram=LocalDramOptions(
            [("", ctypes.addressof(_DEFAULT_LOCAL_DRAM), len(_DEFAULT_LOCAL_DRAM))]
        ),
    )


def _observable_kvcr(
    config: KVCRConfig | None = None,
    bindings: KVCRBindings | None = None,
    backend_configs: KVCRBackendConfigs | None = None,
    guard_config: KVCRGuardConfig | None = None,
    nixl_agent=None,
):
    regions = worker_hooks._FRAMEWORK_REGIONS
    config = config or KVCRConfig(
        pool_layouts=[(r.label, r.size) for r in regions[:1]] or [("", 4096)],
        nixl_agent_name="test-transport",
        nixl_listen_port=1,
    )
    bindings = bindings or KVCRBindings(
        request_pin=lambda keys: PinRequestId(0),
        poll_pin_results=lambda: (),
        release_pin=lambda pin_handle: True,
    )
    with patch.multiple(
        kvcr_progress,
        nixl_agent=lambda *_: nixl_agent or FakeNixlAgent(),
        nixl_agent_config=lambda **kwargs: kwargs,
    ):
        return worker_hooks.ObservableKVCR(
            config,
            bindings,
            backend_configs or _default_backend_configs(),
            guard_config,
        )


def test_descriptor_checksum_hashes_all_pool_segments_in_order():
    first_data = b"remote-kv-"
    second_data = b"block"
    first_buffer, first_descriptor = _memory_descriptor(first_data)
    second_buffer, second_descriptor = _memory_descriptor(second_data)

    assert (
        worker_hooks.descriptor_checksum([first_descriptor, second_descriptor])
        == hashlib.sha256(first_data + second_data).hexdigest()
    )
    assert first_buffer.raw.startswith(first_data)
    assert second_buffer.raw.startswith(second_data)


def test_checksum_pinning_emits_source_digest(monkeypatch):
    key = OffloadKey(b"key")
    data = b"source-kv"
    buffer, descriptor = _memory_descriptor(data)

    class FakePinning:
        def poll_pin_results(self):
            return [(PinRequestId(3), ("pin", {key: [descriptor]}))]

    emitted = []
    monkeypatch.setattr(
        worker_hooks,
        "emit",
        lambda operation, **fields: emitted.append({"operation": operation, **fields}),
    )
    delegate = FakePinning()
    pinning = worker_hooks.ChecksumPinning(delegate.poll_pin_results)

    assert pinning.poll_pin_results() == [
        (PinRequestId(3), ("pin", {key: [descriptor]}))
    ]
    assert emitted == [
        {
            "operation": "source_checksum",
            "key": key.hex(),
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    ]
    assert buffer.raw.startswith(data)


def test_observable_kvcr_emits_source_checksum_from_pin_results(monkeypatch):
    key = BlockKey(b"key")
    data = b"callback-source-kv"
    buffer, descriptor = _memory_descriptor(data)
    completed = [(PinRequestId(3), ("pin", {key: [descriptor]}))]

    def poll_pin_results():
        results = completed[:]
        completed.clear()
        return results

    emitted = []
    monkeypatch.setattr(
        worker_hooks,
        "emit",
        lambda operation, **fields: emitted.append({"operation": operation, **fields}),
    )
    kvcr = _observable_kvcr(
        bindings=KVCRBindings(
            request_pin=lambda keys: PinRequestId(3),
            poll_pin_results=poll_pin_results,
            release_pin=lambda pin_handle: True,
        ),
    )
    emitted.clear()

    list(kvcr.poll_completed())

    assert emitted == [
        {
            "operation": "source_checksum",
            "key": key.hex(),
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    ]
    assert buffer.raw.startswith(data)


def test_observable_kvcr_uses_resolved_local_dram_for_source_checksums(monkeypatch):
    key = BlockKey(b"key")
    data = b"service-source-kv"
    buffer, descriptor = _memory_descriptor(data)
    submitted = []
    emitted = []
    addr = ctypes.addressof(buffer)
    config = KVCRConfig(
        pool_layouts=[("", len(data))],
        nixl_agent_name="test-transport",
        nixl_listen_port=1,
    )

    def initialize_kvcr(self, actual_config, bindings, backend_configs, guard_config):
        assert backend_configs.local_dram is None
        assert guard_config is None
        self._core = SimpleNamespace(
            config=actual_config,
            _local_dram=SimpleNamespace(
                _pools=SimpleNamespace(
                    memory_regions=[
                        RegionDescriptor(
                            addr=addr,
                            size=len(data),
                        )
                    ]
                )
            ),
            _progress=SimpleNamespace(submit=submitted.append),
        )

    monkeypatch.setattr(worker_hooks.KVCR, "__init__", initialize_kvcr)
    monkeypatch.setattr(
        worker_hooks,
        "emit",
        lambda operation, **fields: emitted.append({"operation": operation, **fields}),
    )
    kvcr = worker_hooks.ObservableKVCR(
        config,
        KVCRBindings(
            request_pin=lambda keys: PinRequestId(0),
            poll_pin_results=lambda: (),
            release_pin=lambda pin_handle: True,
        ),
        KVCRBackendConfigs(),
    )
    emitted.clear()
    # A deposit copy lands the key's block in KVCR-owned G2.
    operation = SimpleNamespace(
        deposit_op=object(),
        deliver_op_id=None,
        ordered_keys=(key,),
        local_indices=((0,),),
        dst_descriptors=(
            _TransferRef(end_point_name="test", element_index=0, framework=False),
        ),
    )

    kvcr._core._progress.submit(operation)
    assert submitted == [operation]
    assert emitted == []

    monkeypatch.setattr(
        worker_hooks.KVCR,
        "poll_completed",
        lambda self: [
            (1, {key: OpEntryResult(status=OpEntryStatus.SUCCESS)}),
        ],
    )
    list(kvcr.poll_completed())

    assert [e for e in emitted if e["operation"] == "source_checksum"] == [
        {
            "operation": "source_checksum",
            "key": key.hex(),
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "region": "kvcr_g2",
        }
    ]
    assert buffer.raw.startswith(data)


def test_observable_progress_submit_ignores_operations_without_a_prefix(monkeypatch):
    """Only source writes carry a completed prefix.

    A local copy reaches the progress loop with no completed_count, and the
    observer has to hand it on rather than fail reading a field it never has.
    """
    submitted = []
    monkeypatch.setattr(
        kvcr_progress._KVCRProgress,
        "submit",
        lambda self, op: submitted.append(op),
    )
    emitted = []
    monkeypatch.setattr(
        worker_hooks,
        "emit",
        lambda operation, **fields: emitted.append(operation),
    )
    buffer, descriptor = _memory_descriptor(b"local-kv")
    kvcr = _observable_kvcr(
        config=KVCRConfig(
            pool_layouts=[("", len(b"local-kv"))],
            nixl_agent_name="test-transport",
            nixl_listen_port=1,
        ),
        nixl_agent=FakeNixlAgent(),
        backend_configs=KVCRBackendConfigs(
            local_dram=LocalDramOptions(
                pools=[("", ctypes.addressof(buffer), len(b"local-kv"))],
                backend="UCX",
            ),
        ),
    )
    emitted.clear()

    local_copy = SimpleNamespace(ordered_keys=(BlockKey(b"key"),))
    kvcr._core._progress.submit(local_copy)

    assert submitted == [local_copy]
    assert emitted == []
    assert buffer.raw.startswith(b"local-kv")


def test_observable_kvcr_emits_destination_checksum_after_success(monkeypatch):
    key = OffloadKey(b"key")
    data = b"destination-kv"
    buffer, descriptor = _memory_descriptor(data)
    emitted = []
    monkeypatch.setattr(
        worker_hooks.KVCR,
        "deliver",
        lambda self, blocks, request_id=None: 9,
    )
    monkeypatch.setattr(
        worker_hooks.KVCR,
        "poll_completed",
        lambda self: [(9, {key: OpEntryResult(OpEntryStatus.SUCCESS)})],
    )
    monkeypatch.setattr(
        worker_hooks,
        "emit",
        lambda operation, **fields: emitted.append({"operation": operation, **fields}),
    )
    kvcr = _observable_kvcr()

    assert kvcr.deliver({key: [descriptor]}) == 9
    assert list(kvcr.poll_completed()) == [
        (9, {key: OpEntryResult(OpEntryStatus.SUCCESS)})
    ]

    checksum = next(
        record for record in emitted if record["operation"] == "destination_checksum"
    )
    assert checksum == {
        "operation": "destination_checksum",
        "key": key.hex(),
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "op_handle": 9,
    }
    assert buffer.raw.startswith(data)


def _json_option(command: list[str], option: str) -> dict:
    return json.loads(command[command.index(option) + 1])


def _live_router_context(runtime):
    loop = asyncio.new_event_loop()

    async def router_activity():
        while True:
            await asyncio.sleep(0.05)

    loop.create_task(router_activity())
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    return harness_helpers.RouterCtx(loop, thread, runtime, object())


def test_interaction_trace_numbers_steps_and_sorts_details(capsys):
    trace = InteractionTrace()

    trace.emit(
        "Starting Worker A",
        worker="A",
        gpu=2,
        control_endpoint="tcp://127.0.0.1:23280",
    )
    trace.emit("Router discovered worker", worker_id=42)

    assert capsys.readouterr().out.splitlines() == [
        (
            "[KVCR E2E 01] Starting Worker A: "
            "control_endpoint=tcp://127.0.0.1:23280 gpu=2 worker=A"
        ),
        "[KVCR E2E 02] Router discovered worker: worker_id=42",
    ]


def test_router_messages_are_structured_and_parseable(capsys):
    emit_router_message(
        "to_router",
        "generate",
        worker_id=7,
        token_ids=[1, 2],
    )

    output = capsys.readouterr().out
    assert output.startswith(ROUTER_MESSAGE_PREFIX)
    assert parse_router_messages(output) == [
        {
            "direction": "to_router",
            "message": "generate",
            "token_ids": [1, 2],
            "worker_id": 7,
        }
    ]


def test_worker_cache_geometry_matches_model_limit():
    import math

    prompt_tokens = (
        TEST_CONFIG.isl_blocks * TEST_CONFIG.block_size + TEST_CONFIG.block_size // 2
    )
    expected_num_gpu_blocks = (
        math.ceil((prompt_tokens + TEST_CONFIG.max_output_tokens) / BLOCK_SIZE) + 1
    )
    expected_max_model_len = (expected_num_gpu_blocks - 1) * BLOCK_SIZE
    command = make_worker_cmd(TEST_CONFIG, 0)
    assert command[command.index("--max-model-len") + 1] == str(expected_max_model_len)
    assert command[command.index("--num-gpu-blocks-override") + 1] == str(
        expected_num_gpu_blocks
    )


def test_fill_prompts_are_long_and_fit_generated_tokens():
    assert all("Question:" in prompt for prompt in FILL_PROMPTS)
    assert all("?" in prompt for prompt in FILL_PROMPTS)
    assert all(prompt.endswith("Answer:") for prompt in FILL_PROMPTS)
    assert "Which type of encryption uses a shared secret key?" in FILL_PROMPTS[0]
    harness_helpers.validate_prompt_geometry([58, 56, 53])


def test_tokenizer_is_cached_per_model(monkeypatch):
    calls = []

    class FakeAutoTokenizer:
        @classmethod
        def from_pretrained(cls, model):
            calls.append(model)
            return object()

    monkeypatch.setattr("transformers.AutoTokenizer", FakeAutoTokenizer)
    harness_helpers._load_tokenizer.cache_clear()

    first = harness_helpers._load_tokenizer("model-a")
    second = harness_helpers._load_tokenizer("model-a")

    assert first is second
    assert calls == ["model-a"]


def test_tokenize_and_decode_use_configured_model(monkeypatch):
    calls = []

    class FakeTokenizer:
        def encode(self, text, add_special_tokens):
            calls.append(("encode", text, add_special_tokens))
            return [1, 2]

        def decode(self, token_ids, skip_special_tokens):
            calls.append(("decode", token_ids, skip_special_tokens))
            return "decoded"

    monkeypatch.setattr(
        harness_helpers,
        "_load_tokenizer",
        lambda model: FakeTokenizer(),
        raising=False,
    )

    assert tokenize(TEST_CONFIG, "prompt") == [1, 2]
    assert harness_helpers.decode_tokens(TEST_CONFIG, [1, 2]) == "decoded"
    assert calls == [
        ("encode", "prompt", False),
        ("decode", [1, 2], True),
    ]


def test_generation_comparison_prints_readable_result(capfd):
    harness_helpers.print_generation_comparison(
        prompt="Which body does the Moon orbit?",
        worker_a_output="Earth.",
        worker_b_output="Earth.",
    )

    assert capfd.readouterr().out == (
        "=== KVCR HUMAN-READABLE RESULT ===\n"
        "Prompt:\n"
        "Which body does the Moon orbit?\n"
        "Worker A output (local baseline):\n"
        "Earth.\n"
        "Worker B output (remote KV reuse):\n"
        "Earth.\n"
        "=== END KVCR HUMAN-READABLE RESULT ===\n"
    )


def test_fill_worker_returns_prompts_and_eight_token_local_baselines(monkeypatch):
    token_lists = [[index] * (3 * BLOCK_SIZE) for index in range(len(FILL_PROMPTS))]
    output_lists = [[index] * 8 for index in range(len(FILL_PROMPTS))]
    generated = []
    monkeypatch.setattr(
        harness_helpers,
        "make_fill_token_lists",
        lambda config: token_lists,
    )

    def fake_generate(config, router, token_ids, worker_id, max_tokens):
        assert config is TEST_CONFIG
        output_ids = output_lists[len(generated)]
        generated.append((token_ids, worker_id, max_tokens))
        return output_ids, []

    monkeypatch.setattr(
        harness_helpers,
        "generate",
        fake_generate,
    )

    returned_prompts, returned_outputs = fill_worker(TEST_CONFIG, object(), 42)

    assert returned_prompts == token_lists
    assert returned_outputs == {
        tuple(token_ids): output_ids
        for token_ids, output_ids in zip(token_lists, output_lists)
    }
    assert [call[0] for call in generated] == token_lists
    assert all(
        returned_prompts[index] is generated[index][0]
        for index in range(len(returned_prompts))
    )
    assert all(call[1:] == (42, TEST_CONFIG.max_output_tokens) for call in generated)


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"device_blocks": 0, "host_pinned_extension_blocks": 1}, True),
        ({"device_blocks": 1, "host_pinned_extension_blocks": 1}, False),
        ({"device_blocks": 0, "host_pinned_extension_blocks": 0}, False),
    ],
)
def test_host_only_overlap_requires_zero_device_and_positive_cpu_extension(
    row, expected
):
    assert is_host_only_overlap(row) is expected


def test_harness_uses_expected_gpus_and_unique_ports():
    assert TEST_CONFIG.gpu_indices == (4, 5)

    port_groups = (
        TEST_CONFIG.control_ports,
        TEST_CONFIG.fpm_ports,
        TEST_CONFIG.kv_event_ports,
        TEST_CONFIG.system_ports,
    )
    ports = [port for group in port_groups for port in group]
    assert len(ports) == len(set(ports))
    assert all(port > 0 for port in TEST_CONFIG.control_ports)


def test_dynamo_environment_uses_required_file_backend():
    assert "NATS_SERVER" not in os.environ
    assert os.environ["DYN_REQUEST_PLANE"] == "tcp"
    assert os.environ["DYN_EVENT_PLANE"] == "zmq"
    assert os.environ["DYN_DISCOVERY_BACKEND"] == "file"
    discovery_path = Path(os.environ["DYN_FILE_KV"])
    assert discovery_path.parent == Path("/tmp")
    assert discovery_path.name.startswith("dynamo_store_kv_")
    assert discovery_path.is_dir()


@pytest.mark.parametrize("worker", WORKERS, ids=("worker-a", "worker-b"))
def test_worker_environment_is_deterministic(monkeypatch, worker):
    worker_index, worker_name, gpu_index = worker
    monkeypatch.setenv("NATS_SERVER", "nats://unwanted")

    env = make_worker_env(TEST_CONFIG, worker_index, worker_name)

    assert env["CUDA_VISIBLE_DEVICES"] == gpu_index
    assert env["KVCR_TEST_WORKER"] == worker_name
    assert env["KVCR_TEST_REMOTE_WORKER"] == ("B" if worker_name == "A" else "A")
    assert env["KVCR_TEST_CONTROL_ENDPOINT"] == (
        f"tcp://127.0.0.1:{TEST_CONFIG.control_ports[worker_index]}"
    )
    assert env["KVCR_TEST_REMOTE_CONTROL_ENDPOINT"] == (
        f"tcp://127.0.0.1:{TEST_CONFIG.control_ports[1 - worker_index]}"
    )
    assert env["NCCL_P2P_DISABLE"] == "1"
    assert env["VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES"] == "1"
    assert env["VLLM_WORKER_MULTIPROC_METHOD"] == "fork"
    assert env["PYTHONHASHSEED"] == "0"
    assert env["PATH"].split(os.pathsep)[0] == str(TEST_CONFIG.python.parent)
    pythonpath = env["PYTHONPATH"].split(os.pathsep)
    assert pythonpath[0] == str(SUITE_DIR)
    assert pythonpath[1] == str(TEST_CONFIG.vllm_dir)
    assert "NATS_SERVER" not in env


@pytest.mark.parametrize("worker", WORKERS, ids=("worker-a", "worker-b"))
def test_worker_command_configures_tiering_and_events(worker):
    worker_index, _, _ = worker
    command = make_worker_cmd(TEST_CONFIG, worker_index)

    assert command[:2] == [str(TEST_CONFIG.python), str(WORKER_ENTRYPOINT)]
    assert command[command.index("--model") + 1] == TEST_CONFIG.model
    assert "--enforce-eager" in command
    import math

    prompt_tokens = (
        TEST_CONFIG.isl_blocks * TEST_CONFIG.block_size + TEST_CONFIG.block_size // 2
    )
    expected_num_gpu_blocks = (
        math.ceil((prompt_tokens + TEST_CONFIG.max_output_tokens) / BLOCK_SIZE) + 1
    )
    expected_max_model_len = (expected_num_gpu_blocks - 1) * BLOCK_SIZE
    assert command[command.index("--max-model-len") + 1] == str(expected_max_model_len)
    assert command[command.index("--block-size") + 1] == str(BLOCK_SIZE)
    assert command[command.index("--gpu-memory-utilization") + 1] == "0.1"
    assert command[command.index("--num-gpu-blocks-override") + 1] == str(
        expected_num_gpu_blocks
    )

    events = _json_option(command, "--kv-events-config")
    assert events["endpoint"] == (f"tcp://*:{TEST_CONFIG.kv_event_ports[worker_index]}")
    assert events["enable_kv_cache_events"] is True

    transfer = _json_option(command, "--kv-transfer-config")
    assert transfer["kv_connector"] == "OffloadingConnector"
    assert transfer["kv_role"] == "kv_both"
    extra = transfer["kv_connector_extra_config"]
    assert extra["spec_name"] == "TieringOffloadingSpec"
    assert extra["cpu_bytes_to_use"] == 100_000_000
    assert extra["self_describing_kv_events"] is True
    assert extra["secondary_tiers"] == [
        {
            "type": "kvcr",
            "router_capabilities": ["router_hint"],
            "control_host": "0.0.0.0",
            "control_ports": [TEST_CONFIG.control_ports[worker_index]],
            "control_advertise_host": "127.0.0.1",
            "eager_ctrl_connect": True,
            "policy": "fifo",
        }
    ]


def test_worker_command_configures_kvcr_service_socket():
    config = dataclasses.replace(
        TEST_CONFIG,
        kvcr_service_socket="/tmp/kvcr.sock",
    )
    command = make_worker_cmd(config, 0)

    transfer = _json_option(command, "--kv-transfer-config")
    [tier] = transfer["kv_connector_extra_config"]["secondary_tiers"]
    assert tier["kvcr_service_socket_path"] == "/tmp/kvcr.sock"
    assert tier["compatibility_digest"] == TEST_CONFIG.model


def test_parse_probe_records_ignores_normal_logs():
    text = "\n".join(
        (
            "ordinary startup log",
            f'{PROBE_PREFIX}{{"operation":"submit_hint","worker":"B"}}',
            f"timestamped noise {PROBE_PREFIX}{{}}",
            "ordinary shutdown log",
        )
    )

    assert parse_probe_records(text) == [{"operation": "submit_hint", "worker": "B"}]


def test_parse_probe_records_accepts_engine_core_prefix():
    text = (
        "(EngineCore pid=1037994) KVCR_TEST_EVENT "
        '{"operation":"submit_hint","worker":"B"}'
    )

    assert parse_probe_records(text) == [{"operation": "submit_hint", "worker": "B"}]


def test_probe_parser_ignores_malformed_and_partial_json():
    text = "\n".join(
        (
            f'{PROBE_PREFIX}{{"operation":"submit_hint"}}',
            f"{PROBE_PREFIX}{{not-json}}",
            f'{PROBE_PREFIX}{{"operation":',
        )
    )

    assert parse_probe_records(text) == [{"operation": "submit_hint"}]


def test_router_parser_ignores_malformed_and_partial_json():
    text = "\n".join(
        (
            f'{ROUTER_MESSAGE_PREFIX}{{"message":"generate"}}',
            f"{ROUTER_MESSAGE_PREFIX}{{not-json}}",
        )
    )

    assert parse_router_messages(text) == [{"message": "generate"}]


def test_worker_handle_reads_log_and_returns_bounded_tail(tmp_path):
    log_path = tmp_path / "worker.log"
    log_file = log_path.open("w")
    try:
        log_file.write("first\nsecond\nthird\n")
        process = SimpleNamespace(poll=lambda: None)
        worker = harness_helpers.WorkerHandle(process, log_path, log_file)

        assert worker.log_text() == "first\nsecond\nthird\n"
        assert worker.tail(lines=2) == "second\nthird"
    finally:
        log_file.close()


def test_worker_handle_mirrors_router_messages_once(tmp_path, capsys):
    log_path = tmp_path / "worker.log"
    log_file = log_path.open("w")
    try:
        message = ROUTER_MESSAGE_PREFIX + (
            '{"direction":"from_router","message":"worker_request"}'
        )
        log_file.write(message + "\n")
        process = SimpleNamespace(poll=lambda: None)
        worker = harness_helpers.WorkerHandle(process, log_path, log_file)

        worker.log_text()
        worker.log_text()

        assert capsys.readouterr().out.splitlines() == [message]
    finally:
        log_file.close()


def test_worker_handle_mirrors_peer_messages_once(tmp_path, capsys):
    log_path = tmp_path / "worker.log"
    log_file = log_path.open("w")
    try:
        message = harness_helpers.PEER_MESSAGE_PREFIX + (
            '{"direction":"send","message_type":"start_write",'
            '"remote_worker":"A","worker":"B"}'
        )
        log_file.write(message + "\n")
        process = SimpleNamespace(poll=lambda: None)
        worker = harness_helpers.WorkerHandle(process, log_path, log_file)

        worker.log_text()
        worker.log_text()

        assert capsys.readouterr().out.splitlines() == [message]
    finally:
        log_file.close()


def test_worker_close_terminates_process_group_and_closes_log(monkeypatch, tmp_path):
    signals = []

    def killpg(pgid, sig):
        signals.append((pgid, sig))
        if sig == 0:
            raise ProcessLookupError

    process = SimpleNamespace(
        pid=123,
        returncode=None,
        poll=lambda: None,
        wait=lambda timeout: 0,
    )
    monkeypatch.setattr(os, "killpg", killpg)
    log_path = tmp_path / "worker.log"
    log_file = log_path.open("w")
    worker = harness_helpers.WorkerHandle(process, log_path, log_file)

    try:
        worker.close(timeout=0.1)
    finally:
        if not log_file.closed:
            log_file.close()

    assert signals == [(123, signal.SIGTERM), (123, 0)]
    assert log_file.closed


def test_worker_close_kills_process_group_after_timeout(monkeypatch, tmp_path):
    signals = []
    waits = []

    def wait(timeout):
        waits.append(timeout)
        if len(waits) == 1:
            raise subprocess.TimeoutExpired("worker", timeout)
        return 0

    process = SimpleNamespace(
        pid=123,
        returncode=None,
        poll=lambda: None,
        wait=wait,
    )
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: signals.append((pgid, sig)))
    log_path = tmp_path / "worker.log"
    log_file = log_path.open("w")
    worker = harness_helpers.WorkerHandle(process, log_path, log_file)

    try:
        worker.close(timeout=0.1)
    finally:
        if not log_file.closed:
            log_file.close()

    assert signals == [
        (123, signal.SIGTERM),
        (123, 0),
        (123, signal.SIGKILL),
    ]
    assert waits == [0.1, 10]
    assert log_file.closed


def test_worker_close_kills_child_group_after_root_already_exited(
    monkeypatch, tmp_path
):
    signals = []

    def unexpected_wait(timeout):
        raise AssertionError("exited root should not be waited again")

    process = SimpleNamespace(
        pid=123,
        returncode=0,
        poll=lambda: 0,
        wait=unexpected_wait,
    )
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: signals.append((pgid, sig)))
    log_path = tmp_path / "worker.log"
    log_file = log_path.open("w")
    worker = harness_helpers.WorkerHandle(process, log_path, log_file)

    try:
        worker.close(timeout=0.1)
    finally:
        if not log_file.closed:
            log_file.close()

    assert signals == [
        (123, signal.SIGTERM),
        (123, 0),
        (123, signal.SIGKILL),
    ]
    assert log_file.closed


def test_worker_close_kills_surviving_group_after_root_exits(monkeypatch, tmp_path):
    signals = []
    waits = []
    process = SimpleNamespace(
        pid=123,
        returncode=None,
        poll=lambda: None,
        wait=lambda timeout: waits.append(timeout),
    )
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: signals.append((pgid, sig)))
    log_path = tmp_path / "worker.log"
    log_file = log_path.open("w")
    worker = harness_helpers.WorkerHandle(process, log_path, log_file)

    try:
        worker.close(timeout=0.1)
    finally:
        if not log_file.closed:
            log_file.close()

    assert signals == [
        (123, signal.SIGTERM),
        (123, 0),
        (123, signal.SIGKILL),
    ]
    assert waits == [0.1]
    assert log_file.closed


def test_start_worker_creates_new_process_session(monkeypatch, tmp_path):
    kwargs = {}

    def popen(command, **options):
        kwargs.update(options)
        return SimpleNamespace(pid=123)

    monkeypatch.setattr(harness_helpers.subprocess, "Popen", popen)
    worker = harness_helpers.start_worker(
        TEST_CONFIG,
        0,
        "A",
        tmp_path / "worker.log",
    )
    try:
        assert kwargs["start_new_session"] is True
        assert kwargs["cwd"] == TEST_CONFIG.vllm_dir
        assert kwargs["env"]["DYN_SYSTEM_PORT"] == "24010"
        assert kwargs["env"]["DYN_FORWARDPASS_METRIC_PORT"] == "24020"
    finally:
        worker.log_file.close()


def test_router_run_cancels_timed_out_coroutine():
    cancelled = threading.Event()
    runtime = SimpleNamespace(shutdown=lambda: None)
    context = _live_router_context(runtime)

    async def never_finishes():
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    try:
        with pytest.raises(concurrent.futures.TimeoutError):
            context.run(never_finishes(), timeout=0.1)
        assert cancelled.wait(timeout=1)
    finally:
        context.close()


def test_router_close_shuts_down_runtime_and_loop():
    calls = []
    runtime = SimpleNamespace(shutdown=lambda: calls.append("shutdown"))
    context = _live_router_context(runtime)

    context.close()

    assert calls == ["shutdown"]
    assert not context.thread.is_alive()
    assert context.loop.is_closed()


def test_build_router_failure_shuts_down_runtime_and_loop(monkeypatch):
    runtimes = []
    threads = []
    real_thread = threading.Thread
    llm_module = ModuleType("dynamo.llm")
    runtime_module = ModuleType("dynamo.runtime")

    class FakeRuntime:
        def __init__(self, *args, **kwargs):
            self.shutdown_called = False
            runtimes.append(self)

        def endpoint(self, name):
            return name

        def shutdown(self):
            self.shutdown_called = True

    class FakeConfig:
        def __init__(self, **kwargs):
            pass

    def failing_router(**kwargs):
        raise RuntimeError("router boot failed")

    def record_thread(*args, **kwargs):
        thread = real_thread(*args, **kwargs)
        threads.append(thread)
        return thread

    llm_module.KvRouter = failing_router
    llm_module.KvRouterConfig = FakeConfig
    runtime_module.DistributedRuntime = FakeRuntime
    monkeypatch.setitem(sys.modules, "dynamo.llm", llm_module)
    monkeypatch.setitem(sys.modules, "dynamo.runtime", runtime_module)
    monkeypatch.setattr(harness_helpers.threading, "Thread", record_thread)

    with pytest.raises(RuntimeError, match="router boot failed"):
        harness_helpers.build_router(timeout=1)

    assert runtimes[0].shutdown_called
    assert not threads[0].is_alive()


def test_wait_for_host_only_candidate_selects_observed_cpu_prefix():
    class FakeRouter:
        async def get_overlap_scores(self, token_ids, include_shared):
            host_extension = 1 if token_ids == [2] else 0
            return {
                "workers": [
                    {
                        "worker_id": 7,
                        "device_blocks": 0,
                        "host_pinned_extension_blocks": host_extension,
                    }
                ]
            }

    context = SimpleNamespace(
        router=FakeRouter(),
        run=lambda coroutine, timeout: asyncio.run(coroutine),
    )

    token_ids, row = harness_helpers.wait_for_host_only_candidate(
        context,
        ([1], [2], [3]),
        worker_id=7,
        timeout=0.1,
    )

    assert token_ids == [2]
    assert row["host_pinned_extension_blocks"] == 1


def test_wait_for_probe_applies_predicate_to_matching_records(tmp_path):
    log_path = tmp_path / "worker.log"
    log_file = log_path.open("w")
    try:
        log_file.write(
            "\n".join(
                (
                    f'{PROBE_PREFIX}{{"operation":"deliver","worker":"A"}}',
                    f'{PROBE_PREFIX}{{"operation":"deliver","worker":"B"}}',
                )
            )
        )
        process = SimpleNamespace(poll=lambda: None)
        worker = harness_helpers.WorkerHandle(process, log_path, log_file)

        records = harness_helpers.wait_for_probe(
            worker,
            "deliver",
            predicate=lambda item: item["worker"] == "B",
            timeout=0.1,
        )

        assert records == [
            {"operation": "deliver", "worker": "A"},
            {"operation": "deliver", "worker": "B"},
        ]
    finally:
        log_file.close()


def test_wait_for_worker_ids_bounds_query_and_reports_workers(monkeypatch, tmp_path):
    query_timeouts = []

    def no_worker_ids(router, timeout=30):
        query_timeouts.append(timeout)
        return set()

    monkeypatch.setattr(harness_helpers, "worker_ids", no_worker_ids)
    log_path = tmp_path / "worker.log"
    log_path.write_text("bounded worker tail")
    log_file = log_path.open("a")
    process = SimpleNamespace(pid=321, returncode=None, poll=lambda: None)
    worker = harness_helpers.WorkerHandle(process, log_path, log_file)
    try:
        with pytest.raises(TimeoutError) as exc_info:
            harness_helpers.wait_for_worker_ids(object(), 1, [worker], timeout=0.01)
        message = str(exc_info.value)
        assert query_timeouts[0] <= 0.01
        assert "PID 321" in message
        assert "running" in message
        assert "bounded worker tail" in message
    finally:
        log_file.close()


def test_worker_entrypoint_import_has_no_runtime_side_effects(monkeypatch):
    monkeypatch.setenv("HOME", "/tmp")
    monkeypatch.setenv("XDG_CACHE_HOME", "/tmp")

    from vllm.v1.kv_offload.tiering.kvcr import manager as kvcr_manager

    original_kvcr = kvcr_manager.KVCR
    monkeypatch.delitem(sys.modules, "worker_entrypoint", raising=False)
    monkeypatch.delitem(sys.modules, "dynamo.vllm.main", raising=False)

    import worker_entrypoint

    assert kvcr_manager.KVCR is original_kvcr
    assert "dynamo.vllm.main" not in sys.modules
    assert worker_entrypoint.PROBE_PREFIX is PROBE_PREFIX


def test_sitecustomize_installs_spawned_engine_bridges(monkeypatch):
    from vllm.v1.kv_offload.tiering.kvcr import manager as kvcr_manager

    original_kvcr = kvcr_manager.KVCR
    original_control = kvcr_manager.ZmqPeerControlChannel
    monkeypatch.setenv("KVCR_TEST_WORKER", "A")
    monkeypatch.delitem(sys.modules, "sitecustomize", raising=False)
    try:
        import sitecustomize  # noqa: F401
        import worker_entrypoint

        assert kvcr_manager.KVCR is worker_entrypoint.ObservableKVCR
        assert (
            kvcr_manager.ZmqPeerControlChannel
            is worker_entrypoint.ObservableControlChannel
        )
    finally:
        kvcr_manager.KVCR = original_kvcr
        kvcr_manager.ZmqPeerControlChannel = original_control


def test_run_worker_patches_kvcr_before_calling_dynamo(monkeypatch):
    import worker_entrypoint
    from vllm.v1.kv_offload.tiering.kvcr import manager as kvcr_manager

    monkeypatch.setattr(kvcr_manager, "KVCR", kvcr_manager.KVCR)
    calls = []
    dynamo_module = ModuleType("dynamo")
    dynamo_module.__path__ = []
    dynamo_vllm_module = ModuleType("dynamo.vllm")
    dynamo_vllm_module.__path__ = []
    main_module = ModuleType("dynamo.vllm.main")
    handlers_module = ModuleType("dynamo.vllm.handlers")
    handlers_module.build_sampling_params = lambda request: request

    class FakeAsyncLLM:
        @classmethod
        def from_vllm_config(cls):
            return os.environ["VLLM_WORKER_MULTIPROC_METHOD"]

    def fake_main():
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        calls.append(
            (
                kvcr_manager.KVCR,
                FakeAsyncLLM.from_vllm_config(),
            )
        )

    original_factory = FakeAsyncLLM.__dict__["from_vllm_config"]
    main_module.AsyncLLM = FakeAsyncLLM
    main_module.main = fake_main
    monkeypatch.setitem(sys.modules, "dynamo", dynamo_module)
    monkeypatch.setitem(sys.modules, "dynamo.vllm", dynamo_vllm_module)
    monkeypatch.setitem(sys.modules, "dynamo.vllm.main", main_module)
    monkeypatch.setitem(sys.modules, "dynamo.vllm.handlers", handlers_module)

    try:
        worker_entrypoint.run_worker()
    finally:
        FakeAsyncLLM.from_vllm_config = original_factory

    assert calls == [(worker_entrypoint.ObservableKVCR, "fork")]


def test_fork_launch_bridge_is_idempotent(monkeypatch):
    import worker_entrypoint

    class FakeAsyncLLM:
        @classmethod
        def from_vllm_config(cls):
            return os.environ["VLLM_WORKER_MULTIPROC_METHOD"]

    original_factory = FakeAsyncLLM.__dict__["from_vllm_config"]
    try:
        returned_original = worker_entrypoint.install_kvcr_test_fork_bridge(
            FakeAsyncLLM
        )
        installed_factory = FakeAsyncLLM.__dict__["from_vllm_config"]
        returned_again = worker_entrypoint.install_kvcr_test_fork_bridge(FakeAsyncLLM)
        monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

        assert FakeAsyncLLM.from_vllm_config() == "fork"
        assert returned_original is original_factory
        assert returned_again is original_factory
        assert FakeAsyncLLM.__dict__["from_vllm_config"] is installed_factory
    finally:
        FakeAsyncLLM.from_vllm_config = original_factory


def test_router_decision_probe_emits_router_hint(monkeypatch, capsys):
    import worker_entrypoint

    monkeypatch.setenv("KVCR_TEST_WORKER", "test-worker")

    def build_sampling_params(request):
        return "sampling-params"

    handlers = SimpleNamespace(build_sampling_params=build_sampling_params)
    worker_entrypoint.install_router_decision_probe(handlers)
    plan = {
        "source_control_endpoint": "tcp://127.0.0.1:23280",
        "block_hashes": [11, 22],
        "target_cached_prefix_blocks": 0,
    }
    request = {
        "kv_hint": {
            "actions": [
                {
                    "action_type": "kv.fetch",
                    "payload": plan,
                }
            ]
        }
    }

    assert handlers.build_sampling_params(request) == "sampling-params"
    record = parse_probe_records(capsys.readouterr().out)[0]
    assert record == {
        "operation": "router_decision",
        "worker": "test-worker",
        "plan": plan,
        "no_plan_reason": None,
    }


def test_observable_kvcr_constructor_delegates_and_emits(monkeypatch, capsys):
    monkeypatch.setenv("KVCR_TEST_WORKER", "A")

    pinning = SimpleNamespace(
        request_pin=lambda keys: PinRequestId(0),
        poll_pin_results=lambda: (),
        release_pin=lambda pin_handle: True,
    )
    control = SimpleNamespace(
        endpoint="tcp://127.0.0.1:22480",
        recv=lambda: [],
        wait_for_input=lambda wake_fd, timeout: False,
    )
    config = KVCRConfig(
        pool_layouts=[("", 4096)],
        nixl_agent_name="transport-a",
        nixl_listen_port=1,
    )
    observable = _observable_kvcr(
        config,
        KVCRBindings(
            request_pin=pinning.request_pin,
            poll_pin_results=pinning.poll_pin_results,
            release_pin=pinning.release_pin,
            framework_control=control,
        ),
    )

    assert observable.config.nixl_agent_name == "transport-a"
    assert observable.config is config
    assert observable._core.framework_control is control
    assert parse_probe_records(capsys.readouterr().out) == [
        {
            "operation": "init",
            "worker": "A",
            "endpoint_name": "transport-a",
            "control_endpoint": "tcp://127.0.0.1:22480",
            "kvcr_pid": os.getpid(),
        }
    ]


def test_observable_control_send_emits_structured_peer_record(monkeypatch, capsys):
    monkeypatch.setenv("KVCR_TEST_WORKER", "B")
    monkeypatch.setenv("KVCR_TEST_REMOTE_WORKER", "A")
    monkeypatch.setenv("KVCR_TEST_CONTROL_ENDPOINT", "tcp://127.0.0.1:24281")
    monkeypatch.setattr(
        worker_hooks.ZmqPeerControlChannel,
        "send",
        lambda self, endpoint, message: True,
    )
    channel = object.__new__(worker_hooks.ObservableControlChannel)
    message = msgspec.msgpack.encode(
        {
            "type": "start_write",
            "op_handle": 7,
            "keys": [b"key-a", b"key-b"],
            "dst_descriptors": [{"addr": 1}, {"addr": 2}],
            "target_agent": "target-agent",
            "target_agent_metadata": b"metadata",
        }
    )

    assert channel.send("tcp://127.0.0.1:24280", message) is True

    assert harness_helpers.parse_peer_messages(capsys.readouterr().out) == [
        {
            "direction": "send",
            "worker": "B",
            "remote_worker": "A",
            "local_endpoint": "tcp://127.0.0.1:24281",
            "remote_endpoint": "tcp://127.0.0.1:24280",
            "message_type": "start_write",
            "op_handle": 7,
            "key_count": 2,
            "keys": [b"key-a".hex(), b"key-b".hex()],
            "descriptor_count": 2,
            "target_agent": "target-agent",
            "target_agent_metadata_bytes": len(b"metadata"),
            "payload_bytes": len(message),
            "success": True,
        }
    ]


def test_observable_control_recv_emits_one_record_per_message(monkeypatch, capsys):
    monkeypatch.setenv("KVCR_TEST_WORKER", "A")
    monkeypatch.setenv("KVCR_TEST_REMOTE_WORKER", "B")
    monkeypatch.setenv("KVCR_TEST_CONTROL_ENDPOINT", "tcp://127.0.0.1:24280")
    monkeypatch.setenv("KVCR_TEST_REMOTE_CONTROL_ENDPOINT", "tcp://127.0.0.1:24281")
    messages = [
        msgspec.msgpack.encode(
            {"type": "target_metadata", "target_agent": "target-agent"}
        ),
        msgspec.msgpack.encode({"type": "start_write", "keys": [b"key-a", b"key-b"]}),
    ]
    monkeypatch.setattr(
        worker_hooks.ZmqPeerControlChannel,
        "recv",
        lambda self: messages,
    )
    channel = object.__new__(worker_hooks.ObservableControlChannel)

    assert channel.recv() == messages

    records = harness_helpers.parse_peer_messages(capsys.readouterr().out)
    assert [record["message_type"] for record in records] == [
        "target_metadata",
        "start_write",
    ]
    assert all(record["direction"] == "recv" for record in records)
    assert all(record["worker"] == "A" for record in records)
    assert all(record["remote_worker"] == "B" for record in records)
    assert all(
        record["remote_endpoint"] == "tcp://127.0.0.1:24281" for record in records
    )
    assert records[1]["key_count"] == 2
    assert records[1]["keys"] == [b"key-a".hex(), b"key-b".hex()]


def test_observable_kvcr_submit_hint_delegates_and_emits(monkeypatch, capsys):
    monkeypatch.setenv("KVCR_TEST_WORKER", "A")

    from kvcr import KVCR

    calls = []

    def fake_submit_hint(self, hints, request_id=None):
        calls.append((hints, request_id))

    monkeypatch.setattr(KVCR, "submit_hint", fake_submit_hint)
    plan = {
        "source_control_endpoint": "tcp://peer",
        "block_hashes": [1, 2],
        "mode": "move",
        "priority": 3,
    }
    hints = {
        "actions": [
            {
                "action_type": "kv.fetch",
                "payload": plan,
            }
        ]
    }

    observable = _observable_kvcr(
        bindings=KVCRBindings(
            request_pin=lambda keys: PinRequestId(0),
            poll_pin_results=lambda: (),
            release_pin=lambda pin_handle: True,
            framework_control=SimpleNamespace(
                endpoint="tcp://local",
                recv=lambda: [],
                wait_for_input=lambda wake_fd, timeout: False,
            ),
        )
    )
    capsys.readouterr()
    observable.submit_hint(
        hints,
        request_id="req-1",
    )

    assert calls == [(hints, "req-1")]
    assert parse_probe_records(capsys.readouterr().out) == [
        {
            "operation": "submit_hint",
            "worker": "A",
            "keys": [],
            "src": "tcp://peer",
            "mode": "move",
            "hints": plan,
            "request_id": "req-1",
        }
    ]


def test_observable_kvcr_deliver_emits_flat_block_records(monkeypatch, capsys):
    monkeypatch.setenv("KVCR_TEST_WORKER", "B")

    from vllm.v1.kv_offload.base import OffloadKey

    worker_hooks._FRAMEWORK_REGIONS[:] = [
        RegionDescriptor(mem_type="cuda", device_Id=1, addr=1234, size=4096, count=1)
    ]
    descriptor = MemoryRef(end_point_name="test-transport", element_index=0)

    observable = _observable_kvcr()
    capsys.readouterr()
    op_handle = observable.deliver(
        {OffloadKey(b"\x01\x02"): [descriptor]},
        request_id="req-1",
    )

    assert isinstance(op_handle, int)
    assert parse_probe_records(capsys.readouterr().out) == [
        {
            "operation": "deliver",
            "worker": "B",
            "op_handle": op_handle,
            "request_id": "req-1",
            "blocks": [
                {
                    "key": "0102",
                    "end_point_name": "test-transport",
                    "mem_type": "cuda",
                    "device_Id": 1,
                    "addr": 1234,
                    "size": 4096,
                }
            ],
        }
    ]


def test_observable_kvcr_poll_materializes_once_and_emits(monkeypatch, capsys):
    monkeypatch.setenv("KVCR_TEST_WORKER", "B")

    from vllm.v1.kv_offload.base import OffloadKey

    from kvcr import KVCR

    iterations = []

    def fake_poll_completed(self):
        iterations.append("started")
        yield 7, {OffloadKey(b"\xaa"): OpEntryResult(OpEntryStatus.SUCCESS)}
        yield 8, {OffloadKey(b"\xbb"): OpEntryResult(OpEntryStatus.FAILED)}

    monkeypatch.setattr(KVCR, "poll_completed", fake_poll_completed)

    observable = _observable_kvcr()
    capsys.readouterr()
    completed = observable.poll_completed()

    assert iterations == ["started"]
    assert completed == [
        (
            7,
            {OffloadKey(b"\xaa"): OpEntryResult(OpEntryStatus.SUCCESS)},
        ),
        (
            8,
            {OffloadKey(b"\xbb"): OpEntryResult(OpEntryStatus.FAILED)},
        ),
    ]
    assert parse_probe_records(capsys.readouterr().out) == [
        {
            "operation": "poll_completed",
            "worker": "B",
            "results": [
                {"op_handle": 7, "entries": {"aa": True}},
                {"op_handle": 8, "entries": {"bb": False}},
            ],
        }
    ]


def test_observable_kvcr_does_not_emit_empty_polls(monkeypatch, capsys):
    monkeypatch.setenv("KVCR_TEST_WORKER", "B")

    from kvcr import KVCR

    monkeypatch.setattr(KVCR, "poll_completed", lambda self: ())

    observable = _observable_kvcr()
    capsys.readouterr()
    assert observable.poll_completed() == []
    assert capsys.readouterr().out == ""

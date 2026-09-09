# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from benchmarks.kvccbench.kvccbench.config import (
    CacheConfig,
    KVCCBenchConfig,
    KVCCConfig,
    ModelConfig,
    RunConfig,
    SamplingConfig,
    WorkerConfig,
    WorkloadConfig,
    resolve_config,
)
from benchmarks.kvccbench.kvccbench.run.scenario import validate_scenario_config


def _write_config(tmp_path: Path, contents: str) -> Path:
    path = tmp_path / "kvccbench.toml"
    path.write_text(contents.strip())
    return path


def test_default_config_targets_two_local_workers() -> None:
    config = resolve_config(environ={})

    assert config.run == RunConfig()
    assert config.model == ModelConfig()
    assert config.cache == CacheConfig()
    assert config.kvcc == KVCCConfig()
    assert config.sampling == SamplingConfig()
    assert config.workload == WorkloadConfig()
    assert config.workers == (
        WorkerConfig(id=0, gpus=(0,), tensor_parallel_size=1),
        WorkerConfig(id=1, gpus=(1,), tensor_parallel_size=1),
    )


def test_router_precedence_and_validation(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, '[run]\nrouter = "dynamo"')

    assert resolve_config(environ={}).run.router == "mockrouter"
    assert resolve_config(config_path, environ={}).run.router == "dynamo"
    assert (
        resolve_config(
            config_path,
            environ={"KVCCBENCH_ROUTER": "mockrouter"},
        ).run.router
        == "mockrouter"
    )
    assert (
        resolve_config(
            config_path,
            cli={"router": "dynamo"},
            environ={"KVCCBENCH_ROUTER": "mockrouter"},
        ).run.router
        == "dynamo"
    )

    with pytest.raises(ValueError, match="router must be one of"):
        resolve_config(cli={"router": "other"}, environ={})


def test_run_backend_is_not_a_valid_config_key(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, '[run]\nbackend = "mockrouter"')

    with pytest.raises(ValueError, match="unknown config key: run.backend"):
        resolve_config(config_path, environ={})


def test_runtime_checkout_can_be_selected_by_cli_or_environment() -> None:
    from_environment = resolve_config(
        environ={"KVCCBENCH_VLLM_DIR": "/runtime/from-env"}
    )
    from_cli = resolve_config(
        cli={"vllm_dir": "/runtime/from-cli"},
        environ={"KVCCBENCH_VLLM_DIR": "/runtime/from-env"},
    )

    assert from_environment.run.vllm_dir == "/runtime/from-env"
    assert from_cli.run.vllm_dir == "/runtime/from-cli"


def test_configuration_dataclasses_are_frozen() -> None:
    config = resolve_config(environ={})

    for value in (
        config.run,
        config.model,
        config.cache,
        config.kvcc,
        config.sampling,
        config.workload,
        config.workers[0],
        config,
    ):
        field_name = next(iter(value.__dataclass_fields__))
        with pytest.raises(FrozenInstanceError):
            setattr(value, field_name, None)


def test_cli_overrides_environment_and_file(tmp_path: Path) -> None:
    config_path = _write_config(
        tmp_path,
        """
[run]
name = "from-file"
output_dir = "/from-file"

[model]
name = "file/model"
max_model_len = 4096

[workload]
isl = 128
osl = 64
remote_g2_ratio = 0.25

[[workers]]
id = 0
gpus = [7]

[[workers]]
id = 1
gpus = [8]
""",
    )
    environ = {
        "KVCCBENCH_OUTPUT_DIR": "/from-env",
        "KVCCBENCH_MODEL": "env/model",
        "KVCCBENCH_NUM_WORKERS": "3",
        "KVCCBENCH_WORKER_GPUS": "3,4,5",
        "KVCCBENCH_ISL": "1024",
        "KVCCBENCH_OSL": "128",
        "KVCCBENCH_REMOTE_G2_RATIO": "0.50",
    }
    cli = {
        "model": "cli/model",
        "num_workers": 2,
        "worker_gpus": "0,1",
        "isl": 2048,
        "remote_g2_ratio": 0.75,
    }

    config = resolve_config(config_path, cli=cli, environ=environ)

    assert config.run.name == "from-file"
    assert config.run.output_dir == "/from-env"
    assert config.model.name == "cli/model"
    assert config.model.max_model_len == 4096
    assert config.workload.isl == 2048
    assert config.workload.osl == 128
    assert config.workload.remote_g2_ratio == 0.75
    assert [worker.gpus for worker in config.workers] == [(0,), (1,)]


def test_environment_can_generate_worker_topology() -> None:
    config = resolve_config(
        environ={
            "KVCCBENCH_NUM_WORKERS": "4",
            "KVCCBENCH_WORKER_GPUS": "0,1,2,3",
        }
    )

    assert [worker.id for worker in config.workers] == [0, 1, 2, 3]
    assert [worker.gpus for worker in config.workers] == [
        (0,),
        (1,),
        (2,),
        (3,),
    ]


def test_config_serializes_to_toml_compatible_dict() -> None:
    data = resolve_config(environ={}).to_toml_dict()

    assert data["sampling"] == {"temperature": 0.0, "ignore_eos": True}
    assert data["workload"]["pairing_policy"] == "all_ordered_pairs"
    assert data["workload"]["cacheable_prompt_blocks"] == 16
    assert data["workload"]["preparation_batch_size"] == 8
    assert data["kvcc"]["agent_port_base"] == 23380
    assert data["kvcc"]["checksum"] == "off"
    assert data["kvcc"]["checksum_sample_blocks"] == 1
    assert data["kvcc"]["operation_timeout_ms"] == 30000
    assert data["cache"]["enable_prefix_caching"] is True
    assert data["workers"] == [
        {"id": 0, "gpus": [0], "tensor_parallel_size": 1},
        {"id": 1, "gpus": [1], "tensor_parallel_size": 1},
    ]
    assert "revision" not in data["model"]


def test_functional_mode_requires_prefix_caching(tmp_path: Path) -> None:
    path = _write_config(
        tmp_path,
        """
[cache]
enable_prefix_caching = false
""",
    )

    with pytest.raises(ValueError, match="prefix caching must be enabled"):
        resolve_config(path, environ={})


@pytest.mark.parametrize(
    ("cli", "message"),
    [
        ({"num_workers": 0}, "num_workers must be positive"),
        ({"num_workers": 2, "worker_gpus": "0"}, "worker_gpus count"),
        ({"num_workers": 2, "worker_gpus": "0,0"}, "GPU IDs must be unique"),
        ({"isl": 0}, "isl must be positive"),
        ({"osl": 0}, "osl must be positive"),
        ({"isl": 8192, "osl": 1}, "isl \\+ osl must be"),
        ({"remote_g2_ratio": -0.1}, "remote_g2_ratio must be between"),
        ({"remote_g2_ratio": 1.1}, "remote_g2_ratio must be between"),
        ({"num_requests": 0}, "num_requests must be positive"),
        ({"warmup_requests": -1}, "warmup_requests must be nonnegative"),
        ({"concurrency": 0}, "concurrency must be positive"),
        ({"checksum": "bad"}, "checksum must be one of"),
        ({"checksum_sample_blocks": 0}, "checksum_sample_blocks must be positive"),
        ({"operation_timeout_ms": 0}, "operation_timeout_ms must be positive"),
    ],
)
def test_invalid_cli_values_fail_closed(
    cli: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        resolve_config(cli=cli, environ={})


def test_warmup_request_count_is_independent_of_measured_count() -> None:
    config = resolve_config(cli={"num_requests": 1, "warmup_requests": 9}, environ={})

    assert config.workload.num_requests == 1
    assert config.workload.warmup_requests == 9


def test_kvcc_checksum_and_timeout_resolve_from_file_env_and_cli(
    tmp_path: Path,
) -> None:
    config_path = _write_config(
        tmp_path,
        """
[kvcc]
checksum = "full"
checksum_sample_blocks = 4
operation_timeout_ms = 2000
""",
    )

    from_file = resolve_config(config_path, environ={})
    from_env = resolve_config(
        config_path,
        environ={
            "KVCCBENCH_CHECKSUM": "sample",
            "KVCCBENCH_CHECKSUM_SAMPLE_BLOCKS": "2",
            "KVCCBENCH_OPERATION_TIMEOUT_MS": "6000",
        },
    )
    from_cli = resolve_config(
        config_path,
        environ={"KVCCBENCH_CHECKSUM": "sample"},
        cli={
            "checksum": "off",
            "checksum_sample_blocks": 3,
            "operation_timeout_ms": 9000,
        },
    )

    assert from_file.kvcc.checksum == "full"
    assert from_file.kvcc.checksum_sample_blocks == 4
    assert from_file.kvcc.operation_timeout_ms == 2000
    assert from_env.kvcc.checksum == "sample"
    assert from_env.kvcc.checksum_sample_blocks == 2
    assert from_env.kvcc.operation_timeout_ms == 6000
    assert from_cli.kvcc.checksum == "off"
    assert from_cli.kvcc.checksum_sample_blocks == 3
    assert from_cli.kvcc.operation_timeout_ms == 9000


def test_scaling_workload_fields_resolve_from_toml(tmp_path: Path) -> None:
    config_path = _write_config(
        tmp_path,
        """
[workload]
pairing_policy = "all_ordered_pairs"
cacheable_prompt_blocks = 16
preparation_batch_size = 8
""",
    )

    config = resolve_config(config_path, environ={})

    assert config.workload.pairing_policy == "all_ordered_pairs"
    assert config.workload.cacheable_prompt_blocks == 16
    assert config.workload.preparation_batch_size == 8


def test_assignment_profile_defaults_disabled() -> None:
    config = resolve_config(environ={})

    assert config.workload.assignment_enabled is False
    assert config.workload.assignment_group_id is None
    assert config.workload.assignment_source_worker_id is None
    assert config.workload.assignment_target_worker_id is None
    assert config.workload.assignment_local_tier == "none"
    assert config.workload.assignment_local_blocks == 0
    assert config.workload.assignment_remote_blocks is None


def test_assignment_profile_can_be_loaded_from_toml(tmp_path: Path) -> None:
    config_path = _write_config(
        tmp_path,
        """
[workload]
assignment_enabled = true
assignment_group_id = "isl-4128-candidate-1"
assignment_source_worker_id = 0
assignment_target_worker_id = 1
assignment_local_tier = "g1"
assignment_local_blocks = 64
assignment_remote_blocks = 32
""",
    )

    config = resolve_config(config_path, environ={})

    assert config.workload.assignment_enabled is True
    assert config.workload.assignment_group_id == "isl-4128-candidate-1"
    assert config.workload.assignment_source_worker_id == 0
    assert config.workload.assignment_target_worker_id == 1
    assert config.workload.assignment_local_tier == "g1"
    assert config.workload.assignment_local_blocks == 64
    assert config.workload.assignment_remote_blocks == 32


@pytest.mark.parametrize(
    ("fragment", "message"),
    [
        ('assignment_local_tier = "gpu"', "assignment_local_tier"),
        ("assignment_local_blocks = -1", "assignment_local_blocks"),
        ("assignment_remote_blocks = -1", "assignment_remote_blocks"),
    ],
)
def test_assignment_profile_rejects_invalid_scalar_fields(
    tmp_path: Path,
    fragment: str,
    message: str,
) -> None:
    config_path = _write_config(tmp_path, f"[workload]\n{fragment}")

    with pytest.raises(ValueError, match=message):
        resolve_config(config_path, environ={})


@pytest.mark.parametrize(
    ("workload", "message"),
    [
        ('pairing_policy = "fixed_pair"', "pairing_policy"),
        ("cacheable_prompt_blocks = 0", "cacheable_prompt_blocks must be positive"),
        ("preparation_batch_size = 0", "preparation_batch_size must be positive"),
        (
            "remote_g2_ratio = 0.3",
            "must select a whole cacheable block count",
        ),
    ],
)
def test_invalid_scaling_workload_fields_fail_closed(
    tmp_path: Path,
    workload: str,
    message: str,
) -> None:
    config_path = _write_config(tmp_path, f"[workload]\n{workload}")

    with pytest.raises(ValueError, match=message):
        resolve_config(config_path, environ={})


def test_invalid_worker_file_values_fail_closed(tmp_path: Path) -> None:
    duplicate_ids = _write_config(
        tmp_path,
        """
[[workers]]
id = 0
gpus = [0]

[[workers]]
id = 0
gpus = [1]
""",
    )

    with pytest.raises(ValueError, match="worker IDs must be unique"):
        resolve_config(duplicate_ids, environ={})


def test_local_managed_mode_rejects_tensor_parallel_workers(
    tmp_path: Path,
) -> None:
    config_path = _write_config(
        tmp_path,
        """
[run]
mode = "local"

[[workers]]
id = 0
gpus = [0, 1]
tensor_parallel_size = 2
""",
    )

    with pytest.raises(ValueError, match="one GPU per worker"):
        resolve_config(config_path, environ={})


def test_local_managed_mode_rejects_duplicate_gpus(tmp_path: Path) -> None:
    config_path = _write_config(
        tmp_path,
        """
[[workers]]
id = 0
gpus = [4]

[[workers]]
id = 1
gpus = [4]
""",
    )

    with pytest.raises(ValueError, match="GPU IDs must be unique"):
        resolve_config(config_path, environ={})


def test_duplicate_gpus_are_only_rejected_in_local_managed_mode(
    tmp_path: Path,
) -> None:
    config_path = _write_config(
        tmp_path,
        """
[run]
mode = "external"

[[workers]]
id = 0
gpus = [4]

[[workers]]
id = 1
gpus = [4]
""",
    )

    config = resolve_config(config_path, environ={})

    assert [worker.gpus for worker in config.workers] == [(4,), (4,)]


@pytest.mark.parametrize(
    "kvcc",
    [
        "control_port_base = 65535",
        "agent_port_base = 65535",
        "control_port_base = 23379\nagent_port_base = 23380",
        "control_port_base = 23280\nagent_port_base = 23280",
    ],
)
def test_worker_port_ranges_must_be_valid_and_distinct(
    tmp_path: Path,
    kvcc: str,
) -> None:
    config_path = _write_config(tmp_path, f"[kvcc]\n{kvcc}")

    with pytest.raises(ValueError, match="port"):
        resolve_config(config_path, environ={})


def test_functional_sampling_is_exact_and_reproducible() -> None:
    config = resolve_config(cli={"osl": 37}, environ={})

    first = config.sampling_params_for_request(5)
    repeated = config.sampling_params_for_request(5)
    next_request = config.sampling_params_for_request(6)

    assert first == {
        "temperature": 0.0,
        "ignore_eos": True,
        "max_tokens": 37,
        "seed": 5,
    }
    assert repeated == first
    assert next_request["seed"] != first["seed"]


@pytest.mark.parametrize(
    ("sampling", "message"),
    [
        ("temperature = 0.1\nignore_eos = true", "temperature must be zero"),
        ("temperature = 0.0\nignore_eos = false", "ignore_eos must be true"),
    ],
)
def test_nondeterministic_sampling_fails_closed(
    tmp_path: Path,
    sampling: str,
    message: str,
) -> None:
    config_path = _write_config(tmp_path, f"[sampling]\n{sampling}")

    with pytest.raises(ValueError, match=message):
        resolve_config(config_path, environ={})


def test_request_seed_includes_run_seed() -> None:
    config = KVCCBenchConfig(run=RunConfig(seed=100))

    assert config.sampling_params_for_request(3)["seed"] == 103


def test_run_seed_accepts_signed_int64_maximum_for_one_request(
    tmp_path: Path,
) -> None:
    maximum_seed = 2**63 - 1
    config_path = _write_config(
        tmp_path,
        f"[run]\nseed = {maximum_seed}\n[workload]\nnum_requests = 1",
    )

    config = resolve_config(config_path, environ={})

    assert config.sampling_params_for_request(0)["seed"] == maximum_seed


@pytest.mark.parametrize(
    ("seed", "num_requests"),
    [(2**63, 1), (2**63 - 1, 2)],
)
def test_resolved_sampling_seed_domain_must_fit_signed_int64(
    tmp_path: Path, seed: int, num_requests: int
) -> None:
    config_path = _write_config(
        tmp_path,
        f"[run]\nseed = {seed}\n[workload]\nnum_requests = {num_requests}",
    )

    with pytest.raises(ValueError, match="sampling seeds exceed signed int64"):
        resolve_config(config_path, environ={})


def test_sampling_params_reject_request_index_seed_overflow() -> None:
    config = KVCCBenchConfig(run=RunConfig(seed=2**63 - 1))

    with pytest.raises(ValueError, match="sampling seed exceeds signed int64"):
        config.sampling_params_for_request(1)


@pytest.mark.parametrize("seed", ["0.5", "true", "-1"])
def test_run_seed_must_be_a_nonnegative_integer(
    tmp_path: Path,
    seed: str,
) -> None:
    config_path = _write_config(tmp_path, f"[run]\nseed = {seed}")

    with pytest.raises(ValueError, match="run seed must be a nonnegative integer"):
        resolve_config(config_path, environ={})


@pytest.mark.parametrize("request_index", [1.5, True, -1])
def test_request_index_must_be_a_nonnegative_integer(
    request_index: object,
) -> None:
    config = resolve_config(environ={})

    with pytest.raises(ValueError, match="request_index must be a nonnegative integer"):
        config.sampling_params_for_request(request_index)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "ratio",
    ["nan", "inf", "-inf", "-0.1", "1.1"],
)
def test_shared_prefix_ratio_must_be_finite_and_in_range(
    tmp_path: Path, ratio: str
) -> None:
    config_path = _write_config(tmp_path, f"[workload]\nshared_prefix_ratio = {ratio}")

    with pytest.raises(ValueError, match="shared_prefix_ratio must be between"):
        resolve_config(config_path, environ={})


def test_trace_options_are_validated(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="trace_path requires trace workload"):
        resolve_config(cli={"trace_path": "/tmp/trace.jsonl"}, environ={})
    with pytest.raises(ValueError, match="max_requests requires trace workload"):
        resolve_config(
            _write_config(tmp_path, "[workload]\nmax_requests = 12"), environ={}
        )
    with pytest.raises(ValueError, match="replay_policy requires trace workload"):
        resolve_config(cli={"replay_policy": "timestamp"}, environ={})
    with pytest.raises(ValueError, match="trace_path is required"):
        resolve_config(
            cli={"workload_mode": "trace", "trace_format": "mooncake"},
            environ={},
        )

    config = resolve_config(
        cli={
            "workload_mode": "trace",
            "trace_path": "/tmp/trace.jsonl",
            "trace_format": "mooncake",
            "replay_policy": "concurrency",
        },
        environ={},
    )
    assert config.workload.trace_format == "mooncake"


def test_example_configs_load() -> None:
    examples = Path(__file__).parents[3] / "benchmarks" / "kvccbench" / "examples"

    trace = resolve_config(examples / "trace_mooncake.toml", environ={})
    locals_by_worker_count = {
        worker_count: resolve_config(
            examples / f"local_{worker_count}workers.toml",
            environ={},
        )
        for worker_count in (2, 3, 4)
    }
    comparable_configs = [
        replace(
            local,
            run=replace(local.run, name=""),
            workers=(),
        )
        for local in locals_by_worker_count.values()
    ]

    assert comparable_configs[1:] == comparable_configs[:-1]
    for worker_count, local in locals_by_worker_count.items():
        validate_scenario_config(local)
        assert local.kvcc.agent_port_base == 23380
        assert local.run.router == "mockrouter"
        assert local.model.max_model_len == 288
        assert local.model.block_size == 16
        assert local.cache.num_gpu_blocks_override == 19
        assert local.cache.cpu_bytes_to_use == 1_000_000_000
        assert local.workload.isl == 272
        assert local.workload.osl == 8
        assert local.workload.num_requests == 100
        assert local.workload.warmup_requests == 10
        assert local.workload.concurrency == 2
        assert local.workload.preparation_batch_size == 2
        assert local.workload.remote_g2_ratio == 0.0
        assert local.workload.cacheable_prompt_blocks == 16
        assert local.workload.shared_prefix_ratio == 0.0
        assert local.workload.pairing_policy == "all_ordered_pairs"
        assert tuple(worker.id for worker in local.workers) == tuple(
            range(worker_count)
        )
        assert local.sampling.temperature == 0.0
        assert local.sampling.ignore_eos is True
    assert trace.workload.mode == "trace"


def test_unknown_config_file_section_fails_closed(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, "[unknown]\nvalue = 1")

    with pytest.raises(ValueError, match="unknown config section"):
        resolve_config(config_path, environ={})


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("[kvcc]\ncontrol_port_base = true", "control_port_base must be an integer"),
        ("[kvcc]\nagent_port_base = true", "agent_port_base must be an integer"),
        ("[workload]\nisl = true", "isl must be an integer"),
        ("[workload]\nosl = true", "osl must be an integer"),
        (
            "[workload]\nnum_requests = true",
            "num_requests must be an integer",
        ),
        (
            "[workload]\nwarmup_requests = true",
            "warmup_requests must be an integer",
        ),
        ("[workload]\nconcurrency = true", "concurrency must be an integer"),
        (
            "[workload]\npairing_policy = 1",
            "pairing_policy must be a string",
        ),
        (
            "[workload]\ncacheable_prompt_blocks = true",
            "cacheable_prompt_blocks must be an integer",
        ),
        (
            "[workload]\npreparation_batch_size = true",
            "preparation_batch_size must be an integer",
        ),
        (
            '[workload]\nremote_g2_ratio = "0.5"',
            "remote_g2_ratio must be numeric",
        ),
        ("[model]\nname = 1", "model name must be a string"),
        (
            "[cache]\nenable_external_pinning = 1",
            "enable_external_pinning must be a boolean",
        ),
        (
            "[[workers]]\nid = 0.5\ngpus = [0]",
            "worker id must be an integer",
        ),
        (
            "[[workers]]\nid = 0\ngpus = [1.5]",
            "worker GPU ID must be an integer",
        ),
        (
            "[[workers]]\nid = 0\ngpus = [0]\ntensor_parallel_size = 1.5",
            "tensor_parallel_size must be an integer",
        ),
    ],
)
def test_invalid_toml_scalar_types_fail_closed(
    tmp_path: Path,
    contents: str,
    message: str,
) -> None:
    config_path = _write_config(tmp_path, contents)

    with pytest.raises(ValueError, match=message):
        resolve_config(config_path, environ={})


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ('[workload]\nmode = "trcae"', "unknown workload mode"),
        (
            """
[workload]
mode = "trace"
trace_path = "/tmp/trace.jsonl"
trace_format = "mooncake"
replay_policy = "bogus"
""",
            "unknown replay_policy",
        ),
    ],
)
def test_unknown_workload_options_fail_closed(
    tmp_path: Path,
    contents: str,
    message: str,
) -> None:
    config_path = _write_config(tmp_path, contents)

    with pytest.raises(ValueError, match=message):
        resolve_config(config_path, environ={})


def test_unknown_run_mode_fails_before_topology_validation(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, '[run]\nmode = "invalid-mode"')

    with pytest.raises(ValueError, match="unknown run mode"):
        resolve_config(config_path, environ={})


@pytest.mark.parametrize(
    ("worker", "message"),
    [
        ("id = -1\ngpus = [0]", "worker id must be nonnegative"),
        ("id = 0\ngpus = [-1]", "worker GPU ID must be nonnegative"),
        (
            "id = 0\ngpus = [0]\ntensor_parallel_size = 0",
            "tensor_parallel_size must be positive",
        ),
    ],
)
def test_invalid_worker_ranges_fail_closed_in_external_mode(
    tmp_path: Path,
    worker: str,
    message: str,
) -> None:
    config_path = _write_config(
        tmp_path,
        f'[run]\nmode = "external"\n\n[[workers]]\n{worker}',
    )

    with pytest.raises(ValueError, match=message):
        resolve_config(config_path, environ={})


@pytest.mark.parametrize(
    ("trace_field", "message"),
    [
        ('trace_path = "   "\ntrace_format = "mooncake"', "nonempty trace_path"),
        (
            'trace_path = "/tmp/trace.jsonl"\ntrace_format = "  "',
            "nonempty trace_format",
        ),
    ],
)
def test_trace_path_and_format_must_be_nonempty(
    tmp_path: Path,
    trace_field: str,
    message: str,
) -> None:
    config_path = _write_config(
        tmp_path,
        "\n".join(
            (
                "[workload]",
                'mode = "trace"',
                trace_field,
                'replay_policy = "concurrency"',
            )
        ),
    )

    with pytest.raises(ValueError, match=message):
        resolve_config(config_path, environ={})


def test_qwen3_4b_assignment_example_loads() -> None:
    config = resolve_config(
        Path("benchmarks/kvccbench/examples/qwen3_4b_assignment.toml"),
        environ={},
    )

    assert config.model.name == "/images/models/Qwen/Qwen3-4B"
    assert config.model.block_size == 32
    assert config.workload.assignment_enabled is True
    assert config.workload.assignment_local_tier in {"g1", "local_g2"}

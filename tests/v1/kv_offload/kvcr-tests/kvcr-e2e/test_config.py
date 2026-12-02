# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import sys
from pathlib import Path

import helpers as harness_helpers
import pytest
from helpers import (
    DEFAULT_CONTROL_PORTS,
    DEFAULT_FPM_PORTS,
    DEFAULT_GPU_INDICES,
    DEFAULT_KV_EVENT_PORTS,
    DEFAULT_MODEL,
    DEFAULT_SYSTEM_PORTS,
    REPO_ROOT,
    resolve_harness_config,
)


@pytest.fixture
def valid_paths(tmp_path: Path) -> tuple[Path, Path]:
    python = tmp_path / "python"
    python.write_text("#!/bin/sh\n")
    python.chmod(0o755)
    vllm_dir = tmp_path / "vllm-checkout"
    (vllm_dir / "tests" / "v1" / "kv_offload" / "kvcr-tests").mkdir(parents=True)
    return python, vllm_dir


def test_config_defaults_are_portable() -> None:
    config = resolve_harness_config({}, {})

    assert config.model == DEFAULT_MODEL == "Qwen/Qwen3-0.6B-FP8"
    assert config.python == Path(sys.executable).absolute()
    assert config.vllm_dir == REPO_ROOT
    assert config.gpu_indices == DEFAULT_GPU_INDICES == (0, 1)
    assert config.kv_event_ports == DEFAULT_KV_EVENT_PORTS
    assert config.system_ports == DEFAULT_SYSTEM_PORTS
    assert config.fpm_ports == DEFAULT_FPM_PORTS
    assert config.control_ports == DEFAULT_CONTROL_PORTS
    assert config.eager_ctrl_connect is True


def test_cli_values_override_environment(valid_paths: tuple[Path, Path]) -> None:
    python, vllm_dir = valid_paths
    cli = {
        "model": "cli/model",
        "python": str(python),
        "vllm_dir": str(vllm_dir),
        "gpus": "4, 5",
        "kv_event_ports": "24000,24001",
        "system_ports": "24010,24011",
        "fpm_ports": "24020,24021",
        "control_ports": "24030,24031",
    }
    environ = {
        "KVCR_E2E_MODEL": "env/model",
        "KVCR_E2E_GPUS": "0,1",
    }

    config = resolve_harness_config(cli, environ)

    assert config.model == "cli/model"
    assert config.python == python.resolve()
    assert config.vllm_dir == vllm_dir.resolve()
    assert config.gpu_indices == (4, 5)
    assert config.control_ports == (24030, 24031)


def test_environment_values_override_defaults(
    valid_paths: tuple[Path, Path],
) -> None:
    python, vllm_dir = valid_paths
    config = resolve_harness_config(
        {},
        {
            "KVCR_E2E_MODEL": "env/model",
            "KVCR_E2E_PYTHON": str(python),
            "KVCR_E2E_VLLM_DIR": str(vllm_dir),
            "KVCR_E2E_GPUS": "0,1",
            "KVCR_E2E_KV_EVENT_PORTS": "24100,24101",
            "KVCR_E2E_SYSTEM_PORTS": "24110,24111",
            "KVCR_E2E_FPM_PORTS": "24120,24121",
            "KVCR_E2E_CONTROL_PORTS": "24130,24131",
        },
    )

    assert config.model == "env/model"
    assert config.gpu_indices == (0, 1)
    assert config.kv_event_ports == (24100, 24101)


@pytest.mark.parametrize(
    ("eager", "expected"),
    [
        ("false", (False,)),
        ("true", (True,)),
    ],
)
def test_resolve_kvcr_modes_selects_one_mode(eager, expected) -> None:
    assert harness_helpers.resolve_kvcr_modes(eager, False) == expected


def test_resolve_kvcr_modes_selects_all_modes() -> None:
    assert harness_helpers.resolve_kvcr_modes(None, True) == (False, True)


def test_all_kvcr_modes_rejects_single_mode_options() -> None:
    with pytest.raises(ValueError, match="cannot be combined"):
        harness_helpers.resolve_kvcr_modes("true", True)


def test_resolve_kvcr_modes_rejects_invalid_boolean() -> None:
    with pytest.raises(ValueError, match="true or false"):
        harness_helpers.resolve_kvcr_modes("yes", False)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("gpus", "0", "gpus must contain exactly two"),
        ("gpus", "0,x", "gpus must contain integers"),
        ("gpus", "-1,0", "GPU indices must be nonnegative"),
        ("gpus", "1,1", "GPU indices must be distinct"),
        ("control_ports", "0,2", "ports must be between 1 and 65535"),
        ("control_ports", "2,65536", "ports must be between 1 and 65535"),
    ],
)
def test_invalid_pairs_fail_closed(
    field: str,
    value: str,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        resolve_harness_config({field: value}, {})


def test_duplicate_port_across_groups_is_rejected() -> None:
    with pytest.raises(ValueError, match="ports must be unique"):
        resolve_harness_config(
            {
                "kv_event_ports": "23080,23081",
                "system_ports": "23080,23091",
            },
            {},
        )


def test_empty_model_is_rejected() -> None:
    with pytest.raises(ValueError, match="model must not be empty"):
        resolve_harness_config({"model": "   "}, {})


def test_python_must_be_executable(tmp_path: Path) -> None:
    python = tmp_path / "python"
    python.write_text("not executable")
    with pytest.raises(ValueError, match="python must be an executable file"):
        resolve_harness_config({"python": str(python)}, {})


def test_python_symlink_is_not_resolved_out_of_virtualenv(tmp_path: Path) -> None:
    base_python = tmp_path / "base-python"
    base_python.write_text("#!/bin/sh\n")
    base_python.chmod(0o755)
    venv_python = tmp_path / "venv-python"
    venv_python.symlink_to(base_python)

    config = resolve_harness_config({"python": str(venv_python)}, {})

    assert config.python == venv_python.absolute()


def test_vllm_dir_must_be_kvcr_checkout(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must be a KVCR checkout"):
        resolve_harness_config({"vllm_dir": str(tmp_path)}, {})


def test_prompt_geometry_accepts_compatible_lengths() -> None:
    harness_helpers.validate_prompt_geometry([48, 52, 60])


@pytest.mark.parametrize("lengths", ([47, 52, 60], [48, 52, 89]))
def test_prompt_geometry_rejects_incompatible_lengths(lengths) -> None:
    with pytest.raises(ValueError, match="prompt geometry"):
        harness_helpers.validate_prompt_geometry(lengths)

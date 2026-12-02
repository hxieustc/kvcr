# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import subprocess

import pytest

from benchmarks.kvcrbench.kvcrbench.worker.hardware import probe_gpu_inventory


def test_probe_gpu_inventory_parses_csv_and_selects_configured_gpus(
    monkeypatch,
) -> None:
    completed = subprocess.CompletedProcess(
        args=["nvidia-smi"],
        returncode=0,
        stdout='0, "NVIDIA L40S", 46068\n1, "NVIDIA L40S", 46068\n',
        stderr="",
    )
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: completed)

    inventory = probe_gpu_inventory((1, 0))

    assert inventory.available is True
    assert inventory.warning is None
    assert [gpu.index for gpu in inventory.gpus] == [0, 1]
    assert inventory.gpus[0].name == "NVIDIA L40S"
    assert inventory.gpus[0].memory_total_bytes == 46068 * 1024 * 1024
    assert inventory.to_dict((1, 0)) == {
        "available": True,
        "warning": None,
        "gpus": [
            {
                "index": 0,
                "name": "NVIDIA L40S",
                "memory_total_bytes": 46068 * 1024 * 1024,
            },
            {
                "index": 1,
                "name": "NVIDIA L40S",
                "memory_total_bytes": 46068 * 1024 * 1024,
            },
        ],
        "configured_gpu_indices": [1, 0],
    }


def test_probe_gpu_inventory_is_best_effort_when_nvidia_smi_is_unavailable(
    monkeypatch,
) -> None:
    def unavailable(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(subprocess, "run", unavailable)

    inventory = probe_gpu_inventory((0, 1))

    assert inventory.available is False
    assert inventory.gpus == ()
    assert "nvidia-smi" in inventory.warning


def test_probe_gpu_inventory_rejects_missing_configured_gpu(monkeypatch) -> None:
    completed = subprocess.CompletedProcess(
        args=["nvidia-smi"],
        returncode=0,
        stdout="0, NVIDIA L40S, 46068\n",
        stderr="",
    )
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: completed)

    with pytest.raises(ValueError, match="configured GPU 1"):
        probe_gpu_inventory((0, 1))


@pytest.mark.parametrize(
    "stdout",
    ["not,csv\n", "0, GPU, unknown\n", "0, GPU, -1\n", "0, GPU, 1\n0, GPU, 1\n"],
)
def test_probe_gpu_inventory_treats_malformed_output_as_unavailable(
    monkeypatch,
    stdout: str,
) -> None:
    completed = subprocess.CompletedProcess(
        args=["nvidia-smi"], returncode=0, stdout=stdout, stderr=""
    )
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: completed)

    inventory = probe_gpu_inventory((0,))

    assert inventory.available is False
    assert inventory.gpus == ()
    assert "invalid nvidia-smi output" in inventory.warning

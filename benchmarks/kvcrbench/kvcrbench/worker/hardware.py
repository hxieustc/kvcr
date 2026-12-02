# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import csv
import subprocess
from dataclasses import dataclass

_MIB = 1024 * 1024


@dataclass(frozen=True)
class GPUInfo:
    index: int
    name: str
    memory_total_bytes: int

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "name": self.name,
            "memory_total_bytes": self.memory_total_bytes,
        }


@dataclass(frozen=True)
class HardwareInventory:
    gpus: tuple[GPUInfo, ...] = ()
    available: bool = False
    warning: str | None = None

    def to_dict(self, configured_gpu_indices: tuple[int, ...]) -> dict[str, object]:
        return {
            "available": self.available,
            "warning": self.warning,
            "gpus": [gpu.to_dict() for gpu in self.gpus],
            "configured_gpu_indices": list(configured_gpu_indices),
        }


def probe_gpu_inventory(
    configured_gpu_indices: tuple[int, ...],
) -> HardwareInventory:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return HardwareInventory(warning=f"nvidia-smi unavailable: {error}")
    if result.returncode != 0:
        detail = result.stderr.strip() or f"exit status {result.returncode}"
        return HardwareInventory(warning=f"nvidia-smi unavailable: {detail}")
    try:
        gpus = _parse_inventory(result.stdout)
    except ValueError as error:
        return HardwareInventory(warning=f"invalid nvidia-smi output: {error}")
    present = {gpu.index for gpu in gpus}
    for index in configured_gpu_indices:
        if index not in present:
            raise ValueError(f"configured GPU {index} was not reported by nvidia-smi")
    return HardwareInventory(gpus=gpus, available=True)


def _parse_inventory(output: str) -> tuple[GPUInfo, ...]:
    gpus = []
    seen = set()
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if len(row) != 3:
            raise ValueError("expected index, name, and memory.total")
        try:
            index = int(row[0])
            memory_mib = int(row[2])
        except ValueError as error:
            raise ValueError("GPU index and memory must be integers") from error
        name = row[1].strip()
        if index < 0 or memory_mib < 0 or not name or index in seen:
            raise ValueError("GPU rows must have unique nonnegative values")
        seen.add(index)
        gpus.append(GPUInfo(index, name, memory_mib * _MIB))
    if not gpus:
        raise ValueError("no GPU rows")
    return tuple(sorted(gpus, key=lambda gpu: gpu.index))

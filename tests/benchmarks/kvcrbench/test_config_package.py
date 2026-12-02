# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations


def test_config_package_owns_schema_loading_and_validation() -> None:
    from benchmarks.kvcrbench.kvcrbench.config import loading, schema, validation

    assert schema.KVCRBenchConfig.__module__.endswith(".config.schema")
    assert schema.WorkerConfig.__module__.endswith(".config.schema")
    assert loading.resolve_config.__module__.endswith(".config.loading")
    assert validation.validate_config.__module__.endswith(".config.validation")


def test_config_package_reexports_stable_public_api() -> None:
    from benchmarks.kvcrbench.kvcrbench.config import (
        KVCRBenchConfig,
        WorkerConfig,
        loading,
        resolve_config,
        schema,
    )

    assert KVCRBenchConfig is schema.KVCRBenchConfig
    assert WorkerConfig is schema.WorkerConfig
    assert resolve_config is loading.resolve_config

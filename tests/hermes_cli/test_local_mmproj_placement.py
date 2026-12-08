"""Explicit MMProj placement and host memory accounting."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from hermes_cli.local_runtime import (
    bootstrap,
    catalog,
    growth,
    presets,
)
from hermes_cli.local_runtime.catalog import AssetFile
from hermes_cli.local_runtime.context_policy import (
    FLOOR,
    RUNTIME_OVERHEAD_BYTES,
)
from hermes_cli.local_runtime.estimator import (
    HardwareBudget,
    LayerKind,
    ModelProfile,
)
from hermes_cli.local_runtime.overrides import (
    ModelOverride,
    ResolvedModelOverride,
    OverrideValidationError,
)

GIB = 1 << 30
MODEL_ID = "Local-Vision-Q5_K_M"
PROJECTOR_BYTES = 921705024


@pytest.fixture
def vision_environment(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "HERMES_HOME",
        str(tmp_path / ".hermes"),
    )

    gguf = tmp_path / f"{MODEL_ID}.gguf"
    gguf.touch()

    assets = tmp_path / "assets"
    assets.mkdir()

    projector = assets / "local-mmproj.gguf"
    projector.touch()

    monkeypatch.setattr(
        bootstrap, "assets_dir", lambda: assets,
    )

    entry = replace(
        catalog._packaged_catalog()[0],
        mmproj=AssetFile(
            "local-mmproj.gguf",
            PROJECTOR_BYTES,
        ),
        mtp=False,
        mtp_head=None,
        draft=None,
        sampling={},
    )

    profile = ModelProfile(
        name=MODEL_ID,
        weights_bytes=6 * GIB,
        embd_table_bytes=0,
        n_ctx_train=FLOOR,
        layers=[(LayerKind.FULL, 4096)] * 8,
        n_vocab=131072,
    )

    budget = HardwareBudget(
        usable_vram_bytes=8 * GIB,
        total_device_bytes=10 * GIB,
        ram_available_bytes=16 * GIB,
    )

    monkeypatch.setattr(
        catalog, "entry_for_model", lambda _: entry,
    )

    monkeypatch.setattr(
        presets,
        "read_gguf_header",
        lambda path: SimpleNamespace(
            sampling_defaults={},
        ),
    )

    monkeypatch.setattr(
        presets,
        "profile_from_gguf",
        lambda header: profile,
    )

    monkeypatch.setattr(
        growth,
        "load_window_overrides",
        dict,
    )

    return gguf, projector, budget, profile


def set_device(monkeypatch, device):
    monkeypatch.setattr(
        presets,
        "load_model_override",
        lambda _: ModelOverride(mmproj_device=device),
    )


def test_cpu_projector_memory_accounting():
    budget = HardwareBudget(8 * GIB, 10 * GIB, 16 * GIB)

    companions = presets._Companions(
        nbytes=PROJECTOR_BYTES,
        mmproj_bytes=PROJECTOR_BYTES,
    )

    remaining, overhead, host_bytes = (
        presets._projector_memory(
            budget,
            companions,
            ResolvedModelOverride(mmproj_device="cpu"),
        )
    )

    assert remaining.usable_vram_bytes == budget.usable_vram_bytes

    assert remaining.ram_available_bytes == (
        budget.ram_available_bytes - PROJECTOR_BYTES
    )

    assert overhead == RUNTIME_OVERHEAD_BYTES
    assert host_bytes == PROJECTOR_BYTES

    assert overhead + host_bytes == (
        RUNTIME_OVERHEAD_BYTES + companions.nbytes
    )

    assert budget.ram_available_bytes == 16 * GIB


@pytest.mark.parametrize("device", [None, "gpu"])
def test_default_gpu_accounting_unchanged(device):
    budget = HardwareBudget(8 * GIB, 10 * GIB, 16 * GIB)

    companions = presets._Companions(
        nbytes=PROJECTOR_BYTES,
        mmproj_bytes=PROJECTOR_BYTES,
    )

    remaining, overhead, host_bytes = (
        presets._projector_memory(
            budget,
            companions,
            ResolvedModelOverride(mmproj_device=device),
        )
    )

    assert remaining == budget
    assert host_bytes == 0

    assert overhead == (
        RUNTIME_OVERHEAD_BYTES + PROJECTOR_BYTES
    )


def test_cpu_reserve_does_not_remove_other_companions():
    budget = HardwareBudget(8 * GIB, 10 * GIB, 16 * GIB)
    other_bytes = 512 << 20

    companions = presets._Companions(
        nbytes=PROJECTOR_BYTES + other_bytes,
        mmproj_bytes=PROJECTOR_BYTES,
    )

    _, overhead, host_bytes = presets._projector_memory(
        budget,
        companions,
        ResolvedModelOverride(mmproj_device="cpu"),
    )

    assert overhead == (
        RUNTIME_OVERHEAD_BYTES + other_bytes
    )
    assert host_bytes == PROJECTOR_BYTES


def test_insufficient_projector_ram():
    budget = HardwareBudget(
        8 * GIB, 10 * GIB, PROJECTOR_BYTES - 1,
    )

    companions = presets._Companions(
        nbytes=PROJECTOR_BYTES,
        mmproj_bytes=PROJECTOR_BYTES,
    )

    with pytest.raises(
        OverrideValidationError,
        match="Insufficient host RAM",
    ):
        presets._projector_memory(
            budget,
            companions,
            ResolvedModelOverride(mmproj_device="cpu"),
        )


@pytest.mark.parametrize("device", [None, "auto", "cpu", "gpu"])
def test_projector_preset_keys(
    vision_environment, monkeypatch, device,
):
    gguf, projector, budget, _ = vision_environment

    set_device(monkeypatch, device)

    result = presets.preset_for_model(
        gguf, budget, set(),
        requested_window=FLOOR,
    )

    assert result.refusal is None
    assert result.window == FLOOR
    assert result.keys["mmproj"] == str(projector)

    if device == "cpu":
        assert result.keys["mmproj-device"] == "none"
        assert "mmproj-offload" not in result.keys

    elif device == "gpu":
        assert result.keys["mmproj-offload"] == "on"
        assert "mmproj-device" not in result.keys

    else:
        assert "mmproj-device" not in result.keys
        assert "mmproj-offload" not in result.keys


def test_cpu_projector_missing_refuses(
    vision_environment, monkeypatch,
):
    gguf, projector, budget, _ = vision_environment

    projector.unlink()
    set_device(monkeypatch, "cpu")

    result = presets.preset_for_model(
        gguf, budget, set(),
    )

    assert result.refusal
    assert "staged projector" in result.refusal
    assert result.keys is None


@pytest.mark.parametrize("live_only", [False, True])
def test_cpu_projector_insufficient_ram_refuses(
    vision_environment, monkeypatch, live_only,
):
    gguf, _, budget, _ = vision_environment

    set_device(monkeypatch, "cpu")

    small = replace(
        budget,
        ram_available_bytes=PROJECTOR_BYTES - 1,
    )

    result = presets.preset_for_model(
        gguf,
        budget if live_only else small,
        set(),
        live=small if live_only else None,
    )

    assert result.refusal
    assert "Insufficient host RAM" in result.refusal
    assert result.keys is None


def test_cpu_projector_plans_with_reserved_ram(
    vision_environment, monkeypatch,
):
    gguf, _, budget, _ = vision_environment

    set_device(monkeypatch, "cpu")

    original = presets.plan_launch
    calls = []

    def record(profile, actual_budget, **kwargs):
        calls.append((actual_budget, kwargs))
        return original(profile, actual_budget, **kwargs)

    monkeypatch.setattr(presets, "plan_launch", record)

    result = presets.preset_for_model(
        gguf, budget, set(),
    )

    assert result.refusal is None
    assert calls

    actual_budget, kwargs = calls[0]

    assert actual_budget.ram_available_bytes == (
        budget.ram_available_bytes - PROJECTOR_BYTES
    )
    assert kwargs["fixed_overhead"] == RUNTIME_OVERHEAD_BYTES


def test_cpu_projector_preserves_total_resident_price(
    vision_environment, monkeypatch,
):
    gguf, _, budget, _ = vision_environment

    set_device(monkeypatch, "gpu")
    gpu_price = presets.resident_footprint(
        gguf, budget, FLOOR,
    )

    set_device(monkeypatch, "cpu")
    cpu_price = presets.resident_footprint(
        gguf, budget, FLOOR,
    )

    assert gpu_price is not None
    assert cpu_price == gpu_price


def test_cpu_projector_preserves_total_launch_price(
    vision_environment, monkeypatch,
):
    gguf, _, budget, _ = vision_environment

    set_device(monkeypatch, "gpu")
    gpu_price = presets._launch_footprint(
        gguf, budget,
    )

    set_device(monkeypatch, "cpu")
    cpu_price = presets._launch_footprint(
        gguf, budget,
    )

    assert gpu_price is not None
    assert cpu_price == gpu_price


def test_cpu_projector_refuses_insufficient_combined_memory(
    vision_environment, monkeypatch,
):
    gguf, _, budget, _ = vision_environment

    set_device(monkeypatch, "cpu")

    small = replace(
        budget,
        usable_vram_bytes=2 * GIB,
        ram_available_bytes=2 * GIB,
    )

    result = presets.preset_for_model(
        gguf, small, set(),
    )

    assert result.refusal
    assert result.keys is None


def test_cpu_projector_caps_resident_count(
    vision_environment, monkeypatch,
):
    gguf, _, budget, _ = vision_environment

    set_device(monkeypatch, "cpu")

    monkeypatch.setattr(
        bootstrap, "staged_in", lambda _: [gguf],
    )

    assert presets.admitted_residency_count(
        gguf.parent, budget, 4,
    ) == 1


def test_cpu_projector_prevents_growth(monkeypatch):
    from hermes_cli.local_runtime import overrides

    monkeypatch.setattr(
        bootstrap,
        "get_supervisor",
        lambda: SimpleNamespace(),
    )

    monkeypatch.setattr(
        growth,
        "is_managed_endpoint",
        lambda _: True,
    )

    monkeypatch.setattr(
        overrides,
        "load_model_override",
        lambda _: ModelOverride(mmproj_device="cpu"),
    )

    monkeypatch.setattr(
        bootstrap,
        "staged_models",
        lambda: pytest.fail("Growth must stop before model scan"),
    )

    result = growth.maybe_grow_window(
        MODEL_ID,
        base_url="http://127.0.0.1:1/v1",
        session_tokens=60000,
        current_window=FLOOR,
    )

    assert result is None

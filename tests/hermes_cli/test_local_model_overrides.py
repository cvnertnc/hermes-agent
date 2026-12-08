"""Regression tests for opt-in per-model runtime overrides."""

import pytest

from hermes_cli.local_runtime.overrides import (
    ModelOverride,
    OverrideValidationError,
    parse_model_override,
    resolve_batch_sizes,
)


MODEL = "Qwen3.5-9B-Q5_K_M"
OTHER_MODEL = "Spark-X2.6-4B-Q5_K_M"


def config_for(raw):
    return {
        "local_runtime": {
            "model_overrides": {
                MODEL: raw,
            },
        },
    }


@pytest.mark.parametrize("config", [
    {},
    {"local_runtime": {}},
    {"local_runtime": {"model_overrides": {}}},
    config_for({}),
])
def test_missing_override_keeps_defaults(config):
    assert parse_model_override(MODEL, config) == ModelOverride()


def test_valid_override():
    config = config_for({
        "batch_size": 2048,
        "ubatch_size": 512,
        "cpu_ffn_blocks": 4,
    })

    assert parse_model_override(MODEL, config) == ModelOverride(
        batch_size=2048,
        ubatch_size=512,
        cpu_ffn_blocks=4,
    )


def test_model_isolation():
    config = config_for({"cpu_ffn_blocks": 4})

    assert parse_model_override(OTHER_MODEL, config) == ModelOverride()


def test_zero_ffn_override_is_explicit():
    result = parse_model_override(
        MODEL, config_for({"cpu_ffn_blocks": 0})
    )

    assert result.cpu_ffn_blocks == 0
    assert ModelOverride().cpu_ffn_blocks is None


@pytest.mark.parametrize("raw", [
    {"batch_size": 0},
    {"batch_size": -1},
    {"batch_size": True},
    {"batch_size": "2048"},
    {"batch_size": 2048.0},
    {"ubatch_size": 0},
    {"ubatch_size": False},
    {"cpu_ffn_blocks": -1},
    {"cpu_ffn_blocks": True},
    {"cpu_ffn_blocks": 4.5},
    {"unknown_option": 123},
    {"batch_size": 512, "ubatch_size": 2048},
    [],
    None,
])
def test_invalid_override(raw):
    with pytest.raises(OverrideValidationError):
        parse_model_override(MODEL, config_for(raw))


@pytest.mark.parametrize("config", [
    {"local_runtime": []},
    {"local_runtime": {"model_overrides": []}},
])
def test_invalid_config_shape(config):
    with pytest.raises(OverrideValidationError):
        parse_model_override(MODEL, config)


def test_resolve_default_batch_sizes():
    assert resolve_batch_sizes(
        ModelOverride(),
        default_batch=2048,
        default_ubatch=2048,
    ) == (2048, 2048)


def test_resolve_partial_override():
    assert resolve_batch_sizes(
        ModelOverride(ubatch_size=512),
        default_batch=2048,
        default_ubatch=2048,
    ) == (2048, 512)


def test_resolve_invalid_effective_batch_sizes():
    with pytest.raises(OverrideValidationError):
        resolve_batch_sizes(
            ModelOverride(batch_size=512),
            default_batch=2048,
            default_ubatch=2048,
        )


def test_load_override_from_explicit_config():
    from hermes_cli.local_runtime.overrides import load_model_override

    result = load_model_override(
        MODEL,
        config=config_for({"cpu_ffn_blocks": 4}),
    )

    assert result == ModelOverride(cpu_ffn_blocks=4)


def test_load_override_from_root_config(monkeypatch):
    from hermes_cli import config_effective
    from hermes_cli.local_runtime.overrides import load_model_override

    monkeypatch.setattr(
        config_effective,
        "load_root_config",
        lambda: config_for({
            "batch_size": 2048,
            "ubatch_size": 512,
            "cpu_ffn_blocks": 4,
        }),
    )

    assert load_model_override(MODEL) == ModelOverride(
        batch_size=2048,
        ubatch_size=512,
        cpu_ffn_blocks=4,
    )


def test_load_override_without_configuration(monkeypatch):
    from hermes_cli import config_effective
    from hermes_cli.local_runtime.overrides import load_model_override

    monkeypatch.setattr(
        config_effective,
        "load_root_config",
        lambda: {"local_runtime": {}},
    )

    assert load_model_override(MODEL) == ModelOverride()


@pytest.mark.parametrize("ubatch", [512, 1024, 2048])
def test_custom_ubatch_logits_bytes(ubatch):
    from hermes_cli.local_runtime.context_policy import ub_logits_bytes

    assert ub_logits_bytes(
        248320,
        mtp_capable=False,
        ubatch_size=ubatch,
    ) == ubatch * 248320 * 4


def test_default_logits_policy_is_unchanged():
    from hermes_cli.local_runtime.context_policy import ub_logits_bytes

    vocab = 248320

    assert ub_logits_bytes(
        vocab, mtp_capable=False
    ) == 2048 * vocab * 4

    assert ub_logits_bytes(
        vocab, mtp_capable=True
    ) == 512 * vocab * 4 * 2

    assert ub_logits_bytes(
        vocab, mtp_capable=True, mtp_prefill=True
    ) == int(2048 * vocab * 4 * 1.5)


def test_custom_ubatch_window_compute():
    from hermes_cli.local_runtime.context_policy import posture_profile
    from hermes_cli.local_runtime.estimator import ModelProfile

    profile = ModelProfile(
        "test-model", 4 << 30, 0, 65536, [],
        architecture="qwen4exp",
    )

    default = posture_profile(
        profile, mtp_capable=False, mtp_prefill=False,
    )

    custom = posture_profile(
        profile, mtp_capable=False, mtp_prefill=False,
        ubatch_size=512,
    )

    assert default.window_compute_per_token == 46 * 2048
    assert custom.window_compute_per_token == 46 * 512


def test_custom_ubatch_launch_overhead():
    from hermes_cli.local_runtime.context_policy import plan_launch
    from hermes_cli.local_runtime.estimator import (
        HardwareBudget, ModelProfile,
    )

    profile = ModelProfile(
        "test-model", 4 << 30, 0, 65536, [],
        n_vocab=248320,
    )

    budget = HardwareBudget(
        8 << 30, 8 << 30, 16 << 30,
    )

    default = plan_launch(profile, budget)

    custom = plan_launch(
        profile, budget, ubatch_size=512,
    )

    assert (
        default.overhead_bytes - custom.overhead_bytes
    ) == (2048 - 512) * 248320 * 4


@pytest.mark.parametrize("ubatch", [0, -1, True, "512"])
def test_invalid_planner_ubatch(ubatch):
    from hermes_cli.local_runtime.context_policy import plan_launch
    from hermes_cli.local_runtime.estimator import (
        HardwareBudget, ModelProfile,
    )

    profile = ModelProfile(
        "test-model", 4 << 30, 0, 65536, [],
    )

    budget = HardwareBudget(
        8 << 30, 8 << 30, 16 << 30,
    )

    with pytest.raises(ValueError):
        plan_launch(profile, budget, ubatch_size=ubatch)


def test_custom_ubatch_rejects_mtp():
    from hermes_cli.local_runtime.context_policy import plan_launch
    from hermes_cli.local_runtime.estimator import (
        HardwareBudget, ModelProfile,
    )

    profile = ModelProfile(
        "test-model", 4 << 30, 0, 65536, [],
    )

    budget = HardwareBudget(
        8 << 30, 8 << 30, 16 << 30,
    )

    with pytest.raises(ValueError, match="MTP"):
        plan_launch(
            profile, budget,
            mtp_capable=True,
            ubatch_size=512,
        )


@pytest.fixture
def hybrid_profile():
    from hermes_cli.local_runtime.estimator import (
        LayerKind,
        ModelProfile,
    )

    layers = [
        (
            LayerKind.FULL
            if (index + 1) % 4 == 0
            else LayerKind.RECURRENT,
            0,
        )
        for index in range(32)
    ]

    return ModelProfile(
        name=MODEL,
        weights_bytes=6 << 30,
        embd_table_bytes=0,
        n_ctx_train=262144,
        layers=layers,
        architecture="qwen35",
        ffn_block_bytes={
            index: 100 << 20
            for index in range(32)
        },
    )


@pytest.mark.parametrize("count,expected", [
    (None, None),
    (0, []),
    (1, [0]),
    (4, [0, 1, 2, 4]),
    (8, [0, 1, 2, 4, 5, 6, 8, 9]),
    (12, [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]),
])
def test_dynamic_ffn_selection(
    hybrid_profile, count, expected,
):
    from hermes_cli.local_runtime.overrides import (
        resolve_cpu_ffn_blocks,
    )

    result = resolve_cpu_ffn_blocks(
        ModelOverride(cpu_ffn_blocks=count),
        hybrid_profile,
    )

    assert result == expected


def test_all_recurrent_blocks(hybrid_profile):
    from hermes_cli.local_runtime.overrides import (
        resolve_cpu_ffn_blocks,
    )

    result = resolve_cpu_ffn_blocks(
        ModelOverride(cpu_ffn_blocks=24),
        hybrid_profile,
    )

    assert len(result) == 24
    assert all((index + 1) % 4 != 0 for index in result)


def test_excessive_ffn_blocks(hybrid_profile):
    from hermes_cli.local_runtime.overrides import (
        resolve_cpu_ffn_blocks,
    )

    with pytest.raises(OverrideValidationError):
        resolve_cpu_ffn_blocks(
            ModelOverride(cpu_ffn_blocks=25),
            hybrid_profile,
        )


@pytest.mark.parametrize("kwargs", [
    {"uma": True},
    {"mtp_capable": True},
])
def test_unsupported_ffn_posture(hybrid_profile, kwargs):
    from hermes_cli.local_runtime.overrides import (
        resolve_cpu_ffn_blocks,
    )

    with pytest.raises(OverrideValidationError):
        resolve_cpu_ffn_blocks(
            ModelOverride(cpu_ffn_blocks=4),
            hybrid_profile,
            **kwargs,
        )


def test_moe_ffn_override_rejected(hybrid_profile):
    from dataclasses import replace
    from hermes_cli.local_runtime.overrides import (
        resolve_cpu_ffn_blocks,
    )

    profile = replace(hybrid_profile, moe=True)

    with pytest.raises(OverrideValidationError):
        resolve_cpu_ffn_blocks(
            ModelOverride(cpu_ffn_blocks=4),
            profile,
        )


def test_dense_ffn_override_rejected(hybrid_profile):
    from dataclasses import replace
    from hermes_cli.local_runtime.estimator import LayerKind
    from hermes_cli.local_runtime.overrides import (
        resolve_cpu_ffn_blocks,
    )

    profile = replace(
        hybrid_profile,
        layers=[(LayerKind.FULL, 4096)] * 32,
    )

    with pytest.raises(OverrideValidationError):
        resolve_cpu_ffn_blocks(
            ModelOverride(cpu_ffn_blocks=4),
            profile,
        )


def test_missing_ffn_metadata(hybrid_profile):
    from dataclasses import replace
    from hermes_cli.local_runtime.overrides import (
        resolve_cpu_ffn_blocks,
    )

    profile = replace(
        hybrid_profile,
        ffn_block_bytes={},
    )

    with pytest.raises(OverrideValidationError):
        resolve_cpu_ffn_blocks(
            ModelOverride(cpu_ffn_blocks=4),
            profile,
        )


def test_ffn_tensor_override_pattern():
    from hermes_cli.local_runtime.overrides import (
        cpu_ffn_override_pattern,
    )

    assert cpu_ffn_override_pattern(
        [0, 1, 2, 4]
    ) == r"blk\.(0|1|2|4)\.ffn_.*\.weight=CPU"


def test_empty_ffn_tensor_override_pattern():
    from hermes_cli.local_runtime.overrides import (
        cpu_ffn_override_pattern,
    )

    assert cpu_ffn_override_pattern([]) is None


def test_resolved_empty_override(hybrid_profile):
    from hermes_cli.local_runtime.overrides import (
        ResolvedModelOverride,
        resolve_model_override,
    )

    assert resolve_model_override(
        ModelOverride(),
        hybrid_profile,
    ) == ResolvedModelOverride()


def test_resolved_complete_override(hybrid_profile):
    from hermes_cli.local_runtime.overrides import (
        ResolvedModelOverride,
        resolve_model_override,
    )

    result = resolve_model_override(
        ModelOverride(
            batch_size=2048,
            ubatch_size=512,
            cpu_ffn_blocks=4,
        ),
        hybrid_profile,
    )

    assert result == ResolvedModelOverride(
        batch_size=2048,
        ubatch_size=512,
        cpu_ffn_blocks=(0, 1, 2, 4),
    )


def test_resolved_ubatch_only(hybrid_profile):
    from hermes_cli.local_runtime.overrides import (
        ResolvedModelOverride,
        resolve_model_override,
    )

    assert resolve_model_override(
        ModelOverride(ubatch_size=512),
        hybrid_profile,
    ) == ResolvedModelOverride(
        batch_size=2048,
        ubatch_size=512,
    )


def test_resolved_ffn_only(hybrid_profile):
    from hermes_cli.local_runtime.overrides import (
        ResolvedModelOverride,
        resolve_model_override,
    )

    assert resolve_model_override(
        ModelOverride(cpu_ffn_blocks=4),
        hybrid_profile,
    ) == ResolvedModelOverride(
        cpu_ffn_blocks=(0, 1, 2, 4),
    )


def test_resolved_zero_ffn(hybrid_profile):
    from hermes_cli.local_runtime.overrides import (
        ResolvedModelOverride,
        resolve_model_override,
    )

    assert resolve_model_override(
        ModelOverride(cpu_ffn_blocks=0),
        hybrid_profile,
    ) == ResolvedModelOverride(
        cpu_ffn_blocks=(),
    )


@pytest.mark.parametrize("kwargs", [
    {"mtp_capable": True},
    {"dflash_capable": True},
])
def test_resolved_override_rejects_speculation(
    hybrid_profile, kwargs,
):
    from hermes_cli.local_runtime.overrides import (
        resolve_model_override,
    )

    with pytest.raises(OverrideValidationError):
        resolve_model_override(
            ModelOverride(ubatch_size=512),
            hybrid_profile,
            **kwargs,
        )


@pytest.mark.parametrize("kwargs", [
    {"mtp_capable": True},
    {"dflash_capable": True},
])
def test_empty_override_preserves_speculation(
    hybrid_profile, kwargs,
):
    from hermes_cli.local_runtime.overrides import (
        ResolvedModelOverride,
        resolve_model_override,
    )

    assert resolve_model_override(
        ModelOverride(),
        hybrid_profile,
        **kwargs,
    ) == ResolvedModelOverride()


def test_resolved_invalid_effective_batch(hybrid_profile):
    from hermes_cli.local_runtime.overrides import (
        resolve_model_override,
    )

    with pytest.raises(OverrideValidationError):
        resolve_model_override(
            ModelOverride(batch_size=512),
            hybrid_profile,
        )


@pytest.fixture
def preset_environment(
    tmp_path, monkeypatch, hybrid_profile,
):
    from types import SimpleNamespace

    from hermes_cli.local_runtime import presets
    from hermes_cli.local_runtime.estimator import HardwareBudget
    from hermes_cli.local_runtime import catalog, growth

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    gguf = tmp_path / f"{MODEL}.gguf"
    gguf.touch()

    monkeypatch.setattr(
        presets,
        "read_gguf_header",
        lambda path: SimpleNamespace(
            path=path,
            sampling_defaults={},
        ),
    )

    monkeypatch.setattr(
        presets,
        "profile_from_gguf",
        lambda header: hybrid_profile,
    )

    monkeypatch.setattr(
        catalog,
        "entry_for_model",
        lambda model_id: None,
    )

    monkeypatch.setattr(
        growth,
        "load_window_overrides",
        dict,
    )

    budget = HardwareBudget(
        usable_vram_bytes=6 << 30,
        total_device_bytes=8 << 30,
        ram_available_bytes=16 << 30,
    )

    return presets, gguf, budget


def test_preset_applies_model_override(
    preset_environment, monkeypatch,
):
    presets, gguf, budget = preset_environment

    monkeypatch.setattr(
        presets,
        "load_model_override",
        lambda model_id: ModelOverride(
            batch_size=2048,
            ubatch_size=512,
            cpu_ffn_blocks=4,
        ),
    )

    result = presets.preset_for_model(
        gguf, budget, set(),
    )

    assert result.refusal is None
    assert result.keys["batch-size"] == "2048"
    assert result.keys["ubatch-size"] == "512"

    assert result.keys["override-tensor"] == (
        r"blk\.(0|1|2|4)\.ffn_.*\.weight=CPU"
    )


def test_preset_without_override(
    preset_environment, monkeypatch,
):
    presets, gguf, budget = preset_environment

    monkeypatch.setattr(
        presets,
        "load_model_override",
        lambda model_id: ModelOverride(),
    )

    result = presets.preset_for_model(
        gguf, budget, set(),
    )

    assert result.refusal is None
    assert result.keys["batch-size"] == "2048"
    assert result.keys["ubatch-size"] == "2048"


def test_preset_zero_ffn_override(
    preset_environment, monkeypatch,
):
    presets, gguf, budget = preset_environment

    monkeypatch.setattr(
        presets,
        "load_model_override",
        lambda model_id: ModelOverride(
            cpu_ffn_blocks=0,
        ),
    )

    result = presets.preset_for_model(
        gguf, budget, set(),
    )

    assert result.refusal is None
    assert "override-tensor" not in result.keys


def test_preset_refuses_invalid_override(
    preset_environment, monkeypatch,
):
    presets, gguf, budget = preset_environment

    monkeypatch.setattr(
        presets,
        "load_model_override",
        lambda model_id: ModelOverride(
            cpu_ffn_blocks=999,
        ),
    )

    result = presets.preset_for_model(
        gguf, budget, set(),
    )

    assert result.refusal is not None
    assert result.keys is None
    assert result.window == 0


def test_preset_preserves_physics_refusal(
    preset_environment, monkeypatch,
):
    from dataclasses import replace

    presets, gguf, budget = preset_environment

    monkeypatch.setattr(
        presets,
        "load_model_override",
        lambda model_id: ModelOverride(
            batch_size=2048,
            ubatch_size=512,
            cpu_ffn_blocks=4,
        ),
    )

    insufficient = replace(
        budget,
        usable_vram_bytes=1 << 30,
        total_device_bytes=2 << 30,
        ram_available_bytes=1 << 30,
    )

    result = presets.preset_for_model(
        gguf, insufficient, set(),
    )

    assert result.refusal is not None
    assert result.keys is None


def test_preset_override_model_isolation(
    preset_environment, monkeypatch,
):
    presets, gguf, budget = preset_environment

    monkeypatch.setattr(
        presets,
        "load_model_override",
        lambda model_id: (
            ModelOverride(ubatch_size=512)
            if model_id == MODEL
            else ModelOverride()
        ),
    )

    other = gguf.parent / f"{OTHER_MODEL}.gguf"
    other.touch()

    first = presets.preset_for_model(
        gguf, budget, set(),
    )

    second = presets.preset_for_model(
        other, budget, set(),
    )

    assert first.keys["ubatch-size"] == "512"
    assert second.keys["ubatch-size"] == "2048"


def test_manual_ffn_blocks_prevent_context_growth(monkeypatch):
    from types import SimpleNamespace

    from hermes_cli.local_runtime import (
        bootstrap,
        growth,
        overrides,
    )

    monkeypatch.setattr(
        bootstrap,
        "get_supervisor",
        lambda: SimpleNamespace(),
    )

    monkeypatch.setattr(
        growth,
        "is_managed_endpoint",
        lambda url: True,
    )

    monkeypatch.setattr(
        overrides,
        "load_model_override",
        lambda model_id: ModelOverride(cpu_ffn_blocks=4),
    )

    monkeypatch.setattr(
        bootstrap,
        "staged_models",
        lambda: pytest.fail(
            "Manual FFN placement must block growth planning"
        ),
    )

    result = growth.maybe_grow_window(
        MODEL,
        base_url="http://127.0.0.1:18434/v1",
        session_tokens=60000,
        current_window=65536,
    )

    assert result is None


@pytest.mark.parametrize("override", [
    ModelOverride(),
    ModelOverride(batch_size=2048),
    ModelOverride(ubatch_size=512),
    ModelOverride(cpu_ffn_blocks=0),
])
def test_other_overrides_preserve_growth_path(
    monkeypatch, override,
):
    from types import SimpleNamespace

    from hermes_cli.local_runtime import (
        bootstrap,
        growth,
        overrides,
    )

    monkeypatch.setattr(
        bootstrap,
        "get_supervisor",
        lambda: SimpleNamespace(),
    )

    monkeypatch.setattr(
        growth,
        "is_managed_endpoint",
        lambda url: True,
    )

    monkeypatch.setattr(
        overrides,
        "load_model_override",
        lambda model_id: override,
    )

    calls = []

    def staged():
        calls.append(True)
        return []

    monkeypatch.setattr(
        bootstrap,
        "staged_models",
        staged,
    )

    growth.maybe_grow_window(
        MODEL,
        base_url="http://127.0.0.1:18434/v1",
        session_tokens=60000,
        current_window=65536,
    )

    assert calls == [True]


@pytest.mark.parametrize("blocks", [
    None,
    (),
])
def test_automatic_context_profile_unchanged(
    hybrid_profile, blocks,
):
    from hermes_cli.local_runtime.overrides import (
        ResolvedModelOverride,
        constrain_context_profile,
    )

    result = constrain_context_profile(
        hybrid_profile,
        ResolvedModelOverride(cpu_ffn_blocks=blocks),
    )

    assert result is hybrid_profile
    assert result.n_ctx_train == 262144


def test_manual_ffn_context_profile_limit(hybrid_profile):
    from hermes_cli.local_runtime.overrides import (
        ResolvedModelOverride,
        constrain_context_profile,
    )

    result = constrain_context_profile(
        hybrid_profile,
        ResolvedModelOverride(
            cpu_ffn_blocks=(0, 1, 2, 4),
        ),
    )

    assert result.n_ctx_train == 65536
    assert hybrid_profile.n_ctx_train == 262144
    assert result.layers == hybrid_profile.layers
    assert result.weights_bytes == hybrid_profile.weights_bytes


def test_manual_ffn_preserves_smaller_native_context(
    hybrid_profile,
):
    from dataclasses import replace

    from hermes_cli.local_runtime.overrides import (
        ResolvedModelOverride,
        constrain_context_profile,
    )

    profile = replace(
        hybrid_profile,
        n_ctx_train=32768,
    )

    result = constrain_context_profile(
        profile,
        ResolvedModelOverride(cpu_ffn_blocks=(0,)),
    )

    assert result.n_ctx_train == 32768


@pytest.mark.parametrize("requested", [
    98304,
    147456,
    221184,
    262144,
])
def test_manual_ffn_caps_requested_context(
    preset_environment, monkeypatch, requested,
):
    presets, gguf, budget = preset_environment

    monkeypatch.setattr(
        presets,
        "load_model_override",
        lambda model_id: ModelOverride(
            batch_size=2048,
            ubatch_size=512,
            cpu_ffn_blocks=4,
        ),
    )

    result = presets.preset_for_model(
        gguf,
        budget,
        set(),
        requested_window=requested,
    )

    assert result.refusal is None
    assert result.window == 65536
    assert result.keys["ctx-size"] == "65536"


def test_manual_ffn_caps_saved_context(
    preset_environment, monkeypatch,
):
    from hermes_cli.local_runtime import growth

    presets, gguf, budget = preset_environment

    monkeypatch.setattr(
        growth,
        "load_window_overrides",
        lambda: {MODEL: 147456},
    )

    monkeypatch.setattr(
        presets,
        "load_model_override",
        lambda model_id: ModelOverride(
            batch_size=2048,
            ubatch_size=512,
            cpu_ffn_blocks=4,
        ),
    )

    result = presets.preset_for_model(
        gguf, budget, set(),
    )

    assert result.refusal is None
    assert result.window == 65536


def test_root_override_loader_ignores_profile_config(
    monkeypatch,
):
    from hermes_cli import config, config_effective
    from hermes_cli.local_runtime.overrides import (
        load_model_override,
    )

    monkeypatch.setattr(
        config_effective,
        "load_root_config",
        lambda: config_for({
            "batch_size": 2048,
            "ubatch_size": 512,
            "cpu_ffn_blocks": 4,
        }),
    )

    monkeypatch.setattr(
        config,
        "load_config_readonly",
        lambda: pytest.fail(
            "Runtime overrides must not read profile config"
        ),
    )

    result = load_model_override(MODEL)

    assert result == ModelOverride(
        batch_size=2048,
        ubatch_size=512,
        cpu_ffn_blocks=4,
    )


def test_root_override_unavailable_fails_closed(
    monkeypatch,
):
    from hermes_cli import config_effective
    from hermes_cli.local_runtime.overrides import (
        load_model_override,
    )

    def unavailable():
        raise config_effective.RootConfigUnavailable(
            "Named profile worker"
        )

    monkeypatch.setattr(
        config_effective,
        "load_root_config",
        unavailable,
    )

    with pytest.raises(
        OverrideValidationError,
        match="Root runtime configuration is unavailable",
    ):
        load_model_override(MODEL)


def test_explicit_override_config_bypasses_root_loader(
    monkeypatch,
):
    from hermes_cli import config_effective
    from hermes_cli.local_runtime.overrides import (
        load_model_override,
    )

    monkeypatch.setattr(
        config_effective,
        "load_root_config",
        lambda: pytest.fail(
            "Explicit config must bypass the root loader"
        ),
    )

    result = load_model_override(
        MODEL,
        config=config_for({
            "cpu_ffn_blocks": 4,
        }),
    )

    assert result == ModelOverride(cpu_ffn_blocks=4)


@pytest.mark.parametrize("reduction", [
    256 << 20,
    1 << 30,
    2 << 30,
])
def test_manual_ffn_refuses_reduced_live_budget(
    preset_environment, monkeypatch, reduction,
):
    from dataclasses import replace

    presets, gguf, budget = preset_environment

    monkeypatch.setattr(
        presets,
        "load_model_override",
        lambda model_id: ModelOverride(
            batch_size=2048,
            ubatch_size=512,
            cpu_ffn_blocks=4,
        ),
    )

    live = replace(
        budget,
        usable_vram_bytes=(
            budget.usable_vram_bytes - reduction
        ),
    )

    result = presets.preset_for_model(
        gguf, budget, set(), live=live,
    )

    assert result.refusal is not None
    assert result.keys is None
    assert result.window == 0


def test_manual_ffn_accepts_full_planning_budget(
    preset_environment, monkeypatch,
):
    presets, gguf, budget = preset_environment

    monkeypatch.setattr(
        presets,
        "load_model_override",
        lambda model_id: ModelOverride(
            batch_size=2048,
            ubatch_size=512,
            cpu_ffn_blocks=4,
        ),
    )

    result = presets.preset_for_model(
        gguf, budget, set(), live=budget,
    )

    assert result.refusal is None
    assert result.manual_ffn is True
    assert result.window == 65536


def test_automatic_policy_preserves_live_fit(
    preset_environment, monkeypatch,
):
    from dataclasses import replace

    presets, gguf, budget = preset_environment

    monkeypatch.setattr(
        presets,
        "load_model_override",
        lambda model_id: ModelOverride(),
    )

    live = replace(
        budget,
        usable_vram_bytes=4 << 30,
    )

    result = presets.preset_for_model(
        gguf, budget, set(), live=live,
    )

    assert result.refusal is None
    assert result.manual_ffn is False


@pytest.mark.parametrize("manual", [True, False])
def test_manual_ffn_metadata_roundtrip(
    tmp_path, manual,
):
    from hermes_cli.local_runtime.presets import (
        PresetEntry,
        render_presets,
        read_preset_decisions,
    )

    entry = PresetEntry(
        model_id=MODEL,
        window=65536,
        spilled=True,
        manual_ffn=manual,
        keys={"ctx-size": "65536"},
    )

    path = tmp_path / "presets.ini"
    path.write_text(
        render_presets([entry]),
        encoding="utf-8",
    )

    result = read_preset_decisions(path)[MODEL]

    assert result.manual_ffn is manual
    assert result.window == 65536
    assert result == entry


def test_refused_override_has_no_router_section():
    import configparser

    from hermes_cli.local_runtime.presets import (
        PresetEntry,
        render_presets,
    )

    entry = PresetEntry(
        model_id=MODEL,
        window=0,
        spilled=False,
        refusal="Invalid runtime override",
    )

    parser = configparser.ConfigParser(
        interpolation=None,
    )
    parser.read_string(render_presets([entry]))

    assert MODEL not in parser.sections()


def test_running_manual_ffn_blocks_growth_after_config_change(
    preset_environment, monkeypatch,
):
    from types import SimpleNamespace

    from hermes_cli.local_runtime import (
        bootstrap,
        context_policy,
        gguf as gguf_module,
        growth,
        hardware,
        overrides,
    )

    presets, gguf, budget = preset_environment

    profile = presets.profile_from_gguf(
        presets.read_gguf_header(gguf)
    )

    monkeypatch.setattr(
        bootstrap,
        "get_supervisor",
        lambda: SimpleNamespace(
            is_idle=lambda model_id: True,
        ),
    )

    monkeypatch.setattr(
        growth,
        "is_managed_endpoint",
        lambda base_url: True,
    )

    monkeypatch.setattr(
        overrides,
        "load_model_override",
        lambda model_id: ModelOverride(),
    )

    monkeypatch.setattr(
        bootstrap,
        "staged_models",
        lambda: [gguf],
    )

    monkeypatch.setattr(
        gguf_module,
        "read_gguf_header",
        lambda path: SimpleNamespace(),
    )

    from hermes_cli.local_runtime import estimator

    monkeypatch.setattr(
        estimator,
        "profile_from_gguf",
        lambda header: profile,
    )

    monkeypatch.setattr(
        hardware,
        "probe_budget",
        lambda **kwargs: budget,
    )

    monkeypatch.setattr(
        context_policy,
        "growth_decision",
        lambda *args, **kwargs: (
            context_policy.GrowthDecision(
                action="grow",
                next_window=98304,
            )
        ),
    )

    monkeypatch.setattr(
        presets,
        "read_preset_decisions",
        lambda: {
            MODEL: presets.PresetEntry(
                model_id=MODEL,
                window=65536,
                spilled=True,
                manual_ffn=True,
                keys={"ctx-size": "65536"},
            ),
        },
    )

    monkeypatch.setattr(
        presets,
        "resident_footprint",
        lambda *args, **kwargs: pytest.fail(
            "Running manual FFN preset must block growth"
        ),
    )

    result = growth.maybe_grow_window(
        MODEL,
        base_url="http://127.0.0.1:18434/v1",
        session_tokens=60000,
        current_window=65536,
    )

    assert result is None


@pytest.mark.parametrize("device", ["auto", "cpu", "gpu"])
def test_parse_mmproj_device(device):
    from hermes_cli.local_runtime.overrides import (
        parse_model_override,
    )

    config = {
        "local_runtime": {
            "model_overrides": {
                "vision-model": {
                    "mmproj_device": device,
                },
            },
        },
    }

    result = parse_model_override(
        "vision-model", config,
    )

    assert result.mmproj_device == device


@pytest.mark.parametrize("device", [
    "CUDA0", "CPU", "GPU", "none",
    "", True, False, 0, 1, None, [], {},
])
def test_invalid_mmproj_device(device):
    from hermes_cli.local_runtime.overrides import (
        OverrideValidationError,
        parse_model_override,
    )

    config = {
        "local_runtime": {
            "model_overrides": {
                "vision-model": {
                    "mmproj_device": device,
                },
            },
        },
    }

    with pytest.raises(OverrideValidationError):
        parse_model_override("vision-model", config)


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_resolve_mmproj_device(hybrid_profile, device):
    from hermes_cli.local_runtime.overrides import (
        ModelOverride,
        resolve_model_override,
    )

    result = resolve_model_override(
        ModelOverride(mmproj_device=device),
        hybrid_profile,
        mmproj_available=True,
    )

    assert result.mmproj_device == device


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_mmproj_requires_staged_projector(
    hybrid_profile, device,
):
    from hermes_cli.local_runtime.overrides import (
        ModelOverride,
        OverrideValidationError,
        resolve_model_override,
    )

    with pytest.raises(
        OverrideValidationError, match="staged projector",
    ):
        resolve_model_override(
            ModelOverride(mmproj_device=device),
            hybrid_profile,
        )


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_explicit_mmproj_rejects_uma(
    hybrid_profile, device,
):
    from hermes_cli.local_runtime.overrides import (
        ModelOverride,
        OverrideValidationError,
        resolve_model_override,
    )

    with pytest.raises(
        OverrideValidationError, match="unified memory",
    ):
        resolve_model_override(
            ModelOverride(mmproj_device=device),
            hybrid_profile,
            mmproj_available=True,
            uma=True,
        )


@pytest.mark.parametrize("kwargs", [
    {},
    {"uma": True},
    {"mtp_capable": True},
    {"dflash_capable": True},
])
def test_mmproj_auto_preserves_default_policy(
    hybrid_profile, kwargs,
):
    from hermes_cli.local_runtime.overrides import (
        ModelOverride,
        ResolvedModelOverride,
        resolve_model_override,
    )

    result = resolve_model_override(
        ModelOverride(mmproj_device="auto"),
        hybrid_profile,
        **kwargs,
    )

    assert result == ResolvedModelOverride()


@pytest.mark.parametrize("kwargs", [
    {"mtp_capable": True},
    {"dflash_capable": True},
])
def test_explicit_mmproj_preserves_speculation_guard(
    hybrid_profile, kwargs,
):
    from hermes_cli.local_runtime.overrides import (
        ModelOverride,
        OverrideValidationError,
        resolve_model_override,
    )

    with pytest.raises(OverrideValidationError):
        resolve_model_override(
            ModelOverride(mmproj_device="cpu"),
            hybrid_profile,
            mmproj_available=True,
            **kwargs,
        )


def test_resolve_combined_mmproj_and_ffn_override(
    hybrid_profile,
):
    from hermes_cli.local_runtime.overrides import (
        ModelOverride,
        resolve_model_override,
    )

    result = resolve_model_override(
        ModelOverride(
            batch_size=2048,
            ubatch_size=512,
            cpu_ffn_blocks=4,
            mmproj_device="cpu",
        ),
        hybrid_profile,
        mmproj_available=True,
    )

    assert result.batch_size == 2048
    assert result.ubatch_size == 512
    assert result.cpu_ffn_blocks == (0, 1, 2, 4)
    assert result.mmproj_device == "cpu"

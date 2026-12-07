"""Opt-in per-model overrides for the managed local runtime."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


class OverrideValidationError(ValueError):
    """An invalid per-model runtime override."""


@dataclass(frozen=True)
class ModelOverride:
    """Optional settings layered over the automatic runtime policy."""

    batch_size: int | None = None
    ubatch_size: int | None = None
    cpu_ffn_blocks: int | None = None


_SUPPORTED_KEYS = frozenset({
    "batch_size",
    "ubatch_size",
    "cpu_ffn_blocks",
})


def parse_model_override(
    model_id: str,
    config: Mapping,
) -> ModelOverride:
    """Validate the override configured for one exact model ID."""
    runtime = config.get("local_runtime", {})

    if not isinstance(runtime, Mapping):
        raise OverrideValidationError(
            "local_runtime must be a mapping"
        )

    overrides = runtime.get("model_overrides", {})

    if not isinstance(overrides, Mapping):
        raise OverrideValidationError(
            "local_runtime.model_overrides must be a mapping"
        )

    raw = overrides.get(model_id, {})

    if not isinstance(raw, Mapping):
        raise OverrideValidationError(
            f"{model_id}: override must be a mapping"
        )

    unknown = raw.keys() - _SUPPORTED_KEYS

    if unknown:
        names = ", ".join(sorted(map(str, unknown)))
        raise OverrideValidationError(
            f"{model_id}: unknown override fields: {names}"
        )

    values: dict[str, int] = {}

    for key, value in raw.items():
        minimum = 0 if key == "cpu_ffn_blocks" else 1

        if type(value) is not int or value < minimum:
            raise OverrideValidationError(
                f"{model_id}: {key} must be an integer "
                f">= {minimum}"
            )

        values[key] = value

    batch = values.get("batch_size")
    ubatch = values.get("ubatch_size")

    if batch is not None and ubatch is not None and ubatch > batch:
        raise OverrideValidationError(
            f"{model_id}: ubatch_size cannot exceed batch_size"
        )

    return ModelOverride(**values)


def resolve_batch_sizes(
    override: ModelOverride,
    *,
    default_batch: int,
    default_ubatch: int,
) -> tuple[int, int]:
    """Resolve explicit values against the automatic policy."""
    batch = (
        default_batch
        if override.batch_size is None
        else override.batch_size
    )
    ubatch = (
        default_ubatch
        if override.ubatch_size is None
        else override.ubatch_size
    )

    if ubatch > batch:
        raise OverrideValidationError(
            "Effective ubatch_size cannot exceed batch_size"
        )

    return batch, ubatch


def load_model_override(
    model_id: str,
    config: Mapping | None = None,
) -> ModelOverride:
    """Load one model's override from the shared runtime's root config."""
    if config is None:
        from hermes_cli.config_effective import (
            RootConfigUnavailable,
            load_root_config,
        )

        try:
            config = load_root_config()
        except RootConfigUnavailable as exc:
            raise OverrideValidationError(
                "Root runtime configuration is unavailable "
                "in this managed worker"
            ) from exc

    return parse_model_override(model_id, config)


def resolve_cpu_ffn_blocks(
    override: ModelOverride,
    profile,
    *,
    uma: bool = False,
    mtp_capable: bool = False,
) -> list[int] | None:
    """Resolve explicit recurrent FFN placement from model metadata.

    None preserves the automatic placement policy.
    An empty list disables explicit FFN tensor overrides.
    """
    from hermes_cli.local_runtime.estimator import LayerKind

    count = override.cpu_ffn_blocks

    if count is None:
        return None

    if uma:
        raise OverrideValidationError(
            "CPU FFN overrides are not supported on unified memory"
        )

    if mtp_capable:
        raise OverrideValidationError(
            "CPU FFN overrides are not supported with MTP"
        )

    if profile.moe:
        raise OverrideValidationError(
            "CPU FFN overrides are not supported for MoE models"
        )

    recurrent = [
        index
        for index, (kind, _) in enumerate(profile.layers)
        if kind == LayerKind.RECURRENT
    ]

    if not recurrent:
        raise OverrideValidationError(
            "CPU FFN overrides require recurrent layers"
        )

    if count > len(recurrent):
        raise OverrideValidationError(
            f"cpu_ffn_blocks={count} exceeds the "
            f"{len(recurrent)} available recurrent layers"
        )

    selected = recurrent[:count]

    if any(
        profile.ffn_block_bytes.get(index, 0) <= 0
        for index in selected
    ):
        raise OverrideValidationError(
            "Missing FFN tensor size metadata for selected blocks"
        )

    return selected


def cpu_ffn_override_pattern(
    blocks: list[int],
) -> str | None:
    """Build the llama.cpp tensor placement pattern."""
    if not blocks:
        return None

    pattern = "|".join(map(str, blocks))

    return rf"blk\.({pattern})\.ffn_.*\.weight=CPU"


@dataclass(frozen=True)
class ResolvedModelOverride:
    """Validated launch overrides for a specific model."""

    batch_size: int | None = None
    ubatch_size: int | None = None
    cpu_ffn_blocks: tuple[int, ...] | None = None


def resolve_model_override(
    override: ModelOverride,
    profile,
    *,
    uma: bool = False,
    mtp_capable: bool = False,
    dflash_capable: bool = False,
) -> ResolvedModelOverride:
    """Resolve configuration against model and runtime capabilities."""
    if override == ModelOverride():
        return ResolvedModelOverride()

    if mtp_capable or dflash_capable:
        raise OverrideValidationError(
            "Manual runtime overrides are not supported "
            "with MTP or DFlash"
        )

    batch = None
    ubatch = None

    if (
        override.batch_size is not None
        or override.ubatch_size is not None
    ):
        from hermes_cli.local_runtime.context_policy import (
            PREFILL_UBATCH,
        )

        batch, ubatch = resolve_batch_sizes(
            override,
            default_batch=PREFILL_UBATCH,
            default_ubatch=PREFILL_UBATCH,
        )

    blocks = resolve_cpu_ffn_blocks(
        override,
        profile,
        uma=uma,
        mtp_capable=mtp_capable,
    )

    return ResolvedModelOverride(
        batch_size=batch,
        ubatch_size=ubatch,
        cpu_ffn_blocks=(
            None if blocks is None else tuple(blocks)
        ),
    )


def constrain_context_profile(
    profile,
    override: ResolvedModelOverride,
):
    """Keep explicit FFN placement within the initial context floor.

    Larger context windows require separate placement calibration.
    Automatic placement retains the original model profile.
    """
    if not override.cpu_ffn_blocks:
        return profile

    from dataclasses import replace

    from hermes_cli.local_runtime.context_policy import FLOOR

    limit = min(
        profile.n_ctx_train or FLOOR,
        FLOOR,
    )

    return replace(
        profile,
        n_ctx_train=limit,
    )

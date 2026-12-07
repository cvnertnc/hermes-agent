"""Opt-in machine-scoped catalog additions for local GGUF models."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hermes_cli.local_runtime.catalog import CatalogEntry

logger = logging.getLogger(__name__)

_MAX_CATALOG_BYTES = 1 << 20
_MAX_ASSET_BYTES = 16 << 40
_MAX_LAYERS = 4096

_NUMBER_LIMITS = {
    "n_ctx_train": 1 << 24,
    "full_layers": _MAX_LAYERS,
    "recurrent_layers": _MAX_LAYERS,
    "swa_layers": _MAX_LAYERS,
    "per_layer_f16": 1 << 24,
    "swa_window": 1 << 24,
    "n_vocab": 1 << 24,
}

_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_SAFE_REPO = re.compile(
    r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+"
)

_REQUIRED_NUMBERS = {
    "n_ctx_train": 1,
    "full_layers": 0,
    "recurrent_layers": 0,
    "per_layer_f16": 0,
}

_OPTIONAL_NUMBERS = {
    "swa_layers": 0,
    "swa_window": 0,
    "n_vocab": 0,
}


def local_catalog_path() -> Path:
    """The shared runtime's optional user catalog."""
    from hermes_cli.local_runtime.binaries import runtimes_root

    return runtimes_root() / "local_catalog.json"


def _safe_component(value: str) -> bool:
    return (
        isinstance(value, str)
        and value not in (".", "..")
        and _SAFE_ID.fullmatch(value) is not None
        and not value.endswith(".")
    )


def _validate_repo(repo) -> None:
    if (
        not isinstance(repo, str)
        or _SAFE_REPO.fullmatch(repo) is None
        or not all(
            _safe_component(part)
            for part in repo.split("/")
        )
    ):
        raise ValueError("Invalid Hugging Face repository")


def _validate_asset(asset, *, model: bool = False) -> None:
    if not isinstance(asset, dict):
        raise ValueError("Asset must be an object")

    unknown = asset.keys() - {
        "path", "size_bytes", "local", "repo", "revision",
    }

    if unknown:
        raise ValueError("Unsupported asset fields")

    path = asset.get("path")

    if (
        not isinstance(path, str)
        or not path.endswith(".gguf")
        or not all(
            _safe_component(part)
            for part in path.split("/")
        )
    ):
        raise ValueError("Invalid GGUF asset path")

    size = asset.get("size_bytes")

    if (
        type(size) is not int
        or not 0 < size <= _MAX_ASSET_BYTES
    ):
        raise ValueError("Invalid asset size_bytes")

    basename = path.rsplit("/", 1)[-1]
    local = asset.get("local", basename)

    if (
        not _safe_component(local)
        or not local.endswith(".gguf")
    ):
        raise ValueError("Invalid local asset filename")

    if model and local != basename:
        raise ValueError(
            "Model local filename must match its path basename"
        )

    if "repo" in asset:
        _validate_repo(asset["repo"])

    revision = asset.get("revision", "main")

    if not _safe_component(revision):
        raise ValueError("Invalid asset revision")


def _validate_entry(raw: dict) -> dict:
    """Validate the initial local-overlay schema.

    Local additions support ordinary single-file GGUF models
    and an optional vision projector. Speculative decoding
    companions and arbitrary launch settings are not accepted.
    """
    if not isinstance(raw, dict):
        raise ValueError("Model entry must be an object")

    allowed = {
        "id", "display_name", "description", "repo",
        "variants", "architecture", "moe",
        "mmproj", "recommend", "reasoning_efforts",
        "min_engine",
        *_REQUIRED_NUMBERS,
        *_OPTIONAL_NUMBERS,
    }

    if raw.keys() - allowed:
        raise ValueError("Unsupported local catalog fields")

    if not _safe_component(raw.get("id")):
        raise ValueError("Invalid model family ID")

    for key in ("display_name", "description"):
        value = raw.get(key)

        if (
            not isinstance(value, str)
            or not value.strip()
            or any(ord(c) < 32 for c in value)
        ):
            raise ValueError(f"Invalid {key}")

    _validate_repo(raw.get("repo"))

    for key, minimum in _REQUIRED_NUMBERS.items():
        value = raw.get(key)

        if (
            type(value) is not int
            or not minimum <= value <= _NUMBER_LIMITS[key]
        ):
            raise ValueError(f"Invalid {key}")

    for key, minimum in _OPTIONAL_NUMBERS.items():
        value = raw.get(key, 0)

        if (
            type(value) is not int
            or not minimum <= value <= _NUMBER_LIMITS[key]
        ):
            raise ValueError(f"Invalid {key}")

    if (
        raw["full_layers"]
        + raw["recurrent_layers"]
        + raw.get("swa_layers", 0)
        <= 0
    ):
        raise ValueError("Model must contain layers")

    if (
        raw["full_layers"]
        + raw["recurrent_layers"]
        + raw.get("swa_layers", 0)
        > _MAX_LAYERS
    ):
        raise ValueError("Model exceeds layer limit")

    if raw.get("swa_layers", 0) and not raw.get(
        "swa_window", 0
    ):
        raise ValueError("SWA layers require swa_window")

    if (
        raw["full_layers"] or raw.get("swa_layers", 0)
    ) and raw["per_layer_f16"] <= 0:
        raise ValueError("Attention layers require KV metadata")

    if "moe" in raw and type(raw["moe"]) is not bool:
        raise ValueError("Invalid moe field")

    if "recommend" in raw and type(raw["recommend"]) is not bool:
        raise ValueError("Invalid recommend field")

    architecture = raw.get("architecture", "")

    if not isinstance(architecture, str) or (
        architecture and not _safe_component(architecture)
    ):
        raise ValueError("Invalid architecture")

    min_engine = raw.get("min_engine", "")

    if not isinstance(min_engine, str) or (
        min_engine and re.fullmatch(r"b[0-9]+", min_engine) is None
    ):
        raise ValueError("Invalid minimum engine version")

    efforts = raw.get("reasoning_efforts", [])

    if not isinstance(efforts, list) or not all(
        _safe_component(effort) for effort in efforts
    ):
        raise ValueError("Invalid reasoning_efforts")

    variants = raw.get("variants")

    if not isinstance(variants, list) or len(variants) != 1:
        raise ValueError(
            "Local entries require exactly one variant"
        )

    variant = variants[0]

    if not isinstance(variant, dict) or variant.keys() - {
        "quant", "files", "validated", "lazy_bytes",
    }:
        raise ValueError("Invalid variant")

    if not _safe_component(variant.get("quant")):
        raise ValueError("Invalid quantization")

    if (
        "validated" in variant
        and type(variant["validated"]) is not bool
    ):
        raise ValueError("Invalid validated field")

    files = variant.get("files")

    if not isinstance(files, list) or len(files) != 1:
        raise ValueError(
            "Local entries require a single GGUF file"
        )

    _validate_asset(files[0], model=True)

    if files[0].get("repo", raw["repo"]) != raw["repo"]:
        raise ValueError("Model asset repository must match entry repository")

    if re.search(
        r"-[0-9]{5}-of-[0-9]{5}\.gguf$",
        files[0]["path"],
        re.IGNORECASE,
    ):
        raise ValueError("Split GGUF models are not supported by local catalogs")

    lazy_bytes = variant.get("lazy_bytes", 0)

    if (
        type(lazy_bytes) is not int
        or lazy_bytes < 0
        or lazy_bytes >= files[0]["size_bytes"]
    ):
        raise ValueError("Invalid lazy_bytes")

    if "mmproj" in raw:
        _validate_asset(raw["mmproj"])

    # User entries must never become a quickstart recommendation.
    return {**raw, "recommend": False}


def load_local_catalog(
    path: Path | None = None,
) -> tuple[CatalogEntry, ...]:
    """Read valid local additions without modifying any files."""
    from hermes_cli.local_runtime.catalog import (
        _SCHEMA_VERSION,
        _load_catalog,
    )

    path = local_catalog_path() if path is None else path

    try:
        with path.open("rb") as stream:
            payload = stream.read(_MAX_CATALOG_BYTES + 1)

        if len(payload) > _MAX_CATALOG_BYTES:
            raise ValueError("Local catalog exceeds size limit")

        doc = json.loads(payload.decode("utf-8-sig"))

        if not isinstance(doc, dict):
            raise ValueError("Catalog must be an object")

        if (
            type(doc.get("schema_version")) is not int
            or doc["schema_version"] != _SCHEMA_VERSION
        ):
            raise ValueError("Unsupported local catalog schema")

        models = doc.get("models")

        if not isinstance(models, list):
            raise ValueError("Catalog models must be a list")

    except FileNotFoundError:
        return ()

    except (OSError, ValueError, RecursionError) as exc:
        logger.warning("Local catalog ignored: %s", exc)
        return ()

    entries = []

    for index, raw in enumerate(models):
        try:
            entry = _validate_entry(raw)

            parsed = _load_catalog({
                "schema_version": _SCHEMA_VERSION,
                "models": [entry],
            })

            entries.extend(parsed)

        except (ValueError, TypeError, KeyError) as exc:
            logger.warning(
                "Local catalog entry %d ignored: %s",
                index,
                exc,
            )

    return tuple(entries)


def _asset_names(entry: CatalogEntry) -> set[str]:
    return {
        asset.local_name.casefold()
        for asset in (
            entry.mmproj,
            entry.draft,
            entry.mtp_head,
        )
        if asset is not None
    }


def _model_names(entry: CatalogEntry) -> set[str]:
    return {
        asset.local_name.casefold()
        for variant in entry.variants
        for asset in variant.files
    }


def merge_local_catalog(
    base: tuple[CatalogEntry, ...],
    local: tuple[CatalogEntry, ...],
) -> tuple[CatalogEntry, ...]:
    """Append non-conflicting additions; base entries always win."""
    merged = list(base)

    family_ids = {
        entry.id.casefold()
        for entry in base
    }

    model_ids = {
        variant.model_id.casefold()
        for entry in base
        for variant in entry.variants
    }

    model_names = set()
    asset_names = set()

    for entry in base:
        model_names.update(_model_names(entry))
        asset_names.update(_asset_names(entry))

    for entry in local:
        family = entry.id.casefold()

        variants = {
            variant.model_id.casefold()
            for variant in entry.variants
        }

        models = _model_names(entry)
        assets = _asset_names(entry)

        if (
            family in family_ids
            or variants & model_ids
            or models & model_names
            or assets & asset_names
        ):
            logger.warning(
                "Local catalog entry %s ignored: ID or file collision",
                entry.id,
            )
            continue

        merged.append(entry)

        family_ids.add(family)
        model_ids.update(variants)
        model_names.update(models)
        asset_names.update(assets)

    return tuple(merged)


def with_local_catalog(
    base: tuple[CatalogEntry, ...],
) -> tuple[CatalogEntry, ...]:
    """Apply local additions to a packaged or refreshed catalog."""
    return merge_local_catalog(
        base,
        load_local_catalog(),
    )

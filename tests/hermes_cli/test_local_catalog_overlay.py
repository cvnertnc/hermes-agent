"""Regression coverage for machine-scoped catalog additions."""

import copy
import io
import json

import pytest

from hermes_cli.local_runtime import catalog, local_catalog


def local_entry():
    return {
        "id": "local-qwen35-9b",
        "display_name": "Local Qwen3.5 9B",
        "description": "User-installed model",
        "repo": "example/local-model",
        "variants": [{
            "quant": "Q5_K_M",
            "files": [{
                "path": "Local-Qwen-Q5_K_M.gguf",
                "size_bytes": 6 << 30,
            }],
        }],
        "n_ctx_train": 262144,
        "full_layers": 8,
        "recurrent_layers": 24,
        "per_layer_f16": 4096,
        "architecture": "qwen35",
        "n_vocab": 248320,
    }


def write_catalog(path, entries, version=3):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({
            "schema_version": version,
            "models": entries,
        }),
        encoding="utf-8",
    )
    return path


def test_missing_local_catalog(tmp_path):
    assert local_catalog.load_local_catalog(
        tmp_path / "missing.json"
    ) == ()


def test_valid_local_q5_catalog(tmp_path):
    path = write_catalog(
        tmp_path / "local_catalog.json",
        [local_entry()],
    )

    entries = local_catalog.load_local_catalog(path)

    assert len(entries) == 1

    entry = entries[0]

    assert entry.id == "local-qwen35-9b"
    assert entry.variants[0].quant == "Q5_K_M"
    assert entry.variants[0].model_id == "Local-Qwen-Q5_K_M"
    assert entry.recommend is False


def test_local_recommendation_is_disabled(tmp_path):
    raw = local_entry()
    raw["recommend"] = True

    path = write_catalog(
        tmp_path / "local_catalog.json",
        [raw],
    )

    entry = local_catalog.load_local_catalog(path)[0]

    assert entry.recommend is False


def test_bad_json_is_ignored(tmp_path):
    path = tmp_path / "local_catalog.json"
    path.write_text("{broken", encoding="utf-8")

    assert local_catalog.load_local_catalog(path) == ()


@pytest.mark.parametrize("version", [0, 2, 4, True, "3"])
def test_wrong_schema_is_ignored(tmp_path, version):
    path = write_catalog(
        tmp_path / "local_catalog.json",
        [local_entry()],
        version=version,
    )

    assert local_catalog.load_local_catalog(path) == ()


@pytest.mark.parametrize("filename", [
    "../outside.gguf",
    "/tmp/outside.gguf",
    r"C:\outside.gguf",
    r"..\outside.gguf",
    "file\nflag.gguf",
    "model.txt",
])
def test_unsafe_model_path_is_rejected(tmp_path, filename):
    raw = local_entry()
    raw["variants"][0]["files"][0]["path"] = filename

    path = write_catalog(
        tmp_path / "local_catalog.json",
        [raw],
    )

    assert local_catalog.load_local_catalog(path) == ()


@pytest.mark.parametrize("filename", [
    "../outside.gguf",
    "/tmp/outside.gguf",
    r"..\outside.gguf",
])
def test_unsafe_projector_path_is_rejected(tmp_path, filename):
    raw = local_entry()
    raw["mmproj"] = {
        "path": "mmproj-BF16.gguf",
        "size_bytes": 100,
        "local": filename,
    }

    path = write_catalog(
        tmp_path / "local_catalog.json",
        [raw],
    )

    assert local_catalog.load_local_catalog(path) == ()


@pytest.mark.parametrize("value", [
    -1, 0, True, "100", 1.5,
])
def test_invalid_asset_size_is_rejected(tmp_path, value):
    raw = local_entry()
    raw["variants"][0]["files"][0]["size_bytes"] = value

    path = write_catalog(
        tmp_path / "local_catalog.json",
        [raw],
    )

    assert local_catalog.load_local_catalog(path) == ()


def test_invalid_entry_does_not_hide_valid_entry(tmp_path):
    invalid = copy.deepcopy(local_entry())
    invalid["n_ctx_train"] = -1

    path = write_catalog(
        tmp_path / "local_catalog.json",
        [invalid, local_entry()],
    )

    entries = local_catalog.load_local_catalog(path)

    assert len(entries) == 1


def test_valid_projector_metadata(tmp_path):
    raw = local_entry()

    raw["mmproj"] = {
        "path": "mmproj-BF16.gguf",
        "size_bytes": 921705024,
        "local": "mmproj-Local-Qwen-BF16.gguf",
    }

    path = write_catalog(
        tmp_path / "local_catalog.json",
        [raw],
    )

    entry = local_catalog.load_local_catalog(path)[0]

    assert entry.mmproj is not None

    assert entry.mmproj.local_name == (
        "mmproj-Local-Qwen-BF16.gguf"
    )

    assert entry.companion_bytes == 921705024


def test_merge_preserves_base_catalog(tmp_path):
    base = catalog._packaged_catalog()

    path = write_catalog(
        tmp_path / "local_catalog.json",
        [local_entry()],
    )

    local = local_catalog.load_local_catalog(path)
    merged = local_catalog.merge_local_catalog(base, local)

    assert merged[:-1] == base
    assert merged[-1] == local[0]


def test_family_collision_preserves_base(tmp_path):
    base = catalog._packaged_catalog()

    raw = local_entry()
    raw["id"] = base[0].id

    path = write_catalog(
        tmp_path / "local_catalog.json",
        [raw],
    )

    local = local_catalog.load_local_catalog(path)

    assert local_catalog.merge_local_catalog(
        base, local,
    ) == base


def test_variant_collision_preserves_base(tmp_path):
    base = catalog._packaged_catalog()

    raw = local_entry()

    raw["variants"][0]["files"][0]["path"] = (
        base[0].variants[0].files[0].path
    )

    path = write_catalog(
        tmp_path / "local_catalog.json",
        [raw],
    )

    local = local_catalog.load_local_catalog(path)

    assert local_catalog.merge_local_catalog(
        base, local,
    ) == base


def test_duplicate_local_entries_are_not_appended(tmp_path):
    raw = local_entry()

    path = write_catalog(
        tmp_path / "local_catalog.json",
        [raw, raw],
    )

    local = local_catalog.load_local_catalog(path)

    merged = local_catalog.merge_local_catalog(
        (), local,
    )

    assert len(merged) == 1


def test_packaged_catalog_integration(tmp_path, monkeypatch):
    path = write_catalog(
        tmp_path / "local_catalog.json",
        [local_entry()],
    )

    monkeypatch.setattr(
        local_catalog,
        "local_catalog_path",
        lambda: path,
    )

    base = catalog._packaged_catalog()
    merged = catalog._catalog_with_local(base)

    assert len(merged) == len(base) + 1


def test_remote_refresh_preserves_local_entries(
    tmp_path, monkeypatch,
):
    path = write_catalog(
        tmp_path / "local_catalog.json",
        [local_entry()],
    )

    monkeypatch.setattr(
        local_catalog,
        "local_catalog_path",
        lambda: path,
    )

    packaged_path = (
        tmp_path / "packaged_catalog.json"
    )

    # Simulate a fetched document with no local additions.
    from importlib.resources import files

    raw = files(
        "hermes_cli.local_runtime"
    ).joinpath("catalog.json").read_bytes()

    packaged_path.write_bytes(raw)

    monkeypatch.setattr(
        catalog.urllib.request,
        "urlopen",
        lambda *args, **kwargs: io.BytesIO(raw),
    )

    monkeypatch.setattr(
        catalog,
        "CATALOG",
        catalog._packaged_catalog(),
    )

    monkeypatch.setattr(
        catalog,
        "_last_refresh_attempt",
        None,
    )

    assert catalog.refresh_catalog(force=True) is True

    hit = catalog.find_entry_for_model(
        "Local-Qwen-Q5_K_M"
    )

    assert hit is not None
    assert hit[0].recommend is False

    assert len(catalog.CATALOG) == (
        len(catalog._packaged_catalog()) + 1
    )


def test_missing_overlay_preserves_original_catalog(
    tmp_path, monkeypatch,
):
    monkeypatch.setattr(
        local_catalog,
        "local_catalog_path",
        lambda: tmp_path / "missing.json",
    )

    base = catalog._packaged_catalog()

    assert catalog._catalog_with_local(base) == base


@pytest.mark.parametrize("field,value", [
    ("n_ctx_train", 1 << 30),
    ("full_layers", 1000000000),
    ("recurrent_layers", 1000000000),
    ("swa_layers", 1000000000),
    ("per_layer_f16", 1 << 40),
    ("n_vocab", 1 << 40),
    ("swa_window", 1 << 40),
])
def test_excessive_metadata_is_rejected(
    tmp_path, field, value,
):
    raw = local_entry()
    raw[field] = value

    path = write_catalog(
        tmp_path / "local_catalog.json",
        [raw],
    )

    assert local_catalog.load_local_catalog(path) == ()


def test_combined_layer_limit(tmp_path):
    raw = local_entry()
    raw["full_layers"] = 3000
    raw["recurrent_layers"] = 3000

    path = write_catalog(
        tmp_path / "local_catalog.json",
        [raw],
    )

    assert local_catalog.load_local_catalog(path) == ()


def test_excessive_asset_size_is_rejected(tmp_path):
    raw = local_entry()
    raw["variants"][0]["files"][0]["size_bytes"] = 1 << 60

    path = write_catalog(
        tmp_path / "local_catalog.json",
        [raw],
    )

    assert local_catalog.load_local_catalog(path) == ()


@pytest.mark.parametrize("architecture", [
    False, 0, [], {}, None,
])
def test_invalid_architecture_type(tmp_path, architecture):
    raw = local_entry()
    raw["architecture"] = architecture

    path = write_catalog(
        tmp_path / "local_catalog.json",
        [raw],
    )

    assert local_catalog.load_local_catalog(path) == ()


def test_oversized_catalog_is_ignored(tmp_path):
    path = tmp_path / "local_catalog.json"

    path.write_bytes(
        b" " * (local_catalog._MAX_CATALOG_BYTES + 1)
    )

    assert local_catalog.load_local_catalog(path) == ()


def test_split_gguf_is_rejected(tmp_path):
    raw = local_entry()

    raw["variants"][0]["files"][0]["path"] = (
        "Local-Qwen-Q5_K_M-00001-of-00002.gguf"
    )

    path = write_catalog(
        tmp_path / "local_catalog.json",
        [raw],
    )

    assert local_catalog.load_local_catalog(path) == ()


def test_model_repository_mismatch(tmp_path):
    raw = local_entry()

    raw["variants"][0]["files"][0]["repo"] = (
        "example/other-model"
    )

    path = write_catalog(
        tmp_path / "local_catalog.json",
        [raw],
    )

    assert local_catalog.load_local_catalog(path) == ()


def test_case_insensitive_family_collision(tmp_path):
    base = catalog._packaged_catalog()

    raw = local_entry()
    raw["id"] = base[0].id.upper()

    path = write_catalog(
        tmp_path / "local_catalog.json",
        [raw],
    )

    entries = local_catalog.load_local_catalog(path)

    assert local_catalog.merge_local_catalog(
        base, entries,
    ) == base


def test_projector_filename_collision(tmp_path):
    base = catalog._packaged_catalog()

    existing = next(
        entry.mmproj
        for entry in base
        if entry.mmproj is not None
    )

    raw = local_entry()

    raw["mmproj"] = {
        "path": "local-projector.gguf",
        "size_bytes": 100,
        "local": existing.local_name,
    }

    path = write_catalog(
        tmp_path / "local_catalog.json",
        [raw],
    )

    entries = local_catalog.load_local_catalog(path)

    assert local_catalog.merge_local_catalog(
        base, entries,
    ) == base


def test_catalog_uses_machine_runtime_root(
    tmp_path, monkeypatch,
):
    import hermes_constants

    root = tmp_path / "root"

    monkeypatch.setattr(
        hermes_constants,
        "get_default_hermes_root",
        lambda: root,
    )

    monkeypatch.setenv(
        "HERMES_HOME",
        str(root / "profiles" / "example"),
    )

    assert local_catalog.local_catalog_path() == (
        root / "runtimes" / "llamacpp"
        / "local_catalog.json"
    )


def test_offline_refresh_preserves_local_entries(
    tmp_path, monkeypatch,
):
    path = write_catalog(
        tmp_path / "local_catalog.json",
        [local_entry()],
    )

    merged = local_catalog.merge_local_catalog(
        catalog._packaged_catalog(),
        local_catalog.load_local_catalog(path),
    )

    monkeypatch.setattr(
        catalog,
        "CATALOG",
        merged,
    )

    monkeypatch.setattr(
        catalog,
        "_last_refresh_attempt",
        None,
    )

    def offline(*args, **kwargs):
        raise OSError("Offline")

    monkeypatch.setattr(
        catalog.urllib.request,
        "urlopen",
        offline,
    )

    assert catalog.refresh_catalog(force=True) is False
    assert catalog.CATALOG == merged

"""Regression coverage for managed llama.cpp runtime context resolution."""

from __future__ import annotations

import pytest

import agent.model_metadata as mm
from hermes_cli.local_runtime import endpoint


BASE_URL = "http://127.0.0.1:18434/v1"
ROOT = "http://127.0.0.1:18434"
MODEL = "Managed-Context-Test-Q5_K_M"
KEY = "test-managed-key"

RUNTIME_CONTEXT = 65536
TRAIN_CONTEXT = 1048576


@pytest.fixture
def managed_context_route(monkeypatch):
    """Isolate the managed route from real runtime state and network."""

    monkeypatch.setattr(
        endpoint,
        "_state_endpoint",
        lambda: {
            "base_url": BASE_URL,
            "api_key": KEY,
        },
    )

    requests = []

    def fake_managed_get_json(
        base, api_key, route, timeout_s
    ):
        assert base == ROOT
        assert api_key == KEY

        requests.append(route)

        if route == "/models":
            return {
                "data": [
                    {
                        "id": MODEL,
                        "context_length": TRAIN_CONTEXT,
                        "status": {
                            "value": "unloaded",
                            "args": [
                                "llama-server",
                                "--ctx-size",
                                str(RUNTIME_CONTEXT),
                            ],
                        },
                    }
                ]
            }

        if route == (
            f"/props?model={MODEL}&autoload=false"
        ):
            import urllib.error

            raise urllib.error.HTTPError(
                route,
                400,
                "model is not loaded",
                {},
                None,
            )

        pytest.fail(
            f"Unexpected managed metadata request: {route}"
        )

    monkeypatch.setattr(
        endpoint,
        "managed_get_json",
        fake_managed_get_json,
    )

    monkeypatch.setattr(
        mm,
        "_config_override_context_length",
        lambda *args, **kwargs: None,
    )

    monkeypatch.setattr(
        mm,
        "get_cached_context_length",
        lambda *args, **kwargs: None,
    )

    monkeypatch.setattr(
        mm,
        "fetch_endpoint_model_metadata",
        lambda *args, **kwargs: {
            MODEL: {
                "context_length": TRAIN_CONTEXT,
            }
        },
    )

    return requests


@pytest.mark.parametrize(
    "provider",
    ["llamacpp", "custom"],
)
def test_managed_runtime_window_beats_training_metadata(
    managed_context_route,
    provider,
):
    resolved = mm.get_model_context_length(
        MODEL,
        base_url=BASE_URL,
        api_key=KEY,
        provider=provider,
        config_context_length=None,
    )

    assert resolved == RUNTIME_CONTEXT


@pytest.mark.parametrize(
    "provider",
    ["llamacpp", "custom"],
)
def test_explicit_context_pin_remains_authoritative(
    managed_context_route,
    provider,
):
    resolved = mm.get_model_context_length(
        MODEL,
        base_url=BASE_URL,
        api_key=KEY,
        provider=provider,
        config_context_length=32768,
    )

    assert resolved == 32768
    assert managed_context_route == []



def test_loaded_runtime_context_wins(
    managed_context_route,
    monkeypatch,
):
    requests = []

    def get_json(base, api_key, route, timeout_s):
        assert base == ROOT
        assert api_key == KEY
        requests.append(route)

        return {
            "default_generation_settings": {
                "n_ctx": 98304,
            },
        }

    monkeypatch.setattr(
        endpoint, "managed_get_json", get_json
    )

    assert mm.get_model_context_length(
        MODEL,
        base_url=BASE_URL,
        provider="llamacpp",
    ) == 98304

    assert requests == [
        f"/props?model={MODEL}&autoload=false"
    ]


def test_managed_runtime_beats_stale_cache(
    managed_context_route,
    monkeypatch,
):
    def forbidden_cache(*args, **kwargs):
        pytest.fail("Stale persistent cache consulted")

    monkeypatch.setattr(
        mm,
        "get_cached_context_length",
        forbidden_cache,
    )

    assert mm.get_model_context_length(
        MODEL,
        base_url=BASE_URL,
        provider="custom",
    ) == RUNTIME_CONTEXT


def test_runtime_window_changes_are_observed(
    managed_context_route,
    monkeypatch,
):
    state = {"window": 65536}

    def get_json(base, api_key, route, timeout_s):
        return {
            "default_generation_settings": {
                "n_ctx": state["window"],
            },
        }

    monkeypatch.setattr(
        endpoint,
        "managed_get_json",
        get_json,
    )

    def resolve():
        return mm.get_model_context_length(
            MODEL,
            base_url=BASE_URL,
            provider="llamacpp",
        )

    assert resolve() == 65536

    state["window"] = 98304
    assert resolve() == 98304

    state["window"] = 32768
    assert resolve() == 32768


@pytest.mark.parametrize(
    "invalid_window",
    [None, 0, -1, True, "65536", 65536.5],
)
def test_invalid_props_uses_launch_context(
    managed_context_route,
    monkeypatch,
    invalid_window,
):
    original = endpoint.managed_get_json

    def get_json(base, api_key, route, timeout_s):
        if route.startswith("/props?"):
            return {
                "default_generation_settings": {
                    "n_ctx": invalid_window,
                },
            }

        return original(
            base, api_key, route, timeout_s
        )

    monkeypatch.setattr(
        endpoint,
        "managed_get_json",
        get_json,
    )

    assert mm.get_model_context_length(
        MODEL,
        base_url=BASE_URL,
        provider="llamacpp",
    ) == RUNTIME_CONTEXT


@pytest.mark.parametrize(
    "foreign_url",
    [
        "http://127.0.0.1:18435/v1",
        "http://127.0.0.1:18434/other/v1",
        "https://127.0.0.1:18434/v1",
        "https://example.invalid/v1",
        "http://127.0.0.1:18434/v1?other=true",
    ],
)
def test_foreign_endpoint_is_not_probed(
    managed_context_route,
    foreign_url,
):
    from agent.model_metadata_llamacpp import (
        managed_runtime_context,
    )

    assert managed_runtime_context(
        MODEL, foreign_url
    ) is None

    assert managed_context_route == []


def test_managed_transport_uses_owned_key(
    managed_context_route,
):
    assert mm.get_model_context_length(
        MODEL,
        base_url=BASE_URL,
        api_key="unrelated-caller-key",
        provider="llamacpp",
    ) == RUNTIME_CONTEXT

    assert managed_context_route


def test_unloaded_model_probe_never_autoloads(
    managed_context_route,
):
    assert mm.get_model_context_length(
        MODEL,
        base_url=BASE_URL,
        provider="llamacpp",
    ) == RUNTIME_CONTEXT

    assert managed_context_route == [
        f"/props?model={MODEL}&autoload=false",
        "/models",
    ]


@pytest.mark.parametrize(
    "candidate",
    [
        "other/" + MODEL,
        MODEL + "-v2",
        MODEL.lower(),
        "Unrelated-Model",
        None,
    ],
)
def test_managed_launch_requires_exact_model_id(
    managed_context_route,
    monkeypatch,
    candidate,
):
    from agent.model_metadata_llamacpp import (
        ManagedContextResolutionError,
        managed_runtime_context,
    )

    original = endpoint.managed_get_json

    def get_json(base, api_key, route, timeout_s):
        payload = original(
            base, api_key, route, timeout_s
        )

        if route == "/models":
            payload["data"][0]["id"] = candidate

        return payload

    monkeypatch.setattr(
        endpoint, "managed_get_json", get_json
    )

    with pytest.raises(ManagedContextResolutionError):
        managed_runtime_context(MODEL, BASE_URL)


def test_exact_model_wins_over_namespaced_alias(
    managed_context_route,
    monkeypatch,
):
    original = endpoint.managed_get_json

    def get_json(base, api_key, route, timeout_s):
        payload = original(
            base, api_key, route, timeout_s
        )

        if route == "/models":
            payload["data"].insert(
                0,
                {
                    "id": "other/" + MODEL,
                    "status": {
                        "value": "unloaded",
                        "args": [
                            "llama-server",
                            "--ctx-size",
                            str(TRAIN_CONTEXT),
                        ],
                    },
                },
            )

        return payload

    monkeypatch.setattr(
        endpoint, "managed_get_json", get_json
    )

    assert mm.get_model_context_length(
        MODEL,
        base_url=BASE_URL,
        provider="llamacpp",
    ) == RUNTIME_CONTEXT


@pytest.mark.parametrize(
    "provider",
    ["llamacpp", "custom"],
)
@pytest.mark.parametrize(
    "failure",
    ["transport", "empty", "training-only", "malformed"],
)
def test_managed_resolution_failure_never_uses_generic_metadata(
    managed_context_route,
    monkeypatch,
    provider,
    failure,
):
    from agent.model_metadata_llamacpp import (
        ManagedContextResolutionError,
    )

    def get_json(base, api_key, route, timeout_s):
        if failure == "transport":
            raise OSError("runtime unavailable")

        if failure == "empty":
            return {}

        if failure == "malformed":
            return ["invalid", "payload"]

        return {
            "data": [
                {
                    "id": MODEL,
                    "context_length": TRAIN_CONTEXT,
                    "meta": {
                        "n_ctx_train": TRAIN_CONTEXT,
                    },
                }
            ]
        }

    def forbidden(*args, **kwargs):
        pytest.fail("Unsafe generic context fallback")

    monkeypatch.setattr(
        endpoint, "managed_get_json", get_json
    )

    monkeypatch.setattr(
        mm, "fetch_endpoint_model_metadata", forbidden
    )

    monkeypatch.setattr(
        mm, "get_cached_context_length", forbidden
    )

    with pytest.raises(ManagedContextResolutionError):
        mm.get_model_context_length(
            MODEL,
            base_url=BASE_URL,
            provider=provider,
        )


def test_missing_managed_authentication_fails_closed(
    managed_context_route,
    monkeypatch,
):
    from agent.model_metadata_llamacpp import (
        ManagedContextResolutionError,
    )

    monkeypatch.setattr(
        endpoint,
        "_state_endpoint",
        lambda: {
            "base_url": BASE_URL,
            "api_key": "",
        },
    )

    with pytest.raises(
        ManagedContextResolutionError,
        match="authentication",
    ):
        mm.get_model_context_length(
            MODEL,
            base_url=BASE_URL,
            provider="llamacpp",
        )

    assert managed_context_route == []


def test_non_managed_route_retains_generic_resolution(
    managed_context_route,
    monkeypatch,
):
    monkeypatch.setattr(
        endpoint,
        "_state_endpoint",
        lambda: None,
    )

    assert mm.get_model_context_length(
        MODEL,
        base_url=BASE_URL,
        provider="custom",
    ) == TRAIN_CONTEXT

    assert managed_context_route == []


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--ctx-size"],
        ["--ctx-size", "0"],
        ["--ctx-size", "-65536"],
        ["--ctx-size", "invalid"],
        ["--ctx-size", "65536.5"],
    ],
)
def test_invalid_managed_launch_context_fails_closed(
    managed_context_route,
    monkeypatch,
    args,
):
    from agent.model_metadata_llamacpp import (
        ManagedContextResolutionError,
    )

    original = endpoint.managed_get_json

    def get_json(base, api_key, route, timeout_s):
        payload = original(
            base, api_key, route, timeout_s
        )

        if route == "/models":
            payload["data"][0]["status"]["args"] = args

        return payload

    monkeypatch.setattr(
        endpoint, "managed_get_json", get_json
    )

    with pytest.raises(ManagedContextResolutionError):
        mm.get_model_context_length(
            MODEL,
            base_url=BASE_URL,
            provider="llamacpp",
        )


@pytest.mark.parametrize("provider", ["llamacpp", "custom"])
def test_managed_display_never_falls_back_to_training_context(
    managed_context_route,
    monkeypatch,
    provider,
):
    from types import SimpleNamespace

    from hermes_cli.model_switch import resolve_display_context_length

    def unavailable(*args, **kwargs):
        raise OSError("managed runtime unavailable")

    monkeypatch.setattr(
        endpoint, "managed_get_json", unavailable
    )

    assert resolve_display_context_length(
        MODEL,
        provider,
        base_url=BASE_URL,
        model_info=SimpleNamespace(
            context_window=TRAIN_CONTEXT
        ),
    ) is None


@pytest.mark.parametrize(
    "value",
    ["²", "６５５３６", "9" * 5000],
    ids=["unicode-digit", "non-ascii-number", "oversized-number"],
)
def test_malformed_managed_context_argument_fails_closed(
    managed_context_route,
    monkeypatch,
    value,
):
    from agent.model_metadata_llamacpp import (
        ManagedContextResolutionError,
    )

    original = endpoint.managed_get_json

    def get_json(base, api_key, route, timeout_s):
        payload = original(
            base, api_key, route, timeout_s
        )
        if route == "/models":
            payload["data"][0]["status"]["args"] = [
                "--ctx-size", value
            ]
        return payload

    monkeypatch.setattr(
        endpoint, "managed_get_json", get_json
    )

    with pytest.raises(ManagedContextResolutionError):
        mm.get_model_context_length(
            MODEL,
            base_url=BASE_URL,
            provider="llamacpp",
        )

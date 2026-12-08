"""Regression coverage for opt-in managed-local vision policy."""

from __future__ import annotations

import asyncio

import pytest

from agent import auxiliary_client as aux
from agent import auxiliary_vision_policy as policy
from agent.auxiliary_task_config import session_auxiliary_scope


QWEN = "Local-Vision-Test-Q5_K_M"
SPARK = "Local-Text-Test-Q5_K_M"
ENDPOINT = "http://127.0.0.1:18434/v1"
KEY = "test-managed-vision-key"


@pytest.fixture
def managed(monkeypatch):
    """Use an isolated managed endpoint and deterministic capabilities."""
    monkeypatch.setattr(
        aux, "_client_cache", {},
    )

    monkeypatch.setattr(
        policy,
        "managed_vision_endpoint",
        lambda: (ENDPOINT, KEY),
    )

    monkeypatch.setattr(
        policy,
        "managed_vision_model_ready",
        lambda model: model == QWEN,
    )

    def reject_discovery(*args, **kwargs):
        pytest.fail("Generic provider discovery reached")

    monkeypatch.setattr(
        aux, "_vision_auto_route", reject_discovery,
    )
    monkeypatch.setattr(
        aux, "resolve_provider_client", reject_discovery,
    )

    config = {
        "vision": {
            "provider": "llamacpp",
            "model": QWEN,
            "local_only": True,
            "prefer_native": True,
        }
    }

    with session_auxiliary_scope(config):
        yield config

    aux.shutdown_cached_clients()


def test_policy_is_task_scoped(managed):
    assert policy.vision_local_only("vision")
    assert not policy.vision_local_only("compression")
    assert not policy.vision_local_only("title_generation")
    assert not policy.vision_local_only(None)


def test_valid_strict_route(managed):
    assert policy.strict_managed_vision_route(
        "llamacpp", QWEN,
    ) == (ENDPOINT, KEY, QWEN)


@pytest.mark.parametrize(
    "provider",
    ["auto", "openrouter", "nous", "openai", "custom", ""],
)
def test_foreign_providers_rejected(managed, provider):
    assert policy.strict_managed_vision_route(
        provider, QWEN,
    ) is None


@pytest.mark.parametrize(
    "model",
    [SPARK, "unknown-model", "", None],
)
def test_nonvision_models_rejected(managed, model):
    assert policy.strict_managed_vision_route(
        "llamacpp", model,
    ) is None


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://example.invalid/v1",
        "http://127.0.0.1:9999/v1",
        "http://127.0.0.1:18434/v2",
        ENDPOINT + "?redirect=foreign",
        ENDPOINT + "#fragment",
        ENDPOINT + "/foreign",
        "http://user:pass@127.0.0.1:18434/v1",
    ],
)
def test_foreign_endpoints_rejected(managed, endpoint):
    assert policy.strict_managed_vision_route(
        "llamacpp", QWEN, endpoint,
    ) is None


def test_matching_endpoint_accepted(managed):
    assert policy.strict_managed_vision_route(
        "llamacpp", QWEN, ENDPOINT + "/",
    ) == (ENDPOINT, KEY, QWEN)


def test_missing_managed_key_rejected(managed, monkeypatch):
    monkeypatch.setattr(
        policy,
        "managed_vision_endpoint",
        lambda: (ENDPOINT, ""),
    )

    assert policy.strict_managed_vision_route(
        "llamacpp", QWEN,
    ) is None


def test_sync_client_cache(managed):
    provider, first, model = (
        aux.resolve_vision_provider_client()
    )
    _, second, _ = aux.resolve_vision_provider_client()

    assert provider == "llamacpp"
    assert model == QWEN
    assert first is not None
    assert first is second
    assert first.max_retries == 0
    assert first.api_key == KEY
    assert str(first.base_url).rstrip("/") == ENDPOINT


def test_strict_http_transport(managed):
    _, client, _ = aux.resolve_vision_provider_client()

    assert client is not None
    assert client._client.trust_env is False
    assert client._client.follow_redirects is False


def test_probe_does_not_modify_cache(managed):
    _, first, _ = aux.resolve_vision_provider_client()

    before = dict(aux._client_cache)

    with aux.aux_probe_mode():
        _, probe, _ = aux.resolve_vision_provider_client()

    assert isinstance(probe, aux._AuxProbeClientStub)
    assert probe is not first
    assert aux._client_cache == before


def test_endpoint_change_invalidates_cache(
    managed, monkeypatch,
):
    _, first, _ = aux.resolve_vision_provider_client()

    replacement_url = "http://127.0.0.1:18435/v1"

    monkeypatch.setattr(
        policy,
        "managed_vision_endpoint",
        lambda: (replacement_url, KEY),
    )

    _, second, _ = aux.resolve_vision_provider_client()

    assert second is not None
    assert second is not first
    assert str(second.base_url).rstrip("/") == replacement_url


def test_key_change_invalidates_cache(managed, monkeypatch):
    _, first, _ = aux.resolve_vision_provider_client()

    monkeypatch.setattr(
        policy,
        "managed_vision_endpoint",
        lambda: (ENDPOINT, "replacement-key"),
    )

    _, second, _ = aux.resolve_vision_provider_client()

    assert second is not None
    assert second is not first
    assert second.api_key == "replacement-key"


def test_stopped_runtime_bypasses_cache(managed, monkeypatch):
    _, first, _ = aux.resolve_vision_provider_client()
    assert first is not None

    monkeypatch.setattr(
        policy,
        "managed_vision_endpoint",
        lambda: None,
    )

    assert aux.resolve_vision_provider_client() == (
        "llamacpp", None, None,
    )


def test_poisoned_client_eviction(managed):
    _, first, _ = aux.resolve_vision_provider_client()

    assert aux._evict_cached_client_instance(first)

    _, second, _ = aux.resolve_vision_provider_client()

    assert second is not None
    assert first is not second

    first.close()


def test_async_loop_isolation(managed):
    async def resolve_twice():
        _, first, _ = aux.resolve_vision_provider_client(
            async_mode=True,
        )
        _, second, _ = aux.resolve_vision_provider_client(
            async_mode=True,
        )

        assert first is not None
        assert first is second
        assert first._client.trust_env is False
        assert first._client.follow_redirects is False

        return first

    first = asyncio.run(resolve_twice())
    second = asyncio.run(resolve_twice())

    assert first is not second

    aux.cleanup_stale_async_clients()

    assert not any(
        entry[2] is not None
        and entry[2].is_closed()
        for entry in aux._client_cache.values()
    )


def test_tool_gate_available(managed):
    from tools.vision_tools import check_video_requirements

    before = dict(aux._client_cache)

    assert check_video_requirements()
    assert aux._client_cache == before


def test_tool_gate_unavailable(managed, monkeypatch):
    from tools.vision_tools import check_video_requirements

    monkeypatch.setattr(
        policy,
        "managed_vision_endpoint",
        lambda: None,
    )

    assert not check_video_requirements()


def test_initial_request_fails_closed(managed, monkeypatch):
    monkeypatch.setattr(
        policy,
        "managed_vision_endpoint",
        lambda: None,
    )

    with pytest.raises(
        aux.AuxiliaryClientUnavailable,
        match="external provider fallback is disabled",
    ):
        aux.call_llm(
            task="vision",
            messages=[
                {"role": "user", "content": "Test"},
            ],
        )


def test_raw_stream_rejected_without_closing_cache(managed):
    _, first, _ = aux.resolve_vision_provider_client()

    with pytest.raises(
        aux.AuxiliaryClientUnavailable,
        match="Raw streaming is not supported",
    ):
        aux.call_llm(
            task="vision",
            messages=[
                {"role": "user", "content": "Test"},
            ],
            stream=True,
        )

    _, second, _ = aux.resolve_vision_provider_client()

    assert first is second
    assert not first._client.is_closed


@pytest.fixture
def recovery_guard(managed, monkeypatch):
    """Fail immediately if strict vision enters external recovery."""
    def reject_recovery(*args, **kwargs):
        pytest.fail("External recovery reached in strict vision")

    for name in (
        "_ladder_nous_rungs",
        "_ladder_credential_rungs",
        "_ladder_provider_fallback",
        "_try_configured_fallback_chain",
        "_try_main_fallback_chain",
        "_try_payment_fallback",
        "_try_main_agent_model_fallback",
    ):
        monkeypatch.setattr(aux, name, reject_recovery)

    # No backoff delay in deterministic failure tests.
    monkeypatch.setattr(
        aux, "_transient_retry_count", lambda: 0,
    )

    return managed


def _install_mock_transport(client, handler, monkeypatch):
    """Replace only the HTTP transport of the real SDK client."""
    import httpx

    monkeypatch.setattr(
        client._client,
        "_transport",
        httpx.MockTransport(handler),
    )


def _vision_messages():
    return [
        {
            "role": "user",
            "content": "Describe the test image.",
        }
    ]


def _error_response(request, status):
    import httpx

    return httpx.Response(
        status,
        request=request,
        json={
            "error": {
                "message": f"Simulated local HTTP {status}",
                "type": "test_error",
                "code": "test_error",
            }
        },
    )


def _success_response(request):
    import httpx

    return httpx.Response(
        200,
        request=request,
        json={
            "id": "managed-vision-test",
            "object": "chat.completion",
            "created": 1,
            "model": QWEN,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Local vision result",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 4,
                "total_tokens": 14,
            },
        },
    )


@pytest.mark.parametrize("status", [401, 403, 404, 429, 500, 503])
def test_sync_http_failure_stays_local(
    recovery_guard, monkeypatch, status,
):
    from openai import APIStatusError

    _, client, _ = aux.resolve_vision_provider_client()
    requests = []

    def handler(request):
        requests.append(request)
        assert request.url.host == "127.0.0.1"
        assert request.url.port == 18434
        return _error_response(request, status)

    _install_mock_transport(client, handler, monkeypatch)

    with pytest.raises(APIStatusError) as exc:
        aux.call_llm(
            task="vision",
            messages=_vision_messages(),
        )

    assert exc.value.status_code == status
    assert requests


@pytest.mark.parametrize("status", [401, 403, 404, 429, 500, 503])
def test_async_http_failure_stays_local(
    recovery_guard, monkeypatch, status,
):
    from openai import APIStatusError

    async def run():
        _, client, _ = aux.resolve_vision_provider_client(
            async_mode=True,
        )
        requests = []

        def handler(request):
            requests.append(request)
            assert request.url.host == "127.0.0.1"
            assert request.url.port == 18434
            return _error_response(request, status)

        _install_mock_transport(client, handler, monkeypatch)

        with pytest.raises(APIStatusError) as exc:
            await aux.async_call_llm(
                task="vision",
                messages=_vision_messages(),
            )

        assert exc.value.status_code == status
        assert requests

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["connection", "timeout"])
def test_sync_transport_failure_stays_local(
    recovery_guard, monkeypatch, failure,
):
    import httpx
    from openai import APIConnectionError

    _, client, _ = aux.resolve_vision_provider_client()
    requests = []

    def handler(request):
        requests.append(request)

        if failure == "timeout":
            raise httpx.ReadTimeout(
                "Simulated local timeout",
                request=request,
            )

        raise httpx.ConnectError(
            "Simulated local connection failure",
            request=request,
        )

    _install_mock_transport(client, handler, monkeypatch)

    with pytest.raises(APIConnectionError):
        aux.call_llm(
            task="vision",
            messages=_vision_messages(),
        )

    assert requests


@pytest.mark.parametrize("failure", ["connection", "timeout"])
def test_async_transport_failure_stays_local(
    recovery_guard, monkeypatch, failure,
):
    import httpx
    from openai import APIConnectionError

    async def run():
        _, client, _ = aux.resolve_vision_provider_client(
            async_mode=True,
        )
        requests = []

        def handler(request):
            requests.append(request)

            if failure == "timeout":
                raise httpx.ReadTimeout(
                    "Simulated local timeout",
                    request=request,
                )

            raise httpx.ConnectError(
                "Simulated local connection failure",
                request=request,
            )

        _install_mock_transport(
            client, handler, monkeypatch,
        )

        with pytest.raises(APIConnectionError):
            await aux.async_call_llm(
                task="vision",
                messages=_vision_messages(),
            )

        assert requests

    asyncio.run(run())


def test_sync_successful_managed_request(
    recovery_guard, monkeypatch,
):
    import json

    _, client, _ = aux.resolve_vision_provider_client()
    requests = []

    def handler(request):
        requests.append(request)

        body = json.loads(request.content)

        assert request.url.host == "127.0.0.1"
        assert body["model"] == QWEN

        return _success_response(request)

    _install_mock_transport(client, handler, monkeypatch)

    response = aux.call_llm(
        task="vision",
        messages=_vision_messages(),
    )

    assert response.choices[0].message.content == (
        "Local vision result"
    )
    assert len(requests) == 1


def test_async_successful_managed_request(
    recovery_guard, monkeypatch,
):
    import json

    async def run():
        _, client, _ = aux.resolve_vision_provider_client(
            async_mode=True,
        )
        requests = []

        def handler(request):
            requests.append(request)

            body = json.loads(request.content)

            assert request.url.host == "127.0.0.1"
            assert body["model"] == QWEN

            return _success_response(request)

        _install_mock_transport(
            client, handler, monkeypatch,
        )

        response = await aux.async_call_llm(
            task="vision",
            messages=_vision_messages(),
        )

        assert response.choices[0].message.content == (
            "Local vision result"
        )
        assert len(requests) == 1

    asyncio.run(run())


@pytest.mark.parametrize("status", [302, 307, 308])
def test_http_redirect_never_leaves_managed_endpoint(
    recovery_guard, monkeypatch, status,
):
    import httpx
    from openai import APIStatusError

    _, client, _ = aux.resolve_vision_provider_client()
    requests = []

    def handler(request):
        requests.append(request)

        assert request.url.host == "127.0.0.1"

        return httpx.Response(
            status,
            request=request,
            headers={
                "Location": "https://example.invalid/v1/chat/completions",
            },
        )

    _install_mock_transport(client, handler, monkeypatch)

    with pytest.raises(APIStatusError):
        aux.call_llm(
            task="vision",
            messages=_vision_messages(),
        )

    assert len(requests) == 1


def _multimodal_test_messages():
    """Generate a tiny synthetic PNG without external files."""
    import base64
    from io import BytesIO

    from PIL import Image

    buffer = BytesIO()

    Image.new(
        "RGB", (8, 8), color="red",
    ).save(buffer, format="PNG")

    encoded = base64.b64encode(
        buffer.getvalue(),
    ).decode("ascii")

    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Describe the image.",
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": (
                            "data:image/png;base64,"
                            + encoded
                        ),
                    },
                },
            ],
        },
    ]


@pytest.mark.parametrize("async_mode", [False, True])
def test_multimodal_payload_stays_local(
    recovery_guard, monkeypatch, async_mode,
):
    import json

    messages = _multimodal_test_messages()
    requests = []

    def handler(request):
        requests.append(request)

        assert request.url.host == "127.0.0.1"
        assert request.url.port == 18434

        body = json.loads(request.content)

        assert body["model"] == QWEN

        content = body["messages"][0]["content"]

        assert content[0]["type"] == "text"
        assert content[1]["type"] == "image_url"

        assert content[1]["image_url"]["url"] == (
            messages[0]["content"][1]["image_url"]["url"]
        )

        return _success_response(request)

    if async_mode:
        async def run():
            _, client, _ = (
                aux.resolve_vision_provider_client(
                    async_mode=True,
                )
            )

            _install_mock_transport(
                client, handler, monkeypatch,
            )

            return await aux.async_call_llm(
                task="vision",
                messages=messages,
            )

        response = asyncio.run(run())

    else:
        _, client, _ = aux.resolve_vision_provider_client()

        _install_mock_transport(
            client, handler, monkeypatch,
        )

        response = aux.call_llm(
            task="vision",
            messages=messages,
        )

    assert response.choices[0].message.content == (
        "Local vision result"
    )

    assert len(requests) == 1


@pytest.mark.parametrize("async_mode", [False, True])
def test_parameter_repair_preserves_local_client(
    recovery_guard, monkeypatch, async_mode,
):
    import json

    import httpx

    requests = []

    def handler(request):
        assert request.url.host == "127.0.0.1"

        body = json.loads(request.content)
        requests.append(body)

        assert body["model"] == QWEN

        if len(requests) == 1:
            assert "temperature" in body

            return httpx.Response(
                400,
                request=request,
                json={
                    "error": {
                        "message": (
                            "Unsupported parameter: "
                            "'temperature' is not supported "
                            "with this model."
                        ),
                        "type": "invalid_request_error",
                        "param": "temperature",
                        "code": "unsupported_parameter",
                    },
                },
            )

        assert "temperature" not in body

        return _success_response(request)

    if async_mode:
        async def run():
            _, client, _ = (
                aux.resolve_vision_provider_client(
                    async_mode=True,
                )
            )

            _install_mock_transport(
                client, handler, monkeypatch,
            )

            return await aux.async_call_llm(
                task="vision",
                messages=_multimodal_test_messages(),
                temperature=0.2,
            )

        response = asyncio.run(run())

    else:
        _, client, _ = aux.resolve_vision_provider_client()

        _install_mock_transport(
            client, handler, monkeypatch,
        )

        response = aux.call_llm(
            task="vision",
            messages=_multimodal_test_messages(),
            temperature=0.2,
        )

    assert response.choices[0].message.content == (
        "Local vision result"
    )

    assert len(requests) == 2

    assert requests[0]["messages"] == (
        requests[1]["messages"]
    )


@pytest.mark.parametrize("async_mode", [False, True])
def test_inflight_policy_snapshot_survives_change(
    recovery_guard, monkeypatch, async_mode,
):
    from openai import APIStatusError

    requests = []

    def handler(request):
        requests.append(request)

        assert request.url.host == "127.0.0.1"

        # Simulate the operator disabling strict policy
        # after the request has already been dispatched.
        monkeypatch.setattr(
            policy,
            "vision_local_only",
            lambda task="vision": False,
        )

        return _error_response(request, 429)

    if async_mode:
        async def run():
            _, client, _ = (
                aux.resolve_vision_provider_client(
                    async_mode=True,
                )
            )

            _install_mock_transport(
                client, handler, monkeypatch,
            )

            with pytest.raises(APIStatusError) as exc:
                await aux.async_call_llm(
                    task="vision",
                    messages=_multimodal_test_messages(),
                )

            assert exc.value.status_code == 429

        asyncio.run(run())

    else:
        _, client, _ = aux.resolve_vision_provider_client()

        _install_mock_transport(
            client, handler, monkeypatch,
        )

        with pytest.raises(APIStatusError) as exc:
            aux.call_llm(
                task="vision",
                messages=_multimodal_test_messages(),
            )

        assert exc.value.status_code == 429

    assert requests
    assert not policy.vision_local_only()


@pytest.mark.parametrize("status", [302, 307, 308])
def test_async_redirect_never_leaves_managed_endpoint(
    recovery_guard, monkeypatch, status,
):
    import httpx
    from openai import APIStatusError

    async def run():
        _, client, _ = (
            aux.resolve_vision_provider_client(
                async_mode=True,
            )
        )

        requests = []

        def handler(request):
            requests.append(request)

            assert request.url.host == "127.0.0.1"

            return httpx.Response(
                status,
                request=request,
                headers={
                    "Location": (
                        "https://example.invalid/"
                        "v1/chat/completions"
                    ),
                },
            )

        _install_mock_transport(
            client, handler, monkeypatch,
        )

        with pytest.raises(APIStatusError):
            await aux.async_call_llm(
                task="vision",
                messages=_multimodal_test_messages(),
            )

        assert len(requests) == 1

    asyncio.run(run())


def test_managed_get_disables_proxy(monkeypatch):
    import urllib.request
    from unittest.mock import MagicMock

    from hermes_cli.local_runtime import endpoint

    response = MagicMock()
    response.read.return_value = b'{"status":"ok"}'

    opener = MagicMock()
    opener.open.return_value.__enter__.return_value = response

    captured = []

    def build_opener(*handlers):
        captured.extend(handlers)
        return opener

    monkeypatch.setattr(
        urllib.request, "build_opener", build_opener,
    )

    result = endpoint.managed_get_json(
        "http://127.0.0.1:18434",
        KEY,
        "/health",
        timeout_s=3,
    )

    assert result == {"status": "ok"}

    proxy = next(
        handler for handler in captured
        if isinstance(handler, urllib.request.ProxyHandler)
    )

    assert proxy.proxies == {}

    assert any(
        isinstance(handler, endpoint._RejectManagedRedirect)
        for handler in captured
    )

    request = opener.open.call_args.args[0]

    assert request.full_url == (
        "http://127.0.0.1:18434/health"
    )
    assert request.get_header("Authorization") == (
        f"Bearer {KEY}"
    )
    assert opener.open.call_args.kwargs["timeout"] == 3


@pytest.mark.parametrize("status", [302, 307])
def test_managed_get_rejects_redirect(status):
    import urllib.request
    from email.message import Message

    from hermes_cli.local_runtime.endpoint import (
        _RejectManagedRedirect,
    )

    request = urllib.request.Request(
        ENDPOINT,
        headers={"Authorization": f"Bearer {KEY}"},
    )

    headers = Message()

    headers["Location"] = "https://example.invalid/"

    redirect = _RejectManagedRedirect()

    assert redirect.redirect_request(
        request,
        None,
        status,
        "Redirect",
        headers,
        "https://example.invalid/",
    ) is None


def test_strict_mime_ignores_foreign_main_provider(
    managed, monkeypatch,
):
    from hermes_cli.local_runtime.capabilities import (
        ACCEPTED_IMAGE_MIMES,
    )
    from tools.vision_tools_image_prep import (
        _supported_media_types,
    )

    monkeypatch.setattr(
        aux,
        "_runtime_main_value",
        lambda field: {
            "provider": "openai",
            "base_url": "https://example.invalid/v1",
        }.get(field),
    )

    assert _supported_media_types() == ACCEPTED_IMAGE_MIMES
    assert "image/png" in _supported_media_types()
    assert "image/jpeg" in _supported_media_types()
    assert "image/webp" not in _supported_media_types()


def test_tool_snapshot_survives_config_mutation(
    managed, monkeypatch,
):
    from agent.auxiliary_task_config import (
        _get_auxiliary_task_config,
    )
    from tools import vision_tools

    async def fake_analysis(*args, **kwargs):
        assert policy.vision_local_only()

        managed["vision"]["local_only"] = False
        managed["vision"]["model"] = SPARK

        await asyncio.sleep(0)

        assert policy.vision_local_only()

        assert _get_auxiliary_task_config(
            "vision",
        )["model"] == QWEN

        return "snapshot preserved"

    monkeypatch.setattr(
        vision_tools,
        "_run_analysis",
        fake_analysis,
    )

    result = asyncio.run(
        vision_tools.vision_analyze_tool(
            "unused-test-image.png",
            "Test snapshot",
        )
    )

    assert result == "snapshot preserved"

    # The previous session scope must be restored.
    assert not policy.vision_local_only()

    assert _get_auxiliary_task_config(
        "vision",
    )["model"] == SPARK

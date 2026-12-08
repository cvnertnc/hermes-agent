"""Opt-in managed-local vision routing policy."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit

from agent.auxiliary_task_config import _get_auxiliary_task_config


def vision_local_only(task: str | None = "vision") -> bool:
    """Whether auxiliary vision must stay on the managed local runtime."""
    return (
        task == "vision"
        and _get_auxiliary_task_config(task).get("local_only") is True
    )


def _vision_config(cfg: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(cfg, dict):
        return {}
    auxiliary = cfg.get("auxiliary")
    if not isinstance(auxiliary, dict):
        return {}
    vision = auxiliary.get("vision")
    return vision if isinstance(vision, dict) else {}


def vision_prefers_native(cfg: dict[str, Any] | None) -> bool:
    """Whether managed native vision may take precedence over an aux pin."""
    return _vision_config(cfg).get("prefer_native") is True


def _endpoint_identity(base_url: str) -> tuple | None:
    """Canonical identity of a loopback OpenAI-compatible endpoint."""
    try:
        url = urlsplit(base_url)
        if (
            url.scheme != "http"
            or url.hostname not in {"127.0.0.1", "::1", "localhost"}
            or url.port is None
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
            or url.path.rstrip("/") != "/v1"
        ):
            return None
        return url.scheme, url.hostname, url.port, "/v1"
    except (TypeError, ValueError):
        return None


def managed_vision_endpoint() -> tuple[str, str] | None:
    """Return the ownership-checked managed endpoint, never external discovery."""
    from hermes_cli.local_runtime.endpoint import managed_root

    endpoint = managed_root()
    if endpoint is None:
        return None

    root, api_key = endpoint
    base_url = root.rstrip("/") + "/v1"

    if _endpoint_identity(base_url) is None:
        return None

    return base_url, api_key


def matches_managed_vision_endpoint(base_url: str) -> bool:
    """Check against the current owned endpoint, not a cached host label."""
    identity = _endpoint_identity(base_url)
    if identity is None:
        return False

    endpoint = managed_vision_endpoint()
    return (
        endpoint is not None
        and identity == _endpoint_identity(endpoint[0])
    )


def managed_vision_model_ready(model_id: str) -> bool:
    """Unknown or missing vision capability is not sufficient."""
    from hermes_cli.local_runtime.capabilities import (
        managed_model_supports_vision,
    )

    return managed_model_supports_vision(model_id) is True


def prefer_managed_native_vision(
    provider: str,
    model: str,
    base_url: str,
    cfg: dict[str, Any] | None,
) -> bool:
    """Prefer native vision only for a verified managed vision route."""
    if not vision_prefers_native(cfg):
        return False

    from hermes_cli.local_runtime.capabilities import is_managed_provider

    return (
        is_managed_provider(provider, base_url)
        and matches_managed_vision_endpoint(base_url)
        and managed_vision_model_ready(model)
    )


def strict_managed_vision_route(
    provider: str | None,
    model: str | None,
    base_url: str | None = None,
) -> tuple[str, str, str] | None:
    """Resolve a vision model only against the owned managed endpoint."""
    from hermes_cli.local_runtime.endpoint import LLAMACPP_ALIASES

    requested = (provider or "").strip().lower()

    if requested not in LLAMACPP_ALIASES:
        return None

    endpoint = managed_vision_endpoint()
    if endpoint is None:
        return None

    owned_url, owned_key = endpoint

    if not owned_key:
        return None

    if base_url and (
        _endpoint_identity(base_url)
        != _endpoint_identity(owned_url)
    ):
        return None

    model_id = (model or "").strip()

    if not model_id or not managed_vision_model_ready(model_id):
        return None

    return owned_url, owned_key, model_id

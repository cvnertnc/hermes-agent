"""llama.cpp context-window probes (sibling of ``model_metadata``)."""

from __future__ import annotations

from itertools import pairwise
from typing import Optional
from urllib.parse import quote


def _json_object(resp) -> dict:
    """The response body when it is a JSON object, else an empty dict."""
    try:
        body = resp.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def llamacpp_context(client, server_url: str, model: str) -> Optional[int]:
    """llama.cpp's RUNTIME n_ctx: /props for a loaded model, else the ``--ctx-size`` the router will
    launch it with (its /models entry), so a lazily-loaded model doesn't fall to a family catch-all.
    The /props read passes autoload=false: the router loads any model a request names, and a context
    probe must not undo an Eject or an idle unload."""
    import httpx

    from agent.model_metadata import _positive_int

    for props_path in (f"/props?model={quote(model)}&autoload=false", "/props"):
        try:
            resp = client.get(f"{server_url}{props_path}")
        except httpx.HTTPError:
            return None
        if resp.status_code != 200:
            continue
        settings = _json_object(resp).get("default_generation_settings")
        n_ctx = _positive_int(settings.get("n_ctx")) if isinstance(settings, dict) else None
        if n_ctx is not None:
            return n_ctx
    return router_launch_ctx(client, server_url, model)



class ManagedContextResolutionError(ValueError):
    """The owned managed router could not confirm its context window."""


def managed_runtime_context(
    model: str,
    base_url: str,
) -> Optional[int]:
    """Resolve the runtime window of an owned managed llama.cpp router.

    Prefer the live child window, then the router's launch arguments.
    Never autoload a model or interpret its training window as runtime
    capacity.
    """
    from hermes_cli.local_runtime.endpoint import (
        child_query,
        managed_get_json,
        managed_root,
    )

    if not base_url or not model:
        return None

    endpoint = managed_root()
    if endpoint is None:
        return None

    root, api_key = endpoint
    root = root.rstrip("/")

    if base_url.rstrip("/") != root + "/v1":
        return None

    if not api_key:
        raise ManagedContextResolutionError(
            "Managed llama.cpp runtime authentication is unavailable."
        )

    try:
        props = managed_get_json(
            root,
            api_key,
            "/props?" + child_query(model),
            timeout_s=3,
        )
    except (OSError, ValueError):
        props = None

    if isinstance(props, dict):
        settings = props.get("default_generation_settings")
        if isinstance(settings, dict):
            ctx = settings.get("n_ctx")
            if type(ctx) is int and ctx > 0:
                return ctx

    try:
        payload = managed_get_json(
            root,
            api_key,
            "/models",
            timeout_s=3,
        )
    except (OSError, ValueError):
        payload = None

    if isinstance(payload, dict):
        ctx = _router_launch_context_from_payload(
            payload, model, exact_match=True
        )
        if ctx is not None:
            return ctx

    raise ManagedContextResolutionError(
        f"Could not confirm the managed llama.cpp runtime context "
        f"window for {model!r}. Check the local runtime and retry. "
        "Training context metadata is not a safe runtime substitute."
    )


def router_launch_ctx(client, server_url: str, model: str) -> Optional[int]:
    """``--ctx-size`` from the router's launch args for *model* (GET /models), or None."""
    import httpx

    try:
        resp = client.get(f"{server_url}/models")
    except httpx.HTTPError:
        return None
    if resp.status_code != 200:
        return None
    return _router_launch_context_from_payload(
        _json_object(resp), model
    )


def _router_launch_context_from_payload(
    payload: dict, model: str, *, exact_match: bool = False
) -> Optional[int]:
    """Extract a model-specific runtime window from router launch args."""
    from agent.model_metadata import _model_id_matches

    entries = payload.get("data")
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict):
            continue

        candidate = entry.get("id")
        if not isinstance(candidate, str):
            continue

        matches = (
            candidate == model
            if exact_match
            else _model_id_matches(candidate, model)
        )

        if not matches:
            continue
        status = entry.get("status")
        raw_args = status.get("args") if isinstance(status, dict) else None
        args = [str(a) for a in raw_args] if isinstance(raw_args, list) else []
        for flag, value in pairwise(args):
            if flag not in ("--ctx-size", "-c") or not value.isdigit():
                continue
            if exact_match and not value.isascii():
                continue
            try:
                ctx = int(value)
            except ValueError:
                continue
            if ctx > 0:
                return ctx
    return None

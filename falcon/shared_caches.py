"""Team-wide Hugging Face and uv caches for submitted containers."""

from __future__ import annotations

from typing import Any, Dict, Mapping

SHARED_CACHE_ROOT = "/media/beegfs-new/shared"
# Numeric GID of ``ai-team``, the only group that can write to the caches.
SHARED_CACHE_GROUP = 20100

_HF_LOCATION_KEYS = ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE")


def shared_cache_environment(
    runtime: Mapping[str, Any], environment: Mapping[str, str]
) -> Dict[str, str]:
    """Return cache variables to add to ``environment``.

    A container outside ``ai-team`` could not write to the caches, so it gets
    nothing. A cache location the user already chose is left alone. The caller
    checks that the container mounts ``SHARED_CACHE_ROOT``.
    """
    groups = {runtime.get("run_as_group"), *(runtime.get("supplemental_groups") or ())}
    if not runtime.get("shared_caches") or SHARED_CACHE_GROUP not in groups:
        return {}

    result: Dict[str, str] = {}
    if not any(key in environment for key in _HF_LOCATION_KEYS):
        # The login token defaults to a file inside HF_HOME. Pin it to where it
        # would otherwise be, so one user's login never lands in the shared cache.
        cache_home = environment.get("XDG_CACHE_HOME") or (
            f"{environment.get('HOME') or '~'}/.cache"
        )
        result["HF_HOME"] = f"{SHARED_CACHE_ROOT}/hf/hf-cache"
        result["HF_XET_CACHE"] = f"{SHARED_CACHE_ROOT}/hf/xet"
        result["HF_TOKEN_PATH"] = f"{cache_home}/huggingface/token"
    if "UV_CACHE_DIR" not in environment:
        result["UV_CACHE_DIR"] = f"{SHARED_CACHE_ROOT}/uv/uv-cache"
        result["UV_LINK_MODE"] = "copy"
    return {key: value for key, value in result.items() if key not in environment}

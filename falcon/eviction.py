"""GPU eviction-risk floors taken from the configured GPU presets.

Each preset sets ``minimum_utilization`` (average GPU utilization, percent) and
optionally ``minimum_vram_gib`` (average VRAM in use per physical GPU, GiB).
A GPU whose preset has no VRAM floor is judged on utilization alone.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

from .planning import canonical_gpu

# Used for GPU models that have no preset.
DEFAULT_GPU_FLOOR_PERCENT = 30.0


def eviction_thresholds(
    config: Mapping[str, Any],
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Return ``(gpu_percent_floors, vram_gib_floors)`` keyed by canonical GPU."""

    gpu: Dict[str, float] = {}
    vram: Dict[str, float] = {}
    for preset in (config.get("presets") or {}).values():
        if not isinstance(preset, Mapping) or not preset.get("gpu_type"):
            continue
        model = canonical_gpu(str(preset["gpu_type"]))
        gpu[model] = float(preset.get("minimum_utilization", DEFAULT_GPU_FLOOR_PERCENT))
        if preset.get("minimum_vram_gib") is not None:
            vram[model] = float(preset["minimum_vram_gib"])
    return gpu, vram

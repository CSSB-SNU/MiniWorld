"""Stored-config values of old checkpoints, normalised once where a checkpoint's ``config`` is parsed (``from_checkpoint``).

Checkpoints written before 2026-12-09 (before the engine was renamed foldjet-engine) store the engine backend as
``implementation: miniworld_engine`` (``MINIWORLD_ENGINE`` for the template embedder, ``miniworld_kernels`` in older ones).
``ImplementationType`` knows only the current names, so those values are mapped here and nowhere else. The training resume paths
(``random_recycle_graph_trainer``, ``cudagraph_trainer``, the Fabric clients' ``load_state_dict``) never parse the stored config and
need no mapping.
"""

from typing import Any

#: Legacy stored value -> current value, for keys named ``implementation`` (checkpoints written before 2026-12-09).
LEGACY_IMPLEMENTATION_VALUES = {
    "miniworld_engine": "foldjet_engine",
    "miniworld_kernels": "foldjet_engine",
    "MINIWORLD_ENGINE": "FOLDJET_ENGINE",
    "MINIWORLD_KERNELS": "FOLDJET_ENGINE",
}


def normalize_checkpoint_config(config: Any) -> Any:
    """A copy of a checkpoint's stored ``config`` with legacy ``implementation`` values replaced by the current ones."""
    if isinstance(config, dict):
        return {
            key: (
                LEGACY_IMPLEMENTATION_VALUES.get(value, value)
                if key == "implementation" and isinstance(value, str)
                else normalize_checkpoint_config(value)
            )
            for key, value in config.items()
        }
    if isinstance(config, list):
        return [normalize_checkpoint_config(value) for value in config]
    return config

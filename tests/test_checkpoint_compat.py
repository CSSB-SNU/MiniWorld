"""Checkpoints written before 2026-12-09 store the engine backend under its old value; ``from_checkpoint`` maps it once."""

import pytest

from miniworld.layers.implementation import ImplementationType
from miniworld.training.checkpoint_compat import (
    LEGACY_IMPLEMENTATION_VALUES,
    normalize_checkpoint_config,
)


def test_legacy_values_map_to_the_current_members():
    stored = {
        "model": {
            "shared": {"implementation": "miniworld_engine"},
            "trunk": {
                "pairformer": {"implementation": "miniworld_kernels", "n_block": 8},
                "template_embedder": {"implementation": "MINIWORLD_ENGINE"},
                "blocks": [{"implementation": "miniworld_engine"}, {"implementation": "pytorch"}],
            },
        },
        "train": {"run_dir": "runs/miniworld_engine_run", "implementation_note": "miniworld_engine"},
    }
    out = normalize_checkpoint_config(stored)
    assert out["model"]["shared"]["implementation"] == "foldjet_engine"
    assert out["model"]["trunk"]["pairformer"] == {"implementation": "foldjet_engine", "n_block": 8}
    assert out["model"]["trunk"]["template_embedder"]["implementation"] == "FOLDJET_ENGINE"
    assert [b["implementation"] for b in out["model"]["trunk"]["blocks"]] == ["foldjet_engine", "pytorch"]
    # only keys named ``implementation`` are touched, and the stored dict is not modified
    assert out["train"] == stored["train"]
    assert stored["model"]["shared"]["implementation"] == "miniworld_engine"
    for value in LEGACY_IMPLEMENTATION_VALUES.values():
        if value.islower():
            assert ImplementationType(value) is ImplementationType.FOLDJET_ENGINE


def test_the_enum_has_no_legacy_alias():
    for value in LEGACY_IMPLEMENTATION_VALUES:
        with pytest.raises(ValueError):
            ImplementationType(value)
    assert {m.name for m in ImplementationType} == {"PYTORCH", "FOLDJET_ENGINE", "CUEQUIVARIANCE", "ANTHROPIC"}

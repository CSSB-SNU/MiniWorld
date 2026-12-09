"""Backend names shared by the blocks: ``ImplementationType`` (the value MiniWorld configs spell) and its translation to the engine's
backend strings.

The engine's modules take ``backend="pytorch" | "cuda" | "triton" | "cueq" | "anthropic"`` (a foldjet-engine ``BackendModule``).
``FOLDJET_ENGINE`` (``"foldjet_engine"``) selects the engine's ``"cuda"`` backend, which does not fall back to Triton or PyTorch by
itself: a call it cannot serve raises ``BackendUnsupported``. Checkpoints whose stored config spells an older value are normalised on
load by ``miniworld.training.checkpoint_compat``, not here.
"""

from enum import Enum


class ImplementationType(str, Enum):
    """Implementation types for certain modules."""

    PYTORCH = "pytorch"
    FOLDJET_ENGINE = "foldjet_engine"
    CUEQUIVARIANCE = "cuequivariance"
    ANTHROPIC = "anthropic"


class InvalidImplementationError(ValueError):
    """Raised when an invalid implementation type is specified."""

    def __init__(self, implementation: str) -> None:
        valid = ", ".join(f"'{impl.value}'" for impl in ImplementationType)
        msg = f"Invalid implementation: '{implementation}'. Valid options: {valid}."
        super().__init__(msg)


_ENGINE_BACKEND = {
    ImplementationType.PYTORCH: "pytorch",
    ImplementationType.FOLDJET_ENGINE: "cuda",
    ImplementationType.CUEQUIVARIANCE: "cueq",
    ImplementationType.ANTHROPIC: "anthropic",
}


def to_engine_impl(implementation: ImplementationType | str) -> str:
    """The engine ``backend`` string of a MiniWorld ``ImplementationType`` (``FOLDJET_ENGINE`` -> ``"cuda"``)."""
    return _ENGINE_BACKEND[ImplementationType(implementation)]

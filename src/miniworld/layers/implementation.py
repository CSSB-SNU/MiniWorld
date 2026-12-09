"""Backend names shared by the blocks: ``ImplementationType`` (the value MiniWorld configs spell) and its translation to the engine's
backend strings.

Moved here from ``foldforge.layers.implementation`` (FoldForge, now FoldJet, dropped it when it ported to miniworld-engine 2.5), and
retargeted for the engine's ``backend="pytorch" | "cuda" | "triton" | "cueq" | "anthropic"`` modules (a ``BackendModule``, since
miniworld-engine 3.x; foldjet-engine 1.x is the same engine renamed) instead of the removed ``modules.exceptions.ImplementationType``.
``FOLDJET_ENGINE`` (``"foldjet_engine"``) selects the engine's ``"cuda"`` backend; the names before the engine rename,
``MINIWORLD_ENGINE`` / ``"miniworld_engine"`` (and the older ``"miniworld_kernels"``), still select it, so existing configs and
checkpoint configs load unchanged. Unlike the engine 2.x ``miniworld`` auto-routing, the ``"cuda"`` backend does not fall back to Triton
or PyTorch by itself: a call it cannot serve raises ``BackendUnsupported``.
"""

from enum import Enum


class ImplementationType(str, Enum):
    """Implementation types for certain modules."""

    PYTORCH = "pytorch"
    FOLDJET_ENGINE = "foldjet_engine"
    CUEQUIVARIANCE = "cuequivariance"
    ANTHROPIC = "anthropic"
    # Source compatibility for old consumers (names before the engine rename); iteration uses the canonical member.
    MINIWORLD_ENGINE = FOLDJET_ENGINE  # noqa: PIE796 -- an alias on purpose
    MINIWORLD_KERNELS = FOLDJET_ENGINE  # noqa: PIE796 -- an alias on purpose

    @classmethod
    def _missing_(cls, value):
        if value in ("miniworld_engine", "miniworld_kernels"):
            return cls.FOLDJET_ENGINE
        return None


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

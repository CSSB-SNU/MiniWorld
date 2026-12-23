"""Configurations for MiniWorld."""

from .data import (
    BioMolDBConfig,
    CropConfig,
    MSAConfig,
    SamplerConfig,
    TemplateConfig,
    TokenEmbeddingConfig,
    TokenizerConfig,
)

try:
    from .diffusion import (
        EDMDiffuserConfig,
        XPredDecoupledDiffuserConfig,
    )
except ModuleNotFoundError:
    EDMDiffuserConfig = None  # type: ignore[assignment]
    XPredDecoupledDiffuserConfig = None  # type: ignore[assignment]

try:
    from .models import ContextConfig, SharedConfig
except ModuleNotFoundError:
    ContextConfig = None  # type: ignore[assignment]
    SharedConfig = None  # type: ignore[assignment]

__all__ = [
    "BioMolDBConfig",
    "CropConfig",
    "MSAConfig",
    "SamplerConfig",
    "TemplateConfig",
    "TokenEmbeddingConfig",
    "TokenizerConfig",
]

if ContextConfig is not None:
    __all__.append("ContextConfig")
if SharedConfig is not None:
    __all__.append("SharedConfig")

if EDMDiffuserConfig is not None:
    __all__.extend(
        [
            "EDMDiffuserConfig",
            "XPredDecoupledDiffuserConfig",
        ],
    )

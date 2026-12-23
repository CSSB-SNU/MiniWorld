"""Modular, toggleable atom-level context conditioning for branch ``addContext``.

All context methods affecting the atom conditioning stream ``c_l`` live here and are
individually gated by ``ContextConfig`` (``SharedConfig.context``). When every toggle
for a stage is ``False`` (the default), ``AtomContextConditioner.enabled`` is ``False``,
zero parameters are registered, and the model's ``state_dict`` and forward computation
remain bit-for-bit identical to ``origin/main``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch
import torch.nn.functional as F
from foldjet_engine.modules import LayerNorm
from jaxtyping import Float
from torch import nn

from miniworld.layers.implementation import ImplementationType, to_engine_impl
from miniworld.layers.primitives import Linear
from miniworld.utils.typecheck import typecheck

if TYPE_CHECKING:
    from miniworld.configs.models import ContextConfig
    from miniworld.data.features.features import (
        ReferenceFeatures,
        SchemeFeatures,
        StructureFeatures,
    )

N_ATOM_BOND_CHANNELS = 3
N_ATOM_BOND_ONEHOT = N_ATOM_BOND_CHANNELS * 2


class AtomContextConditioner(nn.Module):
    """Composable residual context injector for atom conditioning ``c_l``.

    Parameters
    ----------
    d_atom:
        Width of the atom conditioning stream ``c_l`` (default 128).
    context_config:
        ``SharedConfig.context`` holding independent booleans per context method.
    stage:
        ``"input"`` (Stage-1 ``ESMFold2InputAtomAttentionEncoder``) or ``"diffusion"``
        (Stage-3 ``SWAAtomAttentionEncoder``, whose ``c_l`` is reused by the decoder).
    implementation:
        Engine backend selector for ``LayerNorm``.
    """

    def __init__(
        self,
        d_atom: int,
        context_config: ContextConfig,
        *,
        stage: Literal["input", "diffusion"],
        implementation: ImplementationType = ImplementationType.PYTORCH,
    ) -> None:
        super().__init__()
        self.stage = stage
        self.use_atom_bond_cond = context_config.atom_bond_cond_for(stage)

        if self.use_atom_bond_cond:
            self.atom_bond_in = Linear(
                N_ATOM_BOND_ONEHOT,
                d_atom,
                bias=False,
                init="default",
            )
            self.atom_bond_norm = LayerNorm(
                d_atom,
                backend=to_engine_impl(implementation),
            )
            self.atom_bond_out = Linear(
                d_atom,
                d_atom,
                bias=False,
                init="zero",
            )

    @property
    def enabled(self) -> bool:
        """True when at least one context method is active for this stage."""
        return self.use_atom_bond_cond

    def set_backend(self, backend: str) -> None:
        """Keep engine child modules aligned when the parent switches backend."""
        if self.use_atom_bond_cond:
            self.atom_bond_norm.set_backend(
                backend if self.atom_bond_norm.has_backend(backend) else "pytorch"
            )

    @typecheck
    def forward(
        self,
        c_l: Float[torch.Tensor, "B L_atom d_atom"],
        *,
        structure: StructureFeatures,
        reference: ReferenceFeatures | None = None,
        scheme: SchemeFeatures | None = None,
    ) -> Float[torch.Tensor, "B L_atom d_atom"]:
        """Apply all enabled context residuals to ``c_l``, masked by ``atom_mask``."""
        del reference, scheme  # reserved for future toggleable methods on addContext
        if not self.enabled:
            return c_l

        mask = structure.atom_mask.unsqueeze(-1).to(c_l.dtype)
        if self.use_atom_bond_cond:
            if structure.atom_bond_feat is None:
                msg = (
                    f"AtomContextConditioner(stage={self.stage!r}) has "
                    "use_atom_bond_cond=True, but structure.atom_bond_feat is None."
                )
                raise ValueError(msg)
            bond_oh = F.one_hot(
                structure.atom_bond_feat.long(),
                num_classes=2,
            ).flatten(-2)  # [B, L_atom, 6]
            h = self.atom_bond_in(bond_oh.to(self.atom_bond_in.weight.dtype))
            h = self.atom_bond_norm(h).to(self.atom_bond_out.weight.dtype)
            delta = self.atom_bond_out(h).to(c_l.dtype)
            c_l = c_l + delta * mask

        return c_l

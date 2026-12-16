"""Prediction-time fix for the bf16 rounding of the token DiT's attention scores (opt-in: ``MW_FP32_ATTENTION_MAP=1``).

Each bias-only token-DiT block's attention weights are ``P = softmax(to_bias(ln_pair(pair)))``
(``miniworld.modules.bias_only_token_dit``). On the GPU the engine builds ``P`` in the step's compute dtype; in bf16 the folded
``ln_pair`` x ``to_bias`` weight and the scores are rounded to bf16 and the softmax runs on the rounded scores
(``miniworld_engine/kernels/bias_only_dit/cuda/runner.py``, ``FusedBiasOnlyDiT.hoist``). With the phase-2a epoch-200 weights the
scores reach ~2.6e6, where bf16 keeps steps of 16,384: close scores merge, each residue draws on the wrong mix of residues, and
consecutive residues end up stretched or squeezed apart (runs/v2.4.0_norestype/lddt_debug).

``enable()`` builds ``P`` exactly wherever prediction builds it and hands it back in the dtype the step expects:

* the engine's fused path, ``FusedBiasOnlyDiT.hoist`` (once per pair; the runner caches ``P`` for every diffusion step), patched on
  the class at run time -- the installed engine package is not modified;
* the module path, for calls the fused path does not serve: ``BiasOnlyAttention.attention_pattern`` through its
  ``FP32_ATTENTION_MAP`` switch.

Exact = LayerNorm and projection in fp64 (the scores then rounded once to fp32: a step of 0.25 at 2.6e6), softmax in fp32. fp64, not
fp32, because the prediction script sets ``torch.set_float32_matmul_precision("medium")``, under which an fp32 matmul may run on
bf16 tensor cores; fp64 matmuls are exempt. Cost: one LayerNorm and one [L*L, 128] x [128, 16] GEMM per block and pair.

Training is untouched: the switch is read only without autograd, and the engine's training kernels are not patched.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

ENV = "MW_FP32_ATTENTION_MAP"
_ROWS = 1 << 20  # pair rows per fp64 chunk: 1 Mi rows x 128 channels x 8 B = 1 GiB
_SEEN: set[str] = set()
_ORIG: dict = {}
_EPS = 1e-5  # the engine runner's LayerNorm epsilon (runner.EPS), set by enable()


def note(path: str) -> None:
    """Print once per path and process which builder ran, so the prediction logs show the fix was used."""
    if path not in _SEEN:
        _SEEN.add(path)
        print(f"[fp32-attention-map] exact attention scores built on the {path} path", flush=True)


def pair_logits_exact(
    pair: torch.Tensor, ln_weight: torch.Tensor, proj_weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """``to_bias(ln_pair(pair))`` with the LayerNorm (no offset) and the projection in fp64: [..., dp] -> [..., H] in fp32."""
    dp = pair.shape[-1]
    w = proj_weight.detach().double() * ln_weight.detach().double()[None, :]  # [H, dp], LayerNorm weight folded in
    z = pair.reshape(-1, dp)
    out = torch.empty(z.shape[0], w.shape[0], device=pair.device, dtype=torch.float32)
    for r0 in range(0, z.shape[0], _ROWS):
        zn = F.layer_norm(z[r0 : r0 + _ROWS].double(), (dp,), eps=eps)
        out[r0 : r0 + _ROWS] = (zn @ w.t()).float()
    return out.view(*pair.shape[:-1], w.shape[0])


def _keeping_init(self, blocks, dtype=torch.bfloat16):
    """``FusedBiasOnlyDiT.__init__`` that also keeps each block's unrounded ``ln_pair`` / ``to_bias`` weights."""
    blocks = list(blocks)
    _ORIG["init"](self, blocks, dtype)
    self._mw_pair_weights = [(b.attention.ln_pair.weight, b.attention.to_bias.weight) for b in blocks]


def _exact_hoist(self, pair, mask=None):
    """``FusedBiasOnlyDiT.hoist`` with exact scores: pair [1, L, L, dp] -> P [nb H, L, L] in the runner's dtype."""
    if self.fp32:  # the fp32 runner builds P exactly already
        return _ORIG["hoist"](self, pair, mask)
    weights = getattr(self, "_mw_pair_weights", None)
    if weights is None:
        msg = "FusedBiasOnlyDiT built before fp32_attention_map.enable(): its pair weights were not kept"
        raise RuntimeError(msg)
    note("fused (FusedBiasOnlyDiT.hoist)")
    L = pair.shape[1]
    m = None if mask is None else mask.reshape(L).to(torch.bool)
    P = torch.empty(self.nb * self.h, L, L, device=pair.device, dtype=self.dtype)
    for b, (ln_w, proj_w) in enumerate(weights):
        logits = pair_logits_exact(pair[0], ln_w, proj_w, _EPS).permute(2, 0, 1)  # [H, L query, L key]
        if m is not None:  # masked keys: the largest negative finite score, as the engine (a fully masked row stays finite)
            logits = logits.masked_fill(~m[None, None, :], torch.finfo(torch.float32).min)
        P[b * self.h : (b + 1) * self.h] = torch.softmax(logits, dim=-1).to(self.dtype)
    return P


def enable() -> None:
    """Switch prediction to exact token-DiT attention scores (idempotent). Call before the model runs."""
    global _EPS
    from miniworld_engine.kernels.bias_only_dit.cuda import runner

    from miniworld.modules import bias_only_token_dit

    cls = runner.FusedBiasOnlyDiT
    if not getattr(cls, "_mw_exact_hoist", False):
        _ORIG["init"], _ORIG["hoist"] = cls.__init__, cls.hoist
        cls.__init__ = _keeping_init
        cls.hoist = _exact_hoist
        cls._mw_exact_hoist = True
    _EPS = runner.EPS
    bias_only_token_dit.FP32_ATTENTION_MAP = True
    print(
        "[fp32-attention-map] ON: token-DiT attention scores in fp64/fp32 "
        "(FusedBiasOnlyDiT.hoist patched, BiasOnlyAttention.attention_pattern switched)",
        flush=True,
    )

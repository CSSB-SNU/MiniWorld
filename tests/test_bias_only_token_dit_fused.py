"""In bf16 the v2.0.0 token DiT on the engine backend (``FOLDJET_ENGINE`` -> ``"cuda"``) runs the engine's fused bias-only blocks.

Training (output and every gradient) and inference against the fp32 PyTorch reference, no worse than the bf16 PyTorch path.
Runs where the engine's ``"cuda"`` backend serves the block (H100 / A100); elsewhere it skips.
"""

import pytest
import torch
from foldjet_engine.kernels.integrations import bias_only_dit, bias_only_dit_train

from miniworld.layers.implementation import ImplementationType
from miniworld.modules.bias_only_token_dit import BiasOnlyTokenDiT

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
A, L = 4, 256


def _dit(dtype, implementation):
    torch.manual_seed(0)
    dit = BiasOnlyTokenDiT(BiasOnlyTokenDiT.Config(n_block=2, implementation=implementation)).cuda()
    with torch.no_grad():  # to_out / to_bias start at zero: randomise everything
        for p in dit.parameters():
            p.normal_(std=p.shape[-1] ** -0.5 if p.dim() > 1 else 0.1)
    return dit.to(dtype)


def _inputs(dtype):
    g = torch.Generator(device="cuda").manual_seed(1)
    single = torch.randn(A, 1, L, 768, device="cuda", generator=g)
    cond = torch.randn(A, 1, L, 384, device="cuda", generator=g)
    pair = torch.randn(1, L, L, 128, device="cuda", generator=g)
    mask = torch.ones(1, L, dtype=torch.bool, device="cuda")
    mask[:, L - 37 :] = False
    return [t.to(dtype).requires_grad_() for t in (single, cond, pair)], mask


@pytest.fixture(autouse=True)
def served():
    dit = _dit(torch.bfloat16, ImplementationType.FOLDJET_ENGINE)
    (single, cond, pair), mask = _inputs(torch.bfloat16)
    why = dit.blocks[0].unsupported(single, cond, pair, mask)
    if why is not None:
        pytest.skip(f"engine cuda backend does not serve the block here: {why}")


def _train(dtype, implementation):
    dit = _dit(dtype, implementation)
    (single, cond, pair), mask = _inputs(dtype)
    out = dit(single, cond, pair, mask)
    w = torch.randn(out.shape, device="cuda", generator=torch.Generator(device="cuda").manual_seed(2))
    (out.float() * w).sum().backward()
    res = {"out": out.detach().float(), "single": single.grad.float(), "cond": cond.grad.float(), "pair": pair.grad.float()}
    res.update({n: p.grad.float() for n, p in dit.named_parameters()})
    return res


def _rel(x, ref):
    return float((x.double() - ref.double()).norm() / ref.double().norm().clamp_min(1e-30))


@pytest.fixture
def calls(monkeypatch):
    seen = []
    for mod, name in ((bias_only_dit_train, "block"), (bias_only_dit, "update")):
        orig = getattr(mod, name)
        monkeypatch.setattr(mod, name, (lambda o, n: lambda *a, **k: seen.append(n) or o(*a, **k))(orig, name))
    return seen


def test_training_takes_the_fused_path(calls):
    truth = _train(torch.float32, ImplementationType.PYTORCH)
    module = _train(torch.bfloat16, ImplementationType.PYTORCH)
    assert calls == []
    fused = _train(torch.bfloat16, ImplementationType.FOLDJET_ENGINE)
    assert calls == ["block", "block"]
    assert set(fused) == set(truth)
    for name, t in truth.items():
        ef, em = _rel(fused[name], t), _rel(module[name], t)
        assert ef < 1.5 * em + 3e-3, (name, ef, em)


def test_inference_takes_the_fused_path(calls):
    outs = {}
    for key, dtype, implementation in (
        ("truth", torch.float32, ImplementationType.PYTORCH),
        ("module", torch.bfloat16, ImplementationType.PYTORCH),
        ("fused", torch.bfloat16, ImplementationType.FOLDJET_ENGINE),
    ):
        dit = _dit(dtype, implementation)
        (single, cond, pair), mask = _inputs(dtype)
        with torch.no_grad():
            outs[key] = dit(single, cond, pair, mask).float()
    assert calls == ["update", "update"]
    ef, em = _rel(outs["fused"], outs["truth"]), _rel(outs["module"], outs["truth"])
    assert ef < 1.5 * em + 3e-3, (ef, em)

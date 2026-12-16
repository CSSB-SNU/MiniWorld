"""GPU check (one H100, ~2 min) for the v2.4.0 no-restype phase 2a: how TRAINING builds the token DiT's attention scores.

The scores are to_bias(ln_pair(pair)) per block; softmax over the keys turns a row of them into attention weights P. The bf16 problem of
the frozen 2a (stretched bonds at epoch 200) was the PREDICTION code rounding the scores to bf16 before the softmax (fixed by
MW_FP32_ATTENTION_MAP=1). Training is not exact either: the engine's fused training kernel multiplies a bf16-rounded LayerNorm output
by bf16-rounded folded weights (fp32 sums, fp32 output). model.diffusion.token_dit.exact_pair_bias=true makes training use exact
scores instead (miniworld.modules.bias_only_token_dit.exact_pair_bias_all: fp64 LayerNorm + GEMM, fp32 scores, fp32 softmax); the
blocks then run the module's PyTorch statements. This check, for the config the launcher passes:

1. config: bf16-mixed training of a bf16 bias-only token DiT; prints exact_pair_bias (hoist_pair_bias must be off: its bias is bf16);
2. route: which path one training call takes (autograd on, bf16 autocast, single / cond / pair bf16, num_augment samples, crop length):
   exact_pair_bias -> the PyTorch statements with fp32 scores; otherwise -> the fused training kernel;
3. scores as large as the frozen 2a's epoch-200 weights made them (pair LayerNorm gain 142, |score| ~1e6) with small differences
   between keys: the share of P's rows that differ from softmax(exact fp64 scores), for the path this config trains with, for the
   fused training kernel and for bf16-rounded scores;
4. exact path only: gradients of every parameter and input at moderate scores against an fp64 PyTorch reference of the same block
   (and the fused kernel's against the same reference, for scale);
5. speed and peak memory of the full token DiT's forward + backward (eager, no torch.compile), exact path vs the fused kernel.
PASS: exact_pair_bias on, route = PyTorch statements with fp32 scores, <= 0.5 % of rows changed at large scores, every gradient within
5 % of the fp64 reference. Without exact_pair_bias the fused kernel is tested and FAILS at large scores (its score inputs are bf16).

Run from the code checkout with its environment, on a GPU node:
    $MW_PY /home/bsoohyuncd/software/MiniWorld/sh_scripts/check_fp32_scores_train.py -- <hydra overrides of the run>
Exit status: 0 PASS, 3 FAIL, 2 no verdict (no H100, a config this check is not for, or a test case that cannot tell exact from
rounded scores); anything else (a traceback) is no verdict too.
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import torch

PASS, NO_VERDICT, FAIL = 0, 2, 3
GAIN, WEIGHT_STD, SPREAD = 142.0, 300.0, 0.02  # epoch-200 block-0 pair LayerNorm gain; to_bias scale and pair spread of the test case
CHANGED = 0.1  # a row counts as changed when some key's attention weight moves by more than this
MAX_ROWS, MAX_GRAD = 0.005, 0.05


def changed_rows(p: torch.Tensor, ref: torch.Tensor) -> float:
    """Fraction of the H x L softmax rows where some weight differs by more than CHANGED."""
    return float(((p - ref).abs().amax(-1) > CHANGED).double().mean())


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


def main() -> int:  # noqa: C901, PLR0915
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    repo = Path.cwd()
    sys.path.insert(0, str(repo / "scripts"))
    from hydra import compose, initialize_config_dir
    from run_miniworld_diffusion_train import Config  # also sets float32_matmul_precision("medium"), as in training

    with initialize_config_dir(str(repo / "configs/miniworld"), version_base=None):
        cfg = Config.model_validate(compose(config_name="phase2a_diffusion_medium_v240", overrides=args.overrides))
    dif, td = cfg.model.diffusion, cfg.model.diffusion.token_dit
    hoist, exact = bool(getattr(td, "hoist_pair_bias", False)), bool(getattr(td, "exact_pair_bias", False))
    print(
        f"[fp32-scores] config: precision {cfg.train.precision} | diffusion dtype {dif.dtype} | token DiT {dif.token_dit_kind} "
        f"{td.n_block} x {td.n_head} heads, {td.implementation} | exact_pair_bias {exact} | hoist_pair_bias {hoist} | "
        f"freeze_trunk {cfg.model.freeze_trunk} | samples {cfg.train.num_augment} | crop {cfg.data.crop.max_tokens}",
        flush=True,
    )
    if (cfg.train.precision, dif.dtype, dif.token_dit_kind) != ("bf16-mixed", "bf16", "bias_only"):
        print("[fp32-scores] NO VERDICT: this check is for bf16-mixed training of a bf16 bias-only token DiT", flush=True)
        return NO_VERDICT
    if hoist:
        print("[fp32-scores] FAIL: hoist_pair_bias is on; the hoisted bias is a bf16 tensor (rounded scores)", flush=True)
        return FAIL
    if not torch.cuda.is_available():
        print("[fp32-scores] NO VERDICT: no GPU", flush=True)
        return NO_VERDICT
    dev = torch.device("cuda", 0)
    from miniworld_engine.kernels.bias_only_dit.cuda import h100_enabled

    if not h100_enabled(dev):
        print(f"[fp32-scores] NO VERDICT: {torch.cuda.get_device_name(dev)} is not an H100 (the check covers the Hopper kernel)", flush=True)
        return NO_VERDICT

    import miniworld_engine.modules.bias_only_dit.module as engine_block
    from foldforge.layers.implementation import ImplementationType
    from miniworld_engine.kernels.integrations import bias_only_dit_train as T

    from miniworld.modules.bias_only_token_dit import BiasOnlyTokenDiT

    A, L, H = cfg.train.num_augment, cfg.data.crop.max_tokens, td.n_head
    bf = torch.bfloat16

    def build(n_block: int, exact_on: bool, implementation=td.implementation) -> BiasOnlyTokenDiT:
        """The token DiT as DiffusionModule builds it; bf16-mixed keeps fp32 master parameters (apply_precision: model.float())."""
        return BiasOnlyTokenDiT(BiasOnlyTokenDiT.Config(d_single=td.d_single, d_cond=td.d_cond, d_pair=td.d_pair, n_head=H,
                                                        n_block=n_block, implementation=implementation,
                                                        exact_pair_bias=exact_on)).to(dev).float()

    def leaves(gen, spread: float | None):
        single = torch.randn(A, 1, L, td.d_single, generator=gen).to(dev, bf).requires_grad_()
        cond = torch.randn(A, 1, L, td.d_cond, generator=gen).to(dev, bf).requires_grad_()
        if spread is None:
            pair = torch.randn(1, L, L, td.d_pair, generator=gen)
        else:  # rows of the pair close to one another: large scores with small differences between keys
            pair = torch.randn(td.d_pair, generator=gen) + spread * torch.randn(1, L, L, td.d_pair, generator=gen)
        return single, cond, pair.to(dev, bf).requires_grad_(), torch.ones(1, L, dtype=torch.bool, device=dev)

    # 2 + 3. one block, epoch-200-sized scores
    gen = torch.Generator().manual_seed(0)
    dit = build(1, exact)
    blk, at = dit.blocks[0], dit.blocks[0].attention
    with torch.no_grad():
        at.ln_pair.weight.fill_(GAIN)
        at.to_bias.weight.copy_(torch.randn(at.to_bias.weight.shape, generator=gen) * WEIGHT_STD)
        at.to_out.weight.copy_(torch.randn(at.to_out.weight.shape, generator=gen) * 0.02)  # zero-initialised: let the output read P
    single, cond, pair, mask = leaves(gen, SPREAD)

    calls: dict[str, int] = {}
    seen: dict[str, object] = {}

    def counted(name, fn):
        def wrapper(*a, **k):
            calls[name] = calls.get(name, 0) + 1
            return fn(*a, **k)

        return wrapper

    def capture_pattern(*a, **k):
        p = type(at).attention_pattern(at, *a, **k)
        seen["P"], seen["scores dtype"] = p.detach().double(), (k.get("bias") if k.get("bias") is not None else a[0]).dtype
        return p

    saved = {(T, "block"): T.block, (T, "block_psb"): T.block_psb,
             (engine_block._fused, "update"): engine_block._fused.update,  # noqa: SLF001
             (engine_block._fused, "update_psb"): engine_block._fused.update_psb}  # noqa: SLF001
    names = {"block": "fused training kernel", "block_psb": "fused training kernel, per-sample bias",
             "update": "PREDICTION kernel", "update_psb": "PREDICTION kernel, per-sample bias"}
    for (mod, attr), fn in saved.items():
        setattr(mod, attr, counted(names[attr], fn))
    hook = at.register_forward_pre_hook(lambda *_: calls.__setitem__("PyTorch statements", calls.get("PyTorch statements", 0) + 1))
    at.attention_pattern = capture_pattern
    try:
        with torch.autocast("cuda", dtype=bf):
            out = dit(single, cond, pair, mask)
        out.float().square().mean().backward()
        torch.cuda.synchronize()
    finally:
        hook.remove()
        del at.attention_pattern
        for (mod, attr), fn in saved.items():
            setattr(mod, attr, fn)
    backward_ok = all(t.grad is not None for t in (single, cond, pair)) and all(p.grad is not None for p in dit.parameters())

    params = [blk.get_parameter(n) for n in T.NAMES]

    def kernel_p() -> torch.Tensor:
        """P as the fused training kernel writes it (bf16 [H, L, L]) for these weights and inputs."""
        with torch.no_grad():
            outs = T._fwd(single.detach(), cond.detach(), pair.detach(), mask, params)  # noqa: SLF001  [out, *saved]; P = first [H, L, L]
        return next(t for t in outs[1:] if tuple(t.shape) == (H, L, L)).double()

    x = pair.detach()[0].double()
    ln = (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, unbiased=False, keepdim=True) + at.ln_pair.eps)
    scores = torch.einsum("ijc,hc->hij", ln * at.ln_pair.weight.detach().double(), at.to_bias.weight.detach().double())  # [H, Lq, Lk]
    p_exact = torch.softmax(scores, -1)
    p_round = torch.softmax(scores.to(bf).double(), -1)
    p_kernel = kernel_p()
    if exact:
        route_ok = calls == {"PyTorch statements": 1} and seen.get("scores dtype") == torch.float32 and backward_ok
        p_train = seen.get("P")
    else:
        route_ok = calls == {"fused training kernel": 1} and bool(T._fp32_logits(dev)) and backward_ok  # noqa: SLF001
        p_train = p_kernel
    print(f"[fp32-scores] training call ran: {calls or 'nothing counted'}; scores reached the softmax as "
          f"{seen.get('scores dtype', 'fp32 sums of bf16 products (fused kernel)')}; backward {'ran' if backward_ok else 'MISSING grads'}",
          flush=True)
    print(f"[fp32-scores] large scores (|score| up to {float(scores.abs().max()):.2e}; the frozen 2a reached 2.6e6 at epoch 200), "
          f"{H} x {L} softmax rows, a row changes when a weight moves by > {CHANGED}:", flush=True)
    rows_train = changed_rows(p_train, p_exact) if p_train is not None else 1.0
    rows_kernel, rows_round = changed_rows(p_kernel, p_exact), changed_rows(p_round, p_exact)
    print(f"[fp32-scores]   THIS RUN's training path ({'exact scores' if exact else 'fused kernel'}) vs exact: {100 * rows_train:5.1f} % of rows changed",
          flush=True)
    print(f"[fp32-scores]   fused training kernel (bf16 score inputs)  vs exact: {100 * rows_kernel:5.1f} % of rows changed", flush=True)
    print(f"[fp32-scores]   bf16-rounded scores (old prediction bug)    vs exact: {100 * rows_round:5.1f} % of rows changed", flush=True)
    sensitive = rows_round >= 0.05

    # 4. gradients at moderate scores vs an fp64 PyTorch reference of the same block
    grads_ok = True
    if exact:
        gen = torch.Generator().manual_seed(1)
        test = build(1, True)
        with torch.no_grad():
            t_at = test.blocks[0].attention
            t_at.to_bias.weight.copy_(torch.randn(t_at.to_bias.weight.shape, generator=gen))  # scores ~ +-11: an unsaturated softmax
            t_at.to_out.weight.copy_(torch.randn(t_at.to_out.weight.shape, generator=gen) * 0.02)
        fused = build(1, False)
        fused.load_state_dict(test.state_dict())
        ref = BiasOnlyTokenDiT(BiasOnlyTokenDiT.Config(d_single=td.d_single, d_cond=td.d_cond, d_pair=td.d_pair, n_head=H, n_block=1,
                                                       implementation=ImplementationType.PYTORCH, exact_pair_bias=True)).to(dev)
        ref.load_state_dict(test.state_dict())
        ref.double()
        s0, c0, p0, m0 = leaves(gen, None)
        weight = torch.randn(A, 1, L, td.d_single, generator=gen).to(dev)

        def run(model, dtype, amp):
            ins = [t.detach().to(dtype).requires_grad_() for t in (s0, c0, p0)]
            with torch.autocast("cuda", dtype=bf, enabled=amp):
                y = model(*ins, m0)
            w_loss = weight.double() if dtype is torch.float64 else weight  # loss = sum(y * w): fp64 for the reference, fp32 otherwise
            (y.to(w_loss.dtype) * w_loss).sum().backward()
            g = {n: p.grad for n, p in model.named_parameters()}
            g.update({"input single": ins[0].grad, "input cond": ins[1].grad, "input pair": ins[2].grad})
            return g

        g_ref = run(ref, torch.float64, False)
        g_exact, g_fused = run(test, bf, True), run(fused, bf, True)
        err_exact = {n: rel(g_exact[n], g_ref[n]) for n in g_ref}
        err_fused = {n: rel(g_fused[n], g_ref[n]) for n in g_ref}
        worst = max(err_exact, key=err_exact.get)
        short = lambda n: n.replace("blocks.0.", "")  # noqa: E731
        print(f"[fp32-scores] gradients vs an fp64 reference block (moderate scores; relative error of each of {len(g_ref)} tensors):",
              flush=True)
        for n in ("blocks.0.attention.ln_pair.weight", "blocks.0.attention.to_bias.weight", "input pair", "input single", worst):
            print(f"[fp32-scores]   {short(n):42s} exact path {err_exact[n]:.2e} | fused kernel {err_fused[n]:.2e}", flush=True)
        print(f"[fp32-scores]   largest error: exact path {err_exact[worst]:.2e} ({short(worst)}), fused kernel "
              f"{max(err_fused.values()):.2e}", flush=True)
        grads_ok = err_exact[worst] <= MAX_GRAD
        del test, fused, ref, g_ref, g_exact, g_fused

    # 5. speed and memory of the full token DiT (forward + backward, eager)
    gen = torch.Generator().manual_seed(2)
    s0, c0, p0, m0 = leaves(gen, None)
    timing, state = {}, None
    for label, exact_on in (("fused kernel", False), ("exact scores", True)):
        model = build(td.n_block, exact_on)
        if state is None:
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            model.load_state_dict(state)  # the same weights for both
        ins = [t.detach().requires_grad_() for t in (s0, c0, p0)]
        times = []
        torch.cuda.reset_peak_memory_stats(dev)
        base = torch.cuda.memory_allocated(dev)
        for it in range(6):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=bf):
                y = model(*ins, m0)
            y.float().square().mean().backward()
            torch.cuda.synchronize()
            if it >= 2:
                times.append(time.perf_counter() - t0)
            for t in ins:
                t.grad = None
            model.zero_grad(set_to_none=True)
        timing[label] = (1000 * sorted(times)[len(times) // 2], (torch.cuda.max_memory_allocated(dev) - base) / 2**30)
        del model, ins, y
        torch.cuda.empty_cache()
    print(f"[fp32-scores] full token DiT ({td.n_block} blocks, {A} samples, L {L}), forward + backward, eager: "
          + " | ".join(f"{k} {ms:.0f} ms, peak +{gib:.1f} GiB" for k, (ms, gib) in timing.items()), flush=True)

    if not sensitive:
        print("[fp32-scores] NO VERDICT: rounding the scores barely changed this test case, so it cannot tell exact from rounded", flush=True)
        return NO_VERDICT
    if not exact:
        print(f"[fp32-scores] FAIL: training uses the fused kernel's bf16 score inputs ({100 * rows_train:.1f} % of rows changed at "
              "large scores); set model.diffusion.token_dit.exact_pair_bias=true for exact scores", flush=True)
        return FAIL
    ok = route_ok and rows_train <= MAX_ROWS and grads_ok
    print(
        "[fp32-scores] PASS: training uses exact fp32 attention scores (the PyTorch statements; attention follows the exact scores; "
        "gradients match the fp64 reference)"
        if ok
        else f"[fp32-scores] FAIL: route ok {route_ok}, rows changed {100 * rows_train:.2f} % (max {100 * MAX_ROWS} %), gradients ok {grads_ok}",
        flush=True,
    )
    return PASS if ok else FAIL


if __name__ == "__main__":
    sys.exit(main())

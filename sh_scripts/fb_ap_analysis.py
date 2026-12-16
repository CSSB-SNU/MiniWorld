"""Analysis of sh_scripts/fb_distogram_ap.py output (one npz per FoldBench target): AUROC / AP per class and checkpoint, per interface,
against near-miss negatives only, the paired difference between two checkpoints, and calibration. CPU only; run it in a Slurm job.

  python fb_ap_analysis.py --out runs/v2.4.0_norestype/eval/foldbench_distogram_ap [--a ep600 --b ep800]

Definitions (per class, pairs pooled over all scored interfaces unless "per interface"):
  * contact = representative-atom distance < 8 A; score = predicted P(d < 8 A);
  * AP = average precision; AUROC = probability that a random contact pair scores higher than a random non-contact pair;
  * near-miss AUROC = AUROC with the negatives restricted to 8 A <= d < 16 A (pairs near the interface, the hard ones);
  * per interface = the metric inside each interface (protein monomer: each chain; needs >= 1 contact and >= 1 non-contact), then
    median / mean over interfaces;
  * paired difference b - a per interface; 95% CI by bootstrap over targets (2000 resamples); sign test on improved vs worsened;
  * calibration: pairs binned by predicted probability (10 bins), ECE = pair-weighted mean |mean predicted - observed contact rate|.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument(
    "--classes",
    default="protein_monomer,protein_protein,antibody_antigen,protein_ligand,protein_dna,protein_rna",
)
ap.add_argument("--a", default="ep600")
ap.add_argument("--b", default="ep800")
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
classes = args.classes.split(",")


def ap_auroc(p: np.ndarray, y: np.ndarray) -> tuple[float, float, float] | None:
    """(AP, AUROC, best F1); None when only one class is present."""
    n_pos, n = int(y.sum()), len(y)
    if n_pos == 0 or n_pos == n:
        return None
    order = np.argsort(-p, kind="stable")
    ys = y[order]
    tp = np.cumsum(ys)
    prec, rec = tp / np.arange(1, n + 1), tp / n_pos
    ranks = np.empty(n)
    ranks[np.argsort(p, kind="stable")] = np.arange(1, n + 1)
    auroc = (ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (n - n_pos))
    return (
        float((prec * ys).sum() / n_pos),
        float(auroc),
        float((2 * prec * rec / np.maximum(prec + rec, 1e-12)).max()),
    )


def sign_test_p(k_up: int, k_down: int) -> float:
    """Two-sided binomial sign test."""
    n = k_up + k_down
    if n == 0:
        return 1.0
    k = min(k_up, k_down)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


# load
data = {
    c: {"y": [], "d": [], "target": [], "iface": [], "p": defaultdict(list)}
    for c in classes
}
n_skipped, layout = 0, defaultdict(int)
for f in sorted(args.out.glob("*.npz")):
    z = np.load(f, allow_pickle=True)
    if "skipped" in z.files:
        n_skipped += 1
        continue
    for row in json.loads(str(z["info"])):
        if row[0] in classes and not isinstance(row[3], int):
            layout[row[0]] += 1
    for c in classes:
        if f"{c}|y" not in z.files:
            continue
        D = data[c]
        D["y"].append(z[f"{c}|y"])
        D["d"].append(z[f"{c}|d"])
        D["target"].append(np.full(len(z[f"{c}|y"]), f.stem, dtype=object))
        D["iface"].append(
            np.char.add(f"{f.stem}#", z[f"{c}|n"].astype(str)).astype(object)
        )
        for k in z.files:
            if k.startswith(f"{c}|") and k.endswith("|p"):
                D["p"][k.split("|")[1]].append(z[k])
print(
    f"targets skipped (input build / OOM): {n_skipped}; interfaces not scored (layout / unresolved): {dict(layout)}"
)

summary = {}
rng = np.random.default_rng(0)
for c in classes:
    D = data[c]
    if not D["y"]:
        print(f"\n== {c}: nothing scored")
        continue
    y, d = np.concatenate(D["y"]), np.concatenate(D["d"])
    target, iface = np.concatenate(D["target"]), np.concatenate(D["iface"])
    P = {m: np.concatenate(v) for m, v in D["p"].items()}
    names = sorted(P, key=lambda s: int("".join(ch for ch in s if ch.isdigit()) or 0))
    u_if, inv = np.unique(iface, return_inverse=True)
    slices = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    if_target = np.array([s.split("#")[0] for s in u_if])
    hard = (y) | ((d >= 8) & (d < 16))
    if_rate = np.array([y[s].mean() for s in slices])  # contact rate of each interface
    if_both = np.array(
        [0 < y[s].sum() < len(s) for s in slices]
    )  # the interfaces the per-interface metrics use
    summary.setdefault(c, {})["counts"] = dict(
        targets=int(len(np.unique(target))),
        interfaces=int(len(u_if)),
        pairs=int(len(y)),
        contacts=int(y.sum()),
        base_rate=float(y.mean()),
        per_interface_base_rate_mean=float(
            if_rate[if_both].mean()
        ),  # ~ the per-interface mean AP of a random predictor
    )
    print(
        f"\n== {c}: {len(np.unique(target))} targets, {len(u_if)} interfaces, {len(y):,} pairs, {int(y.sum()):,} contacts"
        f" (base rate {y.mean():.4f} = the AP of a random predictor; AUROC of a random predictor 0.5)"
    )
    print(
        "  model | pooled AP | AUROC  | near-miss AUROC | best F1 | per-interface AP median/mean | per-interface AUROC median/mean | ECE"
    )
    per_if = {}
    for m in names:
        p = P[m]
        pa, pr, f1 = ap_auroc(p, y)
        _, hard_auroc, _ = ap_auroc(p[hard], y[hard])
        vals = [ap_auroc(p[s], y[s]) for s in slices]
        ok = np.array([v is not None for v in vals])
        pi_ap = np.array([v[0] if v else np.nan for v in vals])
        pi_auc = np.array([v[1] if v else np.nan for v in vals])
        per_if[m] = (pi_ap, pi_auc, ok)
        bins = np.minimum((p * 10).astype(int), 9)
        ece = sum(
            abs(p[bins == k].mean() - y[bins == k].mean()) * (bins == k).sum()
            for k in range(10)
            if (bins == k).any()
        ) / len(p)
        summary.setdefault(c, {})[m] = dict(
            pooled_ap=pa,
            auroc=pr,
            near_miss_auroc=hard_auroc,
            best_f1=f1,
            per_interface_ap_median=float(np.nanmedian(pi_ap)),
            per_interface_ap_mean=float(np.nanmean(pi_ap)),
            per_interface_auroc_median=float(np.nanmedian(pi_auc)),
            per_interface_auroc_mean=float(np.nanmean(pi_auc)),
            n_interfaces_with_both=int(ok.sum()),
            ece=float(ece),
            base_rate=float(y.mean()),
        )
        print(
            f"  {m:>5} |  {pa:.4f}   | {pr:.4f} |     {hard_auroc:.4f}      | {f1:.4f}  |"
            f"      {np.nanmedian(pi_ap):.4f} / {np.nanmean(pi_ap):.4f}       |"
            f"         {np.nanmedian(pi_auc):.4f} / {np.nanmean(pi_auc):.4f}         | {ece:.4f}"
        )
    # calibration table of the last checkpoint
    m = names[-1]
    p = P[m]
    bins = np.minimum((p * 10).astype(int), 9)
    cal = [
        (k / 10, (bins == k).sum(), p[bins == k].mean(), y[bins == k].mean())
        for k in range(10)
        if (bins == k).any()
    ]
    print(
        f"  calibration ({m}): "
        + "  ".join(
            f"[{lo:.1f}+] n={n:,} pred {pm:.2f} obs {om:.2f}" for lo, n, pm, om in cal
        )
    )
    # paired comparison
    if args.a in per_if and args.b in per_if:
        (ap_a, auc_a, ok_a), (ap_b, auc_b, _) = per_if[args.a], per_if[args.b]
        uniq_t = np.unique(if_target[ok_a])
        idx_by_t = {t: np.nonzero((if_target == t) & ok_a)[0] for t in uniq_t}
        out = {}
        for label, va, vb in (("AP", ap_a, ap_b), ("AUROC", auc_a, auc_b)):
            diff = (vb - va)[ok_a]
            boots = []
            for _ in range(args.boot):
                pick = rng.choice(uniq_t, len(uniq_t), replace=True)
                sel = np.concatenate([idx_by_t[t] for t in pick])
                boots.append(np.mean(vb[sel] - va[sel]))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            up, down = int((diff > 1e-6).sum()), int((diff < -1e-6).sum())
            out[label] = dict(
                mean=float(diff.mean()),
                ci95=[float(lo), float(hi)],
                median=float(np.median(diff)),
                improved=up,
                worsened=down,
                sign_p=sign_test_p(up, down),
            )
            print(
                f"  {args.b} - {args.a}, per-interface {label}: mean {diff.mean():+.4f} (95% CI {lo:+.4f} .. {hi:+.4f}), median {np.median(diff):+.4f},"
                f" improved {up} / worsened {down} of {len(diff)} (sign test p = {sign_test_p(up, down):.3g})"
            )
        summary[c]["paired"] = out
(args.out / "analysis.json").write_text(json.dumps(summary, indent=1))
print(f"\nwritten {args.out / 'analysis.json'}")

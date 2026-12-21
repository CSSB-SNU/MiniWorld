"""Antibody-antigen comparison of the 100-SEED pool against the baseline, with the pool reduced to the baseline's budget by
drawing 5 seeds (25 predictions) at random, many times, and averaging (asked 2026-12-17: "i'd like to pick random seed 5 from
eval_phase2a_100epoch_moreabag 100 times and average it compared to baseline results").

Why: "best of 25" rises with the number of predictions, so the 500-prediction pool cannot be compared with the baseline's 25
directly. One draw of 5 seeds is exactly the baseline's budget; the average over many draws is what a 25-prediction run of this
checkpoint scores on average, and the spread over the draws says how much of the gap to the baseline could be seed luck.

Per draw (--seeds-per-draw of the pool's seeds, without replacement, all 5 samples of each) it computes, interface by
interface: the share of the 25 with DockQ >= 0.23 (average of 25), whether any of the 25 reaches 0.23 (best of 25) and the mean
lDDT; and, over interfaces, the four category metrics by upstream's own rule (fb_score_extras: DockQ success %, iRMSD, LRMSD,
lDDT, each as the mean over the 25 and the best of the 25). Those per-interface values are then AVERAGED over the draws, so
"best of 25" becomes the probability that a 25-prediction run solves that interface. The averaged table is handed to the same
figure code as the earlier antibody-antigen figures (fb_paired_compare_plot), so every figure keeps its meaning and look:

  <prefix>_headline.png / _paired.png / _lddt_per_interface.png / _all_metrics.png   as fb_paired_compare_plot.py, with the
                                   pool's numbers averaged over the draws
  <prefix>_geometry.png            only with --geometry (it reads one OpenStructure json per prediction: ~56k for the pool)
  <prefix>_seed_draws.png          NEW: what the draws themselves do -- the spread of the draw results with the baseline and
                                   the pool's own first 5 seeds marked, which is the answer to "is the gap seed bias?"
  <prefix>_plot_data.csv, <prefix>_lddt_per_interface.csv, <prefix>_seed_draws.csv

Plain (stereochemistry-free) lDDT of both runs is drawn in the draws figure as well when --plain-pool / --plain-ref are given
(sh_scripts/fb_plain_lddt.py output), because OpenStructure lDDT is depressed by the bf16 bond damage in both runs.

    $MW_PY sh_scripts/fb_seed_draw_abag.py --pool <run_dir> <label> <colour> --ref <run_dir> <label> <colour> \
        --out <figure dir> --sizes <target_sizes.csv> [--draws 100] [--seeds-per-draw 5] [--geometry]
<run_dir> is <eval dir>/foldbench_eval/<name> (the directory that holds raw/). PNG only.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fb_paired_compare as pc  # noqa: E402
import fb_paired_compare_plot as cp  # noqa: E402
import fb_score_extras as fx  # noqa: E402
import fb_score_plot as fp  # noqa: E402  (sets the Agg backend)
import matplotlib.pyplot as plt  # noqa: E402

METRICS = [  # (name, column, how the per-interface best is taken, scale) -- upstream's rule, as fb_score_extras.category
    ("DockQ success %", "_ok", "max", 100.0),
    ("iRMSD", "irmsd", "min", 1.0),
    ("LRMSD", "lrmsd", "min", 1.0),
    ("lDDT", "lddt", "max", 1.0),
]


def draw_stats(df: pd.DataFrame) -> tuple[pd.DataFrame, dict, float]:
    """One draw: the per-interface table (as fb_paired_compare.per_interface) and the four category metrics."""
    per = pc.per_interface(df)
    vals = {}
    for name, col, best, scale in METRICS:
        v = df["ok"] if col == "_ok" else df[col]
        mean, bst, _ = fx.both(df, pc.KEYS, v, best, scale)
        vals[name] = (mean, bst)
    return per, vals, cp.one_sample(df)[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", nargs=3, required=True, metavar=("RUN_DIR", "LABEL", "COLOUR"))
    ap.add_argument("--ref", nargs=3, required=True, metavar=("RUN_DIR", "LABEL", "COLOUR"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sizes", type=Path, required=True)
    ap.add_argument("--cls", default="interface_antibody_antigen")
    ap.add_argument("--what", default="Antibody–antigen")
    ap.add_argument("--prefix", default="abag")
    ap.add_argument("--short", default="pool")
    ap.add_argument("--desc", default=None)
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--seeds-per-draw", type=int, default=5)
    ap.add_argument("--rng-seed", type=int, default=0)
    ap.add_argument("--geometry", action="store_true", help="also the local-geometry figure (reads one json per prediction)")
    ap.add_argument("--plain-pool", type=Path, help="plain_lddt.csv of the pool run")
    ap.add_argument("--plain-ref", type=Path, help="plain_lddt.csv of the reference run")
    ap.add_argument("--note", default="")
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})

    pool_dir, pool_label, pool_color = a.pool
    ref_dir, ref_label, ref_color = a.ref
    pool_raw = pc.read_raw(Path(pool_dir), a.cls)
    ref_raw = pc.read_raw(Path(ref_dir), a.cls)
    seeds = np.sort(pool_raw["seed"].unique())
    n_ref_seeds = ref_raw["seed"].nunique()
    print(f"pool {len(pool_raw):,} rows, {len(seeds)} seeds; reference {len(ref_raw):,} rows, {n_ref_seeds} seeds")

    # ---- the draws
    rng = np.random.default_rng(a.rng_seed)
    by_seed = {s: g for s, g in pool_raw.groupby("seed")}
    pers, metric_rows, ones, picks = [], [], [], []
    for d in range(a.draws):
        pick = rng.choice(seeds, size=a.seeds_per_draw, replace=False)
        sub = pd.concat([by_seed[s] for s in pick], ignore_index=True)
        per, vals, one = draw_stats(sub)
        pers.append(per)
        metric_rows.append({"draw": d, "seeds": " ".join(map(str, sorted(pick))), "one_prediction": one,
                            **{f"{m} ({k})": v[i] for m, _, _, _ in METRICS
                               for i, k in enumerate(("average of 25", "best of 25"))
                               for v in [vals[m]]}})
        ones.append(one)
        picks.append(sorted(pick))
    draws = pd.DataFrame(metric_rows)
    # average the per-interface tables over the draws (interfaces are the same in every draw)
    per_pool = sum(p.reindex(pers[0].index) for p in pers) / len(pers)
    per_ref = pc.per_interface(ref_raw)

    # ---- the runs, in the shape fb_paired_compare_plot expects
    def mk(key, d, label, color, raw, per, one):
        p = per["mean_succ"].dropna()
        return {"key": key, "dir": Path(d), "label": label, "color": color, "raw": raw, "per": per, "one": (one, len(p)),
                "sd1": 100 * float(np.sqrt((p * (1 - p)).sum())) / len(p)}

    runs = [mk("pool", pool_dir, pool_label, pool_color, pool_raw, per_pool, float(np.mean(ones))),
            mk("ref", ref_dir, ref_label, ref_color, ref_raw, per_ref, cp.one_sample(ref_raw)[0])]
    runs[0]["short"], runs[0]["desc"] = a.short, a.desc or pool_label
    A = runs[0]
    A["n_int"], A["n_tgt"] = len(A["per"]), A["raw"]["pdb_id"].nunique()
    n25 = a.seeds_per_draw * pool_raw["sample"].nunique()
    note = (f"{pool_label}: every number is the average over {a.draws} random draws of {a.seeds_per_draw} of its "
            f"{len(seeds)} seeds ({n25} predictions per draw, the same budget as {ref_label}); \"best of 25\" per interface "
            f"is therefore the share of the draws in which some prediction reaches DockQ 0.23. " + a.note)
    for r in runs:
        print(f"  {r['key']:5s} one prediction {r['one'][0]:6.2f}%   average of 25 {100 * r['per']['mean_succ'].mean():6.2f}%"
              f"   best of 25 {100 * r['per']['best_succ'].mean():6.2f}%   lDDT {r['per']['lddt'].mean():.3f}")

    sizes = pd.read_csv(a.sizes).set_index("target")["tokens"]
    rows: list[list] = []
    cp.fig_headline(runs, A, a.what, note, a.out, a.prefix, rows)
    cp.fig_paired(runs, A, a.what, set(), "", note, a.out, a.prefix, rows, a.n_boot)
    cp.fig_lddt(runs, A, a.what, {"ref"}, sizes, note, a.out, a.prefix, rows)

    # ---- every metric: the published methods from the run's own scoring, our two bars from the draws
    paper = fp.fc.load_paper()
    vals = {r["key"]: cp.load_class(r["dir"] / "raw", a.cls, paper) for r in runs}
    n_int = int(per_pool["mean_succ"].notna().sum())
    for name, _, _, _ in METRICS:
        mean = float(draws[f"{name} (average of 25)"].mean())
        best = float(draws[f"{name} (best of 25)"].mean())
        vals["pool"][name]["ours_mean25"] = (mean, n_int)
        vals["pool"][name]["ours_best"] = (best, n_int)
    cp.fig_all_metrics(runs, vals, a.what, note, a.out, a.prefix, rows)

    if a.geometry:
        geo = cp.geometry_table(runs, set(A["raw"]["pdb_id"]), a.out / f"{a.prefix}_geometry_per_prediction.csv")
        cp.fig_geometry(runs, geo, a.what, "Bad bond = a bond much longer or shorter than chemistry allows; clash = two "
                        "atoms that are not bonded but sit too close. Every prediction of each run is counted, so the pool "
                        f"contributes all {len(seeds)} seeds. " + note, a.out, a.prefix, rows)

    # ---- what the draws themselves do
    fig_draws(a, draws, runs, ref_raw, note)

    with (a.out / f"{a.prefix}_plot_data.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["figure", "panel", "run", "value", "low_95", "high_95", "n", "note"])
        w.writerows(rows)
    per = pd.concat({r["key"]: r["per"] for r in runs}, axis=1)
    per.columns = [f"{c}_{k}" for k, c in per.columns]
    per.insert(0, "tokens", per.index.get_level_values("pdb_id").map(sizes))
    per.to_csv(a.out / f"{a.prefix}_lddt_per_interface.csv")
    draws.to_csv(a.out / f"{a.prefix}_seed_draws.csv", index=False, float_format="%.5f")
    for f in (f"{a.prefix}_plot_data.csv", f"{a.prefix}_lddt_per_interface.csv", f"{a.prefix}_seed_draws.csv"):
        print(f"  {a.out / f}")


def fig_draws(a, draws: pd.DataFrame, runs, ref_raw, note: str) -> None:
    """The draws themselves: one dot per draw, the baseline as a line. Four panels: DockQ success best of 25 and average of
    25, OST lDDT, and plain lDDT when given."""
    pool, ref = runs
    per_ref = ref["per"]
    panels = [
        ("DockQ success, best of 25 (%)", draws["DockQ success % (best of 25)"].to_numpy(),
         100 * float(per_ref["best_succ"].mean()), "{:.1f}"),
        ("DockQ success, average of 25 (%)", draws["DockQ success % (average of 25)"].to_numpy(),
         100 * float(per_ref["mean_succ"].mean()), "{:.1f}"),
        ("lDDT (OpenStructure), average of 25", draws["lDDT (average of 25)"].to_numpy(),
         float(per_ref["lddt"].mean()), "{:.3f}"),
    ]
    if a.plain_pool and a.plain_ref:
        pl = plain_draws(a, draws)
        if pl is not None:
            panels.append(("Plain lDDT (no stereo check), average of 25", pl[0], pl[1], "{:.3f}"))
    fig = plt.figure(figsize=(cp.FIG_W, 6.4), facecolor=fp.SURFACE)
    gs = fig.add_gridspec(1, len(panels), left=0.055, right=0.985, top=0.70, bottom=0.17, wspace=0.26)
    rng = np.random.default_rng(1)
    for k, (title, v, ref_val, fmt) in enumerate(panels):
        ax = fig.add_subplot(gs[0, k])
        cp.chrome(ax, "y")
        lo, hi = float(np.min(v)), float(np.max(v))
        span = max(hi - lo, 1e-9)
        y0, y1 = min(lo, ref_val) - 0.25 * span, max(hi, ref_val) + 0.25 * span
        ax.set_ylim(y0, y1)
        ax.set_xlim(-0.5, 0.5)
        ax.set_xticks([])
        ax.scatter(rng.uniform(-0.22, 0.22, len(v)), v, s=26, facecolors=pool["color"], edgecolors=fp.SURFACE,
                   linewidths=0.8, alpha=0.75, zorder=3)
        m = float(np.mean(v))
        p2, p97 = np.percentile(v, [2.5, 97.5])
        ax.plot([-0.33, 0.33], [m, m], color=pool["color"], lw=2.6, solid_capstyle="round", zorder=5)
        ax.plot([-0.3, 0.3], [ref_val, ref_val], color=ref["color"], lw=2.2, ls=(0, (4, 3)), zorder=5)
        ax.text(0.36, m, f"{fmt.format(m)}  mean of the draws", va="center", ha="left", fontsize=8, color=fp.INK,
                fontweight="bold")
        ax.text(0.36, ref_val, f"{fmt.format(ref_val)}  {ref['label']}", va="center", ha="left", fontsize=8,
                color=ref["color"], fontweight="bold")
        inside = p2 <= ref_val <= p97
        cp.panel_title(ax, title, f"{a.draws} draws of {a.seeds_per_draw} seeds · middle 95 % of the draws "
                       f"{fmt.format(p2)}–{fmt.format(p97)} · {ref['label']} "
                       + ("inside that range" if inside else "OUTSIDE that range"))
    fp.header(fig, 0.012, f"{a.what}: {pool['label']} cut down to {ref['label']}'s budget, {a.draws} times",
              f"Each dot is one draw of {a.seeds_per_draw} seeds ({a.seeds_per_draw * 5} predictions, the baseline's "
              "budget). Solid line: the average over the draws. Dashed line: the baseline.\nIf the baseline sits outside "
              "the spread of the dots, the difference is not seed luck.")
    cp.legend(fig, runs, 0.80)
    cp.foot(fig, note)
    fp.save(fig, a.out, f"{a.prefix}_seed_draws")


def plain_draws(a, draws: pd.DataFrame):
    """Plain lDDT (sh_scripts/fb_plain_lddt.py): per draw, the mean over targets of the draw's 25 predictions; and the
    reference's mean over the same targets."""
    pool = pd.read_csv(a.plain_pool)
    ref = pd.read_csv(a.plain_ref)
    pool, ref = pool[pool["lddt"].notna()], ref[ref["lddt"].notna()]
    targets = sorted(set(pool["pdb_id"]) & set(ref["pdb_id"]))
    if not targets:
        print("  plain lDDT: no targets in common, panel skipped")
        return None
    pool = pool[pool["pdb_id"].isin(targets)]
    ref = ref[ref["pdb_id"].isin(targets)]
    by_seed = {s: g for s, g in pool.groupby("seed")}
    vals = []
    for seeds in draws["seeds"]:
        sub = pd.concat([by_seed[int(s)] for s in seeds.split() if int(s) in by_seed], ignore_index=True)
        vals.append(float(sub.groupby("pdb_id")["lddt"].mean().mean()))
    print(f"  plain lDDT on {len(targets)} targets in common")
    return np.asarray(vals), float(ref.groupby("pdb_id")["lddt"].mean().mean())


if __name__ == "__main__":
    main()

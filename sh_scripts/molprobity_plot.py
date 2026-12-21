"""MolProbity plots of phase-2a FoldBench predictions (submit/molprobity_run.sh -> <run>/molprobity/molprobity.csv), per FoldBench
class, next to the true structures (FoldBench ground truth) and the other runs given. One figure, six panels in 3 rows x 2
columns (clashscore, MolProbity score; Ramachandran favoured, Ramachandran outliers; rotamer outliers, C-beta deviation
outliers), in the style the user asked for on 2026-11-20: bar = mean over targets, dot = one target's mean over its 25 predictions, dashed line = the true
structures' mean for the class, the bar's value at its foot, legend below.

  molprobity.png           the figure
  molprobity_summary.csv   every bar (mean over targets; targets used and dropped) and, per class, the median, quartiles and
                           mean over every prediction -- the table view

A target counts in a class's bars only if every run plotted has a value for it (no clashscore in any of a run's predictions ->
the target leaves the clashscore and MolProbity-score bars of all runs), so the bars of a class compare the same targets.
Monomer DNA / RNA only have a clashscore (the other metrics are protein-only).
Runs are given by key so each keeps its colour whatever else is plotted: ep100 (blue), ep200 (orange), ep200fp32 (aqua);
base100 = psk's baseline at epoch 100, orange as in the restype-ablation-vs-baseline figures, so never together with ep200;
--label KEY=TEXT renames a run in the legend (e.g. "ep100=Restype ablation, epoch 100"). Colours: categorical slots 1-3 of the
dataviz reference palette (validated). PNG only.

Usage: molprobity_plot.py --run ep200 <csv> [--run ep100 <csv> ...] [--gt <csv>] --out <dir> [--title TEXT]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
GT_DASH = (0, (4, 3))
RUNS = {  # key -> (legend label, colour); also the bar order within a class
    "ep100": ("Epoch 100", "#2a78d6"),
    "ep200": ("Epoch 200, original (attention scores rounded to bf16)", "#eb6834"),
    "ep200fp32": ("Epoch 200, fixed (attention scores in fp32)", "#1baf7a"),
    # psk's baseline (residue type in the trunk), epoch 100: orange as in the FoldBench restype-ablation-vs-baseline figures;
    # no 4th colour validates next to blue, orange and aqua, so it never shares a figure with ep200 (checked in main)
    "base100": ("Baseline, epoch 100 (attention scores rounded to bf16)", "#eb6834"),
    # psk's mix A (no distillation) epoch 100: aqua, the third categorical slot, as in the FoldBench three-run figures
    # (noRestype blue, baseline orange, baseline-without-distillation aqua); never shares a figure with ep200fp32
    "base100_nodistill": ("Baseline without distillation, epoch 100", "#1baf7a"),
}
CLASSES = {  # FoldBench target lists of the phase-2a evaluation (eval_phase2a/targets/<file>.txt) -> x-axis label
    "monomer_protein": "Monomer\nprotein",
    "protein_protein": "Protein–\nprotein",
    "antibody_antigen": "Antibody–\nantigen",
    "protein_ligand": "Protein–\nligand",
    "protein_dna": "Protein–\nDNA",
    "protein_rna": "Protein–\nRNA",
    "monomer_dna": "Monomer\nDNA",
    "monomer_rna": "Monomer\nRNA",
}
PROTEIN = list(CLASSES)[:6]
PANELS = [  # (column, panel title, classes, decimals of the bar values), row by row in a 3 x 2 grid (user, 2026-11-20)
    ("clashscore", "Clashscore (lower = better)", list(CLASSES), 1),
    ("molprobity_score", "MolProbity score (lower = better)", PROTEIN, 2),
    ("rama_favored_pct", "Ramachandran favoured % (higher = better)", PROTEIN, 1),
    ("rama_outlier_pct", "Ramachandran outliers % (lower = better)", PROTEIN, 1),
    ("rota_outlier_pct", "Rotamer outliers % (lower = better)", PROTEIN, 1),
    ("cbeta_outlier_pct", "Cβ deviation outliers % (lower = better)", PROTEIN, 1),
]
LAYOUT = (3, 2)  # rows, columns; --layout 6x1 gives one panel per row (and then larger axis text)
# axis text, set in main(): a one-column figure gives every panel the full width, so the numbers can be much bigger
XLAB_PT, TICK_PT, VALUE_PT = 16.0, 14.0, 9.5
SUBTITLE_PT = 26  # panel titles (was 13; the user asked for about twice)
METRICS = [p[0] for p in PANELS]
SHORT = {"clashscore": "clashscore", "molprobity_score": "MolProbity-score", "rota_outlier_pct": "rotamer-outlier",
         "rama_favored_pct": "Ramachandran-favoured", "rama_outlier_pct": "Ramachandran-outlier",
         "cbeta_outlier_pct": "Cβ-outlier"}


def target_of(path: str) -> str:
    p = Path(path)
    return p.parent.name if p.name.endswith("_pred.cif") else p.stem  # predictions: <target>/<target>_..._pred.cif


def load(csv: Path, members: dict[str, set[str]]) -> pd.DataFrame:
    d = pd.read_csv(csv)
    d["target"] = d.file.map(target_of)
    rows = [d[d.target.isin(ids)].assign(cls=c) for c, ids in members.items()]  # a target may sit in several classes
    return pd.concat(rows, ignore_index=True)


def per_target(d: pd.DataFrame) -> pd.DataFrame:
    """(class, target) -> mean of the target's predictions (NaN skipped), per metric."""
    return d.groupby(["cls", "target"])[METRICS].mean()


def bar_data(tables: dict[str, pd.DataFrame], keys: list[str], members: dict[str, set[str]]) -> dict:
    """(metric, class) -> per-run per-target values over the targets every run has a value for, GT values, dropped targets."""
    out = {}
    for metric, _, classes, _ in PANELS:
        for c in classes:
            per = {}
            for k in keys + (["gt"] if "gt" in tables else []):
                t = tables[k]
                per[k] = t.xs(c, level="cls")[metric].dropna() if c in t.index.get_level_values("cls") else pd.Series(
                    dtype=float)
            common = sorted(set.intersection(*(set(per[k].index) for k in keys)))
            out[(metric, c)] = dict(vals={k: per[k].loc[common] for k in keys},
                                    gt=per["gt"].reindex(common).dropna() if "gt" in per else None,
                                    dropped=sorted(members[c] - set(common)))
    return out


def summary(frames: dict[str, pd.DataFrame], data: dict, keys: list[str]) -> pd.DataFrame:
    rows = []
    for key, d in frames.items():
        for metric, _, classes, _ in PANELS:
            for c in classes:
                e = data[(metric, c)]
                v = e["gt"] if key == "gt" else e["vals"][key]
                p = d.loc[d.cls == c, metric].dropna()
                rows.append(dict(run=key, cls=c, metric=metric, n_targets=len(v), targets_dropped=len(e["dropped"]),
                                 mean_over_targets=v.mean() if len(v) else np.nan, n_predictions=len(p),
                                 n_structures=int((d.cls == c).sum()), median=p.median() if len(p) else np.nan,
                                 q25=p.quantile(0.25) if len(p) else np.nan, q75=p.quantile(0.75) if len(p) else np.nan,
                                 mean=p.mean() if len(p) else np.nan))
    return pd.DataFrame(rows)


def rama_floor(data: dict, keys: list[str]) -> int:
    """Ramachandran-favoured axis start: 80 %, lower if a target's mean sits below it."""
    lo = min(float(e["vals"][k].min()) for (m, _), e in data.items() if m == "rama_favored_pct" for k in keys
             if len(e["vals"][k]))
    return min(80, 5 * math.floor((lo - 0.5) / 5))


def panel(ax, metric: str, title: str, classes: list[str], dec: int, data: dict, keys: list[str], has_gt: bool,
          bottom: float, rng: np.random.Generator, top_override: float | None = None):
    k = len(keys)
    # the clashscore panel carries 8 classes instead of 6, so its text is nudged down to keep the names apart
    crowd = 1.0 if len(classes) <= 6 else 0.82
    bw = min(0.8 / k, 0.28)
    tops, gts = [], []
    for i, c in enumerate(classes):
        e = data[(metric, c)]
        for j, key in enumerate(keys):
            if len(e["vals"][key]):
                tops.append(float(e["vals"][key].max()))
        if has_gt and e["gt"] is not None and len(e["gt"]):
            gts.append((i, float(e["gt"].mean())))
    top = max(tops + [g for _, g in gts]) if tops else 1.0
    top = bottom + (top - bottom) * 1.06
    if top_override is not None:
        # a fixed ceiling (--ymax): the bars stay the same, the dots above it are simply off the top of the axis
        top = top_override
    ax.set_ylim(bottom, top)
    lab_y = bottom + (top - bottom) * 0.012
    for i, c in enumerate(classes):
        e = data[(metric, c)]
        for j, key in enumerate(keys):
            v = e["vals"][key]
            if not len(v):
                continue
            x = i + (j - (k - 1) / 2) * bw
            m = float(v.mean())
            ax.bar(x, m, width=bw, color=RUNS[key][1], edgecolor=SURFACE, linewidth=1.5, zorder=2)
            size = 16 if len(v) <= 40 else 9 if len(v) <= 150 else 5
            # dots light and in the middle of the bar, so the bar's top corners stay clear ...
            ax.scatter(x + rng.uniform(-0.24, 0.24, len(v)) * bw, v.to_numpy(), s=size, facecolors=(1, 1, 1, 0.55),
                       edgecolors=(0.32, 0.32, 0.31, 0.55), linewidths=0.5, zorder=4)
            # ... and the bar's end redrawn above them: a thick line in the bar colour with a white outline
            ax.plot([x - bw / 2 + 0.004, x + bw / 2 - 0.004], [m, m], color=RUNS[key][1], lw=3.2, solid_capstyle="butt",
                    zorder=4.5, path_effects=[pe.withStroke(linewidth=5.6, foreground="white")])
            ax.text(x, lab_y, f"{m:.0f}" if abs(m) >= 100 else f"{m:.{dec}f}", ha="center", va="bottom", fontsize=VALUE_PT * crowd,
                    color=INK, zorder=6,
                    bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none"))
    half = k * bw / 2 + 0.06
    for i, g in gts:
        ax.plot([i - half, i + half], [g, g], color=INK, lw=1.5, ls=GT_DASH, zorder=5)
    if gts:
        lo, hi = min(g for _, g in gts), max(g for _, g in gts)
        title += f" · GT {lo:.2f}" + (f"–{hi:.2f}" if f"{hi:.2f}" != f"{lo:.2f}" else "")
    # panel subtitle at twice the old size (user, 2026-11-20): metric on the first line, direction + GT on the second
    name, _, rest = title.partition(" (")
    ax.set_title(f"{name}\n({rest}" if rest else name, loc="left", fontsize=SUBTITLE_PT, color=INK, pad=10,
                 linespacing=1.2)
    ax.set_xticks(range(len(classes)))
    # x class names, y tick numbers and the value at each bar's foot all enlarged (user, 2026-12-18); the value
    # labels stop at 9.5 because three of them sit side by side inside one class slot
    ax.set_xticklabels([CLASSES[c] for c in classes], fontsize=XLAB_PT * crowd, color=INK2)
    ax.set_xlim(-0.6, len(classes) - 0.4)
    ax.set_facecolor(SURFACE)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.tick_params(axis="y", labelsize=TICK_PT, labelcolor=INK2, color=INK2, length=3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK)
        ax.spines[s].set_linewidth(0.9)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=2, action="append", metavar=("KEY", "CSV"), default=[],
                    help=f"run key ({', '.join(RUNS)}) and its molprobity.csv")
    ap.add_argument("--gt", type=Path, help="molprobity.csv of the true structures")
    ap.add_argument("--layout", default="3x2", metavar="ROWSxCOLS",
                    help="panel grid, e.g. 3x2 (default) or 6x1. One column makes every panel full width, so the "
                         "class names, tick numbers and bar values are drawn much larger.")
    ap.add_argument("--ymax", action="append", default=[], metavar="METRIC=VALUE",
                    help="fix a panel's y-axis top, e.g. --ymax clashscore=1000. Dots above it are clipped away; "
                         "the bars and the printed means are unchanged.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--targets-dir", type=Path,
                    default=Path("/home/bsoohyuncd/software/MiniWorld/runs/v2.4.0_norestype/eval_phase2a/targets"))
    ap.add_argument("--title", default="MolProbity validation — phase-2a FoldBench predictions (v2.4.0 no-restype)")
    ap.add_argument("--label", action="append", default=[], metavar="KEY=TEXT",
                    help='legend text for a run key in this figure, e.g. "ep100=Restype ablation, epoch 100"')
    args = ap.parse_args()
    if {"ep200", "base100"} <= set(dict(args.run)):
        ap.error("ep200 and base100 are both orange: plot them in separate figures")
    if {"ep200fp32", "base100_nodistill"} <= set(dict(args.run)):
        ap.error("ep200fp32 and base100_nodistill are both aqua: plot them in separate figures")
    for spec in args.label:
        key, _, text = spec.partition("=")
        if key not in RUNS or not text:
            ap.error(f"--label {spec}: KEY one of {list(RUNS)}, then =TEXT")
        RUNS[key] = (text, RUNS[key][1])
    members = {c: set((args.targets_dir / f"{c}.txt").read_text().split()) for c in CLASSES}
    keys = [k for k in RUNS if k in dict(args.run)]  # fixed order and colours
    frames = {k: load(Path(dict(args.run)[k]), members) for k in keys}
    if args.gt:
        frames["gt"] = load(args.gt, members)
    tables = {k: per_target(d) for k, d in frames.items()}
    data = bar_data(tables, keys, members)
    args.out.mkdir(parents=True, exist_ok=True)
    summary(frames, data, keys).to_csv(args.out / "molprobity_summary.csv", index=False, float_format="%.4f")

    # header: what the marks are, and what is missing
    n_targets = len(set().union(*members.values()))
    n_pred = max(len(frames[k].drop_duplicates("file")) / n_targets for k in keys)
    no_clash = "; ".join(f"{RUNS[k][0].split(' (')[0].lower()} {frames[k].drop_duplicates('file').clashscore.isna().sum():,}"
                         for k in keys)
    drop = {m: set().union(*(set(e["dropped"]) for (mm, _), e in data.items() if mm == m)) for m in METRICS}
    dropped = [f"{len(drop[m]):,} of {n_targets:,} from the {SHORT[m]} bars" for m in METRICS if drop[m]]
    rama0 = rama_floor(data, keys)
    lines = [args.title,
             f"bar: mean over targets · dot: per-target mean of its {n_pred:.0f} predictions · dashed: GT structures "
             "(FoldBench), mean per class",
             f"Ramachandran favoured axis starts at {rama0} % · monomer DNA / RNA: clashscore only (the other metrics are "
             "protein-only)",
             f"predictions without clashscore skipped: {no_clash}",
             "targets dropped (no value in some run): " + ("; ".join(dropped) if dropped else "none")]

    global XLAB_PT, TICK_PT, VALUE_PT, SUBTITLE_PT
    try:
        rows, cols = (int(x) for x in args.layout.lower().split("x"))
    except ValueError:
        ap.error(f"--layout {args.layout}: write it as ROWSxCOLS, e.g. 6x1")
    if rows * cols < len(PANELS):
        ap.error(f"--layout {args.layout} holds {rows * cols} panels, {len(PANELS)} are drawn")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    if cols == 1:
        # one panel per row: full width each, so the axis text is scaled up and the canvas grows with the rows
        XLAB_PT, TICK_PT, VALUE_PT, SUBTITLE_PT = 24.0, 21.0, 15.0, 30
        fig_h, head_in, foot_in = 6.6 * rows + 4.6, 3.4, 2.6
    else:
        fig_h, head_in, foot_in = 21.0, 21.0 * 0.165, 21.0 * 0.055
    fig = plt.figure(figsize=(19.0, fig_h), facecolor=SURFACE)
    gs = fig.add_gridspec(rows, cols, left=0.055, right=0.99, top=1 - head_in / fig_h, bottom=foot_in / fig_h,
                          hspace=0.55 if cols > 1 else 0.42, wspace=0.12)
    rng = np.random.default_rng(0)
    known = {m for m, _, _, _ in PANELS}
    ymax: dict[str, float] = {}
    for spec in args.ymax:
        m, _, v = spec.partition("=")
        if m not in known or not v:
            ap.error(f"--ymax {spec}: METRIC one of {sorted(known)}, then =VALUE")
        ymax[m] = float(v)
    for n, (metric, title, classes, dec) in enumerate(PANELS):
        panel(fig.add_subplot(gs[n // cols, n % cols]), metric, title, classes, dec, data, keys, args.gt is not None,
              rama0 if metric == "rama_favored_pct" else 0.0, rng, ymax.get(metric))
    fig.text(0.012, 1 - 0.35 / fig_h, "\n".join(lines), fontsize=12.5 if cols > 1 else 17, color=INK, va="top",
             ha="left", linespacing=1.45)
    h = [Patch(facecolor=RUNS[k][1], label=RUNS[k][0]) for k in keys]
    if args.gt:
        h.append(Line2D([], [], color=INK, lw=1.5, ls=GT_DASH, label="GT structures (mean)"))
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, (0.25 if cols > 1 else 0.5) / fig_h), ncol=len(h), frameon=False,
               fontsize=12 if cols > 1 else 18,
               labelcolor=INK, handlelength=2.2, columnspacing=2.4)
    fig.savefig(args.out / "molprobity.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)
    for f in ("molprobity.png", "molprobity_summary.csv"):
        print(f"  {args.out / f}")


if __name__ == "__main__":
    main()

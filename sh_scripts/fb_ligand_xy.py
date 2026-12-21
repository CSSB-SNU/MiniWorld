"""Protein-ligand, one run against another INTERFACE BY INTERFACE: a scatter with run A on x and run B on y, so each dot is
one interface and the diagonal says which run did better on it (asked 2026-12-17: "mix D vs mix A scatter plot").

Companion of fb_ligand_compare_plot.py, which draws each run's own cloud of predictions side by side; this one pairs the two
runs on the same interface. Four panels:
  top row     the BEST of each run's 25 predictions per interface -- ligand RMSD (lowest of the 25) and lDDT-PLI (highest)
  bottom row  the AVERAGE of the 25, the expected score of one random prediction
RMSD panels: lower is better, so dots BELOW the diagonal are better for the run on y; the axes are clipped at --rmsd-max.
lDDT-PLI panels: higher is better, so dots ABOVE the diagonal are better for the run on y. The success thresholds of
FoldBench (RMSD < 2 A, lDDT-PLI > 0.8) are drawn as thin lines, which splits each panel into the four quadrants of
"solved by neither / only one / both".

    $MW_PY sh_scripts/fb_ligand_xy.py --x <eval_dir> <name> <label> --y <eval_dir> <name> <label> --out <dir> [--stem ...]
<eval_dir> is the foldbench_eval directory, <name> the run folder inside it. Writes <stem>.png (PNG only) and <stem>.csv
with one row per interface (both runs' values), so the outliers can be looked up.
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FONT_SCALE = 1.0
INK, MUTED, GRID, BG = "#1f1f1f", "#6b6b6b", "#e4e2dc", "#fcfbf9"
DOT = "#2a78d6"
KEY = ["pdb_id", "native_chain_id_1", "native_chain_id_2", "ligand_id"]


def per_interface(eval_dir: Path, name: str) -> pd.DataFrame:
    d = pd.read_csv(eval_dir / name / "raw/interface_protein_ligand_ost.csv").dropna(subset=["rmsd", "lddt-pli"])
    g = d.groupby(KEY)
    return pd.DataFrame({"rmsd_best": g["rmsd"].min(), "rmsd_mean": g["rmsd"].mean(),
                         "pli_best": g["lddt-pli"].max(), "pli_mean": g["lddt-pli"].mean(),
                         "n": g.size()})


def panel(ax, x, y, lo, hi, thr, lower_better: bool, xlab: str, ylab: str, title: str, sub: str):
    ax.set_facecolor(BG)
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1.0, zorder=2)
    if thr is not None:
        ax.axvline(thr, color=MUTED, lw=0.8, ls="--", zorder=1)
        ax.axhline(thr, color=MUTED, lw=0.8, ls="--", zorder=1)
    ax.scatter(np.clip(x, lo, hi), np.clip(y, lo, hi), s=22, c=DOT, edgecolors=BG, linewidths=0.7, alpha=0.75, zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    better = int((y < x).sum() if lower_better else (y > x).sum())
    worse = int((y > x).sum() if lower_better else (y < x).sum())
    ax.set_xlabel(xlab, fontsize=FONT_SCALE * 9, color=INK)
    ax.set_ylabel(ylab, fontsize=FONT_SCALE * 9, color=INK)
    ax.set_title(f"{title}\n", loc="left", fontsize=FONT_SCALE * 11.5, fontweight="bold", color=INK)
    # --bare passes an empty sub: the explanation belongs to the full figure, and wrapped it would run into the title
    if sub:
        ax.text(0, 1.015, "\n".join(textwrap.wrap(sub, 54)), transform=ax.transAxes, fontsize=FONT_SCALE * 8.5,
                color=MUTED, va="bottom", linespacing=1.45)
    side = "below" if lower_better else "above"
    ax.text(0.03, 0.97, f"{side} the line (y better): {better}\nother side: {worse}", transform=ax.transAxes,
            ha="left", va="top", fontsize=FONT_SCALE * 8.5, color=INK, linespacing=1.5,
            bbox=dict(boxstyle="square,pad=0.25", fc=BG, ec="none"))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--x", nargs=3, required=True, metavar=("EVAL_DIR", "NAME", "LABEL"))
    ap.add_argument("--y", nargs=3, required=True, metavar=("EVAL_DIR", "NAME", "LABEL"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stem", default="foldbench_ligand_xy")
    ap.add_argument("--title", default="Protein–ligand, interface by interface")
    ap.add_argument("--rmsd-max", type=float, default=20.0)
    ap.add_argument("--note", default="")
    ap.add_argument("--font-scale", type=float, default=1.0,
                    help="multiply every text size in the figure by this (asked 2026-12-17)")
    ap.add_argument("--bare", action="store_true",
                    help="panels only: no title, no subtitle, no footnote, no csv (asked 2026-12-17)")
    a = ap.parse_args()
    globals()["FONT_SCALE"] = a.font_scale

    xe, xn, xl = a.x
    ye, yn, yl = a.y
    X, Y = per_interface(Path(xe), xn), per_interface(Path(ye), yn)
    both = X.join(Y, how="inner", lsuffix="_x", rsuffix="_y")
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.bare:
        both.to_csv(a.out / f"{a.stem}.csv", float_format="%.4f")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FONT_SCALE * 10, "axes.edgecolor": GRID, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    sc = max(1.0, a.font_scale)   # points do not shrink with the canvas: grow the figure with the text
    fig = plt.figure(figsize=(12.6 * (1 + 0.45 * (sc - 1)), 12.4 * (1 + 0.45 * (sc - 1))), facecolor=BG)
    gs = fig.add_gridspec(2, 2, left=0.08, right=0.97, top=(0.945 - 0.05 * (sc - 1)) if a.bare else 0.845,
                          bottom=0.05 if a.bare else 0.085, wspace=0.26, hspace=0.34)
    n = len(both)
    rows = [("best", "best of 25", "lowest RMSD / highest lDDT-PLI of the 25, picked with the true structure"),
            ("mean", "average of 25", "the expected score of one random prediction")]
    for r, (suf, what, why) in enumerate(rows):
        panel(fig.add_subplot(gs[r, 0]), both[f"rmsd_{suf}_x"], both[f"rmsd_{suf}_y"], 0, a.rmsd_max, 2.0, True,
              f"{xl}: ligand RMSD (Å)", f"{yl}: ligand RMSD (Å)", f"Ligand RMSD, {what}",
              "" if a.bare else f"{why} · n = {n} interfaces · > {a.rmsd_max:.0f} Å drawn at the edge · dashed: the 2 Å success threshold")
        panel(fig.add_subplot(gs[r, 1]), both[f"pli_{suf}_x"], both[f"pli_{suf}_y"], 0, 1, 0.8, False,
              f"{xl}: lDDT-PLI", f"{yl}: lDDT-PLI", f"lDDT-PLI, {what}",
              "" if a.bare else f"{why} · n = {n} interfaces · dashed: the 0.8 success threshold")
    if a.bare:
        fig.savefig(a.out / f"{a.stem}.png", dpi=200, facecolor=BG)
        print(f"wrote {a.out / (a.stem + '.png')}")
        return
    fig.text(0.08, 0.955, a.title, fontsize=FONT_SCALE * 15, fontweight="bold")
    fig.text(0.08, 0.885, f"One dot per interface: {xl} on x, {yl} on y. RMSD is lower-is-better, so dots BELOW the "
             f"diagonal are better for {yl}; lDDT-PLI is higher-is-better, so there the better dots are ABOVE it.\n"
             "FoldBench ligand success needs both RMSD < 2 Å and lDDT-PLI > 0.8; the dashed lines are those thresholds.",
             fontsize=FONT_SCALE * 10, color=MUTED, linespacing=1.5)
    fig.text(0.08, 0.025, f"{n} interfaces scored in both runs, 25 predictions each (5 seeds × 5 samples). Ligand RMSD "
             f"after superposing the pocket (OpenStructure 2.8.0, FoldBench's own code). {a.note}",
             fontsize=FONT_SCALE * 8.5, color=MUTED, wrap=True)
    fig.savefig(a.out / f"{a.stem}.png", dpi=200, facecolor=BG)
    print(f"wrote {a.out / (a.stem + '.png')} and {a.stem}.csv")


if __name__ == "__main__":
    main()

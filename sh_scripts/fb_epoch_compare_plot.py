"""Two FoldBench scorings of the same model side by side (e.g. phase 2a epoch 100 vs epoch 200), both made with psk's
pipeline (scripts/foldbench_evaluate.py) and sh_scripts/fb_score_extras.py:

  foldbench_epoch_compare.png   (a) interface success, (b) monomer TM-score, (c) lDDT: each the best of the 25 predictions
                                per interface (monomers: target); (d) over-long bonds per prediction, median over all 25
  foldbench_epoch_compare.csv   every plotted value plus the mean of the 25 (the table view of the figure)

Colours: categorical slots 1 and 2 of the dataviz reference palette, light mode (blue #2a78d6, orange #eb6834; validated:
CVD dE 24.7, normal-vision dE 33.6, both >= 3:1 on the surface). PNG only.

Usage (from /home/bsoohyuncd/software/MiniWorld):
  fb_epoch_compare_plot.py --run <eval-dir> <name> <label> --run <eval-dir> <name> <label> --out <figure dir> [--title ...]
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fb_score_plot as fp  # noqa: E402  (puts scripts/ on sys.path; Agg backend; fb_score_extras as fp.fx)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

SERIES = ["#2a78d6", "#eb6834"]  # one colour per run, in --run order
BAR_H, GAP = 0.36, 0.05  # two bars per class row (pitch 1), a thin surface gap between them
INTERFACES = ["interface_protein_protein", "interface_antibody_antigen", "interface_protein_dna", "interface_protein_rna",
              "interface_protein_ligand"]
MONOMERS = ["monomer_protein", "monomer_dna", "monomer_rna"]
LDDT_CATS = [c for c in fp.CATS if c != "interface_protein_ligand"]


def load_run(eval_dir: Path, name: str):
    """cat -> metric -> (mean of 25, best of 25, n); geometry per cat from extras_<name>.txt."""
    raw = eval_dir / name / "raw"
    vals: dict = {}
    for cat in fp.CATS:
        res = fp.fx.category(raw, cat)
        if res is not None:
            vals[cat] = {m: (mean, best, n) for m, mean, best, n in res[0]}
    return vals, fp.geometry_from_extras(eval_dir / f"extras_{name}.txt")


def label(ax, y, v, text, size=7.5):
    """Value at the bar tip; inside the bar end in white when it would not fit outside."""
    bb = ax.get_window_extent()
    xa, xb = ax.get_xlim()
    per_pt = (xb - xa) / bb.width * ax.figure.dpi / 72.0
    pad, width = 3 * per_pt, 0.62 * size * len(text) * per_pt
    if v + pad + width <= xb:
        ax.text(v + pad, y, text, va="center", ha="left", fontsize=size, color=fp.INK, zorder=4)
    else:
        ax.text(v - pad, y, text, va="center", ha="right", fontsize=size, color="#ffffff", zorder=4)


def panel(ax, cats, get, xlim, fmtv, title, sub, nrows=None, xticks=None, integer=False):
    """One row per class, one bar per run (top: first run)."""
    ax.set_facecolor(fp.SURFACE)
    ax.set_xlim(*xlim)
    if xticks is not None:
        ax.set_xticks(xticks)
    if integer:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylim((nrows or len(cats)) - 0.5, -0.62)
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels([fp.CATS[c] for c in cats])
    fp._chrome(ax, grid_axis="x")
    dys = [-(BAR_H + GAP) / 2, (BAR_H + GAP) / 2]
    for i, cat in enumerate(cats):
        for r, (color, dy) in enumerate(zip(SERIES, dys, strict=True)):
            v = get(r, cat)
            if v is None or not math.isfinite(v):
                continue
            fp.rbar(ax, i + dy, v, BAR_H, color)
            label(ax, i + dy, v, fmtv(v))
    # fixed offsets in points (fp.panel_title uses axes fractions, which spread out on the taller bottom row)
    ax.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(0, 23), textcoords="offset points", fontsize=10,
                color=fp.INK, fontweight="bold", va="bottom")
    ax.annotate(sub, xy=(0, 1), xycoords="axes fraction", xytext=(0, 7), textcoords="offset points", fontsize=8,
                color=fp.INK2, va="bottom")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=3, action="append", metavar=("EVAL_DIR", "NAME", "LABEL"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", default="MiniWorld v2.4.0 no-restype, phase 2a on FoldBench: epoch 100 vs epoch 200")
    ap.add_argument("--subtitle", default="Same placement (success, TM-score); lDDT falls at epoch 200, where nearly every "
                    "prediction has over-long bonds and OpenStructure removes those residues before computing lDDT")
    ap.add_argument("--legend-suffix", default=" checkpoint", help="appended to each --run label in the legend")
    ap.add_argument("--stem", default="foldbench_epoch_compare", help="file name of the .png / .csv")
    ap.add_argument("--first-sentence", default="Each run predicted every target 25 times (5 seeds × 5 samples) with the same "
                    "settings and inputs;", help="the footnote's opening: how the two runs' predictions were made")
    args = ap.parse_args()
    if len(args.run) != 2:
        sys.exit("give exactly two --run")
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    labels = [lbl for _, _, lbl in args.run]
    runs = [load_run(Path(d), n) for d, n, _ in args.run]

    def best(metric_of):
        return lambda r, cat: runs[r][0].get(cat, {}).get(metric_of(cat), (None, None, None))[1]

    fig = plt.figure(figsize=(15.5, 10.4), facecolor=fp.SURFACE)
    gs = fig.add_gridspec(2, 2, left=0.105, right=0.985, top=0.825, bottom=0.115, wspace=0.24, hspace=0.33,
                          height_ratios=[5, 7])
    panel(fig.add_subplot(gs[0, 0]), INTERFACES, best(fp.HEADLINE.get), (0, 100), lambda v: f"{v:.1f}",
          "Interfaces: success (%)", "Best of 25 per interface · DockQ ≥ 0.23; ligand: RMSD < 2 Å and lDDT-PLI > 0.8",
          xticks=[0, 20, 40, 60, 80, 100])
    # TM-score to 3 decimals: at 2, monomer protein's 0.906 vs 0.905 would read as 0.91 vs 0.90
    panel(fig.add_subplot(gs[0, 1]), MONOMERS, best(fp.HEADLINE.get), (0, 1), lambda v: f"{v:.3f}",
          "Monomers: TM-score", "Best of 25 per target · overall fold similarity (0–1)", nrows=len(INTERFACES),
          xticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
    panel(fig.add_subplot(gs[1, 0]), LDDT_CATS, best(lambda c: "lDDT"), (0, 1), lambda v: f"{v:.2f}",
          "lDDT", "Best of 25 · OpenStructure's stereochemistry-checked lDDT, the number FoldBench reports",
          xticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
    geoms = [g for _, g in runs]
    top = max(max(g[c][0] for c in LDDT_CATS if c in g) for g in geoms)
    share = "; ".join(f"{lbl} {min(g[c][3] for c in LDDT_CATS if c in g):g}–{max(g[c][3] for c in LDDT_CATS if c in g):g}%"
                      for lbl, g in zip(labels, geoms, strict=True))
    ax = fig.add_subplot(gs[1, 1])
    panel(ax, LDDT_CATS, lambda r, cat: geoms[r].get(cat, (None,))[0], (0, max(top, 1.0) * 1.2), lambda v: f"{v:.0f}",
          "Over-long bonds per prediction", f"Median over all 25 · predictions with at least one: {share}", integer=True)
    ax.set_xlabel("over-long bonds per predicted structure (median)", fontsize=8, color=fp.INK2)

    fp.header(fig, 0.012, args.title, args.subtitle)
    fig.legend(handles=[Patch(color=c, label=f"{lbl}{args.legend_suffix}") for c, lbl in zip(SERIES, labels, strict=True)],
               loc="upper left", bbox_to_anchor=(0.012, 0.912), ncol=2, frameon=False, fontsize=8.5,
               labelcolor=fp.INK2, handlelength=1.3, handleheight=0.9, borderaxespad=0, columnspacing=1.8)
    fig.text(0.012, 0.012, f"{args.first_sentence} all predictions were scored with FoldBench's own code (OpenStructure "
             "2.8.0). Best of 25 = the "
             "best prediction per interface or target, found by comparing each with the true structure (the model has "
             "no confidence score to pick one itself): an upper limit; the mean of the 25 is in "
             f"{args.stem}.csv. lDDT is computed after OpenStructure removes residues with a bond, angle or "
             "clash far outside tolerance; DockQ, TM-score and RMSD use the full model. Over-long bonds = model_bad_bonds "
             "of the per-prediction OpenStructure results.", fontsize=7.2, color=fp.MUTED, va="bottom", wrap=True)
    fp.save(fig, args.out, args.stem)

    with (args.out / f"{args.stem}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        # score metrics fill best_of_25 / mean_of_25; geometry rows (counted over all 25 predictions) fill value
        w.writerow(["class", "metric", "checkpoint", "best_of_25", "mean_of_25", "value", "n_interfaces"])
        for cat in fp.CATS:
            for lbl, (vals, geom) in zip(labels, runs, strict=True):
                for m, (mean, b, n) in vals.get(cat, {}).items():
                    w.writerow([cat, m, lbl, round(b, 4), round(mean, 4), "", n])
                if cat in geom:
                    med, avg, between, anyp = geom[cat]
                    for m, x in [("over-long bonds per prediction (median)", med),
                                 ("over-long bonds per prediction (mean)", avg),
                                 ("predictions with at least one over-long bond (%)", anyp),
                                 ("over-long bonds joining consecutive residues (%)", between)]:
                        w.writerow([cat, m, lbl, "", "", x, ""])
    print(f"  {args.out / (args.stem + '.csv')}")


if __name__ == "__main__":
    main()

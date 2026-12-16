"""Headline figure of two FoldBench scorings side by side (e.g. the restype ablation and the baseline at the same epoch), in the
form of fb_score_plot.py's foldbench_headline.png but with the two runs only (no published methods): one panel per class with
its headline metric (DockQ success, ligand success, TM-score), each run's best of its 25 predictions (upstream's 'best' rule,
from fb_score_extras.py).

  <stem>.png   the figure (PNG only)
  <stem>.csv   every plotted value plus each run's mean of 25 and one arbitrary sample, with n (the table view)

Colours: categorical slots 1 and 2 of the dataviz reference palette, light mode (blue #2a78d6, orange #eb6834; the pair
validated in fb_epoch_compare_plot.py: CVD dE 24.7, normal-vision dE 33.6).

Usage (from /home/bsoohyuncd/software/MiniWorld):
  python sh_scripts/fb_headline_compare_plot.py --run <eval-dir> <name> <label> --run <eval-dir> <name> <label> --out <dir> \
      [--title ...] [--note "extra footnote sentence"] [--stem foldbench_headline_compare]
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fb_score_plot as fp  # noqa: E402  (Agg backend; puts scripts/ on sys.path)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

RUN_COLORS = ["#2a78d6", "#eb6834"]
# panels per row -> figure size and margins: 2 = a 4 x 2 array (default), 4 = 2 x 4
LAYOUTS = {
    2: {"figsize": (10.5, 9.0), "left": 0.135, "top": 0.8, "bottom": 0.135, "hspace": 0.62, "wspace": 0.16, "legend_y": 0.9},
    4: {"figsize": (15.5, 5.6), "left": 0.1, "top": 0.66, "bottom": 0.17, "hspace": 0.75, "wspace": 0.12, "legend_y": 0.85},
}
FOOT = ("Each target was predicted 25 times per run (5 seeds × 5 samples); best of 25 = the best prediction per interface or "
        "target, found by comparing each with the true structure (no confidence score to pick one): an upper limit, the same "
        "rule for both runs; each run's mean of the 25 and one arbitrary prediction are in {csv}. DockQ success = share of "
        "interfaces docked at least acceptably (DockQ ≥ 0.23; protein–DNA/RNA DockQ from DockQv2). Ligand success = ligand "
        "within 2 Å of its true pose and its protein contacts mostly right (lDDT-PLI > 0.8). TM-score = overall fold "
        "similarity (0–1). n = interfaces (monomers: targets) scored. Scoring: FoldBench's own code (OpenStructure 2.8.0).")


def fits_outside(ax, v, text, size=8) -> bool:
    bb = ax.get_window_extent()
    xa, xb = ax.get_xlim()
    per_pt = (xb - xa) / bb.width * ax.figure.dpi / 72.0
    return v + 3 * per_pt + 0.62 * size * len(text) * per_pt <= xb


def tip(ax, y, v, text, inside: bool, size=8):
    """Bold value at the bar tip: outside, or inside the bar end in white (one choice per panel, so both runs match)."""
    bb = ax.get_window_extent()
    xa, xb = ax.get_xlim()
    pad = 3 * (xb - xa) / bb.width * ax.figure.dpi / 72.0
    if inside:
        ax.text(v - pad, y, text, va="center", ha="right", fontsize=size, color="#ffffff", fontweight="bold", zorder=4)
    else:
        ax.text(v + pad, y, text, va="center", ha="left", fontsize=size, color=fp.INK, fontweight="bold", zorder=4)


def panel(ax, cat, metric, values, labels, ylabels: bool) -> list:
    ours = [values[i][cat][metric].get("ours_best", (None, None)) for i in range(len(labels))]
    xlim, xticks = fp.scale_for(metric, [v for v, _ in ours if v is not None and math.isfinite(v)])
    ax.set_facecolor(fp.SURFACE)
    ax.set_xlim(*xlim)
    ax.set_ylim(len(labels) - 0.4, -0.6)
    ax.set_xticks(xticks)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels if ylabels else [])
    ax.tick_params(axis="y", length=0, pad=6, labelsize=8.5, labelcolor=fp.INK2)
    ax.tick_params(axis="x", length=0, labelsize=7.5, labelcolor=fp.MUTED)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(axis="x", color=fp.GRID, lw=0.7, zorder=0)
    ax.axvline(0, color=fp.AXIS, lw=0.8, zorder=1)
    shown = [(i, v) for i, (v, _) in enumerate(ours) if v is not None and math.isfinite(v)]
    inside = not all(fits_outside(ax, v, fp.fmt(metric, v)) for _, v in shown)
    for i, v in shown:
        fp.rbar(ax, i, v, 0.62, RUN_COLORS[i])
        tip(ax, i, v, fp.fmt(metric, v), inside)
    return [n for _, n in ours]


def panel_title(ax, top: str, sub: str):
    """Class name and metric above the panel, at fixed point offsets (the panels are short)."""
    ax.annotate(top, (0, 1), xycoords="axes fraction", xytext=(0, 19), textcoords="offset points", fontsize=10,
                color=fp.INK, fontweight="bold", va="bottom")
    ax.annotate(sub, (0, 1), xycoords="axes fraction", xytext=(0, 6), textcoords="offset points", fontsize=8,
                color=fp.INK2, va="bottom")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=3, action="append", metavar=("EVAL_DIR", "NAME", "LABEL"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", default="FoldBench headline metrics, two runs side by side")
    ap.add_argument("--note", default="", help="extra sentence for the footnote (e.g. how one run's predictions were made)")
    ap.add_argument("--stem", default="foldbench_headline_compare")
    ap.add_argument("--cols", type=int, choices=sorted(LAYOUTS), default=2,
                    help="panels per row: 2 = a 4 x 2 array (default), 4 = 2 x 4")
    a = ap.parse_args()
    if len(a.run) != 2:
        ap.error("give exactly two --run")
    a.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    labels = [lab for _, _, lab in a.run]
    values = [fp.load(Path(d) / name / "raw")[0] for d, name, _ in a.run]

    lay = LAYOUTS[a.cols]
    fig = plt.figure(figsize=lay["figsize"], facecolor=fp.SURFACE)
    gs = fig.add_gridspec(math.ceil(len(fp.CATS) / a.cols), a.cols, left=lay["left"], right=0.985, top=lay["top"],
                          bottom=lay["bottom"], wspace=lay["wspace"], hspace=lay["hspace"])
    for i, cat in enumerate(fp.CATS):
        ax = fig.add_subplot(gs[i // a.cols, i % a.cols])
        metric = fp.HEADLINE[cat]
        ns = panel(ax, cat, metric, values, labels, ylabels=i % a.cols == 0)
        n = f"{ns[0]}" if ns[0] == ns[1] else " / ".join(str(x) for x in ns)
        panel_title(ax, fp.CATS[cat], f"{fp.METRIC_LABEL.get(metric, metric)} · n = {n}")
    fp.header(fig, 0.012, a.title, "FoldBench headline metric per class: " + " vs ".join(labels) + ", each the best of its 25 "
              "predictions")
    fig.legend(handles=[Patch(color=RUN_COLORS[i], label=lab) for i, lab in enumerate(labels)], loc="upper left",
               bbox_to_anchor=(0.012, lay["legend_y"]), ncol=2, frameon=False, fontsize=8.5, labelcolor=fp.INK2, handlelength=1.3,
               handleheight=0.9, borderaxespad=0, columnspacing=1.8)
    foot = FOOT.format(csv=f"{a.stem}.csv") + (" " + a.note if a.note else "")
    fig.text(0.012, 0.012, foot, fontsize=7.2, color=fp.MUTED, va="bottom", wrap=True)
    fp.save(fig, a.out, a.stem)

    with (a.out / f"{a.stem}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "metric", "source", "value", "n_interfaces"])
        for cat in fp.CATS:
            m = fp.HEADLINE[cat]
            for i, lab in enumerate(labels):
                for src, what in (("ours_best", "best of 25"), ("ours_mean25", "mean of 25"), ("ours_1", "1 sample")):
                    x, n = values[i][cat][m].get(src, (None, None))
                    w.writerow([cat, m, f"{lab}, {what}", "" if x is None else round(x, 4), "" if n is None else n])
    print(f"  {a.out / a.stem}.csv")


if __name__ == "__main__":
    main()

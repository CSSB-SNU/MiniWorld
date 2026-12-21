"""The foldbench_all_metrics figure of sh_scripts/fb_score_plot.py, but with TWO (or more) of our runs on top of the five published methods
(asked 2026-12-16: "why don't you draw like [foldbench_all_metrics.png] and remove all the other stuffs that are not necessary?").

Same layout, same scoring code and same wording as fb_score_plot.py's foldbench_all_metrics.png: one block per FoldBench category, one panel
per metric of that category, horizontal bars, the published methods (AlphaFold 3, Boltz-1, Chai-1, HelixFold 3, Protenix) in grey underneath.
The only change is that each of our runs gets its own coloured bar, labelled with its value, instead of a single "This model" row.
Every number is each run's BEST of its 25 predictions (upstream's 'best' rule, metric by metric, from fb_score_extras) -- an oracle upper
limit, not a like-for-like comparison with the published single predictions.

    $MW_PY sh_scripts/fb_all_metrics_runs.py --run <run_dir> <label> --run <run_dir> <label> --out <dir> [--stem ...] [--title ...]
<run_dir> is <eval dir>/foldbench_eval/<name>, the directory that holds raw/. The published values are taken from the first run (both runs
are scored over the same interfaces). Writes <stem>.png (PNG only) and <stem>.csv with every plotted value.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import fb_score_plot as fs  # noqa: E402

RUN_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # dataviz categorical slots


def bars_panel(ax, cat, metric, values, ylabels, colors):
    v = values[cat][metric]
    pts = [v.get(src, (None, None))[0] for src, _ in fs.ROWS]
    xlim, xticks = fs.scale_for(metric, [p for p in pts if p is not None and math.isfinite(p)])
    fs.style(ax, xlim, xticks, ylabels)
    n = None
    for (src, _), y, p in zip(fs.ROWS, fs.ROW_Y, pts, strict=True):
        color = colors.get(src, fs.PUBLISHED)
        fs.rbar(ax, y, p, 0.62, color)
        if src in colors and p is not None and math.isfinite(p):
            fs.tip_label(ax, y, p, fs.fmt(metric, p), color, weight="bold")
            n = n or v.get(src, (None, None))[1]
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=2, action="append", required=True, metavar=("RUN_DIR", "LABEL"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stem", default="foldbench_all_metrics_compare")
    ap.add_argument("--title", default="FoldBench, every category metric: our runs next to the published methods")
    ap.add_argument("--note", default="")
    ap.add_argument("--font-scale", type=float, default=1.0,
                    help="multiply every text size in the figure by this (asked 2026-12-17)")
    ap.add_argument("--bare", action="store_true",
                    help="panels only: no title, no subtitle, no legend, no footnote (asked 2026-12-17)")
    ap.add_argument("--no-published", action="store_true",
                    help="drop the five published methods, the grey bars: only our runs are drawn")
    ap.add_argument("--no-csv", action="store_true", help="write the png only")
    ap.add_argument("--cats", nargs="*", default=None,
                    help="classes to draw (default: the ones every run has a raw/<class>_ost.csv for, so a run scored on "
                         "only some classes can be plotted next to a full one)")
    a = ap.parse_args()
    fs.FONT_SCALE = a.font_scale
    if a.bare:
        # the full wording ("Success: RMSD < 2 A and lDDT-PLI > 0.8 (%)") runs into the next column once the text is
        # scaled up; the thresholds are FoldBench's standard definition, and the untailored figure still spells it out
        fs.METRIC_LABEL = dict(fs.METRIC_LABEL)
        fs.METRIC_LABEL["RMSD<2 & lDDT-PLI>0.8 %"] = "Ligand success (%)"

    # fs.load reads every class in fs.CATS, so each run is loaded with fs.CATS cut to the classes IT has: a run scored on
    # only some classes (mix A: antibody-antigen and protein-ligand) can then sit next to a run scored on all of them, with
    # no bar in the classes it is missing. The figure keeps every class any run has, in the usual order.
    ALL = dict(fs.CATS)
    have = {d: [c for c in ALL if (Path(d) / "raw" / f"{c}_ost.csv").exists()] for d, _ in a.run}
    loaded = []
    for d, label in a.run:
        fs.CATS = {c: ALL[c] for c in have[d]}
        loaded.append((label, fs.load(Path(d) / "raw")[0]))
        print(f"{label}: {len(have[d])} classes")
    want = a.cats or [c for c in ALL if any(c in have[d] for d, _ in a.run)]
    fs.CATS = {c: ALL[c] for c in want}
    keys = [f"run{i}_best" for i in range(len(loaded))]
    colors = {k: RUN_COLORS[i % len(RUN_COLORS)] for i, k in enumerate(keys)}

    merged: dict = {}
    for cat in fs.CATS:
        merged[cat] = {}
        base = next(vals for _, vals in loaded if cat in vals)  # published values: the first run that scored this class
        for metric in base[cat]:
            d = dict(base[cat][metric])
            for k, (_, vals) in zip(keys, loaded, strict=True):
                d[k] = vals.get(cat, {}).get(metric, {}).get("ours_best", (None, None))
            merged[cat][metric] = d

    pub = [] if a.no_published else list(fs.PUB)
    fs.ROWS = [(k, label) for k, (label, _) in zip(keys, loaded, strict=True)] + [(p, p) for _, p in pub]
    fs.ROW_Y = [float(i) for i in range(len(keys))] + [len(keys) + 0.5 + i for i in range(len(pub))]
    # The long explanation once, on the first run; the others just their name (the user wants the figure simple).
    fs.LEGEND = []
    for i, (k, (label, _)) in enumerate(zip(keys, loaded, strict=True)):
        fs.LEGEND.append((colors[k], f"{label}: the best of its 25 predictions, found by comparing each with the true structure "
                          "(no confidence score picks one): an upper limit, not a like-for-like comparison" if i == 0 else label))
    fs.LEGEND.append((fs.PUBLISHED, "Other methods, the one prediction each ranked first with its own confidence score "
                                    "(scores from the FoldBench paper)"))

    rows = []
    for cat in fs.CATS:
        for metric, srcs in merged[cat].items():
            for src, label in fs.ROWS:
                val, n = srcs.get(src, (None, None))
                rows.append(dict(category=fs.CATS[cat], metric=metric, source=label, value=val, n=n))
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.no_csv:
        pd.DataFrame(rows).to_csv(a.out / f"{a.stem}.csv", index=False, float_format="%.4f")

    nleg = len(fs.LEGEND)
    # bare: the panels fill the figure, so the height drops with the rows removed and nothing is reserved at the top
    rows_n = len(keys) + len(pub)
    # the text is in points and does not shrink with the canvas, so a larger --font-scale needs a larger figure or the
    # per-metric subtitles run into the next column and the class title is cut off at the top
    sc = max(1.0, a.font_scale)
    width = 15.5 * (1 + 0.75 * (sc - 1))
    height = ((2.0 + 1.05 * rows_n) * len(fs.CATS) * (1 + 0.3 * (sc - 1))) if a.bare else 23.5 + 0.9 * len(keys)
    fig = plt.figure(figsize=(width, height), facecolor=fs.SURFACE)
    top = (0.985 - 0.025 * (sc - 1)) if a.bare else 0.913 - 0.004 * nleg
    gs = fig.add_gridspec(len(fs.CATS), 4, left=0.165, right=0.985, top=top,
                          bottom=0.012 if a.bare else 0.045, wspace=0.12 + 0.12 * (sc - 1), hspace=0.80)
    for r, cat in enumerate(fs.CATS):
        for c, metric in enumerate(merged[cat]):
            ax = fig.add_subplot(gs[r, c])
            n = bars_panel(ax, cat, metric, merged, c == 0, colors)
            fs.panel_title(ax, fs.CATS[cat] if c == 0 else None, f"{fs.METRIC_LABEL.get(metric, metric)} · n = {n}")
    if not a.bare:
        fs.header(fig, 0.012, a.title, "Every FoldBench category metric of each run, next to the five methods in the "
                  "FoldBench paper (lDDT is stereochemistry-checked by OpenStructure)")
        fs.legend(fig, 0.012, top + 0.049)
        fig.text(0.012, 0.006, (a.note + " " if a.note else "") + fs.FOOT, fontsize=7.2, color=fs.MUTED, va="bottom",
                 wrap=True)
    fs.save(fig, a.out, a.stem)
    if not a.no_csv:
        print(f"  {a.out / a.stem}.csv")


if __name__ == "__main__":
    main()

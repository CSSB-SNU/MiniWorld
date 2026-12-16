"""Line plot of the FoldBench distogram contact metrics against the training epoch, from sh_scripts/fb_ap_analysis.py's analysis.json.

  python fb_ap_plot.py --out runs/v2.4.0_norestype/eval/foldbench_epoch_sweep [--title "v2.4.0 no-restype phase 1a"]

<out>/epoch_curve.png: row 1 AUROC, row 2 AP, one column per interface class; each point is the metric computed inside each interface,
then averaged over the class's interfaces (every interface counts equally). All panels of a row span the same metric range (each
centred on its own data), so a slope reads the same in every class. <out>/epoch_curve.csv: these numbers plus the pooled AUROC / AP,
near-miss AUROC, best F1, per-interface medians, ECE and the random baselines. Run it inside the analysis job (submit/analyze_fb_ap.sh).
"""

import argparse
import csv
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

CLASSES = {
    "protein_monomer": "Protein monomer",
    "protein_protein": "Protein–protein",
    "antibody_antigen": "Antibody–antigen",
    "protein_ligand": "Protein–ligand",
    "protein_dna": "Protein–DNA",
    "protein_rna": "Protein–RNA",
}
# light-mode tokens of the dataviz reference palette: categorical slot 2 for the line, ink and chart chrome
SURFACE, INK, INK2, MUTED, GRID, AXIS = (
    "#fcfcfb",
    "#0b0b0b",
    "#52514e",
    "#898781",
    "#e1e0d9",
    "#c3c2b7",
)
LINE = "#eb6834"
ROWS = (  # y label, key in analysis.json, smallest y-span of the row
    ("mean AUROC", "per_interface_auroc_mean", 0.06),
    ("mean AP", "per_interface_ap_mean", 0.15),
)
CSV_KEYS = (
    "per_interface_auroc_mean",
    "per_interface_ap_mean",
    "per_interface_auroc_median",
    "per_interface_ap_median",
    "auroc",
    "pooled_ap",
    "near_miss_auroc",
    "best_f1",
    "ece",
    "base_rate",
    "n_interfaces_with_both",
)

ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--title", default="v2.4.0 no-restype phase 1a")
args = ap.parse_args()

summary = json.loads((args.out / "analysis.json").read_text())
curves = {}  # class -> [(epoch, metrics)] sorted by epoch
for c in CLASSES:
    pts = [
        (int(m.group(1)), v)
        for k, v in summary.get(c, {}).items()
        if (m := re.fullmatch(r"ep(\d+)", k))
    ]
    if pts:
        curves[c] = sorted(pts, key=lambda x: x[0])
if not curves:
    raise SystemExit(f"no epNNN results in {args.out / 'analysis.json'}")

with open(args.out / "epoch_curve.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(("class", "epoch") + CSV_KEYS + ("per_interface_base_rate_mean",))
    for c, pts in curves.items():
        rand = summary[c].get("counts", {}).get("per_interface_base_rate_mean", math.nan)
        for e, v in pts:
            w.writerow(
                [c, e]
                + [round(v[k], 6) if isinstance(v[k], float) else v[k] for k in CSV_KEYS]
                + [round(rand, 6)]
            )

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2,
    }
)
cls = list(curves)
fig, axes = plt.subplots(
    2, len(cls), figsize=(3.2 * len(cls) + 0.6, 7.2), squeeze=False, facecolor=SURFACE
)
epochs = sorted({e for pts in curves.values() for e, _ in pts})
x0, x1 = epochs[0], epochs[-1]
xr = max(x1 - x0, 100)
for r, (label, key, min_span) in enumerate(ROWS):
    lohi = {
        c: (min(v[key] for _, v in pts), max(v[key] for _, v in pts))
        for c, pts in curves.items()
    }
    span = min(1.0, max(min_span, 1.35 * max(hi - lo for lo, hi in lohi.values())))
    for j, c in enumerate(cls):
        ax = axes[r][j]
        ax.set_facecolor(SURFACE)
        lo, hi = lohi[c]
        y0 = min(max((lo + hi - span) / 2, 0.0), 1.0 - span)
        ax.set_ylim(y0, y0 + span)
        xs = [e for e, _ in curves[c]]
        ys = [v[key] for _, v in curves[c]]
        ax.plot(
            xs,
            ys,
            color=LINE,
            lw=1.6,
            marker="o",
            ms=5.5,
            mfc=LINE,
            mec=SURFACE,
            mew=1.2,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=3,
            clip_on=False,
        )
        ax.annotate(
            f"{ys[-1]:.3f}",
            (xs[-1], ys[-1]),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=INK2,
        )
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.xaxis.set_major_locator(MultipleLocator(200))
        ax.xaxis.set_minor_locator(MultipleLocator(100))
        ax.set_xlim(x0 - 0.08 * xr, x1 + 0.2 * xr)
        ax.tick_params(length=3, width=0.8)
        ax.tick_params(which="minor", length=2, width=0.6)
        ax.set_xlabel("epoch", color=INK2)
        counts = summary[c].get("counts", {})
        if j == 0:
            ax.set_ylabel(label, color=INK, fontsize=10)
        if r == 0:
            ax.set_title(
                CLASSES[c],
                loc="left",
                fontsize=10.5,
                color=INK,
                fontweight="bold",
                pad=18,
            )
            ax.text(
                0,
                1.035,
                (
                    f"{counts.get('interfaces', '?')} chains · residues ≥ 24 apart"  # fb_distogram_ap.py --min-seq-sep
                    if c == "protein_monomer"
                    else f"{counts.get('interfaces', '?')} interfaces · {counts.get('targets', '?')} complexes"
                ),
                transform=ax.transAxes,
                fontsize=8,
                color=MUTED,
                va="bottom",
            )
        elif "per_interface_base_rate_mean" in counts:
            rand = counts["per_interface_base_rate_mean"]
            ax.text(
                0.02,
                0.04,
                f"random ≈ {rand:.2g}",
                transform=ax.transAxes,
                fontsize=7.5,
                color=MUTED,
                va="bottom",
            )

fig.text(
    0.012,
    0.975,
    f"FoldBench interface contacts across training · {args.title}",
    fontsize=13,
    color=INK,
    va="top",
    fontweight="bold",
)
fig.text(
    0.012,
    0.935,
    "Each point: AUROC or AP computed inside each interface (monomer: inside each chain, residues ≥ 24 apart in sequence), then"
    " averaged over all interfaces of that type (every interface counts equally).  Contact: representative atoms closer than 8 Å; score: predicted P(d < 8 Å) from the distogram; EMA weights, 4 recycles.",
    fontsize=8.5,
    color=INK2,
    va="top",
)
fig.text(
    0.012,
    0.012,
    "AUROC: 0.5 = random, 1 = perfect.   AP: 1 = perfect, random ≈ the interfaces' average contact rate (bottom left of each AP"
    " panel).   Panels in a row share one y-span.   One run per checkpoint, random MSA sampling: small wiggles can be noise.",
    fontsize=8,
    color=MUTED,
    va="bottom",
)
fig.subplots_adjust(
    left=0.055, right=0.985, top=0.81, bottom=0.12, wspace=0.32, hspace=0.55
)
fig.savefig(args.out / "epoch_curve.png", dpi=150, facecolor=SURFACE)
print(f"written {args.out / 'epoch_curve.png'} and {args.out / 'epoch_curve.csv'}")

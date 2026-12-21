"""Plots of a FoldBench scoring by psk's pipeline (scripts/foldbench_evaluate.py + scripts/foldbench_compare.py) and
sh_scripts/fb_score_extras.py: our model next to the published methods on the same interfaces.

  foldbench_headline.png             one panel per class with its headline metric (DockQ success, ligand success, TM-score)
  foldbench_all_metrics.png          every category metric of upstream task_score_summary.py, one panel each
  foldbench_lddt_geometry.png        lDDT per class, TM-score vs lDDT per monomer-protein target (ours vs AlphaFold 3),
                                     bad bonds per prediction (OpenStructure stereochemistry checks); texts from the data
  foldbench_plot_data.csv            every plotted value plus our mean of 25 (the table view of the figures)
  foldbench_monomer_protein_tm_lddt.csv   the per-target points of the scatter

Ours: "1 sample" = one arbitrary sample per interface, as foldbench_compare.py's ours@1 and upstream's "rank" summary (the
model has no confidence head); "best of 25" = upstream's 'best' rule, each metric's own best sample (an oracle upper bound,
from fb_score_extras.py). Published: the FoldBench paper's per-target scores (AlphaFold 3, Boltz-1, Chai-1, HelixFold 3,
Protenix), recomputed by foldbench_compare.py over the interfaces we scored, each method over the ones it has a score for.
Light-mode tokens of the dataviz reference palette; emphasis form: ours in orange (categorical slot 2, as the earlier
FoldBench AP plots), its oracle in a validated lighter step, the published methods in the de-emphasis gray.

Usage: fb_score_plot.py --eval-dir <foldbench_eval> --name <name> --out <figure dir> [--title ...]
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, PathPatch  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "sh_scripts")]
import fb_score_extras as fx  # noqa: E402
import foldbench_compare as fc  # noqa: E402

FONT_SCALE = 1.0
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
OURS, ORACLE, PUBLISHED = "#eb6834", "#f39a77", "#898781"
CATS = {
    "interface_protein_protein": "Protein–protein",
    "interface_antibody_antigen": "Antibody–antigen",
    "interface_protein_dna": "Protein–DNA",
    "interface_protein_rna": "Protein–RNA",
    "interface_protein_ligand": "Protein–ligand",
    "monomer_protein": "Monomer protein",
    "monomer_dna": "Monomer DNA",
    "monomer_rna": "Monomer RNA",
}
NA = {"interface_protein_dna", "interface_protein_rna"}
PUB = [("af3", "AlphaFold 3"), ("Boltz-1", "Boltz-1"), ("Chai-1", "Chai-1"), ("HF3", "HelixFold 3"), ("Protenix", "Protenix")]
# The one-arbitrary-prediction bar (psk's ours@1: FoldBench takes the first of 25 tied rows in the score file) is not plotted:
# the user found it too arbitrary. Its values stay in foldbench_plot_data.csv with the mean of the 25.
ROWS = [("ours_best", "This model: best of 25")] + [(p, p) for _, p in PUB]
ROW_Y = [0.0, 1.5, 2.5, 3.5, 4.5, 5.5]
LEGEND = [  # plain words: the user found "1 sample / oracle upper bound / top-ranked sample" unclear
    (ORACLE, "This model, the best of its 25 predictions, found by comparing each with the true structure (it has no "
             "confidence score to pick one itself): an upper limit, not a like-for-like comparison"),
    (PUBLISHED, "Other methods, the one prediction each method ranked first with its own confidence score "
                "(scores from the FoldBench paper)"),
]
HEADLINE = {c: "DockQ success %" for c in list(CATS)[:4]}
HEADLINE |= {"interface_protein_ligand": "RMSD<2 & lDDT-PLI>0.8 %"} | {c: "TM-score" for c in list(CATS)[5:]}
METRIC_LABEL = {
    "DockQ success %": "DockQ success (%)",
    "RMSD<2 & lDDT-PLI>0.8 %": "Success: RMSD < 2 Å and lDDT-PLI > 0.8 (%)",
    "iRMSD": "iRMSD (Å, lower is better)",
    "LRMSD": "LRMSD (Å, lower is better)",
    "RMSD": "RMSD (Å, lower is better)",
}
LOWER_BETTER = {"iRMSD", "LRMSD", "RMSD"}


# ----------------------------------------------------------------------------------------------------------------- data
def load(raw: Path):
    """values[cat][metric][source] -> (value, n interfaces); also ours' 1-sample rows per category and the paper rows."""
    paper = fc.load_paper()
    values: dict = {}
    firsts: dict = {}
    for cat in CATS:
        _, precs = paper[cat]
        ost, dq = raw / f"{cat}_ost.csv", raw / f"{cat}_dockqv2.csv"
        src = dq if (cat in NA and dq.exists()) else ost
        with src.open() as f:
            rows = list(csv.DictReader(f))
        if src is dq:  # as foldbench_compare.main: DockQ from DockQv2, lDDT from the OST csv
            with ost.open() as f:
                lddt_by = {(r["pdb_id"], r.get("seed"), r.get("sample")): r.get("lddt") for r in csv.DictReader(f)}
            for r in rows:
                r["lddt"] = lddt_by.get((r["pdb_id"], r.get("seed"), r.get("sample")))
        first, _ = fc.reduce_ours(rows, cat)
        keys = set(first)
        firsts[cat] = first
        v: dict = defaultdict(dict)
        for m, x in fc.category_metrics(list(first.values()), cat).items():
            v[m]["ours_1"] = (x, None)
        by_model = defaultdict(list)
        for r in precs:
            if fc.key_of(r, cat) in keys:
                by_model[r["model"]].append(r)
        for model, label in PUB:
            n = len({fc.key_of(r, cat) for r in by_model.get(model, [])})
            for m, x in fc.category_metrics(by_model.get(model, []), cat).items():
                v[m][label] = (x, n)
        extras, _ = fx.category(raw, cat)
        for m, mean, best, n in extras:
            v[m]["ours_mean25"] = (mean, n)
            v[m]["ours_best"] = (best, n)
            v[m]["ours_1"] = (v[m]["ours_1"][0], n)
        values[cat] = v
    return values, firsts, paper


def geometry_from_extras(path: Path) -> dict[str, tuple[float, float, float, float]]:
    """class -> (median bad bonds per prediction, mean, share between residues %, share of predictions with any %) from
    fb_score_extras' text output."""
    out = {}
    pat = re.compile(r"^\s+(\S+)\s+(\d+)\s+([\d.]+)%\s+(\d+) \(mean\s+(\d+)\)\s+([\d.]+)%")
    for line in path.read_text().splitlines():
        if (m := pat.match(line)) and m.group(1) in CATS:
            out[m.group(1)] = (float(m.group(4)), float(m.group(5)), float(m.group(6)), float(m.group(3)))
    return out


# ---------------------------------------------------------------------------------------------------------------- marks
def rbar(ax, y, v, h, color, r_pt=3.0, z=2):
    """Horizontal bar 0 -> v: square at the baseline, a 3 pt (4 px) rounded data end."""
    if v is None or not math.isfinite(v) or v <= 0:
        return
    bb = ax.get_window_extent()
    (xa, xb), (ya, yb) = ax.get_xlim(), ax.get_ylim()
    ppt = ax.figure.dpi / 72.0
    rx = min(r_pt * ppt * abs(xb - xa) / bb.width, v)
    ry = min(r_pt * ppt * abs(yb - ya) / bb.height, h / 2)
    k, lo, hi = 0.5523, y - h / 2, y + h / 2
    verts = [(0, lo), (v - rx, lo), (v - rx + k * rx, lo), (v, lo + ry - k * ry), (v, lo + ry), (v, hi - ry),
             (v, hi - ry + k * ry), (v - rx + k * rx, hi), (v - rx, hi), (0, hi), (0, lo)]
    codes = [MPath.MOVETO, MPath.LINETO] + [MPath.CURVE4] * 3 + [MPath.LINETO] + [MPath.CURVE4] * 3
    codes += [MPath.LINETO, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none", zorder=z))


def fmt(metric: str, v: float) -> str:
    return f"{v:.1f}" if metric.endswith("%") or metric in LOWER_BETTER else f"{v:.2f}"


def tip_label(ax, y, v, text, fill, size=None, weight="normal"):
    """Value at the bar tip; inside the bar end (white / near-black by fill) when it would not fit outside."""
    size = FONT_SCALE * 7.5 if size is None else size
    bb = ax.get_window_extent()
    xa, xb = ax.get_xlim()
    per_pt = (xb - xa) / bb.width * ax.figure.dpi / 72.0
    pad, width = 3 * per_pt, 0.62 * size * len(text) * per_pt
    if v + pad + width <= xb:
        ax.text(v + pad, y, text, va="center", ha="left", fontsize=size, color=INK, fontweight=weight, zorder=4)
    else:
        # white on any dark bar, not just the one orange it used to test for: with several run colours the near-black
        # label was being drawn inside a dark blue/green bar and could not be read (asked 2026-12-17)
        r, g, b = (int(str(fill).lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4))
        ink = "#ffffff" if (0.2126 * r + 0.7152 * g + 0.0722 * b) < 0.6 else INK
        ax.text(v - pad, y, text, va="center", ha="right", fontsize=size, color=ink, fontweight=weight, zorder=4)


def style(ax, xlim, xticks, ylabels: bool):
    ax.set_facecolor(SURFACE)
    ax.set_xlim(*xlim)
    ax.set_ylim(ROW_Y[-1] + 0.6, ROW_Y[0] - 0.6)
    ax.set_xticks(xticks)
    ax.set_yticks(ROW_Y)
    ax.set_yticklabels([lbl for _, lbl in ROWS] if ylabels else [])
    ax.tick_params(axis="y", length=0, pad=6, labelsize=FONT_SCALE * 8.5, labelcolor=INK2)
    ax.tick_params(axis="x", length=0, labelsize=FONT_SCALE * 7.5, labelcolor=MUTED)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.7, zorder=0)
    ax.axvline(0, color=AXIS, lw=0.8, zorder=1)


def scale_for(metric: str, vals: list[float]):
    if metric.endswith("%"):
        return (0, 100), [0, 20, 40, 60, 80, 100]
    if metric in LOWER_BETTER:
        top = max(vals) * 1.22
        step = 1 if top <= 6 else 2 if top <= 12 else 5 if top <= 30 else 10
        return (0, top), list(range(0, int(top) + 1, step))
    return (0, 1.0), [0, 0.2, 0.4, 0.6, 0.8, 1.0]


def bars_panel(ax, cat, metric, values, ylabels):
    v = values[cat][metric]
    pts = [v.get(src, (None, None))[0] for src, _ in ROWS]
    xlim, xticks = scale_for(metric, [p for p in pts if p is not None and math.isfinite(p)])
    style(ax, xlim, xticks, ylabels)
    for (src, _), y, p in zip(ROWS, ROW_Y, pts, strict=True):
        color = ORACLE if src == "ours_best" else PUBLISHED
        rbar(ax, y, p, 0.62, color)
        if src == "ours_best" and p is not None and math.isfinite(p):
            tip_label(ax, y, p, fmt(metric, p), color, weight="bold")
    return v.get("ours_best", (None, None))[1]


def panel_title(ax, top: str | None, sub: str):
    if top:
        ax.text(0, 1.16, top, transform=ax.transAxes, fontsize=FONT_SCALE * 10, color=INK, fontweight="bold", va="bottom")
    ax.text(0, 1.03, sub, transform=ax.transAxes, fontsize=FONT_SCALE * 8, color=INK2, va="bottom")


def legend(fig, x, y):
    fig.legend(handles=[Patch(color=c, label=t) for c, t in LEGEND], loc="upper left", bbox_to_anchor=(x, y), ncol=1,
               frameon=False, fontsize=FONT_SCALE * 8.5, labelcolor=INK2, handlelength=1.3, handleheight=0.9, labelspacing=0.45,
               borderaxespad=0)


def header(fig, x, title, subtitle):
    fig.text(x, 0.992, title, fontsize=FONT_SCALE * 13, color=INK, fontweight="bold", va="top")
    fig.text(x, 0.992 - 0.42 / fig.get_figheight(), subtitle, fontsize=FONT_SCALE * 8.5, color=INK2, va="top")


def save(fig, out: Path, stem: str):
    fig.savefig(out / f"{stem}.png", dpi=200, facecolor=SURFACE)  # PNG only: the user does not want PDFs
    plt.close(fig)
    print(f"  {out / stem}.png")


FOOT = ("Each target was predicted 25 times (5 seeds × 5 samples); single-prediction scores (psk's ours@1, an arbitrary one "
        "of the 25) and the 25-prediction mean are in foldbench_plot_data.csv. DockQ success = share of interfaces docked at least acceptably (DockQ ≥ 0.23; protein–DNA/RNA DockQ from "
        "DockQv2). Ligand success = ligand within 2 Å of its true pose and its protein contacts mostly right (lDDT-PLI > 0.8). "
        "TM-score = overall fold similarity (0–1). Other methods are scored on the same interfaces, each over the ones it has "
        "a score for. n = interfaces (monomers: targets) scored. Scoring: FoldBench's own code (OpenStructure 2.8.0).")


# -------------------------------------------------------------------------------------------------------------- figures
def fig_headline(values, out, title):
    fig = plt.figure(figsize=(15.5, 8.3), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 4, left=0.115, right=0.985, top=0.775, bottom=0.11, wspace=0.12, hspace=0.52)
    for i, cat in enumerate(CATS):
        ax = fig.add_subplot(gs[i // 4, i % 4])
        metric = HEADLINE[cat]
        n = bars_panel(ax, cat, metric, values, ylabels=i % 4 == 0)
        panel_title(ax, CATS[cat], f"{METRIC_LABEL.get(metric, metric)} · n = {n}")
    header(fig, 0.012, title, "FoldBench headline metric per class, next to the five methods in the FoldBench paper")
    legend(fig, 0.012, 0.912)
    fig.text(0.012, 0.012, FOOT, fontsize=FONT_SCALE * 7.2, color=MUTED, va="bottom", wrap=True)
    save(fig, out, "foldbench_headline")


def fig_all(values, out, title):
    metrics = {c: list(values[c]) for c in CATS}
    fig = plt.figure(figsize=(15.5, 22.0), facecolor=SURFACE)
    gs = fig.add_gridspec(8, 4, left=0.115, right=0.985, top=0.913, bottom=0.045, wspace=0.12, hspace=0.78)
    for r, cat in enumerate(CATS):
        for c, metric in enumerate(metrics[cat]):
            ax = fig.add_subplot(gs[r, c])
            n = bars_panel(ax, cat, metric, values, ylabels=c == 0)
            panel_title(ax, CATS[cat] if c == 0 else None, f"{METRIC_LABEL.get(metric, metric)} · n = {n}")
    header(fig, 0.012, title, "Every FoldBench category metric, next to the five methods in the FoldBench paper "
           "(lDDT is stereochemistry-checked by OpenStructure: see foldbench_lddt_geometry)")
    legend(fig, 0.012, 0.962)
    fig.text(0.012, 0.006, FOOT, fontsize=FONT_SCALE * 7.2, color=MUTED, va="bottom", wrap=True)
    save(fig, out, "foldbench_all_metrics")


def fig_lddt(values, raw, paper, geom, out, title):
    fig = plt.figure(figsize=(15.5, 5.9), facecolor=SURFACE)
    gs = fig.add_gridspec(1, 3, left=0.095, right=0.985, top=0.70, bottom=0.17, wspace=0.42, width_ratios=[1.15, 1, 1])
    cats = [c for c in CATS if c != "interface_protein_ligand"]
    ring = {"edgecolors": SURFACE, "linewidths": 1.2}

    # (a) lDDT per class: ours vs the published methods
    ax = fig.add_subplot(gs[0, 0])
    ax.set_facecolor(SURFACE)
    for i, cat in enumerate(cats):
        v = values[cat]["lDDT"]
        pub = [v[p][0] for _, p in PUB if v.get(p, (None,))[0] is not None]
        ax.scatter(pub, [i] * len(pub), s=46, color=PUBLISHED, zorder=3, **ring)
        o = v["ours_best"][0]
        ax.scatter([o], [i], s=46, color=ORACLE, zorder=4, **ring)
        # above the dot: beside it, the label can land on a published dot once ours is inside their range (epoch 100)
        ax.text(o, i - 0.2, f"{o:.2f}", ha="center", va="bottom", fontsize=FONT_SCALE * 7.5, color=INK, fontweight="bold", zorder=5)
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels([CATS[c] for c in cats])
    ax.set_ylim(len(cats) - 0.5, -0.6)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    _chrome(ax, grid_axis="x")
    panel_title(ax, "lDDT per class", "This model (best of its 25) vs the five other methods")

    # (b) monomer protein: TM-score vs lDDT per target, ours vs AlphaFold 3
    ax = fig.add_subplot(gs[0, 1])
    ax.set_facecolor(SURFACE)
    d = pd.read_csv(raw / "monomer_protein_ost.csv")  # per target: its highest-lDDT prediction of the 25, with its TM
    d = d[d["lddt"].notna() & d["tm_score"].notna()]
    b = d.loc[d.groupby("pdb_id")["lddt"].idxmax()]
    ours = list(zip(b["tm_score"], b["lddt"], b["pdb_id"], b["seed"], b["sample"], strict=True))
    af3 = {}
    for r in paper["monomer_protein"][1]:
        if r["model"] == "af3":
            t, l = fc.fnum(r.get("tm-score", r.get("tm_score"))), fc.fnum(r.get("lddt"))
            if t is not None and l is not None:
                af3[r["pdb_id"]] = (t, l)
    ax.scatter([t for t, _ in af3.values()], [l for _, l in af3.values()], s=30, color=PUBLISHED, zorder=3,
               edgecolors=SURFACE, linewidths=0.7)
    ax.scatter([o[0] for o in ours], [o[1] for o in ours], s=30, color=ORACLE, zorder=4, edgecolors=SURFACE,
               linewidths=0.7)
    mo = (np.median([o[0] for o in ours]), np.median([o[1] for o in ours]))
    ma = (np.median([t for t, _ in af3.values()]), np.median([l for _, l in af3.values()]))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("TM-score (global fold)", fontsize=FONT_SCALE * 8, color=INK2)
    ax.set_ylabel("lDDT (stereochemistry-checked)", fontsize=FONT_SCALE * 8, color=INK2)
    _chrome(ax, grid_axis="both")
    panel_title(ax, "Monomer protein: global fold vs lDDT",
                f"Per target: this model's highest-lDDT prediction of 25 vs AlphaFold 3 (n = {len(ours)})\n"
                f"Median TM-score / lDDT: this model {mo[0]:.2f} / {mo[1]:.2f}, AlphaFold 3 {ma[0]:.2f} / {ma[1]:.2f}")
    with (out / "foldbench_monomer_protein_tm_lddt.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pdb_id", "ours_best_lddt", "ours_tm_score_of_that_prediction", "ours_seed", "ours_sample",
                    "af3_tm_score", "af3_lddt"])
        for t, l, p, s, k in sorted(ours, key=lambda x: x[2]):
            a = af3.get(p, (None, None))
            w.writerow([p, l, t, s, k, a[0], a[1]])

    # (c) bad bonds per prediction (OpenStructure stereochemistry checks), ours only
    ax = fig.add_subplot(gs[0, 2])
    ax.set_facecolor(SURFACE)
    gc = [c for c in cats if c in geom]
    top = max(max(geom[c][0] for c in gc) * 1.25, 10.0)  # at least 0-10: medians of 0-2 must not fill the panel
    ax.set_xlim(0, top)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # counts
    ax.set_ylim(len(gc) - 0.5, -0.6)
    ax.set_yticks(range(len(gc)))
    ax.set_yticklabels([CATS[c] for c in gc])
    _chrome(ax, grid_axis="x")
    for i, c in enumerate(gc):
        rbar(ax, i, geom[c][0], 0.62, ORACLE)
        tip_label(ax, i, geom[c][0], f"{geom[c][0]:.0f}", ORACLE)
    lo, hi = min(geom[c][2] for c in gc), max(geom[c][2] for c in gc)
    alo, ahi = min(geom[c][3] for c in gc), max(geom[c][3] for c in gc)
    ax.set_xlabel("over-long bonds per predicted structure (median)", fontsize=FONT_SCALE * 8, color=INK2)
    panel_title(ax, "Over-long bonds per prediction",
                f"{alo:g}–{ahi:g}% of predictions have at least one; {lo:.0f}–{hi:.0f}% of these\n"
                "bonds join consecutive residues (peptide C–N, nucleic O3′–P)")

    header(fig, 0.012, title, "lDDT next to the global fold and the local geometry: OpenStructure removes residues with "
           "bad bonds, angles or clashes before computing lDDT; DockQ, TM-score and RMSD use the full model")
    fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=7, color=ORACLE,
                               label="This model, the best of its 25 predictions (right panel: all 25)"),
                        Line2D([], [], ls="", marker="o", ms=7, color=PUBLISHED,
                               label="Other methods, the prediction each ranked first (middle panel: AlphaFold 3 only)")],
               loc="upper left", bbox_to_anchor=(0.012, 0.86), ncol=2, frameon=False, fontsize=FONT_SCALE * 8.5, labelcolor=INK2,
               borderaxespad=0, handletextpad=0.4, columnspacing=1.6)
    fig.text(0.012, 0.012, "lDDT here is OpenStructure's stereochemistry-checked lDDT, the number FoldBench reports for "
             "every method: residues with a bond, angle or clash far outside tolerance are removed first. Bad bonds from "
             f"the per-prediction OpenStructure results (model_bad_bonds); {alo:g}–{ahi:g}% of predictions have at least one.",
             fontsize=FONT_SCALE * 7.2, color=MUTED, va="bottom", wrap=True)
    save(fig, out, "foldbench_lddt_geometry")


def _chrome(ax, grid_axis):
    ax.tick_params(length=0, labelsize=FONT_SCALE * 7.5, labelcolor=INK2)
    ax.tick_params(axis="y", labelsize=FONT_SCALE * 8.5)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, lw=0.7, zorder=0)
    ax.axvline(0, color=AXIS, lw=0.8, zorder=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", default="MiniWorld v2.4.0 no-restype, phase 2a (epoch 200) on FoldBench")
    args = ap.parse_args()
    raw = args.eval_dir / args.name / "raw"
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})

    values, firsts, paper = load(raw)
    with (args.out / "foldbench_plot_data.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "metric", "source", "value", "n_interfaces"])
        for cat in CATS:
            for m, by_src in values[cat].items():
                for src in ["ours_1", "ours_mean25", "ours_best"] + [p for _, p in PUB]:
                    x, n = by_src.get(src, (None, None))
                    name = {"ours_1": "this model, 1 sample", "ours_mean25": "this model, mean of 25",
                            "ours_best": "this model, best of 25 (oracle)"}.get(src, src)
                    w.writerow([cat, m, name, "" if x is None else round(x, 4), "" if n is None else n])
    geom = geometry_from_extras(args.eval_dir / f"extras_{args.name}.txt")
    print(f"writing figures to {args.out}")
    fig_headline(values, args.out, args.title)
    fig_all(values, args.out, args.title)
    fig_lddt(values, raw, paper, geom, args.out, args.title)
    print(f"  {args.out / 'foldbench_plot_data.csv'}, {args.out / 'foldbench_monomer_protein_tm_lddt.csv'}")


if __name__ == "__main__":
    main()

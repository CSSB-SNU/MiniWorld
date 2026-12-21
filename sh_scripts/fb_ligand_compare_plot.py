"""Protein-ligand FoldBench success of two OR MORE runs, split into its two conditions (asked 2026-12-10: "why success rate of protein-ligand so low
even though it has high lddt-lp and lddt-pli?").

FoldBench's ligand success needs BOTH ligand RMSD < 2 A (ligand placed in its true pose, after superposing the pocket) AND lDDT-PLI > 0.8
(the protein-ligand contacts right). lDDT-LP scores only the pocket's protein atoms, so it can be high with the ligand in the wrong place.
Reads <eval_dir>/<name>/raw/interface_protein_ligand_ost.csv of each run (one row per interface x sample). Writes:
  <stem>.png   left two panels: every sample's ligand RMSD vs lDDT-PLI per run (success box shaded);
               right: share of samples / interfaces passing each condition per run (all samples, and best of 25 per interface)
  <stem>.csv   the plotted shares and medians; <stem>_paired.txt the per-interface best-of-25 success of the two runs side by side
Colours: dataviz reference palette, light mode, categorical slots 1 and 2 (blue #2a78d6 first run, orange #eb6834 second run). PNG only.

usage: fb_ligand_compare_plot.py --run <eval_dir> <name> <label> --run <eval_dir> <name> <label> --out <dir> [--stem ...] [--title ...]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # dataviz categorical slots, in run order
FONT_SCALE = 1.0
INK, MUTED, GRID, BG = "#1f1f1f", "#6b6b6b", "#e4e2dc", "#fcfbf9"
KEY = ["pdb_id", "native_chain_id_1", "native_chain_id_2", "ligand_id"]


def load(eval_dir: Path, name: str) -> pd.DataFrame:
    d = pd.read_csv(eval_dir / name / "raw/interface_protein_ligand_ost.csv")
    d = d.dropna(subset=["rmsd", "lddt-pli"])
    d["ok_rmsd"] = d["rmsd"] < 2.0
    d["ok_pli"] = d["lddt-pli"] > 0.8
    d["ok"] = d["ok_rmsd"] & d["ok_pli"]
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=3, action="append", required=True, metavar=("EVAL_DIR", "NAME", "LABEL"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stem", default="foldbench_ligand_compare")
    ap.add_argument("--title", default="Protein–ligand: why the success rate differs")
    ap.add_argument("--note", default="")
    ap.add_argument("--font-scale", type=float, default=1.0,
                    help="multiply every text size in the figure by this (asked 2026-12-17)")
    ap.add_argument("--bare", action="store_true",
                    help="panels only: no title, no subtitle, no footnote, and no csv/txt written (asked 2026-12-17)")
    ap.add_argument("--colors", nargs="+", default=None,
                    help="one colour per run, to keep a run's colour the same as in the other figures "
                         "(default: the palette order blue, orange, aqua, yellow)")
    a = ap.parse_args()
    globals()["FONT_SCALE"] = a.font_scale
    if a.colors:
        COLORS[: len(a.colors)] = a.colors
    assert len(a.run) >= 2, "at least two runs"
    runs = [(lab, load(Path(e), n)) for e, n, lab in a.run]
    common = set.intersection(*(set(map(tuple, d[KEY].values)) for _, d in runs))
    runs = [(lab, d[[tuple(r) in common for r in d[KEY].values]].copy()) for lab, d in runs]

    rows, best = [], []
    for lab, d in runs:
        g = d.groupby(KEY)
        b = pd.DataFrame({"ok_rmsd": g["ok_rmsd"].any(), "ok_pli": g["ok_pli"].any(), "ok": g["ok"].any()})
        best.append(b["ok"].rename(lab))
        rows.append(
            dict(
                run=lab, interfaces=len(b), samples=len(d),
                samples_rmsd_lt2=100 * d.ok_rmsd.mean(), samples_pli_gt08=100 * d.ok_pli.mean(), samples_both=100 * d.ok.mean(),
                best25_rmsd_lt2=100 * b.ok_rmsd.mean(), best25_pli_gt08=100 * b.ok_pli.mean(), best25_both=100 * b.ok.mean(),
                median_rmsd=d.rmsd.median(), median_lddt_pli=d["lddt-pli"].median(), median_lddt_lp=d["lddt-lp"].median(),
            )
        )
    tab = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.bare:
        tab.to_csv(a.out / f"{a.stem}.csv", index=False, float_format="%.4f")
    pb = pd.concat(best, axis=1)
    l0 = pb.columns[0]
    with open(os.devnull if a.bare else a.out / f"{a.stem}_paired.txt", "w") as f:
        f.write(f"best-of-25 ligand success per interface ({len(pb)} interfaces scored in every run)\n")
        for l1 in pb.columns[1:]:  # the first run against each other run
            f.write(f"\n{l0} vs {l1}\n")
            w = max(len(l0), len(l1)) + 2  # the labels can be long: pad to the longest so the counts line up
            f.write(f"  {'both succeed':<{w + 5}}{int((pb[l0] & pb[l1]).sum())}\n")
            f.write(f"  only {l0:<{w}}{int((pb[l0] & ~pb[l1]).sum())}\n")
            f.write(f"  only {l1:<{w}}{int((~pb[l0] & pb[l1]).sum())}\n")
            f.write(f"  {'neither':<{w + 5}}{int((~pb[l0] & ~pb[l1]).sum())}\n")
        f.write("\n")
        f.write(tab.to_string(index=False, float_format=lambda v: f"{v:.2f}") + "\n")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FONT_SCALE * 10, "axes.edgecolor": GRID, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    n_run = len(runs)
    # the text is in points, so a larger --font-scale needs a larger canvas and more margin or the panel titles clip
    sc = max(1.0, a.font_scale)
    fig = plt.figure(figsize=((5.9 * n_run + 5.2) * (1 + 0.55 * (sc - 1)), 6.2 * (1 + 0.5 * (sc - 1))), facecolor=BG)
    gs = fig.add_gridspec(1, n_run + 1, left=0.05, right=0.98,
                          top=(0.90 - 0.09 * (sc - 1)) if a.bare else 0.74,
                          bottom=(0.075 + 0.05 * (sc - 1)) if a.bare else 0.17, wspace=0.28,
                          width_ratios=[1] * n_run + [1.25])
    for i, (lab, d) in enumerate(runs):
        ax = fig.add_subplot(gs[0, i], facecolor=BG)
        ax.add_patch(plt.Rectangle((0, 0.8), 2, 0.2, color=COLORS[i], alpha=0.10, lw=0, zorder=0))
        ax.scatter(d.rmsd.clip(upper=20), d["lddt-pli"], s=3, alpha=0.18, color=COLORS[i], lw=0, rasterized=True)
        ax.axvline(2, color=MUTED, lw=1, ls="--")
        ax.axhline(0.8, color=MUTED, lw=1, ls="--")
        ax.set_xlim(0, 20)
        ax.set_ylim(0, 1)
        ax.set_xlabel("ligand RMSD (Å; > 20 shown at 20)")
        if i == 0:
            ax.set_ylabel("lDDT-PLI (protein–ligand contacts)")
        r = tab.iloc[i]
        ax.set_title(f"{lab}\n", loc="left", fontsize=FONT_SCALE * 11.5, fontweight="bold", color=COLORS[i])
        # --bare drops it: wrapped it runs into the run's own title, and the tailored figure carries no explanations
        if not a.bare:
            ax.text(0, 1.015, f"every sample (n = {int(r.samples):,}); median RMSD {r.median_rmsd:.1f} Å, lDDT-PLI "
                    f"{r.median_lddt_pli:.2f}, lDDT-LP {r.median_lddt_lp:.2f}", transform=ax.transAxes,
                    fontsize=FONT_SCALE * 8.5, color=MUTED, va="bottom")
        ax.text(1.0, 0.97, f"success box\n{r.samples_both:.1f}% of samples", fontsize=FONT_SCALE * 8.5, color=INK, va="top")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    ax = fig.add_subplot(gs[0, n_run], facecolor=BG)
    groups = [("RMSD < 2 Å", "rmsd_lt2"), ("lDDT-PLI > 0.8", "pli_gt08"), ("both = success", "both")]
    y = np.arange(len(groups)) * (1.4 * n_run + 1.8)
    h = 0.62
    for i, (lab, _) in enumerate(runs):
        r = tab.iloc[i]
        for j, (_, k) in enumerate(groups):
            yy = y[j] + i * 1.4
            ax.barh(yy, r[f"best25_{k}"], h, color=COLORS[i], alpha=0.38)
            ax.barh(yy, r[f"samples_{k}"], h, color=COLORS[i])
            ax.text(r[f"best25_{k}"] + 1, yy, f"{r[f'samples_{k}']:.1f} / {r[f'best25_{k}']:.1f}", va="center", fontsize=FONT_SCALE * 8.5, color=INK)
    ax.set_yticks(y + 0.7 * (n_run - 1), [g for g, _ in groups])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("%")
    ax.set_title("Share passing each condition\n", loc="left", fontsize=FONT_SCALE * 11.5, fontweight="bold")
    if not a.bare:
        ax.text(0, 1.015, "dark: one random sample (all samples) · light: best of 25 per interface · labels: dark / light",
                transform=ax.transAxes, fontsize=FONT_SCALE * 8.5, color=MUTED, va="bottom")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    if not a.bare:
        fig.text(0.05, 0.95, a.title, fontsize=FONT_SCALE * 15, fontweight="bold")
        fig.text(0.05, 0.895, "FoldBench ligand success = ligand RMSD < 2 Å AND lDDT-PLI > 0.8. lDDT-LP scores only the pocket's protein atoms, so it "
                 "stays high when the pocket is right but the ligand is placed wrong.", fontsize=FONT_SCALE * 10, color=MUTED)
        fig.text(0.05, 0.03, f"{len(common)} interfaces scored in every run; 25 predictions each (5 seeds × 5 samples). Ligand RMSD after "
                 f"superposing the pocket (OpenStructure 2.8.0, FoldBench's own code). {a.note}", fontsize=FONT_SCALE * 8.5,
                 color=MUTED, wrap=True)
    fig.savefig(a.out / f"{a.stem}.png", dpi=200, facecolor=BG)
    print(f"wrote {a.out / (a.stem + '.png')}" + ("" if a.bare else f", {a.stem}.csv, {a.stem}_paired.txt"))


if __name__ == "__main__":
    main()

"""ONE figure with every FoldBench class and metric of two (or more) runs side by side (asked 2026-12-16: "why don't you put every all
metric png in one plot? i want to keep it simple").

Replaces the per-class <prefix>_all_metrics.png files of fb_paired_compare_plot.py with a single grid: one ROW per class, one COLUMN per
metric of that class, two bars per panel (one per run). Each bar is the run's BEST of its 25 predictions per interface, averaged over
interfaces; the lighter bar behind it is the AVERAGE of the 25 (the expected score of one random prediction). Values are printed at the
bar foot, as in the user's reference style.

Classes and metrics (interfaces are the unit, monomers the target):
  protein-protein / antibody-antigen / protein-DNA / protein-RNA   DockQ success % (DockQ >= 0.23), iRMSD, LRMSD, lDDT
      DockQ of the two nucleic classes is taken from <cls>_dockqv2.csv (upstream puts it there, not in <cls>_ost.csv); iRMSD/LRMSD too,
      and lDDT from the ost file.
  protein-ligand                                                   success % (RMSD < 2 A AND lDDT-PLI > 0.8), lDDT-PLI, lDDT-LP, RMSD
  monomer protein                                                  lDDT, TM-score, GDT-TS, RMSD
"best" means the max over the 25 for a score and the min for a distance (RMSD/iRMSD/LRMSD), per interface, metric by metric -- upstream's
own 'best' rule, so it is an oracle upper bound, not a like-for-like number.
Colours: dataviz reference palette, categorical slots 1 and 2 (blue #2a78d6, orange #eb6834). PNG only.

    $MW_PY sh_scripts/fb_all_metrics_one.py --run <run_dir> <label> --run <run_dir> <label> --out <dir> [--stem foldbench_all_metrics_compare]
<run_dir> is <eval dir>/foldbench_eval/<name> (the directory that holds raw/).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = ["#2a78d6", "#eb6834"]
INK, MUTED, GRID, BG = "#1f1f1f", "#6b6b6b", "#e4e2dc", "#fcfbf9"
IKEY = ["pdb_id", "interface_chain_id_1", "interface_chain_id_2"]
NKEY = ["pdb_id", "native_chain_id_1", "native_chain_id_2", "ligand_id"]

# class -> (row title, key columns, [(label, column, lower_is_better, success threshold or None)])
CLASSES = [
    ("interface_protein_protein", "Protein–protein", IKEY, None),
    ("interface_antibody_antigen", "Antibody–antigen", IKEY, None),
    ("interface_protein_dna", "Protein–DNA", IKEY, "dockqv2"),
    ("interface_protein_rna", "Protein–RNA", IKEY, "dockqv2"),
    ("interface_protein_ligand", "Protein–ligand", NKEY, "ligand"),
    ("monomer_protein", "Monomer protein", ["pdb_id"], "monomer"),
]
DOCKQ = [("DockQ success %", "dockq_score", False, 0.23), ("iRMSD (Å)", "irmsd", True, None),
         ("LRMSD (Å)", "lrmsd", True, None), ("lDDT", "lddt", False, None)]
LIGAND = [("success % (RMSD<2 & lDDT-PLI>0.8)", "_ok", False, 0.5), ("lDDT-PLI", "lddt-pli", False, None),
          ("lDDT-LP", "lddt-lp", False, None), ("RMSD (Å)", "rmsd", True, None)]
MONOMER = [("lDDT", "lddt", False, None), ("TM-score", "tm_score", False, None),
           ("GDT-TS", "gdt_ts", False, None), ("RMSD (Å)", "rmsd", True, None)]


def load(run: Path, cls: str, kind: str | None) -> tuple[pd.DataFrame, list]:
    df = pd.read_csv(run / "raw" / f"{cls}_ost.csv")
    if kind == "dockqv2":  # upstream scores DockQ of the nucleic interfaces separately
        d2 = pd.read_csv(run / "raw" / f"{cls}_dockqv2.csv")
        keep = [c for c in ("dockq_score", "irmsd", "lrmsd") if c in d2.columns]
        df = df.drop(columns=[c for c in keep if c in df.columns]).merge(
            d2[[*IKEY, "seed", "sample", *keep]], on=[*IKEY, "seed", "sample"], how="left")
        return df, DOCKQ
    if kind == "ligand":
        df["_ok"] = ((df["rmsd"] < 2.0) & (df["lddt-pli"] > 0.8)).astype(float)
        return df, LIGAND
    if kind == "monomer":
        return df, MONOMER
    return df, DOCKQ


def stats(df: pd.DataFrame, key: list, col: str, lower: bool, thr: float | None) -> tuple[float, float, int]:
    """(best of the 25 averaged over interfaces, average of the 25 averaged over interfaces, n interfaces)."""
    d = df.dropna(subset=[col])
    if d.empty:
        return float("nan"), float("nan"), 0
    key = [c for c in key if c in d.columns]
    v = d.groupby(key)[col]
    if thr is not None:  # a success rate: per interface, did ANY / what share of the 25 pass
        ok = (d[col] >= thr).astype(float) if not lower else (d[col] <= thr).astype(float)
        g = ok.groupby([d[k] for k in key])
        return 100 * g.max().mean(), 100 * g.mean().mean(), g.ngroups
    best = v.min() if lower else v.max()
    return float(best.mean()), float(v.mean().mean()), v.ngroups


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=2, action="append", required=True, metavar=("RUN_DIR", "LABEL"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stem", default="foldbench_all_metrics_compare")
    ap.add_argument("--title", default="FoldBench, every class and metric: two runs side by side")
    ap.add_argument("--note", default="")
    a = ap.parse_args()

    rows, panels = [], []
    for cls, what, key, kind in CLASSES:
        loaded = []
        for d, label in a.run:
            try:
                df, metrics = load(Path(d), cls, kind)
            except FileNotFoundError:
                df, metrics = None, None
            loaded.append((label, df, metrics))
        if any(df is None for _, df, _ in loaded):
            print(f"  {cls}: missing raw csv in one run, skipped")
            continue
        metrics = loaded[0][2]
        cells = []
        for mlabel, col, lower, thr in metrics:
            vals = []
            for label, df, _ in loaded:
                b, m, n = stats(df, key, col, lower, thr)
                vals.append((label, b, m, n))
                rows.append(dict(cls=what, metric=mlabel, run=label, best_of_25=b, mean_of_25=m, n=n))
            cells.append((mlabel, vals))
        panels.append((what, cells))

    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out / f"{a.stem}.csv", index=False, float_format="%.4f")

    nrow, ncol = len(panels), max(len(c) for _, c in panels)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 2.5 * nrow), facecolor=BG, squeeze=False)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.885, bottom=0.075, hspace=0.75, wspace=0.22)
    for r, (what, cells) in enumerate(panels):
        for c in range(ncol):
            ax = axes[r][c]
            ax.set_facecolor(BG)
            if c >= len(cells):
                ax.axis("off")
                continue
            mlabel, vals = cells[c]
            x = np.arange(len(vals))
            for i, (_, best, mean, _) in enumerate(vals):
                # Solid bar = the average of the 25; a line across it = the best of the 25. A line (not a second bar) because for a
                # distance metric the best is SMALLER than the average, so a pale bar behind would be hidden by the solid one.
                ax.bar(x[i], mean, 0.62, color=COLORS[i % 2], zorder=2)
                ax.hlines(best, x[i] - 0.33, x[i] + 0.33, color=INK, lw=2.0, zorder=4)
                top = max(v for v in (best, mean) if v == v)
                ax.text(x[i], top, f"  {mean:.2f} / {best:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK)
            ax.set_xticks(x, ["" for _ in vals])
            ax.set_title(f"{mlabel} · n = {vals[0][3]}", fontsize=8.5, color=MUTED, loc="left", pad=3)
            if c == 0:
                ax.set_ylabel(what, fontsize=10.5, fontweight="bold", color=INK)
            ax.margins(y=0.3)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[i % 2]) for i in range(len(a.run))]
    fig.legend(handles, [lab for _, lab in a.run], loc="upper left", bbox_to_anchor=(0.065, 0.945),
               ncol=len(a.run), frameon=False, fontsize=10)
    fig.text(0.065, 0.965, a.title, fontsize=15, fontweight="bold")
    fig.text(0.065, 0.905, "Solid bar: the average of the 25 predictions (what one random prediction scores). Black line across it: the best of "
             "the 25, picked per interface against the true structure (an oracle upper limit). Labels: average / best. For iRMSD, LRMSD and "
             "RMSD lower is better, so the line sits BELOW the bar top.", fontsize=8.5, color=MUTED)
    fig.text(0.065, 0.018, a.note, fontsize=7.5, color=MUTED, wrap=True)
    fig.savefig(a.out / f"{a.stem}.png", dpi=190, facecolor=BG)
    print(f"wrote {a.out / (a.stem + '.png')} and {a.stem}.csv")


if __name__ == "__main__":
    main()

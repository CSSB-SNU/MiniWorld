"""noRestype minus each baseline, from the all-metrics comparison csv, as Markdown to paste into Notion (2026-12-18).

Reads the foldbench_all_metrics_compare.csv that sh_scripts/fb_all_metrics_runs.py writes beside its figure (one row
per category, metric and source; value is what the bar shows) and prints one row per category and metric:

    noRestype | Baseline | diff | Baseline (w/o distill) | diff | n targets

diff is noRestype - that run. The arrow reads the metric's own direction: RMSD, iRMSD and LRMSD are lower-is-better,
everything else higher-is-better.

    python -I sh_scripts/fb_diff_table.py <figure dir>/foldbench_all_metrics_compare.csv [-o out.md]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

OURS = "Ours: pf8 mix D, epoch 100 (FP32)"
BASE = "Baseline"
NODIST = "Mix A, epoch 100"
LOWER_BETTER = {"RMSD", "iRMSD", "LRMSD"}
# the order the figure draws them in
CATS = ["Protein–protein", "Antibody–antigen", "Protein–DNA", "Protein–RNA", "Protein–ligand",
        "Monomer protein", "Monomer DNA", "Monomer RNA"]
METRICS = ["DockQ success %", "iRMSD", "LRMSD", "lDDT", "RMSD<2 & lDDT-PLI>0.8 %", "lDDT-PLI", "lDDT-LP", "RMSD",
           "TM-score", "GDT-TS"]
NAME = {"RMSD<2 & lDDT-PLI>0.8 %": "Ligand success %"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=None)
    a = ap.parse_args()

    d = pd.read_csv(a.csv)
    v = d.pivot_table(index=["category", "metric"], columns="source", values="value")
    n = d.pivot_table(index=["category", "metric"], columns="source", values="n")
    out = ["| Category | Metric | noRestype | Baseline | Δ vs baseline | Baseline (w/o distill) | "
           "Δ vs w/o distill | Targets |",
           "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for c in CATS:
        for m in METRICS:
            if (c, m) not in v.index:
                continue
            r = v.loc[(c, m)]
            o = r.get(OURS)
            if pd.isna(o):
                continue
            dec = 1 if "%" in m else 2
            lower = m in LOWER_BETTER
            cells = [c, NAME.get(m, m), f"{o:.{dec}f}"]
            for other in (BASE, NODIST):
                x = r.get(other)
                if pd.isna(x):
                    cells += ["—", "—"]
                    continue
                diff = o - x
                better = (diff < 0) if lower else (diff > 0)
                mark = "=" if round(diff, dec) == 0 else ("✅" if better else "🔻")
                cells += [f"{x:.{dec}f}", f"{diff:+.{dec}f} {mark}"]
            nt = n.loc[(c, m)].get(OURS)
            cells.append("—" if pd.isna(nt) else f"{nt:.0f}")
            out.append("| " + " | ".join(cells) + " |")
    text = "\n".join(out)
    print(text)
    if a.out:
        a.out.write_text(text + "\n")
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()

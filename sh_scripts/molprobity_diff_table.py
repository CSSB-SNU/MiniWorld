"""noRestype minus each baseline, as a Markdown table to paste into Notion (asked 2026-12-18).

Reads the molprobity_summary.csv that sh_scripts/molprobity_plot.py writes (mean_over_targets: the mean over the
targets a class keeps, the same number printed at each bar's foot) and prints one row per metric and class:

    noRestype | Baseline | diff | Baseline (w/o distill) | diff | GT

diff is noRestype - that run, so a NEGATIVE diff is noRestype ahead on every metric here except Ramachandran
favoured %, where higher is better; the arrow column says which way each row went for noRestype.

    python -I sh_scripts/molprobity_diff_table.py <figure dir>/molprobity_summary.csv [-o out.md]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# metric -> (printed name, decimals, higher is better)
METRICS = {
    "clashscore": ("Clashscore", 1, False),
    "molprobity_score": ("MolProbity score", 2, False),
    "rama_favored_pct": ("Ramachandran favoured %", 2, True),
    "rama_outlier_pct": ("Ramachandran outliers %", 2, False),
    "rota_outlier_pct": ("Rotamer outliers %", 2, False),
    "cbeta_outlier_pct": ("C-beta deviation outliers %", 2, False),
}
CLASSES = {"monomer_protein": "Monomer protein", "protein_protein": "Protein–protein",
           "antibody_antigen": "Antibody–antigen", "protein_ligand": "Protein–ligand",
           "protein_dna": "Protein–DNA", "protein_rna": "Protein–RNA",
           "monomer_dna": "Monomer DNA", "monomer_rna": "Monomer RNA"}
OURS, BASE, NODIST, GT = "ep100", "base100", "base100_nodistill", "gt"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=None, help="also write the Markdown here")
    a = ap.parse_args()

    w = pd.read_csv(a.csv).pivot_table(index=["metric", "cls"], columns="run", values="mean_over_targets")
    out = ["| Metric | Class | noRestype | Baseline | Δ vs baseline | Baseline (w/o distill) | "
           "Δ vs w/o distill | Ground truth |",
           "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for m, (mname, dec, higher) in METRICS.items():
        for c, cname in CLASSES.items():
            if (m, c) not in w.index:
                continue
            r = w.loc[(m, c)]
            o = r.get(OURS)
            if pd.isna(o):
                continue
            cells = [mname, cname, f"{o:.{dec}f}"]
            for other in (BASE, NODIST):
                v = r.get(other)
                if pd.isna(v):
                    cells += ["—", "—"]
                    continue
                d = o - v
                better = (d > 0) if higher else (d < 0)
                mark = "✅" if abs(d) > 0 and better else ("🔻" if abs(d) > 0 else "=")
                cells += [f"{v:.{dec}f}", f"{d:+.{dec}f} {mark}"]
            g = r.get(GT)
            cells.append("—" if pd.isna(g) else f"{g:.{dec}f}")
            out.append("| " + " | ".join(cells) + " |")
    text = "\n".join(out)
    print(text)
    if a.out:
        a.out.write_text(text + "\n")
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()

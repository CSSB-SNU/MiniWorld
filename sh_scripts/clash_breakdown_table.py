"""Aggregate sh_scripts/clash_breakdown.py into a per-run, per-class table (asked 2026-12-18).

Joins clash_breakdown.csv (one row per structure) to index.csv (cls, run, file) and reports, per class and run:
the mean clashscore of the sampled structures, the mean number of clashes, and what share of the clashes falls in
each bucket -- intra-residue, adjacent (i, i+-1), intra-chain (same chain, further apart), inter-chain (between two
chains, i.e. the interface). The last columns give each bucket's share of the clashscore (share x clashscore), which
is what answers "where did the extra clashes come from".

    python -I sh_scripts/clash_breakdown_table.py <dir> [-o out.md]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

BUCKETS = ["intra_residue", "adjacent", "intra_chain", "inter_chain"]
RUNS = {"noRestype": "noRestype", "baseline": "Baseline", "nodistill": "Baseline (w/o distill)"}
CLS = {"protein_protein": "Protein–protein", "protein_rna": "Protein–RNA"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=None)
    a = ap.parse_args()

    d = pd.read_csv(a.dir / "clash_breakdown.csv").merge(pd.read_csv(a.dir / "index.csv"), on="file", how="left")
    d = d[d.n_clash > 0]
    inter_cols = [c for c in d.columns if c.startswith("inter_") and c not in BUCKETS]
    lines = ["| Class | Run | Structures | Clashscore | Clashes / structure | intra-residue | adjacent (i, i±1) | "
             "intra-chain | inter-chain | inter-chain share of clashscore |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    detail = []
    for cls, cname in CLS.items():
        for run, rname in RUNS.items():
            s = d[(d.cls == cls) & (d.run == run)]
            if s.empty:
                continue
            tot = s[BUCKETS].sum()
            share = tot / tot.sum() * 100
            cs = s.clashscore.mean()
            lines.append("| " + " | ".join([
                cname, rname, f"{len(s)}", f"{cs:.1f}", f"{s.n_clash.mean():.1f}",
                *(f"{share[b]:.1f} %" for b in BUCKETS),
                f"{cs * share['inter_chain'] / 100:.1f}"]) + " |")
            if inter_cols:
                sub = s[inter_cols].sum()
                sub = sub[sub > 0]
                if len(sub):
                    detail.append(f"- **{cname} · {rname}** inter-chain by partner: " + ", ".join(
                        f"{c.replace('inter_', '').replace('_', '–')} {v / sub.sum() * 100:.0f} %"
                        for c, v in sub.sort_values(ascending=False).items()))
    # backbone / side-chain split of each bucket: columns named "<bucket>__<part>_<part>"
    parts = ["bb_bb", "bb_sc", "sc_sc"]
    plines = ["", "| Class | Run | Bucket | backbone–backbone | backbone–side chain | side chain–side chain |",
              "| --- | --- | --- | --- | --- | --- |"]
    any_part = False
    for cls, cname in CLS.items():
        for run, rname in RUNS.items():
            s = d[(d.cls == cls) & (d.run == run)]
            if s.empty:
                continue
            for b in ("intra_chain", "inter_chain"):
                cols = [f"{b}__{p}" for p in parts if f"{b}__{p}" in d.columns]
                if not cols:
                    continue
                v = s[cols].sum()
                if not v.sum():
                    continue
                any_part = True
                plines.append("| " + " | ".join(
                    [cname, rname, b.replace("_", "-")]
                    + [f"{s[f'{b}__{p}'].sum() / v.sum() * 100:.1f} %" if f"{b}__{p}" in d.columns else "—"
                       for p in parts]) + " |")
    text = "\n".join(lines) + ("\n\n" + "\n".join(detail) if detail else "")
    if any_part:
        text += "\n" + "\n".join(plines)
    print(text)
    if a.out:
        a.out.write_text(text + "\n")
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()

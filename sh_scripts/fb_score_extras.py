"""Two extra readings of a FoldBench scoring by scripts/foldbench_evaluate.py (upstream FoldBench), for a model whose samples
are unranked (no confidence head).

1. Mean over samples. Upstream reports one arbitrary sample per interface ("rank") and the best of the N samples ("best", an
   oracle). The expected score of one random sample is the steadier number: each category metric is averaged over every
   interface's samples, then over interfaces (a success rate = the mean per-interface fraction of successful samples). Same
   metric sources, NaN handling (rows without a score are dropped) and thresholds as upstream task_score_summary.py: DockQ >= 0.23
   (protein-DNA/RNA DockQ, iRMSD, LRMSD from DockQv2, lDDT from OST); protein-ligand RMSD < 2 A and lDDT-PLI > 0.8.
   Next to it the best of the samples by upstream's 'best' rule (each metric's own best sample; ligand success on the
   lowest-RMSD sample). Upstream's own 'best' mode crashes on the monomer classes (it looks up 'gdt_ts'/'tm_score' in lists
   spelled 'gdt-ts'/'tm-score': UnboundLocalError), so for monomers this is the only best-of-N; for the interface classes it
   should equal upstream's summary_<name>_best.csv.
2. Local geometry. OpenStructure computes lDDT on a stereo-checked model: residues with a bond, angle or clash far outside
   tolerance are removed first, so stretched bonds cost lDDT even when the fold is right. DockQ, TM-score, GDT-TS and RMSD use
   the unfiltered model (ost/mol/alg/scoring.py). From the per-prediction OST jsons: share of predictions with bad bonds, bad
   bonds and clashes per prediction, and the share of bad bonds that link two residues (peptide C-N, nucleic O3'-P).

Usage (CPU job, reads ~23k jsons):  fb_score_extras.py --eval-dir <eval-dir> --name <name> [--out <file>]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

DOCKQ_CATS = [
    "interface_protein_protein",
    "interface_antibody_antigen",
    "interface_protein_dna",
    "interface_protein_rna",
]
DOCKQV2 = {"interface_protein_dna", "interface_protein_rna"}
LIGAND = "interface_protein_ligand"
MONOMERS = ["monomer_protein", "monomer_dna", "monomer_rna"]
RENAME = {"native_chain_id_1": "interface_chain_id_1", "native_chain_id_2": "interface_chain_id_2"}


def read(p: Path) -> pd.DataFrame | None:
    if not p.exists() or p.stat().st_size == 0:
        return None
    return pd.read_csv(p).rename(columns=RENAME)


def per_key(df: pd.DataFrame, keys: list[str], v: pd.Series, how: str, scale: float = 1.0) -> tuple[float, int]:
    """Each interface over its scored samples (how = mean / max / min), then the mean over interfaces; (value, interfaces)."""
    v = v[v.notna()]
    if v.empty:
        return math.nan, 0
    g = pd.DataFrame({"v": v, **{k: df.loc[v.index, k] for k in keys}}).groupby(keys)["v"].agg(how)
    return scale * float(g.mean()), len(g)


def both(df: pd.DataFrame, keys: list[str], v: pd.Series, best: str, scale: float = 1.0) -> tuple[float, float, int]:
    """(mean over samples, best of the samples, interfaces); best = max or min, per metric as upstream's 'best' mode."""
    m, n = per_key(df, keys, v, "mean", scale)
    return m, per_key(df, keys, v, best, scale)[0], n


def category(raw: Path, cat: str) -> tuple[list[tuple[str, float, float, int]], str] | None:
    ost = read(raw / f"{cat}_ost.csv")
    if ost is None:
        return None
    keys = ["pdb_id"] if cat in MONOMERS else ["pdb_id", "interface_chain_id_1", "interface_chain_id_2"]
    rows: list[tuple[str, float, float, int]] = []
    main = ost
    if cat in DOCKQ_CATS:
        dq = read(raw / f"{cat}_dockqv2.csv") if cat in DOCKQV2 else ost
        if dq is not None:
            s = dq["dockq_score"]
            # best: the success indicator's max = "the best-DockQ sample reaches 0.23", as upstream
            rows.append(("DockQ success %", *both(dq, keys, (s >= 0.23).astype(float).where(s.notna()), "max", 100)))
            rows.append(("iRMSD", *both(dq, keys, dq["irmsd"], "min")))
            rows.append(("LRMSD", *both(dq, keys, dq["lrmsd"], "min")))
            main = dq
        rows.append(("lDDT", *both(ost, keys, ost["lddt"], "max")))
        col = "dockq_score"
    elif cat == LIGAND:
        r, p = ost["rmsd"], ost["lddt-pli"]
        ok = ((r < 2.0) & (p > 0.8)).astype(float).where(r.notna() & p.notna())
        m, n = per_key(ost, keys, ok, "mean", 100)
        # best as upstream: per interface the lowest-RMSD sample (rows with both scores), then RMSD < 2 and lDDT-PLI > 0.8 on it
        d = ost[r.notna() & p.notna()]
        b = d.loc[d.groupby(keys)["rmsd"].idxmin()]
        rows.append(("RMSD<2 & lDDT-PLI>0.8 %", m, 100 * float(((b["rmsd"] < 2.0) & (b["lddt-pli"] > 0.8)).mean()), n))
        rows.append(("lDDT-LP", *both(ost, keys, ost["lddt-lp"], "max")))
        rows.append(("lDDT-PLI", *both(ost, keys, ost["lddt-pli"], "max")))
        # the ligand RMSD itself (asked 2026-12-17); best = the lowest of the samples, as upstream does for a distance
        rows.append(("RMSD", *both(ost, keys, ost["rmsd"], "min")))
        col = "rmsd"
    else:
        for label, c, best in (("GDT-TS", "gdt_ts", "max"), ("TM-score", "tm_score", "max"), ("RMSD", "rmsd", "min"), ("lDDT", "lddt", "max")):
            rows.append((label, *both(ost, keys, ost[c], best)))
        col = "lddt"
    n_int = len(main.groupby(keys))
    note = f"{n_int} interfaces/targets, {main[col].notna().sum()} of {len(main)} (interface x sample) rows scored ({col})"
    return rows, note


def geometry(detail: Path, ids: dict[str, set[str]]) -> list[str]:
    per: dict[str, list[tuple[int, int, int, int]]] = {}
    bad_json = failed = 0
    for f in detail.glob("*_structure_ost.json"):
        pdb = f.name[: -len("_structure_ost.json")].rsplit("_", 2)[0]
        try:
            d = json.loads(f.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            bad_json += 1
            continue
        if d.get("status") != "SUCCESS":
            failed += 1
            continue
        bonds = d.get("model_bad_bonds") or []
        inter = sum(1 for b in bonds if b["a1"].split(".")[:3] != b["a2"].split(".")[:3])
        n_ang, n_cl = len(d.get("model_bad_angles") or []), len(d.get("model_clashes") or [])
        per.setdefault(pdb, []).append((len(bonds), inter, n_ang, n_cl))
    out = [
        f"structure jsons: {sum(map(len, per.values()))} read, {failed} with status != SUCCESS, {bad_json} unreadable",
        f"  {'class':28s}{'preds':>7s}{'with bad bonds':>16s}{'bad bonds/pred':>16s}{'links between res.':>20s}"
        f"{'bad angles/pred':>17s}{'clashes/pred':>14s}",
    ]
    for cat, s in ids.items():
        a = np.array([x for p in s for x in per.get(p, [])])
        if not len(a):
            continue
        share = a[:, 1].sum() / max(a[:, 0].sum(), 1)
        out.append(
            f"  {cat:28s}{len(a):7d}{100 * (a[:, 0] > 0).mean():15.1f}%{np.median(a[:, 0]):9.0f} (mean {a[:, 0].mean():4.0f})"
            f"{100 * share:19.1f}%{np.median(a[:, 2]):10.0f} ({a[:, 2].mean():3.0f}){np.median(a[:, 3]):8.0f} ({a[:, 3].mean():3.0f})"
        )
    out.append("  (bad bonds/angles/clashes per prediction: median (mean))")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", type=Path, required=True, help="foldbench_evaluate.py --eval-dir")
    ap.add_argument("--name", required=True, help="foldbench_evaluate.py --name")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    raw, detail = args.eval_dir / args.name / "raw", args.eval_dir / args.name / "detail"

    lines = [
        "MEAN OF THE SAMPLES (expected score of one random sample per interface) and BEST OF THE SAMPLES (oracle; upstream's",
        "'best' rule, per metric), with upstream's metrics, sources and thresholds; 'over' = interfaces (monomers: targets) scored",
    ]
    ids: dict[str, set[str]] = {}
    for cat in [*DOCKQ_CATS, LIGAND, *MONOMERS]:
        res = category(raw, cat)
        if res is None:
            lines.append(f"\n{cat}: no raw csv")
            continue
        rows, note = res
        lines.append(f"\n{cat}  ({note})")
        lines.append(f"  {'metric':26s}{'mean':>10s}{'best':>10s}")
        for label, m, b, n in rows:
            lines.append(f"  {label:26s}{m:10.3f}{b:10.3f}   over {n}")
        if cat != LIGAND:
            ids[cat] = set(read(raw / f"{cat}_ost.csv")["pdb_id"])

    lines += ["", "LOCAL GEOMETRY of the predictions (OpenStructure stereo checks; they remove residues from lDDT only)"]
    lines += geometry(detail, ids)
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")
        print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()

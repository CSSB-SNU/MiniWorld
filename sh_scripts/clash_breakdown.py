"""What KIND of clash is the no-distillation run making? (asked 2026-12-18)

molprobity.csv only stores the clashscore (serious overlaps >= 0.4 A per 1000 atoms). This re-runs the same tool
(molprobity.clashscore2, same env) with json=True, which lists every clash with both atoms, and classifies each one
by where the two atoms sit:

  intra_residue      same chain, same residue number          (a residue folded into itself)
  adjacent           same chain, residue numbers differ by 1  (a bad peptide / backbone junction)
  intra_chain        same chain, further apart in sequence    (the chain packed into itself)
  inter_chain        different chains                         (the INTERFACE: two bodies driven into each other)

inter_chain is split again by what the two chains are (protein-protein, protein-rna, ...) from the residue names.

    $PY sh_scripts/clash_breakdown.py --list files.txt --out out.csv [--nproc 24] [--timeout 900]
Writes one row per structure: the counts per bucket, the total, and the clashscore the tool reports, so a bucket's
share of the clashscore is bucket_count / n_clash * clashscore.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

AA = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO",
      "SER", "THR", "TRP", "TYR", "VAL", "MSE", "SEC", "PYL"}
RNA = {"A", "U", "G", "C", "I"}
DNA = {"DA", "DT", "DG", "DC", "DI"}
BUCKETS = ["intra_residue", "adjacent", "intra_chain", "inter_chain"]
# which part of the residue the atom belongs to. Protein: N, CA, C, O (+ OXT and their hydrogens) are main chain,
# everything else is side chain. Nucleic: the phosphate and the ribose are "backbone", the base is "side chain".
BB_PROT = {"N", "CA", "C", "O", "OXT", "H", "H1", "H2", "H3", "HN", "HA", "HA2", "HA3", "HXT"}
BB_NUC = {"P", "OP1", "OP2", "OP3", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'",
          "H5'", "H5''", "H4'", "H3'", "H2'", "H2''", "HO2'", "H1'", "HO3'", "HO5'"}
# cctbx id_str: pdb=" CB  LYS A  12 " -> PDB columns: name 4, altloc 1, resname 3, space, chain 1+, resseq 4
ID = re.compile(r'(?:pdb=)?"?(?P<name>.{4})(?P<alt>.)(?P<res>.{3}).(?P<chain>.{1,2})\s*(?P<seq>-?\d+)')


def kind(resname: str) -> str:
    r = resname.strip().upper()
    return "protein" if r in AA else "dna" if r in DNA else "rna" if r in RNA else "other"


def part(resname: str, atom: str) -> str:
    """'bb' (main chain / sugar-phosphate) or 'sc' (side chain / base); 'other' for a ligand or ion."""
    k = kind(resname)
    if k == "protein":
        return "bb" if atom.upper() in BB_PROT else "sc"
    if k in ("rna", "dna"):
        return "bb" if atom.upper() in BB_NUC else "sc"
    return "other"


def parse_atom(s: str):
    m = ID.match(s.strip())
    if not m:
        return None
    return (m.group("chain").strip(), int(m.group("seq")), m.group("res").strip(), m.group("name").strip())


def one(task):
    path, timeout = task
    row = {"file": path, "clashscore": float("nan"), "n_clash": 0, "error": ""}
    row.update({b: 0 for b in BUCKETS})
    try:
        with tempfile.TemporaryDirectory() as tmp:
            p = subprocess.run(["molprobity.clashscore2", path, "json=True"], cwd=tmp, capture_output=True,
                               text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        row["error"] = f"timeout after {timeout} s"
        return row
    txt = p.stdout
    i = txt.find("{")
    if i < 0:
        row["error"] = (p.stderr.strip().splitlines() or ["no json"])[-1][:200]
        return row
    try:
        js = json.loads(txt[i:txt.rfind("}") + 1])
    except json.JSONDecodeError as e:
        row["error"] = f"json: {e}"[:200]
        return row
    # clashscore2 json: summary_results is {"<model id>": {clashscore, num_clashes}} and each flat_results entry is
    # one clash, with the two atoms as chain_id/resseq/resname and target_chain_id/target_resseq/target_resname
    flat = js.get("flat_results") or []
    summ = js.get("summary_results") or {}
    if isinstance(summ, dict):
        first = next(iter(summ.values()), {})
        row["clashscore"] = float(first.get("clashscore", float("nan"))) if isinstance(first, dict) else float("nan")
    pairs, seen = {}, set()
    for r in flat:
        try:
            a = (str(r["chain_id"]).strip(), int(r["resseq"]), str(r["resname"]).strip(), str(r["name"]).strip())
            b = (str(r["target_chain_id"]).strip(), int(r["target_resseq"]), str(r["target_resname"]).strip(),
                 str(r["target_name"]).strip())
        except (KeyError, TypeError, ValueError):
            row["error"] = row["error"] or f"unparsed clash: {str(r)[:160]}"
            continue
        key = tuple(sorted((a, b)))
        if key in seen:   # a clash listed from both atoms' side counts once
            continue
        seen.add(key)
        row["n_clash"] += 1
        if a[0] != b[0]:
            bucket = "inter_chain"
            k = "_".join(sorted((kind(a[2]), kind(b[2]))))
            pairs[k] = pairs.get(k, 0) + 1
        elif a[1] == b[1]:
            bucket = "intra_residue"
        elif abs(a[1] - b[1]) == 1:
            bucket = "adjacent"
        else:
            bucket = "intra_chain"
        row[bucket] += 1
        # which parts of the two residues touch: backbone-backbone, backbone-side chain, side chain-side chain
        pp = "_".join(sorted((part(a[2], a[3]), part(b[2], b[3]))))
        key2 = f"{bucket}__{pp}"
        pairs[key2] = pairs.get(key2, 0) + 1
    for k, v in pairs.items():
        # "<bucket>__bb_sc" keys stay as they are; the chain-type keys get the inter_ prefix
        row[k if "__" in k else f"inter_{k}"] = v
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", type=Path, required=True, help="one structure path per line")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=900)
    a = ap.parse_args()

    files = [l.strip() for l in a.list.read_text().splitlines() if l.strip()]
    print(f"{len(files)} structures, {a.nproc} processes", flush=True)
    rows = []
    with Pool(a.nproc) as pool:
        for i, r in enumerate(pool.imap_unordered(one, [(f, a.timeout) for f in files]), 1):
            rows.append(r)
            if i % 20 == 0 or i == len(files):
                print(f"  {i}/{len(files)}", flush=True)
                pd.DataFrame(rows).to_csv(a.out, index=False)
    d = pd.DataFrame(rows).fillna(0)
    d.to_csv(a.out, index=False)
    bad = int((d.n_clash == 0).sum())
    print(f"wrote {a.out}  ({len(d)} rows, {bad} with no clash list)")
    if d.n_clash.sum():
        tot = d[BUCKETS].sum()
        print((tot / tot.sum() * 100).round(1).to_string(), file=sys.stdout)


if __name__ == "__main__":
    main()

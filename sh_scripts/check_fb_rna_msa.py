"""Do the two FoldBench RNA MSA databases give the same MSAs? (CPU only: run it as a batch job, submit/check_fb_monomer.sh.)

/home/psk6950/data/foldbench_v240eval/inputs points the 232 interface protein-DNA / protein-RNA targets at the corrected
/home/psk6950/data/foldbench_fix/a3m_rna.lmdb (2026-10-21) and every other target, the monomer RNA ones included, at
/home/psk6950/data/foldbench/msa/a3m_rna.lmdb (rewritten 2026-10-29). Both hold the same 58 keys, with different bytes. For every key
this decodes both with the inference loader (miniworld.data.io.load.load_a3m), compares the arrays, and checks each MSA's first row
(the query, in tokens; the stored query_sequence holds letters) against the chain's fasta encoded as the inference encodes a
query-only chain (RNA A/U/G/C = 21-24, unknown 25, gap 31); fasta positions of modified residues (X -> 25) are skipped, the MSA carries
the canonical parent there. Exit 1 if a key differs or a first row does not match.

    python sh_scripts/check_fb_rna_msa.py [--inputs /home/psk6950/data/foldbench_v240eval/inputs]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

DBS = {
    "fix": Path("/home/psk6950/data/foldbench_fix/a3m_rna.lmdb"),
    "msa": Path("/home/psk6950/data/foldbench/msa/a3m_rna.lmdb"),
}
FIELDS = ("query_sequence", "aligned_sequences", "deletions", "deletion_mean", "profile", "species")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, default=Path("/home/psk6950/data/foldbench_v240eval/inputs"))
    args = ap.parse_args()
    import lmdb

    from miniworld.data.constants import ResidueMapping
    from miniworld.data.inference import InferenceSpec
    from miniworld.data.inference.build import _encode_query_only
    from miniworld.data.inference.fasta import parse_fasta_file
    from miniworld.data.io.load import load_a3m

    # RNA key -> [(target, chain index, database the target's inputs read it from)]
    users: dict[str, list[tuple[str, int, str]]] = {}
    for y in sorted(args.inputs.glob("*/data.yaml")):
        d = yaml.safe_load(y.read_text())
        dbs = [str(p) for p in (d.get("a3m_db") or [])]
        src = next((n for n, p in DBS.items() if str(p) in dbs), "?")
        for ci, key in (d.get("a3m_key") or {}).items():
            if str(key).startswith("R"):
                users.setdefault(str(key), []).append((y.parent.name, int(ci), src))
    keys: set[str] = set()
    for p in DBS.values():
        env = lmdb.open(str(p), readonly=True, lock=False, readahead=False)
        with env.begin() as txn:
            keys |= {k.decode() for k in txn.cursor().iternext(keys=True, values=False)}
        env.close()

    rm = ResidueMapping()
    n_diff = n_badq = 0
    print(f"{len(keys)} RNA keys; fix = {DBS['fix']}, msa = {DBS['msa']}")
    print(f"{'key':<22}{'rows fix/msa':>14}{'len':>6}  {'same arrays':<12}{'row0=fasta fix/msa':<21}targets (inputs read from)")
    for key in sorted(keys):
        m = {n: load_a3m(key=key, env_path=p) for n, p in DBS.items()}
        if m["fix"] is None or m["msa"] is None:
            print(f"{key:<22} missing in {[n for n, v in m.items() if v is None]}")
            n_diff += 1
            continue
        diff = [f for f in FIELDS if not np.array_equal(np.asarray(getattr(m["fix"], f)), np.asarray(getattr(m["msa"], f)))]
        n_diff += bool(diff)
        q_ok = {}
        u = users.get(key, [])
        if u:
            tid, ci, _ = u[0]
            spec = InferenceSpec.from_yaml(args.inputs / tid / "data.yaml")
            cs = parse_fasta_file(Path(spec.fasta[spec.chain_letters[str(ci)]]), ci)
            q = _encode_query_only(cs, rm)
            q_ok = {}
            for n, v in m.items():
                row0 = np.asarray(v.aligned_sequences)[0]
                q_ok[n] = len(row0) == len(q) and bool(np.all((row0 == q) | (q == rm.RNA_UNKNOWN)))
            n_badq += not all(q_ok.values())
        rows = "/".join(str(np.asarray(v.aligned_sequences).shape[0]) for v in m.values())
        qs = "/".join({True: "yes", False: "NO"}[q_ok[n]] for n in DBS) if q_ok else "(unused)"
        who = ", ".join(f"{t}:{c}({s})" for t, c, s in u[:3]) + (f" +{len(u) - 3}" if len(u) > 3 else "")
        same = "yes" if not diff else "NO " + ",".join(diff)
        print(f"{key:<22}{rows:>14}{len(m['fix'].query_sequence):>6}  {same:<12} {qs:<20}{who}")
    print(f"\nkeys whose decoded arrays differ between the two databases: {n_diff} / {len(keys)}")
    print(f"keys whose MSA first row does not match the chain fasta (either database): {n_badq}")
    print("[rna-msa] OK: both databases give the same MSAs" if n_diff == 0 and n_badq == 0 else "[rna-msa] DIFFERENT (see above)")
    sys.exit(0 if n_diff == 0 and n_badq == 0 else 1)


if __name__ == "__main__":
    main()

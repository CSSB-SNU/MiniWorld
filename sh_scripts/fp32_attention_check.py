"""GPU check of the fp32 attention-map fix (MW_FP32_ATTENTION_MAP=1, miniworld.inference.fp32_attention_map): the fixed epoch-200
predictions of a few targets next to the original epoch-200 and the epoch-100 predictions of the same seed / samples.

Per target and run (seed 0, samples 0-4): the peptide C(i)-N(i+1) link length (median, share > 1.612 A = OpenStructure's 12-sd
limit), the nucleic O3'(i)-P(i+1) link when present, and OpenStructure's over-long bonds, lDDT and TM-score. The fixed
predictions are scored here with FoldBench's own compare-structures flags (evaluation/eval_by_ost.py); the other two runs' scores
are read from their FoldBench scoring (foldbench_eval/<name>/detail/<target>_<seed>_<sample>_structure_ost.json).

Usage: python fp32_attention_check.py --fixed <predictions dir> --work <dir> --targets T1 T2 ...
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import subprocess
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from Bio.PDB import MMCIFParser

warnings.filterwarnings("ignore")
E = Path("/home/bsoohyuncd/software/MiniWorld/runs/v2.4.0_norestype")
RUNS = {  # label -> (predictions dir, OST detail dir or None = score here)
    "epoch 200 original": (E / "eval_phase2a/predictions", E / "eval_phase2a/foldbench_eval/v240_norestype_2a_ep200/detail"),
    "epoch 100": (E / "eval_phase2a_100epoch/predictions",
                  E / "eval_phase2a_100epoch/foldbench_eval/v240_norestype_2a_ep100/detail"),
}
GT = Path("/home/psk6950/data/foldbench/ground_truth")
OST = "/home/bsoohyuncd/software/FoldBench/bin/ost"
FLAGS = ["--fault-tolerant", "--min-pep-length", "4", "--min-nuc-length", "4", "--lddt", "--rigid-scores", "--tm-score", "--dockq"]


def links(cif: Path) -> dict[str, list[float]]:
    out = {"C-N": [], "O3'-P": []}
    for ch in next(iter(MMCIFParser(QUIET=True).get_structure("x", str(cif)))):
        res = {r.id[1]: r for r in ch if r.id[0] == " "}
        for i, r in res.items():
            n = res.get(i + 1)
            if n is None:
                continue
            if "C" in r and "N" in n:
                out["C-N"].append(r["C"] - n["N"])
            if "O3'" in r and "P" in n:
                out["O3'-P"].append(r["O3'"] - n["P"])
    return out


def ost_json(model: Path, ref: Path, out: Path) -> dict:
    if not out.exists():
        subprocess.run([OST, "compare-structures", "-m", str(model), "-r", str(ref), "-o", str(out), *FLAGS],
                       check=False, capture_output=True)
    return json.loads(out.read_text()) if out.exists() else {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixed", type=Path, required=True, help="predictions dir of the fixed run")
    ap.add_argument("--work", type=Path, required=True, help="where the fixed run's OST jsons go")
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--samples", type=int, default=5)
    args = ap.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    runs = {"epoch 200 FIXED": (args.fixed, None), **RUNS}
    jobs = []
    for t in args.targets:
        for k in range(args.samples):
            m = args.fixed / t / f"{t}_seed0_sample{k}_pred.cif"
            if m.exists():
                jobs.append((m, GT / f"{t}.cif", args.work / f"{t}_0_{k}_structure_ost.json"))
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda j: ost_json(*j), jobs))
    print(f"{'target':16} {'run':20} {'n':>2} {'C-N med':>8} {'C-N >1.612':>10} {'O3P med':>8} {'bad bonds':>9} "
          f"{'lDDT':>6} {'TM':>6}   (medians over seed 0, samples 0-{args.samples - 1})")
    for t in args.targets:
        for label, (pdir, ddir) in runs.items():
            cn, op, bb, ld, tm, n = [], [], [], [], [], 0
            for k in range(args.samples):
                cif = pdir / t / f"{t}_seed0_sample{k}_pred.cif"
                if not cif.exists():
                    continue
                n += 1
                L = links(cif)
                cn += L["C-N"]
                op += L["O3'-P"]
                j = (json.loads((ddir / f"{t}_0_{k}_structure_ost.json").read_text()) if ddir is not None
                     else ost_json(cif, GT / f"{t}.cif", args.work / f"{t}_0_{k}_structure_ost.json"))
                if j:
                    bb.append(len(j.get("model_bad_bonds", [])))
                    if j.get("lddt") is not None:
                        ld.append(j["lddt"])
                    if j.get("tm_score") is not None:
                        tm.append(j["tm_score"])
            if n == 0:
                print(f"{t:16} {label:20}  0  (no predictions)")
                continue
            f = lambda v, p=3: f"{st.median(v):.{p}f}" if v else "-"  # noqa: E731
            share = f"{100 * sum(x > 1.612 for x in cn) / len(cn):.1f}%" if cn else "-"
            print(f"{t:16} {label:20} {n:2d} {f(cn):>8} {share:>10} {f(op):>8} {f(bb, 0):>9} {f(ld):>6} {f(tm):>6}")


if __name__ == "__main__":
    main()

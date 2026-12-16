"""Exact token / atom counts of FoldBench targets, as the model sees them (CPU only, parallel: run it as a batch job).

Builds every target's inference batch the way scripts/run_miniworld_diffusion_inference.py foldbench does (no_pairing MSA, depth 2048,
seed 0; like scripts/foldbench_scan_shapes.py, but on a chosen inputs root) and records the real token and atom counts and the padded
bucket inference runs at, for every target of the class lists <out>/targets/<class>.txt (written by submit/eval_fb_2a_infer.sh).
Writes <out>/target_sizes.csv and prints (and writes <out>/target_sizes_summary.txt) the token distribution per class.

    python sh_scripts/fb_target_sizes.py --out <eval dir> [--inputs /home/psk6950/data/foldbench_v240eval/inputs] [--workers N]
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

BINS = [(1, 256), (257, 512), (513, 768), (769, 1024), (1025, 1536), (1537, 2048), (2049, 2560), (2561, 10**9)]


def one(job: tuple[str, str]) -> tuple[str, int, int]:
    tid, inputs = job
    from miniworld.data.inference import InferenceSpec, build_inference_batch

    try:
        spec = InferenceSpec.from_yaml(Path(inputs) / tid / "data.yaml")
        spec = spec.model_copy(update={"no_pairing_msa": True})
        b = build_inference_batch(spec, max_msa_depth=2048, missing_policy="query", seed=0, msa_subsample=True)
        return tid, int(b.token_length), int(b.atom_length)
    except Exception as e:  # noqa: BLE001 - one bad target must not kill the scan
        print(f"FAILED {tid}: {type(e).__name__}: {e}", flush=True)
        return tid, -1, -1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, default=Path("/home/psk6950/data/foldbench_v240eval/inputs"))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    args = ap.parse_args()
    sys.path.insert(0, str(Path.cwd() / "scripts"))
    from run_miniworld_diffusion_inference import _ATOM_BUCKETS, _TOKEN_BUCKETS, _bucket

    ids = sorted({x for p in (args.out / "targets").glob("*.txt") for x in p.read_text().split()})
    print(f"{len(ids)} targets, {args.workers} workers, inputs {args.inputs}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(one, [(t, str(args.inputs)) for t in ids], chunksize=4))
    with (args.out / "target_sizes.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target", "tokens", "atoms", "tok_bucket", "atom_bucket"])
        for tid, t, a in rows:
            w.writerow([tid, t, a, _bucket(t, _TOKEN_BUCKETS) if t > 0 else -1, _bucket(a, _ATOM_BUCKETS) if a > 0 else -1])

    tok = {tid: t for tid, t, _ in rows if t > 0}
    groups = {"all": list(tok)}
    for p in sorted((args.out / "targets").glob("*.txt")):
        groups[p.stem] = [x for x in p.read_text().split() if x in tok]
    lines = [f"tokens per target (failed to build: {sum(t < 0 for _, t, _ in rows)})"]
    lines.append(f"{'class':<17}{'n':>6}{'min':>6}{'p10':>6}{'p25':>6}{'median':>8}{'p75':>6}{'p90':>6}{'max':>6}{'mean':>7}")
    for g, members in groups.items():
        v = np.array([tok[x] for x in members])
        q = np.percentile(v, [10, 25, 50, 75, 90])
        lines.append(
            f"{g:<17}{len(v):>6}{v.min():>6}{q[0]:>6.0f}{q[1]:>6.0f}{q[2]:>8.0f}{q[3]:>6.0f}{q[4]:>6.0f}{v.max():>6}{v.mean():>7.0f}"
        )
    lines.append("")
    lines.append("targets per token range")
    lines.append(f"{'class':<17}" + "".join(f"{(f'{lo}-{hi}' if hi < 10**9 else f'>{lo - 1}'):>11}" for lo, hi in BINS))
    for g, members in groups.items():
        v = np.array([tok[x] for x in members])
        lines.append(f"{g:<17}" + "".join(f"{int(((v >= lo) & (v <= hi)).sum()):>11}" for lo, hi in BINS))
    text = "\n".join(lines)
    print(text)
    (args.out / "target_sizes_summary.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()

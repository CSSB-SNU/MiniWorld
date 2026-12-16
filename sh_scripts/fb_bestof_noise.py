"""How much does a "best of N predictions" score bounce around just because of which seeds were drawn? (asked 2026-12-16: "sample more
seeds for abag targets ... just to make sure if there is no seed bias that causes discrepancy between baseline and frozen epoch 100").

"Best of 25" takes, per interface, the best of that run's 25 predictions, then averages over interfaces (DockQ success = share with
DockQ >= 0.23). The 25 predictions are random draws, so the number itself is random: another 25 seeds of the SAME model give a different
value. This script estimates that spread by resampling, per interface, --draw of the run's own predictions WITH replacement (a bootstrap over
samples, not over interfaces: the interface set is held fixed, which is what a paired run-vs-run comparison keeps fixed too), recomputing
best-of-draw, and repeating --n-boot times. It prints the percentile interval and, for every other run given, where that run's observed
best-of-draw falls in the first run's distribution (a two-sided bootstrap p: the share of resamples at least as far from the median).

A gap that sits well inside the interval is explained by seed draw alone; one outside it is not. With only 25 predictions the resampling
can only reuse the same 25 structures, so the interval is a LOWER bound on the true spread -- predicting fresh seeds and rerunning this with
--draw 25 on the larger pool is the honest version.

    $MW_PY sh_scripts/fb_bestof_noise.py --run A.csv "label" --run B.csv "label" [--metric dockq_score] [--threshold 0.23] [--draw 25]

Each CSV is a FoldBench raw per-(interface x sample) table (<eval>/<name>/raw/interface_<class>_ost.csv). CPU, reads only.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

# One interface = these columns, whichever the class's table uses (ligand tables carry ligand_id; the DockQ ones the two chain ids).
KEY = ["pdb_id", "interface_chain_id_1", "interface_chain_id_2", "native_chain_id_1", "native_chain_id_2", "ligand_id"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=2, action="append", required=True, metavar=("CSV", "LABEL"))
    ap.add_argument("--metric", default="dockq_score")
    ap.add_argument("--threshold", type=float, default=0.23)
    ap.add_argument("--draw", type=int, default=25, help="predictions per interface in each resample (the N of 'best of N')")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    runs = []
    for csv, label in a.run:
        d = pd.read_csv(csv).dropna(subset=[a.metric])
        key = [c for c in KEY if c in d.columns]
        g = [np.asarray(v, dtype=float) for _, v in d.groupby(key)[a.metric]]
        runs.append((label, g, d))
        print(f"{label}: {len(g)} interfaces, {len(d)} scored rows, {np.mean([len(x) for x in g]):.1f} predictions per interface")

    common = None
    for _, _, d in runs:
        key = [c for c in KEY if c in d.columns]
        ids = set(map(tuple, d[key].values))
        common = ids if common is None else (common & ids)
    print(f"interfaces scored in every run: {len(common)}")

    obs = []
    for label, _, d in runs:
        key = [c for c in KEY if c in d.columns]
        dd = d[[tuple(r) in common for r in d[key].values]]
        best = dd.groupby(key)[a.metric].max()
        obs.append((label, 100 * (best >= a.threshold).mean(), len(best)))
    print(f"\nobserved best-of-all-predictions {a.metric} >= {a.threshold} (%), on the {len(common)} shared interfaces:")
    for label, v, n in obs:
        print(f"  {label:<34} {v:6.2f}   (n = {n})")

    label0, _, d0 = runs[0]
    key = [c for c in KEY if c in d0.columns]
    dd = d0[[tuple(r) in common for r in d0[key].values]]
    groups = [np.asarray(v, dtype=float) for _, v in dd.groupby(key)[a.metric]]
    rng = np.random.default_rng(a.seed)
    boot = np.empty(a.n_boot)
    for b in range(a.n_boot):
        hits = 0
        for v in groups:
            if v[rng.integers(0, len(v), a.draw)].max() >= a.threshold:
                hits += 1
        boot[b] = 100 * hits / len(groups)
    lo, med, hi = np.percentile(boot, [2.5, 50, 97.5])
    print(f"\nresampling {label0} ({a.n_boot} resamples of {a.draw} of its own predictions per interface):")
    print(f"  median {med:.2f} %, 95 % interval {lo:.2f} - {hi:.2f} %, sd {boot.std():.2f}")
    for label, v, _ in obs[1:]:
        p = 2 * min((boot <= v).mean(), (boot >= v).mean())
        inside = "INSIDE" if lo <= v <= hi else "OUTSIDE"
        print(f"  {label}: {v:.2f} % is {inside} the interval (two-sided bootstrap p = {p:.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

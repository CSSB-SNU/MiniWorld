"""Paired comparison of FoldBench runs on one interface class, interface by interface.

Per run and interface: the share of its scored samples with DockQ >= 0.23 ("mean of the samples", the expected success
of one random sample), whether any sample reaches 0.23 ("best of the samples") and the mean OST lDDT of the samples.
Every run is then compared with the FIRST run on the interfaces both scored, with a 95% interval from resampling
targets (the interfaces of one target move together).

With --geometry it also reads the OpenStructure stereo checks (detail/*_structure_ost.json, ~400 MB per run for
antibody-antigen; run it on a compute node): bad bonds / bad angles / clashes per prediction, and the first run's
targets with broken predictions next to the same targets in the other runs.

Reads only. usage:
  fb_paired_compare.py --cls interface_antibody_antigen --run joint=<eval_dir>/<name> --run frozen=<eval_dir>/<name> ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["pdb_id", "interface_chain_id_1", "interface_chain_id_2"]
RENAME = {"native_chain_id_1": "interface_chain_id_1", "native_chain_id_2": "interface_chain_id_2"}


def read_raw(run: Path, cls: str) -> pd.DataFrame:
    df = pd.read_csv(run / "raw" / f"{cls}_ost.csv").rename(columns=RENAME)
    df["ok"] = (df["dockq_score"] >= 0.23).astype(float).where(df["dockq_score"].notna())
    return df


def per_interface(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(KEYS)
    return pd.DataFrame({"mean_succ": g["ok"].mean(), "best_succ": g["ok"].max(), "lddt": g["lddt"].mean()})


def boot_mean(d: pd.Series, n_boot: int, seed: int = 0) -> tuple[float, float, float]:
    """Mean of d over interfaces, with a 95% interval from resampling targets with replacement."""
    codes, uniq = pd.factorize(d.index.get_level_values("pdb_id"))
    s = np.bincount(codes, weights=d.to_numpy(), minlength=len(uniq))
    c = np.bincount(codes, minlength=len(uniq)).astype(float)
    idx = np.random.default_rng(seed).integers(0, len(uniq), size=(n_boot, len(uniq)))
    m = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def compare(names: list[str], per: dict[str, pd.DataFrame], n_boot: int) -> list[str]:
    a = names[0]
    out = []
    for label, col, scale, unit in (
        ("DockQ success, mean of the samples", "mean_succ", 100, "%"),
        ("DockQ success, best of the samples", "best_succ", 100, "%"),
        ("lDDT (OST), mean of the samples", "lddt", 1, ""),
    ):
        out.append(f"\n{label}")
        out.append(f"  {'run':14s}{'value':>9s}{a + ' minus run':>22s}{'95% interval':>20s}{'interfaces':>12s}"
                   f"{a + ' better / worse / same':>34s}")
        for n in names:
            v = per[n][col].dropna()
            row = f"  {n:14s}{scale * v.mean():8.2f}{unit:1s}"
            if n != a:
                both = pd.concat([per[a][col], per[n][col]], axis=1, keys=["a", "b"]).dropna()
                d = both["a"] - both["b"]
                m, lo, hi = boot_mean(d, n_boot)
                eps = 1e-9
                row += (f"{scale * m:+21.2f}{unit:1s}   [{scale * lo:+6.2f}, {scale * hi:+6.2f}]{len(d):12d}"
                        f"{(d > eps).sum():>20d} / {(d < -eps).sum():d} / {(d.abs() <= eps).sum():d}")
            out.append(row)
    out.append(f"\nbest of the samples, interface by interface (solved = some sample reaches DockQ 0.23)")
    out.append(f"  {'run':14s}{'both':>8s}{a + ' only':>16s}{'run only':>10s}{'neither':>9s}")
    for n in names[1:]:
        both = pd.concat([per[a]["best_succ"], per[n]["best_succ"]], axis=1, keys=["a", "b"]).dropna()
        x, y = both["a"] > 0, both["b"] > 0
        out.append(f"  {n:14s}{(x & y).sum():8d}{(x & ~y).sum():16d}{(~x & y).sum():10d}{(~x & ~y).sum():9d}")
    out.append("\nONE SAMPLE per interface (upstream 'rank': the top ranking_score; all ranking scores are 1 without a "
               "confidence head, so it is the first scored row, an arbitrary sample): expected value and the spread of "
               "a single draw, from each interface's success share p (SD = sqrt(sum p(1-p)) / interfaces)")
    for n in names:
        p = per[n]["mean_succ"].dropna()
        out.append(f"  {n:14s}{100 * p.mean():6.2f}% +- {100 * np.sqrt((p * (1 - p)).sum()) / len(p):4.2f} points")
    return out


def read_geometry(run: Path, ids: set[str]) -> pd.DataFrame:
    rows = []
    for f in (run / "detail").glob("*_structure_ost.json"):
        parts = f.name[: -len("_structure_ost.json")].rsplit("_", 2)
        if len(parts) != 3 or parts[0] not in ids:
            continue
        pdb, seed, sample = parts
        try:
            d = json.loads(f.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if d.get("status") != "SUCCESS":
            continue
        rows.append((pdb, int(seed), int(sample), len(d.get("model_bad_bonds") or []),
                     len(d.get("model_bad_angles") or []), len(d.get("model_clashes") or [])))
    return pd.DataFrame(rows, columns=["pdb_id", "seed", "sample", "bonds", "angles", "clashes"])


def geometry(names: list[str], runs: dict[str, Path], raw: dict[str, pd.DataFrame], top: int, clash_cut: int) -> list[str]:
    ids = set(raw[names[0]]["pdb_id"])
    geo = {n: read_geometry(runs[n], ids) for n in names}
    out = ["\nLOCAL GEOMETRY per prediction (OpenStructure stereo checks): quantiles over predictions",
           f"  {'run':14s}{'preds':>7s}   {'bad bonds p50/p90/p99/max':>27s}   {'bad angles p50/p90/p99/max':>28s}"
           f"   {'clashes p50/p90/p99/max':>25s}   {'preds >= ' + str(clash_cut) + ' clashes':>20s}"]
    for n in names:
        g = geo[n]
        q = {c: np.percentile(g[c], [50, 90, 99, 100]).round().astype(int) for c in ("bonds", "angles", "clashes")}
        out.append(f"  {n:14s}{len(g):7d}   {'/'.join(map(str, q['bonds'])):>27s}   {'/'.join(map(str, q['angles'])):>28s}"
                   f"   {'/'.join(map(str, q['clashes'])):>25s}   {(g['clashes'] >= clash_cut).sum():>20d}")
    # scores of broken vs other predictions in the first run (a target's rows = its interfaces x samples)
    a = names[0]
    m = raw[a].merge(geo[a], on=["pdb_id", "seed", "sample"], how="inner")
    broken = m["clashes"] >= clash_cut
    out.append(f"\n{a}: predictions with >= {clash_cut} clashes vs the rest ((interface x sample) rows)")
    for lab, sel in (("broken", broken), ("rest", ~broken)):
        out.append(f"  {lab:8s}{sel.sum():6d} rows   DockQ success {100 * m.loc[sel, 'ok'].mean():5.1f}%   "
                   f"mean lDDT {m.loc[sel, 'lddt'].mean():.3f}")
    # worst targets of the first run, by number of broken predictions, next to the other runs
    cnt = {n: geo[n].assign(b=geo[n]["clashes"] >= clash_cut).groupby("pdb_id")["b"].sum() for n in names}
    worst = cnt[a][cnt[a] > 0].sort_values(ascending=False).head(top)
    out.append(f"\n{a}: targets with predictions of >= {clash_cut} clashes (of 25), worst first; the same count in the "
               f"other runs")
    out.append(f"  {'target':18s}" + "".join(f"{n:>16s}" for n in names)
               + f"   {a}: {'max clashes':>11s}{'max bonds':>11s}{'max angles':>12s}")
    for pdb in worst.index:
        g = geo[a][geo[a]["pdb_id"] == pdb]
        out.append(f"  {pdb:18s}" + "".join(f"{int(cnt[n].get(pdb, 0)):>16d}" for n in names)
                   + f"   {'':{len(a) + 1}s} {g['clashes'].max():11d}{g['bonds'].max():11d}{g['angles'].max():12d}")
    out.append(f"  targets with any such prediction: " + ", ".join(f"{n} {int((cnt[n] > 0).sum())}" for n in names))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cls", default="interface_antibody_antigen")
    ap.add_argument("--run", action="append", required=True, help="name=<eval_dir>/<run name>; the first is compared with the rest")
    ap.add_argument("--geometry", action="store_true")
    ap.add_argument("--clash-cut", type=int, default=1000)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    runs = dict(r.split("=", 1) for r in args.run)
    runs = {k: Path(v) for k, v in runs.items()}
    names = list(runs)
    raw = {n: read_raw(runs[n], args.cls) for n in names}
    per = {n: per_interface(raw[n]) for n in names}
    lines = [f"{args.cls}: paired comparison against '{names[0]}'"]
    lines += [f"  {n:14s}{runs[n]}  ({len(per[n])} interfaces, {per[n]['mean_succ'].notna().sum()} with DockQ, "
              f"{per[n]['lddt'].notna().sum()} with lDDT)" for n in names]
    lines += compare(names, per, args.n_boot)
    if args.geometry:
        lines += geometry(names, runs, raw, args.top, args.clash_cut)
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if args.out:
        args.out.write_text(text)
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()

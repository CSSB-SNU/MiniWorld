"""Plain all-atom lDDT (sh_scripts/fb_plain_lddt.py: no OpenStructure, no stereo-check filter) next to FoldBench's
OpenStructure lDDT, per FoldBench class, for one run or two runs side by side.

One --run (a run's own figure, e.g. in its eval dir's figure/):
  <stem>.png   one panel per class FoldBench scores with lDDT (7; protein-ligand has lDDT-PLI instead, which OpenStructure
               computes without the stereo filter): best of 25 and mean of 25, each as OpenStructure's lDDT (gray) and ours
               (the run's colour, --color). Panel subtitles give the median numbers of bad bonds and clashes
               OpenStructure flags per prediction (from the scoring's extras_<name>.txt, when present): what drives the gap.
  <stem>.csv   per class and lDDT kind: mean of 25 and best of 25, n; ours - OpenStructure with a 95 % bootstrap interval
               over targets.
Two --run (comparison):
  <stem>.png   per class each run's best of 25: OpenStructure's lDDT in the upper pair of bars, ours in the lower pair;
               blue = the first run, orange = the second
  <stem>.csv   per class, lDDT kind and run: mean of 25 and best of 25, n; the paired difference (first run - second run)
               of both, with a 95 % bootstrap interval over targets. Only interfaces with our lDDT in both runs are used.

Aggregation as fb_score_extras.py (= upstream FoldBench): each interface (monomers: target) over its 25 predictions (the
mean, or the best = max), then the mean over interfaces. Every interface of a target carries the target's lDDT (one value
per prediction, for the whole complex), so as in FoldBench a target with several interfaces in a class weighs more.

Colours: categorical slots 1 and 2 of the dataviz reference palette (blue #2a78d6, orange #eb6834; validated pair, see
fb_epoch_compare_plot.py). One run: OpenStructure in the de-emphasis gray of the FoldBench figures (#898781; next to blue
CVD dE 15.9, normal 17.8; next to orange 9.8 / 17.6; every bar labelled).

Usage (from /home/bsoohyuncd/software/MiniWorld; light, the login node is fine):
  python sh_scripts/fb_plain_lddt_plot.py --run <foldbench_eval dir> <name> <label> <plain_lddt.csv> [--color #eb6834] \
      --out <dir> [--stem ...] [--title ...] [--note ...]
  python sh_scripts/fb_plain_lddt_plot.py --run ... --run ... --out <dir> [--stem ...] [--title ...] [--note ...]
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fb_headline_compare_plot as hc  # noqa: E402  (imports fb_score_plot: Agg backend, scripts/ on sys.path)
import fb_score_extras as fx  # noqa: E402
import fb_score_plot as fp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

CATS = [c for c in fp.CATS if c != "interface_protein_ligand"]
COLORS = hc.RUN_COLORS
OST_GRAY = fp.PUBLISHED
KINDS = [("ost", "OpenStructure\n(FoldBench)"), ("own", "Plain lDDT\n(no filter)")]  # "own" = plain lDDT (internal key)
BAR_Y = {("ost", 0): 0.0, ("ost", 1): 1.0, ("own", 0): 2.6, ("own", 1): 3.6}  # two runs
ROWS_1 = [("best", "ost", 0.0), ("best", "own", 1.0), ("mean", "ost", 2.6), ("mean", "own", 3.6)]  # one run
GROUPS_1 = [(0.5, "Best of 25"), (3.1, "Mean of 25")]
N_BOOT = 2000
EXPLAIN = (
    "What differs. FoldBench's lDDT comes from OpenStructure, which first deletes every residue that has a bond or angle "
    "more than 12 standard deviations off, or a clash (the whole residue if a backbone atom is involved), and then counts "
    "all of that residue's distances as wrong. Plain lDDT scores every atom by its distances alone, with the same atoms, "
    "the same 15 Å radius and the same 0.5 / 1 / 2 / 4 Å thresholds. A stretched bond then costs only as much as its "
    "displaced atoms really cost."
)
LDDT_DEF = ("lDDT = share of the true structure's atom-pair distances (pairs closer than 15 Å, from different residues) "
            "that the prediction keeps within 0.5, 1, 2 and 4 Å, over the whole complex.")
FOOT = (
    "Each target was predicted 25 times per run (5 seeds × 5 samples). Best of 25 = each interface's (monomers: target's) "
    "best prediction, found by comparing each with the true structure: an upper limit, the same rule for both runs. The "
    "mean of 25 and paired differences with 95 % intervals (bootstrap over targets) are in {csv}. " + LDDT_DEF + " n = "
    "interfaces (monomers: targets) with plain lDDT in both runs. Δ = first run − second run (blue − orange), best of 25."
)
FOOT_1 = (
    "Each target was predicted 25 times (5 seeds × 5 samples). Best of 25 = each interface's (monomers: target's) best "
    "prediction, found by comparing each with the true structure (an upper limit); mean of 25 = the expected score of one "
    "prediction. " + LDDT_DEF + " Bad bonds and clashes = what OpenStructure's stereo check flags (a bond more than 12 "
    "standard deviations off; two atoms overlapping), median per prediction from the FoldBench scoring; OpenStructure "
    "deletes the residue involved (only its side chain if no backbone atom is) before computing lDDT. n = interfaces "
    "(monomers: targets) with plain lDDT. Plain − "
    "OpenStructure with 95 % intervals (bootstrap over targets) is in {csv}."
)
GEOM_ROW = re.compile(r"^\s+(\S+)\s+\d+\s+[\d.]+%\s+(\d+) \(mean\s+\d+\)\s+[\d.]+%\s+\d+ \(\s*\d+\)\s+(\d+) \(\s*\d+\)")


def geometry(path: Path) -> dict[str, tuple[int, int]]:
    """class -> (median bad bonds, median clashes) per prediction, from fb_score_extras.py's text output."""
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if (m := GEOM_ROW.match(line)) and m.group(1) in fp.CATS:
                out[m.group(1)] = (int(m.group(2)), int(m.group(3)))
    return out


def per_interface(raw: Path, cat: str, own: dict) -> pd.DataFrame:
    ost = fx.read(raw / f"{cat}_ost.csv")
    keys = ["pdb_id"] if cat in fx.MONOMERS else ["pdb_id", "interface_chain_id_1", "interface_chain_id_2"]
    df = ost[keys + ["seed", "sample", "lddt"]].copy()
    df["own"] = [own.get((p, int(s), int(k)), math.nan) for p, s, k in zip(df["pdb_id"], df["seed"], df["sample"])]
    g = df.groupby(keys)
    out = pd.DataFrame({"ost_mean": g["lddt"].mean(), "ost_best": g["lddt"].max(), "own_mean": g["own"].mean(),
                        "own_best": g["own"].max(), "n_own": g["own"].count()})
    return out[out["n_own"] > 0]


def read_own(path: Path) -> dict:
    out = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            if r["lddt"] not in ("", None):
                out[(r["pdb_id"], int(r["seed"]), int(r["sample"]))] = float(r["lddt"])
    return out


def boot_diff(a: pd.Series, b: pd.Series, rng: np.random.Generator) -> tuple[float, float, float, int]:
    """Mean over interfaces of a - b; 95 % interval by resampling targets (a target's interfaces stay together)."""
    d = (a - b).dropna()
    if d.empty:
        return math.nan, math.nan, math.nan, 0
    t = d.groupby(level="pdb_id").agg(["sum", "count"])
    s, c = t["sum"].to_numpy(), t["count"].to_numpy()
    idx = rng.integers(0, len(t), size=(N_BOOT, len(t)))
    boots = s[idx].sum(1) / c[idx].sum(1)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), len(t)


def axes(ax, yticks: list[float], ylabels: list[str] | None):
    ax.set_facecolor(fp.SURFACE)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(4.2, -0.6)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels or [])
    ax.tick_params(axis="y", length=0, pad=6, labelsize=8.5, labelcolor=fp.INK2)
    ax.tick_params(axis="x", length=0, labelsize=7.5, labelcolor=fp.MUTED)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(axis="x", color=fp.GRID, lw=0.7, zorder=0)
    ax.axvline(0, color=fp.AXIS, lw=0.8, zorder=1)


def bars(ax, items: list[tuple[float, float, str]]):
    """(y, value, colour) bars with the value at the tip; one inside/outside choice for the group."""
    shown = [(y, v, c) for y, v, c in items if math.isfinite(v)]
    inside = not all(hc.fits_outside(ax, v, f"{v:.2f}") for _, v, _ in shown)
    for y, v, c in shown:
        fp.rbar(ax, y, v, 0.8, c)
        hc.tip(ax, y, v, f"{v:.2f}", inside)


def frame(fig_title: str, subtitle: str, handles: list, explain_cell: bool = True):
    fig = plt.figure(figsize=(10.5, 11.2), facecolor=fp.SURFACE)
    gs = fig.add_gridspec(4, 2, left=0.15, right=0.985, top=0.855, bottom=0.115, hspace=0.62, wspace=0.16)
    if explain_cell:  # the eighth cell: what differs between the two lDDTs
        cell = gs[3, 1].get_position(fig)
        fig.text(cell.x0, cell.y1 + 0.006, "\n".join(textwrap.wrap(EXPLAIN, 68)), fontsize=8, color=fp.INK2, va="top",
                 linespacing=1.35)
    fp.header(fig, 0.012, fig_title, subtitle)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.012, 0.925), ncol=2, frameon=False, fontsize=8.5,
               labelcolor=fp.INK2, handlelength=1.3, handleheight=0.9, borderaxespad=0, columnspacing=1.8)
    return fig, gs


def single(a, rng) -> None:
    d, name, label, plain = a.run[0]
    own = read_own(Path(plain))
    geom = geometry(Path(d) / f"extras_{name}.txt")
    rows, stats = [], {}
    for cat in CATS:
        p = per_interface(Path(d) / name / "raw", cat, own)
        stats[cat] = ({(w, k): float(p[f"{k}_{w}"].mean()) for w in ("best", "mean") for k in ("ost", "own")}, len(p))
        for k in ("ost", "own"):
            rows.append([cat, k, label, round(float(p[f"{k}_mean"].mean()), 4), round(float(p[f"{k}_best"].mean()), 4),
                         int(p[f"{k}_best"].notna().sum()), "", "", ""])
        for w in ("mean", "best"):
            dd, lo, hi, _ = boot_diff(p[f"own_{w}"], p[f"ost_{w}"], rng)
            rows.append([cat, "own - ost", f"{label}, {w} of 25", "", "", len(p), round(dd, 4), round(lo, 4), round(hi, 4)])

    handles = [Patch(color=OST_GRAY, label="OpenStructure lDDT (as in FoldBench)"),
               Patch(color=a.color, label="Plain lDDT (no stereo filter)")]
    fig, gs = frame(a.title, f"FoldBench lDDT per class, {label}: OpenStructure's lDDT and plain lDDT, best of 25 and "
                             "mean of 25", handles)
    for i, cat in enumerate(CATS):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        st, n = stats[cat]
        axes(ax, [y for y, _ in GROUPS_1], [lab for _, lab in GROUPS_1] if i % 2 == 0 else None)
        for what in ("best", "mean"):
            bars(ax, [(y, st[(w, k)], OST_GRAY if k == "ost" else a.color) for w, k, y in ROWS_1 if w == what])
        sub = f"lDDT · n = {n}"
        if cat in geom:
            sub += f" · per prediction (median): {geom[cat][0]} bad bonds, {geom[cat][1]} clashes"
        hc.panel_title(ax, fp.CATS[cat], sub)
    fig.text(0.012, 0.012, FOOT_1.format(csv=f"{a.stem}.csv") + (" " + a.note if a.note else ""), fontsize=7.2,
             color=fp.MUTED, va="bottom", wrap=True)
    fp.save(fig, a.out, a.stem)
    write_csv(a, rows)
    print(f"{'class':28s} {'OST mean/best':>14s} {'own mean/best':>14s}   own-OST mean [CI]        own-OST best [CI]"
          "   bonds clashes")
    for cat in CATS:
        r = [x for x in rows if x[0] == cat]
        dm, db = r[2], r[3]
        b, c = geom.get(cat, ("-", "-"))
        print(f"{cat:28s} {r[0][3]:6.3f} {r[0][4]:6.3f}  {r[1][3]:6.3f} {r[1][4]:6.3f}   {dm[6]:+.3f} [{dm[7]:+.3f},{dm[8]:+.3f}]"
              f"  {db[6]:+.3f} [{db[7]:+.3f},{db[8]:+.3f}]  {b!s:>5s} {c!s:>7s}  n={dm[5]}")


def compare(a, rng) -> None:
    labels = [r[2] for r in a.run]
    owns = [read_own(Path(r[3])) for r in a.run]
    rows, stats, subs = [], {}, {}
    for cat in CATS:
        per = [per_interface(Path(d) / name / "raw", cat, own) for (d, name, _, _), own in zip(a.run, owns)]
        common = per[0].index.intersection(per[1].index)
        per = [p.loc[common] for p in per]
        st = {}
        for kind, _ in KINDS:
            for i, lab in enumerate(labels):
                m, b = per[i][f"{kind}_mean"], per[i][f"{kind}_best"]
                st[(kind, i)] = float(b.mean())
                rows.append([cat, kind, lab, round(float(m.mean()), 4), round(float(b.mean()), 4), int(b.notna().sum()), "", "", ""])
            for what in ("mean", "best"):
                d, lo, hi, nt = boot_diff(per[0][f"{kind}_{what}"], per[1][f"{kind}_{what}"], rng)
                rows.append([cat, kind, f"{labels[0]} - {labels[1]}, {what} of 25", "", "", len(common), round(d, 4),
                             round(lo, 4), round(hi, 4)])
                if what == "best":
                    st[(kind, "diff")] = d
        stats[cat] = st
        subs[cat] = len(common)

    handles = [Patch(color=COLORS[i], label=lab) for i, lab in enumerate(labels)]
    fig, gs = frame(a.title, "FoldBench lDDT per class, each run the best of its 25 predictions: upper pair OpenStructure's "
                             "lDDT (as in FoldBench), lower pair plain lDDT", handles)
    for i, cat in enumerate(CATS):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        st = stats[cat]
        axes(ax, [0.5, 3.1], [lab for _, lab in KINDS] if i % 2 == 0 else None)
        for kind, _ in KINDS:
            bars(ax, [(BAR_Y[(kind, j)], st[(kind, j)], COLORS[j]) for j in (0, 1)])
        hc.panel_title(ax, fp.CATS[cat], f"lDDT, best of 25 · n = {subs[cat]} · Δ OpenStructure "
                                          f"{st[('ost', 'diff')]:+.3f}, plain {st[('own', 'diff')]:+.3f}")
    fig.text(0.012, 0.012, FOOT.format(csv=f"{a.stem}.csv") + (" " + a.note if a.note else ""), fontsize=7.2,
             color=fp.MUTED, va="bottom", wrap=True)
    fp.save(fig, a.out, a.stem)
    write_csv(a, rows)
    print(f"{'class':28s} {'kind':4s} " + "  ".join(f"{lab[:22]:>22s} mean/best" for lab in labels) + "   diff mean [CI]       diff best [CI]")
    for cat in CATS:
        for kind, _ in KINDS:
            r = [x for x in rows if x[0] == cat and x[1] == kind]
            vals = "  ".join(f"{x[3]:>22.3f} {x[4]:.3f}" for x in r[:2])
            dm, db = r[2], r[3]
            print(f"{cat:28s} {kind:4s} {vals}   {dm[6]:+.3f} [{dm[7]:+.3f},{dm[8]:+.3f}]  {db[6]:+.3f} [{db[7]:+.3f},{db[8]:+.3f}]  n={dm[5]}")


def write_csv(a, rows) -> None:
    with (a.out / f"{a.stem}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "lddt", "run", "mean_of_25", "best_of_25", "n_interfaces", "difference", "ci95_lo", "ci95_hi"])
        w.writerows([r[:1] + [{"own": "plain", "own - ost": "plain - ost"}.get(r[1], r[1])] + r[2:] for r in rows])
    print(f"  {a.out / a.stem}.csv")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=4, action="append", metavar=("EVAL_DIR", "NAME", "LABEL", "PLAIN_CSV"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stem", default=None,
                    help="default: foldbench_plain_vs_ost_lddt (one run) / foldbench_plain_lddt_compare")
    ap.add_argument("--title", default=None)
    ap.add_argument("--note", default="", help="extra sentence for the footnote")
    ap.add_argument("--color", default=COLORS[0], help="one run: colour of the plain lDDT bars (blue #2a78d6 or orange #eb6834)")
    a = ap.parse_args()
    if len(a.run) not in (1, 2):
        ap.error("give one --run (its own figure) or two (comparison)")
    one = len(a.run) == 1
    a.stem = a.stem or ("foldbench_plain_vs_ost_lddt" if one else "foldbench_plain_lddt_compare")
    a.title = a.title or ("lDDT with and without OpenStructure's stereo filter" if one
                          else "lDDT without OpenStructure's stereo filter, two runs side by side")
    a.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    rng = np.random.default_rng(0)
    (single if one else compare)(a, rng)


if __name__ == "__main__":
    main()

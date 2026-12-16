"""Plots of a paired FoldBench comparison on one interface class: the FIRST run against earlier runs on the same
interfaces, from the per-sample scores (raw/<class>_ost.csv) and the OpenStructure stereo checks
(detail/*_structure_ost.json). Companion of fb_paired_compare.py (the text report); same look as fb_score_plot.py.

  <prefix>_headline.png            DockQ success (one prediction / average of 25 / best of 25) and lDDT, per run
  <prefix>_paired.png              first run minus each other run on the same interfaces, 95% range from resampling targets
  <prefix>_lddt_per_interface.png  per-interface lDDT, first run vs each run in --lddt-runs, and the change vs target size
  <prefix>_geometry.png            share of predictions with at least N bad bonds / clashes
  <prefix>_all_metrics.png         every category metric (DockQ success, iRMSD, LRMSD, lDDT) of each run, best of 25 and
                                   average of 25, next to the five methods of the FoldBench paper (as fb_score_plot.py's
                                   foldbench_all_metrics.png)
  <prefix>_plot_data.csv, <prefix>_lddt_per_interface.csv   the plotted values (table view)
  <prefix>_geometry_per_prediction.csv                      cache of the json reading (reused when present)

Colours: give each run its own (--run ... COLOUR) in display order. The antibody-antigen call uses the dataviz reference
palette, light mode, in the order aqua #1baf7a, yellow #eda100, blue #2a78d6, orange #eb6834 (validated in that order:
adjacent CVD dE >= 9.1, normal vision >= 22.9; the frozen ablation stays blue and the baseline orange as in the earlier
FoldBench figures). PNG only. The first call reads ~400 MB of json per run: run it on a compute node.

usage: fb_paired_compare_plot.py --run KEY RUN_DIR LABEL COLOUR [--run ...] --out <figure dir> --sizes <target_sizes.csv>
       [--cls interface_antibody_antigen] [--prefix abag] [--what Antibody–antigen] [--lddt-runs KEY ...]
       [--no-lddt KEY --no-lddt-why TEXT] [--note TEXT]
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fb_paired_compare as pc  # noqa: E402
import fb_score_plot as fp  # noqa: E402  (sets the Agg backend)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

MINUS = "−"
FIG_W = 15.5
BOND_CUTS, CLASH_CUTS = (1, 10, 100, 1000), (10, 100, 1000, 10000)
METRICS4 = ["DockQ success %", "iRMSD", "LRMSD", "lDDT"]


# ------------------------------------------------------------------------------------------------------------ helpers
def sgn(x: float, nd: int = 1) -> str:
    return f"{x:+.{nd}f}".replace("-", MINUS)


def pts(ax, n: float, axis: str = "x") -> float:
    """n typographic points in data units along x or y (linear axes, current limits)."""
    bb = ax.get_window_extent()
    lo, hi = ax.get_xlim() if axis == "x" else ax.get_ylim()
    return abs(hi - lo) / (bb.width if axis == "x" else bb.height) * ax.figure.dpi / 72.0 * n


def chrome(ax, grid: str = "x"):
    ax.set_facecolor(fp.SURFACE)
    for s in ax.spines.values():
        s.set_visible(False)
    if grid:
        ax.grid(axis=grid, color=fp.GRID, lw=0.7, zorder=0)
    ax.tick_params(axis="both", length=0, labelsize=7.5, labelcolor=fp.MUTED)


def ticks_for(v: float, pct: bool) -> tuple[float, list[float]]:
    """Axis top (>= 1.25 v) and 3-6 clean ticks from 0; percentages stop at 100."""
    top = max(v, 1e-9) * 1.25
    if pct and top > 100:
        return 100.0, [0, 25, 50, 75, 100]
    mag = 10 ** math.floor(math.log10(top))
    for s in (0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10):
        step = s * mag
        if top / step <= 5:
            k = math.ceil(top / step - 1e-9)
            return k * step, [round(i * step, 10) for i in range(k + 1)]
    return top, [0, top]


def tick_texts(ticks: list[float]) -> list[str]:
    """One number style per axis: as many decimals as the finest tick needs (0.0 0.5 1.0; 0 25 50)."""
    dec = max(len(f"{t:g}".split(".")[1]) if "." in f"{t:g}" else 0 for t in ticks)
    return [f"{t:,.{dec}f}" for t in ticks]


def panel_title(ax, top: str | None, sub: str):
    if top:
        ax.annotate(top, (0, 1), xycoords="axes fraction", xytext=(0, 19), textcoords="offset points", fontsize=10,
                    color=fp.INK, fontweight="bold", va="bottom")
    ax.annotate(sub, (0, 1), xycoords="axes fraction", xytext=(0, 6), textcoords="offset points", fontsize=8,
                color=fp.INK2, va="bottom")


def legend(fig, runs, y: float):
    fig.legend(handles=[Patch(color=r["color"], label=r["label"]) for r in runs], loc="upper left",
               bbox_to_anchor=(0.012, y), ncol=len(runs), frameon=False, fontsize=8.5, labelcolor=fp.INK2,
               handlelength=1.3, handleheight=0.9, borderaxespad=0, columnspacing=1.8)


def foot(fig, text: str):
    fig.text(0.012, 0.012, text, fontsize=7.2, color=fp.MUTED, va="bottom", wrap=True)


def hbars(ax, vals, labels, colors, fmt, pct: bool, ylabels: bool, bold: bool = True, scale_of=None):
    """Horizontal bars from 0 in display order, value at each tip; the axis is widened until every tip label fits.
    scale_of: values that set the ticks instead of vals (panels that share one scale)."""
    n = len(vals)
    chrome(ax, "x")
    shown = [v for v in vals if v is not None and math.isfinite(v)]
    ref = [v for v in (scale_of or shown) if v is not None and math.isfinite(v)]
    top, ticks = ticks_for(max(ref) if ref and max(ref) > 0 else 1.0, pct)
    ax.set_xlim(0, top)
    ax.set_ylim(n - 0.45, -0.55)
    w_pt = ax.get_window_extent().width * 72.0 / ax.figure.dpi
    need = [v / max(1 - (3 + 0.62 * 8 * len(fmt(v))) / w_pt, 0.3) for v in (ref if scale_of else shown)]
    ax.set_xlim(0, max([top] + need))
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_texts(ticks))
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels if ylabels else [])
    ax.tick_params(axis="y", labelsize=8.5, labelcolor=fp.INK2, pad=6)
    ax.axvline(0, color=fp.AXIS, lw=0.8, zorder=1)
    h = min(0.62, pts(ax, 17, "y"))
    for i, (v, c) in enumerate(zip(vals, colors, strict=True)):
        if v is None or not math.isfinite(v):
            continue
        fp.rbar(ax, i, v, h, c)
        ax.text(v + pts(ax, 3), i, fmt(v), va="center", ha="left", fontsize=8, color=fp.INK,
                fontweight="bold" if bold else "normal", zorder=4)


# --------------------------------------------------------------------------------------------------------------- data
def one_sample(raw: pd.DataFrame) -> tuple[float, int]:
    """Upstream 'rank' rule for DockQ success: rows with a DockQ, then the top ranking_score per interface (all 1
    without a confidence head, so the first row: an arbitrary prediction)."""
    d = raw[raw["dockq_score"].notna()]
    rows = d.loc[d.groupby(pc.KEYS)["ranking_score"].idxmax()]
    return 100 * float((rows["dockq_score"] >= 0.23).mean()), len(rows)


def paired(a: pd.Series, b: pd.Series, n_boot: int) -> dict:
    both = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    d = both["a"] - both["b"]
    m, lo, hi = pc.boot_mean(d, n_boot)
    eps = 1e-9
    return {"m": m, "lo": lo, "hi": hi, "n": len(d), "better": int((d > eps).sum()), "worse": int((d < -eps).sum()),
            "same": int((d.abs() <= eps).sum()), "d": d}


def load_class(raw: Path, cat: str, paper) -> dict:
    """fb_score_plot.load for one class: values[metric][source] -> (value, n). Sources: ours_best / ours_mean25 (from
    fb_score_extras), and the FoldBench paper's methods over the interfaces this run scored (foldbench_compare)."""
    fc, fx = fp.fc, fp.fx
    _, precs = paper[cat]
    ost, dq = raw / f"{cat}_ost.csv", raw / f"{cat}_dockqv2.csv"
    src = dq if (cat in fp.NA and dq.exists()) else ost
    with src.open() as f:
        rows = list(csv.DictReader(f))
    if src is dq:  # as foldbench_compare.main: DockQ from DockQv2, lDDT from the OST csv
        with ost.open() as f:
            lddt_by = {(r["pdb_id"], r.get("seed"), r.get("sample")): r.get("lddt") for r in csv.DictReader(f)}
        for r in rows:
            r["lddt"] = lddt_by.get((r["pdb_id"], r.get("seed"), r.get("sample")))
    first, _ = fc.reduce_ours(rows, cat)
    keys = set(first)
    v: dict = defaultdict(dict)
    by_model = defaultdict(list)
    for r in precs:
        if fc.key_of(r, cat) in keys:
            by_model[r["model"]].append(r)
    for model, label in fp.PUB:
        n = len({fc.key_of(r, cat) for r in by_model.get(model, [])})
        for m, x in fc.category_metrics(by_model.get(model, []), cat).items():
            v[m][label] = (x, n)
    extras, _ = fx.category(raw, cat)
    for m, mean, best, n in extras:
        v[m]["ours_mean25"] = (mean, n)
        v[m]["ours_best"] = (best, n)
    return v


def geometry_table(runs, ids: set[str], cache: Path) -> pd.DataFrame:
    keys = [r["key"] for r in runs]
    if cache.exists():
        g = pd.read_csv(cache)
        if set(keys) <= set(g["run"]):
            print(f"  geometry from {cache}")
            return g[g["run"].isin(keys)]
    parts = []
    for r in runs:
        print(f"  reading the stereo checks of {r['key']} ...", flush=True)
        parts.append(pc.read_geometry(r["dir"], ids).assign(run=r["key"]))
    g = pd.concat(parts, ignore_index=True)
    g.to_csv(cache, index=False)
    print(f"  {cache}")
    return g


# ------------------------------------------------------------------------------------------------------------ figures
def fig_headline(runs, a, what, note, out, prefix, rows_csv):
    fig = plt.figure(figsize=(13.0, 8.2), facecolor=fp.SURFACE)
    gs = fig.add_gridspec(2, 2, left=0.17, right=0.985, top=0.78, bottom=0.135, wspace=0.14, hspace=0.62)
    labels, colors = [r["label"] for r in runs], [r["color"] for r in runs]
    n_dq = int(a["per"]["mean_succ"].notna().sum())
    n_l = int(a["per"]["lddt"].notna().sum())
    panels = [
        ("DockQ success, one prediction (%)", f"an arbitrary one of the 25 (no confidence score to pick one) · n = {n_dq}",
         [r["one"][0] for r in runs], lambda v: f"{v:.1f}", True),
        ("DockQ success, average of 25 (%)", f"the expected success of one random prediction · n = {n_dq}",
         [100 * r["per"]["mean_succ"].mean() for r in runs], lambda v: f"{v:.1f}", True),
        ("DockQ success, best of 25 (%)", f"the best prediction per interface, picked with the true structure · n = {n_dq}",
         [100 * r["per"]["best_succ"].mean() for r in runs], lambda v: f"{v:.1f}", True),
        ("lDDT, average of 25", f"OpenStructure lDDT (0–1) · n = {n_l}",
         [r["per"]["lddt"].mean() for r in runs], lambda v: f"{v:.3f}", False),
    ]
    # one prediction and average of 25 share one scale, so the two can be read against each other
    shared = panels[0][2] + panels[1][2]
    axes = []
    for k, (title, sub, vals, fmt, _pct) in enumerate(panels):
        ax = fig.add_subplot(gs[k // 2, k % 2])
        hbars(ax, vals, labels, colors, fmt, pct=False, ylabels=k % 2 == 0, scale_of=shared if k < 2 else None)
        axes.append(ax)
        panel_title(ax, title, sub)
        for r, v in zip(runs, vals, strict=True):
            rows_csv.append(["headline", title, r["label"], round(v, 4), "", "", n_l if "lDDT" in title else n_dq, ""])
    if axes[0].get_xlim() != axes[1].get_xlim():  # label room may differ; redraw both on the wider one
        raise SystemExit(f"shared scale differs: {axes[0].get_xlim()} vs {axes[1].get_xlim()}")
    fp.header(fig, 0.012, f"{what} on FoldBench: {runs[0]['desc']} vs the earlier runs",
              f"{a['n_int']} interfaces on {a['n_tgt']} targets, 25 predictions each (5 seeds × 5 samples); DockQ success = "
              "share of interfaces docked at least acceptably (DockQ ≥ 0.23)")
    legend(fig, runs, 0.905)
    foot(fig, "One prediction moves by about ±" + f"{min(r['sd1'] for r in runs):.1f}–{max(r['sd1'] for r in runs):.1f}"
         " points by chance alone (from each interface's share of successful predictions); the average of 25 is the "
         "steadier number. Best of 25 is an upper limit (the true structure picks the prediction), the same rule for "
         "every run. " + note)
    fp.save(fig, out, f"{prefix}_headline")


def fig_paired(runs, a, what, no_lddt, no_lddt_why, note, out, prefix, rows_csv, n_boot):
    others = runs[1:]
    fig = plt.figure(figsize=(FIG_W, 6.0), facecolor=fp.SURFACE)
    gs = fig.add_gridspec(1, 3, left=0.13, right=0.985, top=0.665, bottom=0.2, wspace=0.1)
    mask = {"boxstyle": "square,pad=0.12", "facecolor": fp.SURFACE, "edgecolor": "none"}  # hides gridlines under text
    metrics = [
        ("DockQ success, average of 25", "mean_succ", 100, 1, "percentage points"),
        ("DockQ success, best of 25", "best_succ", 100, 1, "percentage points"),
        ("lDDT, average of 25", "lddt", 1, 3, "lDDT"),
    ]
    for k, (title, col, scale, nd, unit) in enumerate(metrics):
        ax = fig.add_subplot(gs[0, k])
        chrome(ax, "x")
        res = []
        for r in others:
            if col == "lddt" and r["key"] in no_lddt:
                res.append(None)
                continue
            res.append(paired(a["per"][col], r["per"][col], n_boot))
        vals = [scale * v for p in res if p for v in (p["lo"], p["hi"])] + [0.0]
        lo, hi = min(vals), max(vals)
        span = hi - lo
        ax.set_xlim(lo - 0.14 * span, hi + 0.14 * span)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        ax.xaxis.set_major_formatter(lambda t, _: (f"{t:+g}" if t else "0").replace("-", MINUS))
        n = len(others)
        ax.set_ylim(n - 0.35, -0.95)
        ax.set_yticks(range(n))
        ax.set_yticklabels([f"vs {r['label']}" for r in others] if k == 0 else [])
        ax.tick_params(axis="y", labelsize=8.5, labelcolor=fp.INK2, pad=8)
        ax.axvline(0, color=fp.AXIS, lw=1.0, zorder=1)
        ax.text(-pts(ax, 4), -0.72, f"← run higher", ha="right", va="center", fontsize=7.5, color=fp.MUTED)
        ax.text(pts(ax, 4), -0.72, f"{runs[0]['short']} higher →", ha="left", va="center", fontsize=7.5, color=fp.MUTED)
        for i, (r, p) in enumerate(zip(others, res, strict=True)):
            if p is None:
                ax.text(0.5, i, f"not compared\n({no_lddt_why})", transform=ax.get_yaxis_transform(), ha="center",
                        va="center", fontsize=7.5, color=fp.MUTED, linespacing=1.4)
                rows_csv.append(["paired", title, r["label"], "", "", "", "", "not compared: " + no_lddt_why])
                continue
            m, l, h = scale * p["m"], scale * p["lo"], scale * p["hi"]
            ax.plot([l, h], [i, i], color=r["color"], lw=2, solid_capstyle="round", zorder=3)
            ax.plot([m], [i], marker="o", ms=8.5, mfc=r["color"], mec=fp.SURFACE, mew=1.6, ls="none", zorder=4)
            ax.text(m, i - 0.17, f"{sgn(m, nd)}   [{sgn(l, nd)}, {sgn(h, nd)}]", ha="center", va="bottom", fontsize=8,
                    color=fp.INK, fontweight="bold", zorder=5, bbox=mask)
            if col == "best_succ":
                both = pd.concat([a["per"][col], r["per"][col]], axis=1, keys=["a", "b"]).dropna()
                x, y = both["a"] > 0, both["b"] > 0
                txt = f"docked only by {runs[0]['short']}: {int((x & ~y).sum())} · only by the run: {int((~x & y).sum())}"
            else:
                txt = f"{runs[0]['short']} higher on {p['better']}, lower on {p['worse']}, equal on {p['same']} of {p['n']}"
            ax.text(m, i + 0.2, txt, ha="center", va="top", fontsize=7.2, color=fp.INK2, zorder=5, bbox=mask)
            rows_csv.append(["paired", title, r["label"], round(m, 4), round(l, 4), round(h, 4), p["n"], txt])
        panel_title(ax, title, f"{runs[0]['short']} minus run, {unit} · n = {res[0]['n'] if res[0] else ''}")
    fp.header(fig, 0.012, f"{what}: {runs[0]['desc']} minus each earlier run, on the same interfaces",
              "Dot = the average difference over the interfaces; line = the range that holds the true difference with "
              f"95% confidence (resampling the {a['n_tgt']} targets {n_boot:,} times).\nA line that crosses 0: the "
              "difference could be chance.")
    legend(fig, others, 0.845)
    skipped = [r["label"] for r in others if r["key"] in no_lddt]
    foot(fig, "Average of 25 = the expected success of one random prediction; best of 25 = some prediction of the 25 "
         "reaches DockQ 0.23 (picked with the true structure). The interfaces of one target are resampled together, "
         "because they come from the same predictions. "
         + (f"{' and '.join(skipped)} not in the lDDT panel: {no_lddt_why}. " if skipped else "") + note)
    fp.save(fig, out, f"{prefix}_paired")


def fig_lddt(runs, a, what, lddt_keys, sizes, note, out, prefix, rows_csv):
    sel = [r for r in runs[1:] if r["key"] in lddt_keys]
    fig = plt.figure(figsize=(6.2 * len(sel) + 1.4, 12.2), facecolor=fp.SURFACE)
    gs = fig.add_gridspec(2, len(sel), left=0.09, right=0.98, top=0.86, bottom=0.115, wspace=0.22, hspace=0.3,
                          height_ratios=[1.25, 1])
    # the bottom panels share one y scale
    diffs = [(a["per"]["lddt"] - r["per"]["lddt"]).dropna() for r in sel]
    dlo, dhi = min(float(x.min()) for x in diffs), max(float(x.max()) for x in diffs)
    for k, r in enumerate(sel):
        both = pd.concat([r["per"]["lddt"], a["per"]["lddt"]], axis=1, keys=["x", "y"]).dropna()
        x, y = both["x"].to_numpy(), both["y"].to_numpy()
        ids = both.index.get_level_values("pdb_id")
        # top: one dot per interface
        ax = fig.add_subplot(gs[0, k])
        chrome(ax, "both")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.plot([0, 1], [0, 1], color=fp.AXIS, lw=1.0, zorder=1)
        ax.scatter(x, y, s=40, c=r["color"], edgecolors=fp.SURFACE, linewidths=1.2, alpha=0.9, zorder=3)
        ax.set_xlabel(f"{r['label']}: lDDT", fontsize=8.5, color=fp.INK2)
        ax.set_ylabel(f"{runs[0]['label']}: lDDT", fontsize=8.5, color=fp.INK2)
        up, down = int((y > x + 1e-9).sum()), int((y < x - 1e-9).sum())
        ax.text(0.03, 0.97, f"above the line ({runs[0]['short']} higher): {up}\nbelow the line: {down}",
                transform=ax.transAxes, ha="left", va="top", fontsize=8, color=fp.INK, linespacing=1.5)
        d = pd.Series(y - x, index=both.index)
        worst = d.groupby(level="pdb_id").min().sort_values()
        lab = [t for t, v in worst.items() if v <= -0.15][:4]
        for t in lab:
            m = ids == t
            ax.annotate(t.split("-")[0], (x[m].mean(), y[m].mean()), xytext=(7, -1), textcoords="offset points",
                        fontsize=7.5, color=fp.INK2, va="center")
        panel_title(ax, f"vs {r['label']}", f"one dot per interface (lDDT averaged over its 25 predictions) · n = {len(d)}")
        # bottom: the change against target size
        ax2 = fig.add_subplot(gs[1, k])
        chrome(ax2, "y")
        t = np.asarray(ids.map(sizes), dtype=float)
        ax2.axhline(0, color=fp.AXIS, lw=1.0, zorder=1)
        ax2.axvline(384, color=fp.AXIS, lw=0.8, zorder=1)
        ax2.scatter(t, d.to_numpy(), s=40, c=r["color"], edgecolors=fp.SURFACE, linewidths=1.2, alpha=0.9, zorder=3)
        ax2.set_xlim(0, max(2500, np.nanmax(t) * 1.05))
        ax2.set_ylim(min(dlo, 0) - 0.06, max(dhi, 0) + 0.06)
        ax2.yaxis.set_major_formatter(lambda v, _: (f"{v:+.1f}" if v else "0").replace("-", MINUS))
        ax2.set_xlabel("target size (tokens, about one per residue)", fontsize=8.5, color=fp.INK2)
        ax2.set_ylabel(f"lDDT, {runs[0]['short']} minus run", fontsize=8.5, color=fp.INK2)
        ax2.text(384 + pts(ax2, 4), ax2.get_ylim()[1] - pts(ax2, 4, "y"), "training crop: 384 tokens", ha="left",
                 va="top", fontsize=7.5, color=fp.MUTED)
        for tg in lab:
            m = ids == tg
            ax2.annotate(tg.split("-")[0], (float(np.nanmean(t[m])), float(d[m].mean())), xytext=(-7, 0),
                         textcoords="offset points", fontsize=7.5, color=fp.INK2, va="center", ha="right")
        panel_title(ax2, None, f"{runs[0]['short']} minus {r['label']}, per interface, against the size of its target")
        rows_csv.append(["lddt_per_interface", f"vs {r['label']}", r["label"], round(float(d.mean()), 4), "", "", len(d),
                         f"higher {up}, lower {down}; biggest drops: " + ", ".join(lab)])
    fp.header(fig, 0.012, f"{what} lDDT per interface: {runs[0]['short']} vs " + " / ".join(r["label"] for r in sel),
              "Top: above the diagonal = higher lDDT for " + runs[0]["short"] + ". Bottom: the same difference against "
              "the size of the target.")
    foot(fig, note)
    fp.save(fig, out, f"{prefix}_lddt_per_interface")


def fig_geometry(runs, geo, what, note, out, prefix, rows_csv):
    fig = plt.figure(figsize=(FIG_W, 7.9), facecolor=fp.SURFACE)
    gs = fig.add_gridspec(2, 4, left=0.13, right=0.985, top=0.75, bottom=0.17, wspace=0.12, hspace=0.75)
    labels, colors = [r["label"] for r in runs], [r["color"] for r in runs]
    n_pred = {r["key"]: int((geo["run"] == r["key"]).sum()) for r in runs}
    for row, (col, cuts, names) in enumerate((("bonds", BOND_CUTS, ("bad bond", "bad bonds")),
                                              ("clashes", CLASH_CUTS, ("clash", "clashes")))):
        for k, c in enumerate(cuts):
            ax = fig.add_subplot(gs[row, k])
            cnt = [int((geo.loc[geo["run"] == r["key"], col] >= c).sum()) for r in runs]
            pct = [100 * x / max(n_pred[r["key"]], 1) for x, r in zip(cnt, runs, strict=True)]
            txt = {round(p, 6): f"{p:.1f}% ({x:,})" for p, x in zip(pct, cnt, strict=True)}
            hbars(ax, pct, labels, colors, lambda v, t=txt: t.get(round(v, 6), f"{v:.1f}%"), pct=True,
                  ylabels=k == 0, bold=False)
            top = ("Bad bonds per prediction" if col == "bonds" else "Clashes per prediction") if k == 0 else None
            panel_title(ax, top, f"share of predictions with ≥ {c:,} {names[c > 1]} (%)")
            for r, p, x in zip(runs, pct, cnt, strict=True):
                rows_csv.append(["geometry", f"{col} >= {c}", r["label"], round(p, 4), "", "", n_pred[r["key"]], x])
    fp.header(fig, 0.012, f"{what}: local geometry of every prediction",
              "OpenStructure stereochemistry checks; " + " · ".join(f"{r['label']} {n_pred[r['key']]:,}" for r in runs)
              + " predictions")
    legend(fig, runs, 0.875)
    foot(fig, note)
    fp.save(fig, out, f"{prefix}_geometry")


def fig_all_metrics(runs, vals, what, note, out, prefix, rows_csv):
    """As fb_score_plot's foldbench_all_metrics, for one class: every metric of each run (top row: best of 25; bottom
    row: average of 25) next to the five methods of the FoldBench paper (their top-ranked prediction, gray)."""
    pub = vals[runs[0]["key"]]
    n_ours = len(runs)
    ys = list(range(n_ours)) + [n_ours + 0.5 + i for i in range(len(fp.PUB))]
    names = [r["label"] for r in runs] + [p for _, p in fp.PUB]
    fig = plt.figure(figsize=(FIG_W, 10.0), facecolor=fp.SURFACE)
    gs = fig.add_gridspec(2, 4, left=0.13, right=0.985, top=0.783, bottom=0.11, wspace=0.12, hspace=0.42)
    for row, (src, row_title) in enumerate((("ours_best", "Our runs: the best of their 25 predictions"),
                                            ("ours_mean25", "Our runs: the average of their 25 predictions"))):
        for c, metric in enumerate(METRICS4):
            ax = fig.add_subplot(gs[row, c])
            ours = [vals[r["key"]][metric].get(src, (None, None))[0] for r in runs]
            pubv = [pub[metric].get(p, (None, None))[0] for _, p in fp.PUB]
            xlim, xticks = fp.scale_for(metric, [v for v in ours + pubv if v is not None and math.isfinite(v)])
            chrome(ax, "x")
            ax.set_xlim(*xlim)
            ax.set_ylim(ys[-1] + 0.6, -0.6)
            ax.set_xticks(xticks)
            ax.set_xticklabels(tick_texts(xticks))
            ax.set_yticks(ys)
            ax.set_yticklabels(names if c == 0 else [])
            ax.tick_params(axis="y", labelsize=8.5, labelcolor=fp.INK2, pad=6)
            ax.axvline(0, color=fp.AXIS, lw=0.8, zorder=1)
            for y, v, r in zip(ys[:n_ours], ours, runs, strict=True):
                if v is None or not math.isfinite(v):
                    continue
                fp.rbar(ax, y, v, 0.62, r["color"])
                ax.text(v + pts(ax, 3), y, fp.fmt(metric, v), va="center", ha="left", fontsize=7.5, color=fp.INK,
                        fontweight="bold", zorder=4)
                rows_csv.append(["all_metrics", f"{metric}, {'best of 25' if row == 0 else 'average of 25'}",
                                 r["label"], round(v, 4), "", "", vals[r["key"]][metric][src][1], ""])
            for y, v, (_, p) in zip(ys[n_ours:], pubv, fp.PUB, strict=True):
                fp.rbar(ax, y, v, 0.62, fp.PUBLISHED)
                if row == 0 and v is not None:
                    rows_csv.append(["all_metrics", metric, p, round(v, 4), "", "", pub[metric][p][1],
                                     "the prediction ranked first by its own confidence score (FoldBench paper)"])
            n = vals[runs[0]["key"]][metric]["ours_best"][1]
            panel_title(ax, row_title if c == 0 else None, f"{fp.METRIC_LABEL.get(metric, metric)} · n = {n}")
    fp.header(fig, 0.012, f"{what} on FoldBench, every metric: our {n_ours} runs next to the five methods in the "
              "FoldBench paper",
              "Top row: the best of each run's 25 predictions, picked by comparing each with the true structure (an upper "
              "limit, not a like-for-like comparison).\nBottom row: the average of each run's 25 predictions (the "
              "expected score of one random prediction).\nGray: the other methods' one prediction, ranked first by their "
              "own confidence score (FoldBench paper); the same in both rows.")
    fig.legend(handles=[Patch(color=r["color"], label=r["label"]) for r in runs], loc="upper left",
               bbox_to_anchor=(0.012, 0.895), ncol=n_ours, frameon=False, fontsize=8.5, labelcolor=fp.INK2,
               handlelength=1.3, handleheight=0.9, borderaxespad=0, columnspacing=1.8)
    fig.legend(handles=[Patch(color=fp.PUBLISHED, label="Other methods (FoldBench paper): the one prediction each "
                              "ranked first with its own confidence score")], loc="upper left",
               bbox_to_anchor=(0.012, 0.871), frameon=False, fontsize=8.5, labelcolor=fp.INK2, handlelength=1.3,
               handleheight=0.9, borderaxespad=0)
    cover = ", ".join(f"{p} {pub['DockQ success %'][p][1]}" for _, p in fp.PUB)
    foot(fig, "DockQ success = share of interfaces docked at least acceptably (DockQ ≥ 0.23). iRMSD = RMSD of the "
         "interface residues after superposing them; LRMSD = RMSD of the smaller partner after superposing the larger "
         "one (Å, lower is better). lDDT is stereochemistry-checked by OpenStructure (residues with bad bonds or "
         f"clashes are removed). Other methods are scored on the same interfaces, each over the ones it has a score "
         f"for ({cover}). n = interfaces our runs scored. " + note)
    fp.save(fig, out, f"{prefix}_all_metrics")


# --------------------------------------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=4, action="append", required=True, metavar=("KEY", "RUN_DIR", "LABEL", "COLOUR"))
    ap.add_argument("--short", default="joint", help="short name of the first run in the texts")
    ap.add_argument("--desc", default=None, help="the first run in the figure titles (default: its label)")
    ap.add_argument("--cls", default="interface_antibody_antigen")
    ap.add_argument("--what", default="Antibody–antigen")
    ap.add_argument("--prefix", default="abag")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sizes", type=Path, required=True, help="target_sizes.csv of fb_target_sizes.py (target,tokens,...)")
    ap.add_argument("--lddt-runs", nargs="+", default=None, help="runs in the per-interface lDDT figure (default: all)")
    ap.add_argument("--no-lddt", nargs="*", default=[], help="runs left out of the lDDT comparison")
    ap.add_argument("--no-lddt-why", default="not compared")
    ap.add_argument("--note", default="", help="footnote sentence(s) on how the runs were made")
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})

    runs = []
    for key, d, label, color in args.run:
        raw = pc.read_raw(Path(d), args.cls)
        per = pc.per_interface(raw)
        p = per["mean_succ"].dropna()
        runs.append({"key": key, "dir": Path(d), "label": label, "color": color, "raw": raw, "per": per,
                     "one": one_sample(raw), "sd1": 100 * float(np.sqrt((p * (1 - p)).sum())) / len(p)})
    runs[0]["short"], runs[0]["desc"] = args.short, args.desc or runs[0]["label"]
    a = runs[0]
    a["n_int"], a["n_tgt"] = len(a["per"]), a["raw"]["pdb_id"].nunique()
    for r in runs:
        print(f"  {r['key']:16s} one prediction {r['one'][0]:6.2f}% (n {r['one'][1]})   average of 25 "
              f"{100 * r['per']['mean_succ'].mean():6.2f}%   best of 25 {100 * r['per']['best_succ'].mean():6.2f}%   "
              f"lDDT {r['per']['lddt'].mean():.3f}")
    sizes = pd.read_csv(args.sizes).set_index("target")["tokens"]
    rows: list[list] = []

    fig_headline(runs, a, args.what, args.note, args.out, args.prefix, rows)
    fig_paired(runs, a, args.what, set(args.no_lddt), args.no_lddt_why, args.note, args.out, args.prefix, rows,
               args.n_boot)

    geo = geometry_table(runs, set(a["raw"]["pdb_id"]), args.out / f"{args.prefix}_geometry_per_prediction.csv")
    ga = geo[geo["run"] == a["key"]]
    exploded = ga[ga["bonds"] >= 1000].groupby("pdb_id").size().sort_values(ascending=False)
    heavy = ga[ga["clashes"] >= 10000].groupby("pdb_id").size().sort_values(ascending=False)
    boom = (", ".join(f"{t.split('-')[0]} ({n} of 25, {int(sizes.get(t, 0)):,} tokens)" for t, n in exploded.items())
            or "none") + (f". {a['short'].capitalize()} predictions with 10,000 or more clashes: "
                          + (", ".join(f"{t.split('-')[0]} ({n} of 25)" for t, n in heavy.items()) or "none"))
    lddt_keys = set(args.lddt_runs or [r["key"] for r in runs[1:]]) - set(args.no_lddt)
    skipped = [r["label"] for r in runs[1:] if r["key"] in set(args.no_lddt)]
    fig_lddt(runs, a, args.what, lddt_keys, sizes,
             f"Size = the tokens of the whole target as the model sees it. {a['short'].capitalize()} predictions with "
             f"1,000 or more bad bonds (the structure comes apart): {boom or 'none'}. "
             + (f"{' and '.join(skipped)} left out: {args.no_lddt_why}. " if skipped else "") + args.note,
             args.out, args.prefix, rows)
    fig_geometry(runs, geo, args.what,
                 "Bad bond = a bond much longer or shorter than chemistry allows; clash = two atoms that are not bonded "
                 f"but sit too close. {a['short'].capitalize()} predictions with 1,000 or more bad bonds: {boom or 'none'}. "
                 "Predictions whose structure check did not finish are left out (the same count in every run). "
                 + args.note, args.out, args.prefix, rows)

    paper = fp.fc.load_paper()
    vals = {r["key"]: load_class(r["dir"] / "raw", args.cls, paper) for r in runs}
    fig_all_metrics(runs, vals, args.what, args.note, args.out, args.prefix, rows)

    with (args.out / f"{args.prefix}_plot_data.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["figure", "panel", "run", "value", "low_95", "high_95", "n", "note"])
        w.writerows(rows)
    per = pd.concat({r["key"]: r["per"] for r in runs}, axis=1)
    per.columns = [f"{c}_{k}" for k, c in per.columns]
    per.insert(0, "tokens", per.index.get_level_values("pdb_id").map(sizes))
    per.to_csv(args.out / f"{args.prefix}_lddt_per_interface.csv")
    print(f"  {args.out / args.prefix}_plot_data.csv\n  {args.out / args.prefix}_lddt_per_interface.csv")


if __name__ == "__main__":
    main()

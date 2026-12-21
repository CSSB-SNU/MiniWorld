"""How different are a model's 25 antibody-antigen predictions FROM EACH OTHER, per target (asked 2026-12-17).

LRMSD in the FoldBench csv is a distance to the TRUE structure, so its spread over the 25 samples mixes two things: how
far apart the samples are, and how wrong they are. Two samples with the same LRMSD can sit on opposite sides of the
antibody. This script measures the samples against each other instead, with no reference to the native:

  pairwise LRMSD   for every one of the 300 sample pairs: superpose the ANTIBODY chain of one on the other (Kabsch on the
                   CA atoms, which correspond one to one -- same sequence, same model), then RMSD of the ANTIGEN CA atoms.
                   This is DockQ's LRMSD with the other sample in place of the native: "how far did the antigen move".
  binding modes    average-linkage clustering of those distances, cut at --cutoffs (default 5 and 10 A): how many
                   DISTINCT placements the 25 samples actually hold. 1 = the model is certain (right or wrong), 25 = noise.
  epitope Jaccard  per sample the set of antigen residues with a heavy atom within --contact A of the antibody, then the
                   overlap of those sets over the 300 pairs. 1 = always the same patch of the antigen, 0 = a different
                   epitope every time. This is "interface diversity" in the biologist's sense.

Next to each, from the scoring csv, whether any of the 25 reached DockQ >= 0.23, so diversity can be read against success.

    $MW_PY sh_scripts/fb_abag_diversity.py --run <eval_dir> <name> <label> --run ... --out <dir> [--procs 32]

<eval_dir> is the foldbench_eval directory and <name> the run folder in it. Writes <stem>_<run>.csv (one row per interface),
<stem>.txt (the summary) and <stem>.png (PNG only). Reads the prediction cifs named in the csv, so it wants a CPU job.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.cluster.hierarchy import fcluster, linkage  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

INK, MUTED, GRID, BG = "#1f1f1f", "#6b6b6b", "#e4e2dc", "#fcfbf9"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
KEYS = ["pdb_id", "interface_chain_id_1", "interface_chain_id_2"]
CONTACT = 5.0


# ---------------------------------------------------------------- cif reading

def read_cif(path: str, chains: set[str]) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """-> chain: (CA coords, CA residue ids, heavy-atom coords, residue id of each heavy atom).

    Minimal _atom_site reader; these are our own predicted cifs, one model, no alt locs."""
    cols: list[str] = []
    ca: dict[str, list] = {c: [] for c in chains}
    cid: dict[str, list] = {c: [] for c in chains}
    heavy: dict[str, list] = {c: [] for c in chains}
    hres: dict[str, list] = {c: [] for c in chains}
    with open(path) as fh:
        for line in fh:
            if line.startswith("_atom_site."):
                cols.append(line.strip().split(".", 1)[1])
                continue
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            if not cols:
                raise RuntimeError(f"no _atom_site header in {path}")
            g = dict(zip(cols, line.split(), strict=False))
            ch = g.get("auth_asym_id") or g["label_asym_id"]
            if ch not in chains or g["type_symbol"] == "H":
                continue
            res = g.get("auth_seq_id") or g["label_seq_id"]
            heavy[ch].append((float(g["Cartn_x"]), float(g["Cartn_y"]), float(g["Cartn_z"])))
            hres[ch].append(res)
            if g["label_atom_id"] == "CA":
                ca[ch].append(heavy[ch][-1])
                cid[ch].append(res)
    return {c: (np.array(ca[c], float), np.array(cid[c]), np.array(heavy[c], float), np.array(hres[c]))
            for c in chains}


def kabsch_rmsd(mob_fit: np.ndarray, ref_fit: np.ndarray, mob_mov: np.ndarray, ref_mov: np.ndarray) -> float:
    """Superpose mob_fit on ref_fit, apply to mob_mov, RMSD against ref_mov."""
    mc, rc = mob_fit.mean(0), ref_fit.mean(0)
    u, _, vt = np.linalg.svd((mob_fit - mc).T @ (ref_fit - rc))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    moved = (mob_mov - mc) @ rot.T + rc
    return float(np.sqrt(((moved - ref_mov) ** 2).sum(1).mean()))


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else np.nan


# ---------------------------------------------------------------- one interface

def one(job: tuple) -> dict | None:
    key, ab, ag, paths, best_dockq, cutoffs, fix = job
    try:
        st = [read_cif(p, {ab, ag}) for p in paths]
    except (OSError, RuntimeError, KeyError, ValueError) as e:
        return {"key": key, "error": str(e)[:120]}
    n = len(st)
    ids_ab, ids_ag = st[0][ab][1], st[0][ag][1]
    for s in st:
        if not (np.array_equal(s[ab][1], ids_ab) and np.array_equal(s[ag][1], ids_ag)):
            return {"key": key, "error": "residue ids differ between samples"}
    if len(ids_ab) < 3 or len(ids_ag) < 3:
        return {"key": key, "error": "too few CA atoms"}

    # epitope per sample: antigen residues with a heavy atom within CONTACT of an antibody heavy atom
    epitopes = []
    for s in st:
        pairs = cKDTree(s[ag][2]).query_ball_tree(cKDTree(s[ab][2]), CONTACT)
        epitopes.append({s[ag][3][i] for i, hits in enumerate(pairs) if hits})

    # which chain is held still (the "receptor") and which one's displacement is measured. RMSD is NOT symmetric in
    # this choice: the measured body's atoms swing by its own lever arm, so fixing the small chain and measuring the
    # big one inflates the number for the same physical disagreement.
    rec = {"antibody": ab, "antigen": ag,
           "larger": ab if len(ids_ab) >= len(ids_ag) else ag}[fix]
    lig = ag if rec == ab else ab

    d = np.zeros((n, n))
    jac = []
    for i in range(n):
        for j in range(i + 1, n):
            d[i, j] = d[j, i] = kabsch_rmsd(st[i][rec][0], st[j][rec][0], st[i][lig][0], st[j][lig][0])
            jac.append(jaccard(epitopes[i], epitopes[j]))
    iu = np.triu_indices(n, 1)
    pw = d[iu]
    z = linkage(pw, method="average")
    out = {"key": key, "n_samples": n, "n_res_ab": len(ids_ab), "n_res_ag": len(ids_ag),
           "receptor": "antibody" if rec == ab else "antigen",
           "pair_lrmsd_mean": float(pw.mean()), "pair_lrmsd_median": float(np.median(pw)),
           "pair_lrmsd_min": float(pw.min()), "pair_lrmsd_max": float(pw.max()),
           "epitope_jaccard_mean": float(np.nanmean(jac)), "epitope_jaccard_median": float(np.nanmedian(jac)),
           "epitope_size_mean": float(np.mean([len(e) for e in epitopes])),
           "best_dockq": best_dockq, "solved": int(best_dockq >= 0.23)}
    for c in cutoffs:
        out[f"modes_{c:g}A"] = int(fcluster(z, t=c, criterion="distance").max())
    return out


# ---------------------------------------------------------------- run

def jobs_for(eval_dir: Path, name: str, cutoffs: list[float], fix: str = "antibody") -> list[tuple]:
    df = pd.read_csv(eval_dir / name / "raw/interface_antibody_antigen_ost.csv")
    out = []
    for key, g in df.groupby(KEYS):
        g = g.sort_values(["seed", "sample"])
        ab, ag = str(g["antibody_chain"].iloc[0]), str(g["antigen_chain"].iloc[0])
        if ab == ag:
            continue
        best = float(g["dockq_score"].max()) if g["dockq_score"].notna().any() else np.nan
        out.append((key, ab, ag, list(g["prediction_path"]), best, cutoffs, fix))
    return out


def table(rows: list[dict]) -> pd.DataFrame:
    ok = [r for r in rows if "error" not in r]
    df = pd.DataFrame(ok)
    k = pd.DataFrame(list(df.pop("key")), columns=KEYS)
    return pd.concat([k, df], axis=1).set_index(KEYS)


# ---------------------------------------------------------------- figure

def ecdf(ax, vals, color, label):
    v = np.sort(np.asarray(vals, float))
    v = v[~np.isnan(v)]
    ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=color, lw=2.0, label=label)


def style(ax, xlab, ylab, title, sub):
    ax.set_facecolor(BG)
    ax.set_xlabel(xlab, fontsize=9)
    ax.set_ylabel(ylab, fontsize=9)
    ax.set_title(f"{title}\n", loc="left", fontsize=11.5, fontweight="bold", color=INK)
    ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=8.3, color=MUTED, va="bottom")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def figure(runs: list[tuple[str, pd.DataFrame]], out: Path, stem: str, title: str, cut: float, note: str,
           fix: str = "antibody", short: list[str] | None = None) -> None:
    moved = {"antibody": "antigen", "antigen": "antibody", "larger": "smaller chain"}[fix]
    fixed = "larger chain" if fix == "larger" else fix
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig = plt.figure(figsize=(18.6, 12.2), facecolor=BG)
    gs = fig.add_gridspec(2, 3, left=0.055, right=0.985, top=0.775, bottom=0.115, wspace=0.26, hspace=0.40)

    ax = fig.add_subplot(gs[0, 0])
    for i, (lab, d) in enumerate(runs):
        ecdf(ax, d["pair_lrmsd_mean"], COLORS[i], f"{lab}  (median {d['pair_lrmsd_mean'].median():.1f} Å)")
    style(ax, "mean pairwise LRMSD over the 300 sample pairs (Å)", "share of interfaces at or below",
          "How far apart are the 25 predictions?",
          f"{fixed} superposed, {moved} moved · left = the model agrees with itself")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")

    ax = fig.add_subplot(gs[0, 1])
    for i, (lab, d) in enumerate(runs):
        ecdf(ax, d["epitope_jaccard_mean"], COLORS[i], f"{lab}  (median {d['epitope_jaccard_mean'].median():.2f})")
    style(ax, f"mean epitope overlap (Jaccard) over the 300 pairs", "share of interfaces at or below",
          "Do the 25 use the same epitope?",
          f"antigen residues within {CONTACT:g} Å of the antibody · right = the same patch every time")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    ax = fig.add_subplot(gs[0, 2])
    col = f"modes_{cut:g}A"
    w = 0.8 / len(runs)
    bins = np.arange(1, 26)
    for i, (lab, d) in enumerate(runs):
        h = np.array([(d[col] == b).sum() for b in bins]) / len(d) * 100
        ax.bar(bins + (i - (len(runs) - 1) / 2) * w, h, width=w, color=COLORS[i], label=lab)
    style(ax, f"distinct binding modes among the 25 (average linkage cut at {cut:g} Å)", "% of interfaces",
          "How many different placements?", "1 = one pose, right or wrong · 25 = every sample its own")
    ax.legend(frameon=False, fontsize=8.5)

    if len(runs) >= 2:
        (la, A), (lb, B) = runs[0], runs[1]
        # the paired panels can carry shorter axis names than the legends do (asked 2026-12-17: x = pf16, y = pf8)
        xa, ya = (short[0], short[1]) if short else (la, lb)
        both = A.join(B, how="inner", lsuffix="_a", rsuffix="_b")
        for n, (c, lo, hi, nm, lower) in enumerate(
                [("pair_lrmsd_mean", 0, None, "mean pairwise LRMSD (Å)", True),
                 ("epitope_jaccard_mean", 0, 1, "mean epitope overlap", False)]):
            ax = fig.add_subplot(gs[1, n])
            x, y = both[f"{c}_a"], both[f"{c}_b"]
            clipped = 0
            if hi is None:
                # a single far outlier squashes the cloud; clip to a round bound above the 98th percentile and
                # draw what is past it on the edge, with the count said in the panel
                hi = float(np.ceil(np.nanpercentile(np.r_[x, y], 98) / 10) * 10)
                clipped = int(((x > hi) | (y > hi)).sum())
                x, y = x.clip(lo, hi), y.clip(lo, hi)
            ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1.0)
            ax.scatter(x, y, s=22, c=COLORS[0], edgecolors=BG, linewidths=0.7, alpha=0.75)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal")
            more = int((y > x).sum())
            style(ax, f"{xa}: {nm}", f"{ya}: {nm}", f"Interface by interface: {nm.split('(')[0].strip()}",
                  f"n = {len(both)} interfaces scored in both runs"
                  + (f" · {clipped} past {hi:.0f} Å drawn at the edge" if clipped else ""))
            ax.text(0.03, 0.97, f"above the line ({ya} more diverse): {more}\nbelow: {len(both) - more}",
                    transform=ax.transAxes, ha="left", va="top", fontsize=8.5, linespacing=1.5,
                    bbox=dict(boxstyle="square,pad=0.25", fc=BG, ec="none"))

    ax = fig.add_subplot(gs[1, 2])
    for i, (lab, d) in enumerate(runs):
        ax.scatter(d["pair_lrmsd_mean"], d["best_dockq"], s=20, c=COLORS[i], alpha=0.65, edgecolors=BG,
                   linewidths=0.6, label=f"{lab}  (solved {int(d['solved'].sum())}/{len(d)})")
    ax.axhline(0.23, color=MUTED, lw=0.9, ls="--")
    style(ax, "mean pairwise LRMSD (Å)", "best DockQ of the 25",
          "Does spreading out help?", "dashed: the DockQ 0.23 success line")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.text(0.055, 0.955, title, fontsize=15.5, fontweight="bold")
    fig.text(0.055, 0.885, "Diversity measured between the samples themselves, with no reference to the true structure: "
             f"for each of the 300 pairs of the 25 predictions, the {fixed} of one is superposed on the other and the "
             f"{moved}'s displacement is measured.\nThe LRMSD in the scoring csv cannot do this — it is a distance to the "
             f"native, so two samples on opposite sides of the {fixed} can share one value.", fontsize=10, color=MUTED,
             linespacing=1.5)
    fig.text(0.055, 0.045, "\n".join(textwrap.wrap(note, 215)), fontsize=8.5, color=MUTED, va="top", linespacing=1.6)
    fig.savefig(out / f"{stem}.png", dpi=190, facecolor=BG)


def figure_pair_only(runs, out: Path, stem: str, short, bare: bool, font_scale: float) -> None:
    """Just the interface-by-interface pairwise-LRMSD panel, on its own (asked 2026-12-17)."""
    (la, A), (lb, B) = runs[0], runs[1]
    xa, ya = (short[0], short[1]) if short else (la, lb)
    both = A.join(B, how="inner", lsuffix="_a", rsuffix="_b")
    x, y = both["pair_lrmsd_mean_a"], both["pair_lrmsd_mean_b"]
    hi = float(np.ceil(np.nanpercentile(np.r_[x, y], 98) / 10) * 10)
    clipped = int(((x > hi) | (y > hi)).sum())
    x, y = x.clip(0, hi), y.clip(0, hi)
    fs_ = font_scale
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": fs_ * 10, "axes.edgecolor": GRID,
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig = plt.figure(figsize=(7.6 * fs_, 7.9 * fs_), facecolor=BG)
    ax = fig.add_subplot(111)
    ax.set_facecolor(BG)
    ax.plot([0, hi], [0, hi], color=MUTED, lw=1.0)
    ax.scatter(x, y, s=26 * fs_, c=COLORS[0], edgecolors=BG, linewidths=0.7, alpha=0.75)
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_aspect("equal")
    ax.set_xlabel(f"{xa}: mean pairwise LRMSD (Å)", fontsize=fs_ * 10)
    ax.set_ylabel(f"{ya}: mean pairwise LRMSD (Å)", fontsize=fs_ * 10)
    more = int((y > x).sum())
    ax.text(0.03, 0.97, f"above the line ({ya} more diverse): {more}\nbelow: {len(both) - more}",
            transform=ax.transAxes, ha="left", va="top", fontsize=fs_ * 9, linespacing=1.5,
            bbox=dict(boxstyle="square,pad=0.3", fc=BG, ec="none"))
    if not bare:
        ax.set_title("Interface by interface: mean pairwise LRMSD\n", loc="left", fontsize=fs_ * 12,
                     fontweight="bold", color=INK)
        ax.text(0, 1.015, f"n = {len(both)} interfaces scored in both runs"
                + (f" · {clipped} past {hi:.0f} Å drawn at the edge" if clipped else ""),
                transform=ax.transAxes, fontsize=fs_ * 8.5, color=MUTED, va="bottom")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / f"{stem}.png", dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"wrote {out / (stem + '.png')}  ({len(both)} interfaces)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=3, action="append", required=True, metavar=("EVAL_DIR", "NAME", "LABEL"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stem", default="abag_diversity")
    ap.add_argument("--title", default="Antibody–antigen: how diverse are the 25 predictions of one target?")
    ap.add_argument("--cutoffs", type=float, nargs="+", default=[5.0, 10.0])
    ap.add_argument("--mode-cut", type=float, default=10.0)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--note", default="")
    ap.add_argument("--pair-only", action="store_true",
                    help="write ONLY the interface-by-interface pairwise-LRMSD scatter, as its own png")
    ap.add_argument("--bare", action="store_true", help="with --pair-only: no panel title or subtitle")
    ap.add_argument("--pair-stem", default="abag_pairwise_lrmsd_scatter",
                    help="file name of the --pair-only png; --stem still names the csvs that are read")
    ap.add_argument("--font-scale", type=float, default=1.0)
    ap.add_argument("--short-labels", nargs=2, default=None, metavar=("X", "Y"),
                    help="short names for the paired scatter axes, in place of the full run labels")
    ap.add_argument("--fix", choices=["antibody", "antigen", "larger"], default="antibody",
                    help="which chain is superposed (the receptor); the other one's displacement is what is measured. "
                         "'larger' is DockQ's own rule. The antigen is the larger chain on about half of FoldBench's "
                         "antibody-antigen interfaces, so this choice moves the numbers.")
    ap.add_argument("--from-csv", action="store_true",
                    help="redraw from the per-interface csvs already in --out; reads no structures")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    runs, lines = [], []
    for eval_dir, name, label in a.run:
        slug = label.lower().replace(" ", "_").replace("/", "_")
        csv_path = a.out / f"{a.stem}_{slug}.csv"
        if a.from_csv:
            d, bad, jb = pd.read_csv(csv_path).set_index(KEYS), [], []
        else:
            jb = jobs_for(Path(eval_dir), name, a.cutoffs, a.fix)
            with mp.Pool(a.procs) as pool:
                rows = pool.map(one, jb, chunksize=1)
            bad = [r for r in rows if "error" in r]
            d = table(rows)
            d.to_csv(csv_path, float_format="%.4f")
        runs.append((label, d))
        lines.append(f"\n== {label}   {len(d)} interfaces"
                     + ("" if a.from_csv else f" of {len(jb)} ({len(bad)} failed)"))
        n_nan = int(d["epitope_jaccard_mean"].isna().sum())
        if n_nan:
            lines.append(f"  NO CONTACT AT ALL in any of the 25 (epitope empty, overlap undefined): {n_nan} interfaces")
        for c in ["pair_lrmsd_mean", "pair_lrmsd_median", "epitope_jaccard_mean", "epitope_size_mean",
                  *[f"modes_{c:g}A" for c in a.cutoffs]]:
            q = d[c].quantile([0.25, 0.5, 0.75])
            lines.append(f"  {c:22s} median {q[0.5]:8.3f}   IQR {q[0.25]:7.3f} - {q[0.75]:7.3f}   mean {d[c].mean():8.3f}")
        s = d["solved"] == 1
        lines.append(f"  solved by >=1 of 25: {int(s.sum())}/{len(d)};  mean pairwise LRMSD  solved "
                     f"{d.loc[s, 'pair_lrmsd_mean'].median():.2f}  unsolved {d.loc[~s, 'pair_lrmsd_mean'].median():.2f}")
        lines.append(f"  one mode at {a.mode_cut:g} A: {int((d[f'modes_{a.mode_cut:g}A'] == 1).sum())} interfaces; "
                     f"more than 10 modes: {int((d[f'modes_{a.mode_cut:g}A'] > 10).sum())}")
        for b in bad[:5]:
            lines.append(f"  FAILED {b['key']}: {b['error']}")

    if len(runs) >= 2:
        (la, A), (lb, B) = runs[0], runs[1]
        both = A.join(B, how="inner", lsuffix="_a", rsuffix="_b")
        lines.append(f"\n== paired, {len(both)} interfaces in both")
        for c, nm in [("pair_lrmsd_mean", "mean pairwise LRMSD"), ("epitope_jaccard_mean", "mean epitope overlap"),
                      (f"modes_{a.mode_cut:g}A", f"modes at {a.mode_cut:g} A")]:
            x, y = both[f"{c}_a"], both[f"{c}_b"]
            lines.append(f"  {nm:24s} {la}: {x.median():7.3f}   {lb}: {y.median():7.3f}   "
                         f"{lb} larger on {int((y > x).sum())}/{len(both)}")

    if a.pair_only:
        figure_pair_only(runs, a.out, a.pair_stem, a.short_labels, a.bare, a.font_scale)
        return
    text = "\n".join(lines)
    print(text)
    (a.out / f"{a.stem}.txt").write_text(text + "\n")
    figure(runs, a.out, a.stem, a.title, a.mode_cut, a.note, a.fix, a.short_labels)
    print(f"\n-> {a.out / (a.stem + '.png')}")


if __name__ == "__main__":
    main()

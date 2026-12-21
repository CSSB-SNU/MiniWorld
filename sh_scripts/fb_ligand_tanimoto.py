"""Protein-ligand scores against how familiar the ligand is, chemically, from training (asked 2026-12-17).

x  the mean Tanimoto similarity of the FoldBench ligand to the TRAINING ligands. Morgan fingerprints (radius 2, 2048
   bits, RDKit) from the CCD's own SMILES. "Training ligands" are the CCD non-polymer components whose
   _chem_comp.pdbx_initial_date is on or before the training cut-off (--cutoff, default 2021-09-30, the date of
   /home/psk6950/data/filtering/edge_node/train_item_20210930.tsv): the chemistry that existed in the PDB while the
   model was being trained. This is a PROXY -- it is every such ligand in the CCD, not only the ones the sampler
   actually drew -- and it is stated on the figure.
y  lDDT-PLI, lDDT-LP and ligand RMSD, one panel each, per interface, for every --run.

The mean over thousands of ligands is a narrow number (most pairs of unrelated ligands sit near 0.1), so --also-max
adds the SAME three panels against the similarity to the NEAREST training ligand, which is what "has the model seen
anything like this" usually means.

    $MW_PY sh_scripts/fb_ligand_tanimoto.py --run <eval_dir> <name> <label> [--run ...] --out <dir>
Writes <stem>.png (PNG only) and <stem>.csv (per interface: ligand, both similarities, each run's scores).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
from rdkit.Chem import rdFingerprintGenerator  # noqa: E402

RDLogger.DisableLog("rdApp.*")

INK, MUTED, GRID, BG = "#1f1f1f", "#6b6b6b", "#e4e2dc", "#fcfbf9"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
KEY = ["pdb_id", "native_chain_id_1", "native_chain_id_2", "ligand_id"]
CCD = Path("/home/psk6950/data/CCD/components.cif")
# metrics: column, label, how the 25 samples are reduced, lower-is-better
METRICS = [("lddt-pli", "lDDT-PLI", "max", False), ("lddt-lp", "lDDT-LP", "max", False),
           ("rmsd", "ligand RMSD (Å)", "min", True)]


def read_ccd(path: Path) -> dict[str, tuple[str, str, str]]:
    """-> comp_id: (SMILES, initial date, type). One pass over the 440 MB components.cif."""
    out: dict[str, tuple[str, str, str]] = {}
    cid = date = ctype = smiles = None
    pat = re.compile(r'^(\S+)\s+SMILES_CANONICAL\s+(?:"[^"]*"|\S+)\s+\S+\s+(?:"([^"]*)"|(\S+))\s*$')
    with path.open(errors="ignore") as fh:
        for line in fh:
            if line.startswith("data_"):
                if cid:
                    out[cid] = (smiles or "", date or "", ctype or "")
                cid, date, ctype, smiles = line[5:].strip(), None, None, None
            elif line.startswith("_chem_comp.pdbx_initial_date"):
                date = line.split(maxsplit=1)[1].strip().strip('"')
            elif line.startswith("_chem_comp.type"):
                ctype = line.split(maxsplit=1)[1].strip().strip('"').upper()
            elif smiles is None and "SMILES_CANONICAL" in line and (m := pat.match(line.strip())):
                smiles = m.group(2) or m.group(3)
    if cid:
        out[cid] = (smiles or "", date or "", ctype or "")
    return out


def fingerprints(smiles: dict[str, str]):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps, ids = [], []
    for c, s in smiles.items():
        if not s:
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is None or mol.GetNumHeavyAtoms() < 2:
            continue
        fps.append(gen.GetFingerprint(mol))
        ids.append(c)
    return ids, fps


def per_interface(eval_dir: Path, name: str) -> pd.DataFrame:
    d = pd.read_csv(eval_dir / name / "raw/interface_protein_ligand_ost.csv")
    d = d.dropna(subset=["rmsd", "lddt-pli"])
    g = d.groupby(KEY)
    return pd.DataFrame({f"{c}_best": g[c].agg(how) for c, _, how, _ in METRICS}
                        | {f"{c}_mean": g[c].mean() for c, _, _, _ in METRICS})


def figure_by_run(tab: pd.DataFrame, runs: list, a, xcol: str, xlab: str) -> Path:
    """One row per run, one column per metric. Within a column every panel shares the same x and y range, so the
    three colours are read against an identical frame; the shared range is the metric's own fixed range."""
    fs_ = a.font_scale
    nrow = len(runs)
    sub_all = tab[tab[xcol].notna()]
    xlo, xhi = float(sub_all[xcol].min()), float(sub_all[xcol].max())
    pad = 0.04 * (xhi - xlo or 1.0)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": fs_ * 10, "axes.edgecolor": GRID,
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig = plt.figure(figsize=(6.2 * fs_ * 3, 4.6 * fs_ * nrow + 1.4), facecolor=BG)
    gs = fig.add_gridspec(nrow, 3, left=0.065, right=0.985, top=0.925 - 0.01 * nrow, bottom=0.085,
                          wspace=0.2, hspace=0.3)
    for r, (lab, _) in enumerate(runs):
        for c, (col, ylab, _how, lower) in enumerate(METRICS):
            ax = fig.add_subplot(gs[r, c])
            ax.set_facecolor(BG)
            sub = tab[(tab.run == lab) & tab[xcol].notna()]
            y = sub[f"{col}_{a.reduce}"]
            ax.scatter(sub[xcol], y, s=15 * fs_, c=COLORS[r % len(COLORS)], alpha=0.5, edgecolors="none")
            if col == "rmsd":
                ax.set_ylim(0, 20)
                ax.axhline(2.0, color=MUTED, lw=0.9, ls="--")
            else:
                ax.set_ylim(0, 1)
                ax.axhline(0.8, color=MUTED, lw=0.9, ls="--")
            ax.set_xlim(xlo - pad, xhi + pad)
            if r == nrow - 1:
                ax.set_xlabel(xlab, fontsize=fs_ * 9.5)
            if c == 0:
                ax.set_ylabel(f"{lab}\n{ylab}, {'best' if a.reduce == 'best' else 'average'} of 25",
                              fontsize=fs_ * 9.5)
            else:
                ax.set_ylabel(f"{ylab}, {'best' if a.reduce == 'best' else 'average'} of 25", fontsize=fs_ * 9.5)
            ax.set_title(f"{lab} · {ylab}   (r = {sub[xcol].corr(y):+.2f}, n = {len(sub)})", loc="left",
                         fontsize=fs_ * 10.5, fontweight="bold", color=INK, pad=6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.grid(color=GRID, lw=0.6)
            ax.set_axisbelow(True)
    fig.text(0.065, 0.985, a.title or "Protein–ligand accuracy against how familiar the ligand is from training",
             fontsize=fs_ * 14, fontweight="bold", va="top")
    fig.text(0.065, 0.016, "One dot per scored interface, one row per run. Each column shares the same x and y range, "
             "so the rows are directly comparable. Dashed: the FoldBench success threshold (lDDT 0.8, RMSD 2 Å); "
             "RMSD clipped at 20 Å. r is Pearson's correlation.", fontsize=fs_ * 8, color=MUTED, va="bottom",
             wrap=True)
    out = a.out / f"{a.stem}_by_run.png"
    fig.savefig(out, dpi=190, facecolor=BG)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=3, action="append", required=True, metavar=("EVAL_DIR", "NAME", "LABEL"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stem", default="ligand_tanimoto_vs_score")
    ap.add_argument("--cutoff", default="2021-09-30", help="training cut-off date for the CCD components")
    ap.add_argument("--reduce", choices=["best", "mean"], default="best",
                    help="best = best of the 25 per interface (oracle), mean = the average of the 25")
    ap.add_argument("--also-max", action="store_true", help="second row: similarity to the NEAREST training ligand")
    ap.add_argument("--split-runs", action="store_true",
                    help="also write <stem>_by_run.png: one ROW per run, one COLUMN per metric, the y-axis (and the "
                         "x-axis) shared down each column so the three colours can be compared panel to panel")
    ap.add_argument("--font-scale", type=float, default=1.0)
    ap.add_argument("--title", default=None)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    print(f"reading {CCD} ...", flush=True)
    ccd = read_ccd(CCD)
    train = {c: v[0] for c, v in ccd.items() if v[1] and v[1] <= a.cutoff and "NON-POLYMER" in v[2]}
    print(f"  {len(ccd)} components, {len(train)} non-polymer with a date <= {a.cutoff}")
    tr_ids, tr_fps = fingerprints(train)
    print(f"  {len(tr_fps)} training fingerprints")

    runs = [(lab, per_interface(Path(ed), nm)) for ed, nm, lab in a.run]
    ligs = sorted({str(k[3]).strip("()") for _, d in runs for k in d.index})
    lig_smiles = {c: ccd.get(c, ("", "", ""))[0] for c in ligs}
    lg_ids, lg_fps = fingerprints(lig_smiles)
    print(f"  {len(ligs)} FoldBench ligands, {len(lg_fps)} with a usable SMILES")

    sim = {}
    for c, fp in zip(lg_ids, lg_fps, strict=True):
        s = np.array(DataStructs.BulkTanimotoSimilarity(fp, tr_fps))
        # a ligand present in the training CCD matches itself at 1.0; that is the honest reading of "seen before"
        sim[c] = (float(s.mean()), float(s.max()))
    smean = {c: v[0] for c, v in sim.items()}
    smax = {c: v[1] for c, v in sim.items()}

    rows = []
    for lab, d in runs:
        d = d.reset_index()
        d["ligand"] = d["ligand_id"].astype(str).str.strip("()")
        d["tanimoto_mean"] = d["ligand"].map(smean)
        d["tanimoto_max"] = d["ligand"].map(smax)
        d["run"] = lab
        rows.append(d)
    tab = pd.concat(rows, ignore_index=True)
    tab.to_csv(a.out / f"{a.stem}.csv", index=False, float_format="%.4f")

    fs_ = a.font_scale
    xs = [("tanimoto_mean", "mean Tanimoto to the training ligands")]
    if a.also_max:
        xs.append(("tanimoto_max", "Tanimoto to the NEAREST training ligand"))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": fs_ * 10, "axes.edgecolor": GRID,
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig = plt.figure(figsize=(6.2 * fs_ * 3, 5.9 * fs_ * len(xs) + 1.5), facecolor=BG)
    gs = fig.add_gridspec(len(xs), 3, left=0.06, right=0.985, top=0.855 if len(xs) == 1 else 0.90,
                          bottom=0.095, wspace=0.24, hspace=0.33)
    for r, (xcol, xlab) in enumerate(xs):
        for c, (col, ylab, _how, lower) in enumerate(METRICS):
            ax = fig.add_subplot(gs[r, c])
            ax.set_facecolor(BG)
            for i, (lab, _) in enumerate(runs):
                sub = tab[(tab.run == lab) & tab[xcol].notna()]
                y = sub[f"{col}_{a.reduce}"]
                ax.scatter(sub[xcol], y, s=15 * fs_, c=COLORS[i], alpha=0.5, edgecolors="none",
                           label=f"{lab}  (r = {sub[xcol].corr(y):+.2f})")
            if col == "rmsd":
                ax.set_ylim(0, 20)
                ax.axhline(2.0, color=MUTED, lw=0.9, ls="--")
            else:
                ax.set_ylim(0, 1)
                ax.axhline(0.8, color=MUTED, lw=0.9, ls="--")
            ax.set_xlabel(xlab, fontsize=fs_ * 9.5)
            ax.set_ylabel(f"{ylab}, {'best' if a.reduce == 'best' else 'average'} of 25", fontsize=fs_ * 9.5)
            ax.set_title(f"{ylab}\n", loc="left", fontsize=fs_ * 11.5, fontweight="bold", color=INK)
            ax.text(0, 1.015, "dashed: the FoldBench success threshold" + (" · clipped at 20 Å" if lower else ""),
                    transform=ax.transAxes, fontsize=fs_ * 8.2, color=MUTED, va="bottom")
            ax.legend(frameon=False, fontsize=fs_ * 8.2, loc="upper right" if lower else "lower right")
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.grid(color=GRID, lw=0.6)
            ax.set_axisbelow(True)
    title = a.title or "Protein–ligand accuracy against how familiar the ligand is from training"
    fig.text(0.06, 0.985, title, fontsize=fs_ * 14, fontweight="bold", va="top")
    fig.text(0.06, 0.02, f"One dot per scored interface. x: Morgan fingerprint (radius 2, 2048 bits) Tanimoto of the "
             f"FoldBench ligand against {len(tr_fps):,} CCD non-polymer components first released on or before "
             f"{a.cutoff}, the training cut-off — a proxy for the training ligands: it is the chemistry available to "
             f"the training set, not the sampled set itself. r is Pearson's correlation. Scores: FoldBench's own code "
             f"(OpenStructure 2.8.0), 25 predictions per interface.", fontsize=fs_ * 8, color=MUTED, va="bottom",
             wrap=True)
    fig.savefig(a.out / f"{a.stem}.png", dpi=190, facecolor=BG)
    plt.close(fig)
    print(f"wrote {a.out / (a.stem + '.png')} and {a.stem}.csv")
    if a.split_runs:
        print(f"wrote {figure_by_run(tab, runs, a, *xs[0])}")
    for lab, _ in runs:
        s = tab[tab.run == lab]
        print(f"  {lab:34s} n = {len(s)}  r(mean) = " + ", ".join(
            f"{ylab} {s['tanimoto_mean'].corr(s[f'{col}_{a.reduce}']):+.2f}" for col, ylab, _, _ in METRICS))


if __name__ == "__main__":
    main()

"""Protein-RNA DockQ against how unusual the RNA chemistry is (asked 2026-12-17).

x  the number of NON-CANONICAL residues in the interface's RNA chain: residues of the true structure whose component
   id is not A, U, G or C (modified bases such as PSU, 5MC, 1MA, 2MG, and anything else the CCD spells out). Counted
   from FoldBench's own ground-truth cif, chain by chain, so it is a property of the target, not of any prediction.
y  DockQ of that interface, per --run. DockQ comes from the dockqv2 csv where FoldBench wrote one (it is what the
   paper reports for nucleic interfaces) and from the OST csv otherwise.

    $MW_PY sh_scripts/fb_rna_noncanonical.py --run <eval_dir> <name> <label> [--run ...] --out <dir>
Writes <stem>.png (PNG only) and <stem>.csv (one row per interface and run).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, MUTED, GRID, BG = "#1f1f1f", "#6b6b6b", "#e4e2dc", "#fcfbf9"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
GT = Path("/home/psk6950/data/foldbench/ground_truth")
CANON = {"A", "U", "G", "C"}
KEY = ["pdb_id", "interface_chain_id_1", "interface_chain_id_2"]


def chain_residues(cif: Path) -> dict[str, list[str]]:
    """chain id -> the component id of each residue, in order, keyed by BOTH label_asym_id and auth_asym_id.

    FoldBench's task csv names chains by label_asym_id (8dp3: label A/B/C, auth H/L/R), so keying on auth alone
    silently lost 26 of 70 interfaces. Minimal _atom_site reader."""
    cols: list[str] = []
    seen: dict[str, set] = {}
    out: dict[str, list[str]] = {}
    with cif.open(errors="ignore") as fh:
        for line in fh:
            if line.startswith("_atom_site."):
                cols.append(line.strip().split(".", 1)[1])
                continue
            if not (line.startswith("ATOM") or line.startswith("HETATM")) or not cols:
                continue
            g = dict(zip(cols, line.split(), strict=False))
            res = g.get("label_seq_id") or g.get("auth_seq_id")
            comp = g.get("label_comp_id") or g.get("auth_comp_id")
            for key, ch in (("label", g.get("label_asym_id")), ("auth", g.get("auth_asym_id"))):
                if ch is None:
                    continue
                name = ch if key == "label" else f"auth:{ch}"
                if (name, res, comp) in seen.setdefault(name, set()):
                    continue
                seen[name].add((name, res, comp))
                out.setdefault(name, []).append(comp)
    return out


def rna_chain_stats(pdb_id: str, chains: tuple[str, str], types: tuple[str, str]) -> tuple[int, int] | None:
    """(non-canonical residues, length) of the RNA side of the interface."""
    cif = GT / f"{pdb_id}.cif"
    if not cif.exists():
        return None
    res = chain_residues(cif)
    # the RNA side is the chain the task csv typed as rna; fall back to the chain that looks like RNA
    want = [c for c, t in zip(chains, types, strict=True) if str(t).lower() == "rna"]
    for c in want or list(chains):
        cc = str(c).split("-")[0]
        seq = res.get(cc) or res.get(str(c)) or res.get(f"auth:{cc}") or []
        if not seq:
            continue
        canon = sum(1 for r in seq if r in CANON)
        if canon >= 0.5 * len(seq) or want:   # an RNA chain: mostly A/U/G/C, or the csv says so
            return sum(1 for r in seq if r not in CANON), len(seq)
    return None


def per_interface(eval_dir: Path, name: str) -> pd.DataFrame:
    raw = eval_dir / name / "raw"
    dq = raw / "interface_protein_rna_dockqv2.csv"
    src = dq if dq.exists() and dq.stat().st_size else raw / "interface_protein_rna_ost.csv"
    d = pd.read_csv(src).dropna(subset=["dockq_score"])
    g = d.groupby(KEY)
    out = pd.DataFrame({"dockq_best": g["dockq_score"].max(), "dockq_mean": g["dockq_score"].mean(),
                        "n_samples": g.size()})
    t = pd.read_csv(raw / "interface_protein_rna_ost.csv").groupby(KEY)[
        ["interface_chain_type_1", "interface_chain_type_2"]].first()
    return out.join(t, how="left")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=3, action="append", required=True, metavar=("EVAL_DIR", "NAME", "LABEL"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stem", default="rna_noncanonical_vs_dockq")
    ap.add_argument("--reduce", choices=["best", "mean"], default="best")
    ap.add_argument("--font-scale", type=float, default=1.0)
    ap.add_argument("--per-run-panels", action="store_true", help="one panel per run instead of one shared panel")
    ap.add_argument("--title", default=None)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    runs = [(lab, per_interface(Path(ed), nm)) for ed, nm, lab in a.run]
    stats: dict[tuple, tuple[int, int]] = {}
    for _, d in runs:
        for k, row in d.iterrows():
            if k in stats:
                continue
            s = rna_chain_stats(k[0], (k[1], k[2]),
                                (row.get("interface_chain_type_1"), row.get("interface_chain_type_2")))
            if s:
                stats[k] = s
    print(f"RNA chain read for {len(stats)} of {len({k for _, d in runs for k in d.index})} interfaces")

    rows = []
    for lab, d in runs:
        d = d.copy()
        d["n_noncanonical"] = [stats.get(k, (np.nan, np.nan))[0] for k in d.index]
        d["rna_length"] = [stats.get(k, (np.nan, np.nan))[1] for k in d.index]
        d["run"] = lab
        rows.append(d.reset_index())
    tab = pd.concat(rows, ignore_index=True)
    tab.to_csv(a.out / f"{a.stem}.csv", index=False, float_format="%.4f")

    fs_ = a.font_scale
    ycol = f"dockq_{a.reduce}"
    npan = len(runs) if a.per_run_panels else 1
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": fs_ * 10, "axes.edgecolor": GRID,
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig = plt.figure(figsize=(max(9.6, 6.4 * fs_ * npan) + 0.6, 6.6 * fs_ + 0.8), facecolor=BG)
    gs = fig.add_gridspec(1, npan, left=0.075, right=0.985, top=0.845, bottom=0.175, wspace=0.22)
    xmax = float(np.nanmax(tab["n_noncanonical"])) if tab["n_noncanonical"].notna().any() else 1.0
    for p in range(npan):
        ax = fig.add_subplot(gs[0, p])
        ax.set_facecolor(BG)
        here = runs if npan == 1 else [runs[p]]
        for i, (lab, _) in enumerate(here):
            sub = tab[(tab.run == lab) & tab["n_noncanonical"].notna()]
            col = COLORS[(i if npan == 1 else p) % len(COLORS)]
            ax.scatter(sub["n_noncanonical"], sub[ycol], s=28 * fs_, c=col, alpha=0.65, edgecolors=BG,
                       linewidths=0.6, label=f"{lab}  (r = {sub['n_noncanonical'].corr(sub[ycol]):+.2f}, n = {len(sub)})")
        ax.axhline(0.23, color=MUTED, lw=0.9, ls="--")
        ax.set_xlim(-0.5, xmax * 1.05)
        ax.set_ylim(0, 1)
        ax.set_xlabel("non-canonical residues in the RNA chain", fontsize=fs_ * 9.5)
        ax.set_ylabel(f"DockQ, {'best' if a.reduce == 'best' else 'average'} of 25", fontsize=fs_ * 9.5)
        ax.set_title(("Protein–RNA" if npan == 1 else here[0][0]) + "\n", loc="left", fontsize=fs_ * 11.5,
                     fontweight="bold", color=INK)
        ax.text(0, 1.015, "dashed: the DockQ 0.23 success line", transform=ax.transAxes, fontsize=fs_ * 8.2,
                color=MUTED, va="bottom")
        ax.legend(frameon=False, fontsize=fs_ * 8.2, loc="upper right")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    fig.text(0.075, 0.975, a.title or "Protein–RNA: DockQ vs non-canonical RNA residues",
             fontsize=fs_ * 13, fontweight="bold", va="top")
    fig.text(0.075, 0.012, "One dot per scored interface. Non-canonical = a residue of the ground-truth RNA chain "
             "whose component id is not A, U, G or C (modified bases such as PSU, 5MC, 1MA). Counted from FoldBench's "
             "ground-truth cif, so it is a property of the target. DockQ from DockQv2 where FoldBench wrote it. "
             "r is Pearson's correlation.", fontsize=fs_ * 8, color=MUTED, va="bottom", wrap=True)
    fig.savefig(a.out / f"{a.stem}.png", dpi=190, facecolor=BG)
    print(f"wrote {a.out / (a.stem + '.png')} and {a.stem}.csv")
    for lab, _ in runs:
        s = tab[(tab.run == lab) & tab["n_noncanonical"].notna()]
        print(f"  {lab:34s} n = {len(s)}  median non-canonical {s['n_noncanonical'].median():.0f}  "
              f"r = {s['n_noncanonical'].corr(s[ycol]):+.2f}")


if __name__ == "__main__":
    main()

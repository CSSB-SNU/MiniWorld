"""FoldBench distogram contact AP for phase-1 (trunk only) checkpoints: protein monomer, protein-protein, antibody-antigen,
protein-ligand, protein-DNA, protein-RNA.

Based on scripts/analysis/overfitting_v240/fb_epoch_sweep.py (same inputs, same contact definition, same per-target npz),
extended with protein-ligand interfaces and a merge step. The checkpoints run one after another on the same inputs of a target, and
only one checkpoint's distogram is on the GPU at a time. Per interface (targets/interface_*.csv row), every inter-chain token
pair is scored when both representative atoms are resolved in the answer CIF:
  * contact = representative-atom distance < 8 A; protein CB (CA for Gly), purine C4, pyrimidine C2 (the training distogram's
    representative atoms); a ligand is one token per heavy atom (as in training), so its representative atom is the atom itself
    (matched to the answer CIF by CCD atom name); a canonical residue used as a ligand (e.g. free TRP) is one token (its CB / C4 / C2);
  * score = predicted P(distance bin <= 23) = P(d < 8 A);
  * protein monomer (targets/monomer_protein.csv): the chain against itself, pairs i < j at least --min-seq-sep (24) residues apart
    in sequence (long-range contacts as in CASP; residues closer in sequence touch anyway); the distogram head is symmetric.
The protein-ligand AP is this repo-style distogram metric applied to ligand atoms, not FoldBench's own structure-based ligand score.
Model: the run's phase-1a config plus --override (e.g. +model.trunk.restype_msa_only=true), EMA weights, eval mode (no dropout),
4 recycles, MSA depth 2048 (seed 0, per-chain subsample), as the original sweep.

  python fb_distogram_ap.py --out DIR --shard 0 --nshards 4 --override +model.trunk.restype_msa_only=true ep600=CKPT ep800=CKPT
  python fb_distogram_ap.py --out DIR --classes protein_monomer --tag _monomer ... # npz <target>_monomer.npz, next to the others
  python fb_distogram_ap.py --out DIR --merge          # pooled AP / best F1 / AUROC per class and checkpoint
  python fb_distogram_ap.py --out DIR --dry-run --limit 5   # CPU: inputs and answer mapping only, no model
"""

import argparse
import csv
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path("/home/bsoohyuncd/software/MiniWorld")
CB_BIN = (
    23  # bins 0..23 cover d < 8.0 A (bin k >= 1 is [2.25 + 0.25 (k - 1), 2.25 + 0.25 k))
)
CLASS_CSV = {
    "protein_monomer": "monomer_protein",
    "protein_rna": "interface_protein_rna",
    "protein_dna": "interface_protein_dna",
    "protein_ligand": "interface_protein_ligand",
    "protein_protein": "interface_protein_protein",
    "antibody_antigen": "interface_antibody_antigen",
}
PURINE = {"A", "G", "DA", "DG", "I", "DI"}
PYRIMIDINE = {"C", "U", "T", "DC", "DT", "DU"}

ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
ap.add_argument("--repo", type=Path, default=REPO)
ap.add_argument(
    "--fb",
    type=Path,
    default=Path("/home/psk6950/data/foldbench_v240eval"),
    help="FoldBench with the corrected nucleic inputs",
)
ap.add_argument("--config", default="phase1a_distogram_medium_v240")
ap.add_argument(
    "--override",
    action="append",
    default=[],
    help="Hydra override for the model config (repeatable)",
)
ap.add_argument(
    "--classes",
    default="protein_monomer,protein_protein,antibody_antigen,protein_ligand,protein_dna,protein_rna",
)
ap.add_argument(
    "--min-seq-sep",
    type=int,
    default=24,
    help="protein monomer: smallest sequence separation j - i of a scored pair",
)
ap.add_argument(
    "--tag",
    default="",
    help="suffix of the per-target npz name (<target><tag>.npz), e.g. _monomer next to an earlier run's files",
)
ap.add_argument("--weights", choices=("ema", "raw"), default="ema")
ap.add_argument("--recycles", type=int, default=4)
ap.add_argument("--max-msa-depth", type=int, default=2048)
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument(
    "--merge",
    action="store_true",
    help="merge the per-target npz in --out and print the table",
)
ap.add_argument(
    "--dry-run",
    action="store_true",
    help="build inputs and answer mapping only (CPU, no model)",
)
ap.add_argument(
    "ckpts", nargs="*", help="name=path of full training checkpoints (names like ep600)"
)
args = ap.parse_args()
classes = args.classes.split(",")


# ----------------------------------------------------------------------------------------------------------------- merge
def pooled_metrics(p: np.ndarray, y: np.ndarray) -> dict | None:
    n_pos, n = int(y.sum()), len(y)
    if n_pos == 0 or n_pos == n:
        return None
    order = np.argsort(-p, kind="stable")
    ys = y[order]
    tp = np.cumsum(ys)
    prec, rec = tp / np.arange(1, n + 1), tp / n_pos
    ranks = np.empty(n)
    ranks[np.argsort(p, kind="stable")] = np.arange(1, n + 1)
    return {
        "ap": float((prec * ys).sum() / n_pos),
        "best_f1": float((2 * prec * rec / np.maximum(prec + rec, 1e-12)).max()),
        "auroc": float(
            (ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (n - n_pos))
        ),
    }


def merge(out: Path) -> None:
    acc: dict = {}
    counts = {c: {"targets": 0, "scored": 0, "not_scored": 0} for c in classes}
    skipped = []
    for f in sorted(out.glob("*.npz")):
        z = np.load(f, allow_pickle=True)
        if "skipped" in z.files:
            skipped.append((f.stem, str(z["skipped"])))
            continue
        info = json.loads(str(z["info"]))
        for c in classes:
            rows = [r for r in info if r[0] == c]
            if rows:
                counts[c]["targets"] += 1
            counts[c]["scored"] += sum(isinstance(r[3], int) for r in rows)
            counts[c]["not_scored"] += sum(not isinstance(r[3], int) for r in rows)
            if f"{c}|y" not in z.files:
                continue
            a = acc.setdefault(
                c,
                {
                    "y": [],
                    "d": [],
                    "iface": [],
                    "m": defaultdict(lambda: {"p": [], "e": []}),
                },
            )
            a["y"].append(z[f"{c}|y"])
            a["d"].append(z[f"{c}|d"])
            a["iface"].append(np.char.add(f"{f.stem}#", z[f"{c}|n"].astype(str)))
            for k in z.files:
                if k.startswith(f"{c}|") and k.endswith("|p"):
                    name = k.split("|")[1]
                    a["m"][name]["p"].append(z[k])
                    a["m"][name]["e"].append(z[k[:-1] + "e"])
    print(
        f"targets skipped (input build / OOM): {len(skipped)}"
        + (f"  {skipped[:8]}" if skipped else "")
    )
    res = {}
    for c in classes:
        if c not in acc:
            print(f"\n== {c}: nothing scored ({counts[c]})")
            continue
        y, dt, iface = (
            np.concatenate(acc[c]["y"]),
            np.concatenate(acc[c]["d"]),
            np.concatenate(acc[c]["iface"]),
        )
        _, inv = np.unique(iface, return_inverse=True)
        by_iface = np.argsort(inv, kind="stable")
        slices = np.split(
            by_iface, np.cumsum(np.bincount(inv))[:-1]
        )  # pair indices of each interface
        print(
            f"\n== {c}: {counts[c]['targets']} targets, {counts[c]['scored']} interfaces scored ({counts[c]['not_scored']} not scored),"
            f" {len(y):,} pairs, {int(y.sum()):,} contacts (< 8 A)"
        )
        print(
            "  model |   AP   | best F1 | AUROC  | per-interface AP: median (n)    | |E[d]-d| for d < 20 A"
        )
        for name in sorted(acc[c]["m"], key=lambda s: int(re.sub(r"\D", "", s) or 0)):
            p, e = (
                np.concatenate(acc[c]["m"][name]["p"]),
                np.concatenate(acc[c]["m"][name]["e"]),
            )
            m = pooled_metrics(p, y)
            per = [pooled_metrics(p[s], y[s]) for s in slices]
            per_ap = np.array([x["ap"] for x in per if x is not None])
            near = dt < 20
            mae = float(np.abs(e[near] - dt[near]).mean())
            res.setdefault(c, {})[name] = dict(
                m,
                per_interface_ap_median=float(np.median(per_ap)),
                n_interfaces_with_contacts=len(per_ap),
                mae_d_lt_20=mae,
            )
            print(
                f"  {name:>5} | {m['ap']:.4f} | {m['best_f1']:.4f}  | {m['auroc']:.4f} | {np.median(per_ap):.4f} ({len(per_ap):3d} interfaces)"
                f"         | {mae:.2f} A"
            )
    (out / "merged.json").write_text(
        json.dumps({"counts": counts, "skipped": skipped, "results": res}, indent=1)
    )
    print(f"\nwritten {out / 'merged.json'}")


if args.merge:
    merge(args.out)
    sys.exit(0)

# ------------------------------------------------------------------------------------------------------------ evaluate
import torch  # noqa: E402
import yaml  # noqa: E402
from Bio.PDB.MMCIF2Dict import MMCIF2Dict  # noqa: E402

sys.path[:0] = [str(args.repo / "scripts"), str(args.repo / "src")]
from miniworld.data.constants import CANONICAL_CHEMCOMPS  # noqa: E402
from miniworld.data.inference import InferenceSpec, build_inference_batch  # noqa: E402
from miniworld.data.inference.ccd import CCDLookup  # noqa: E402
from miniworld.data.inference.fasta import parse_fasta_file  # noqa: E402

args.out.mkdir(parents=True, exist_ok=True)

# interfaces per target and class
ifaces: dict = defaultdict(
    lambda: defaultdict(set)
)  # target -> class -> {(chain1, chain2)}
for cls in classes:
    for r in csv.DictReader(open(args.fb / "targets" / f"{CLASS_CSV[cls]}.csv")):
        if cls == "protein_monomer":
            pair = (r["chain_id"], r["chain_id"])  # the chain against itself
        elif cls == "antibody_antigen":
            pair = (r["antibody_chain"], r["antigen_chain"])
        elif cls == "protein_ligand":
            types = (r["native_chain_type_1"], r["native_chain_type_2"])
            c1, c2 = r["native_chain_id_1"], r["native_chain_id_2"]
            pair = (
                (c1, c2) if types == ("protein", "ligand") else (c2, c1)
            )  # (protein chain, ligand chain)
        else:
            pair = (r["interface_chain_id_1"], r["interface_chain_id_2"])
        ifaces[r["pdb_id"]][cls].add(pair)
chain_meta = {}  # (target, chain) -> (entity_type, n_res_used, trim_offset)
for r in csv.DictReader(open(args.fb / "meta/chain_seqid_map.tsv"), delimiter="\t"):
    chain_meta[(r["target"], r["chain_id"])] = (
        r["entity_type"],
        int(r["n_res_used"] or 0),
        int(r["trim_offset"] or 0),
    )
order = {c: i for i, c in enumerate(CLASS_CSV)}
targets = sorted(ifaces, key=lambda t: (min(order[c] for c in ifaces[t]), t))
targets = [t for i, t in enumerate(targets) if i % args.nshards == args.shard]
if args.limit:
    targets = targets[: args.limit]
print(
    f"shard {args.shard}/{args.nshards}: {len(targets)} targets, classes {classes}",
    flush=True,
)

# models
models: dict = {}
dev = torch.device("cpu" if args.dry_run else "cuda")
if not args.dry_run:
    from hydra import compose, initialize_config_dir
    from run_miniworld_distogram_train import Config
    from run_miniworld_diffusion_inference import _pad_inference_batch

    from miniworld.models.distogram_only.model_mini_swa import MiniSWAModel
    from miniworld.training.precision import apply_precision, model_autocast

    with initialize_config_dir(str(args.repo / "configs/miniworld"), version_base=None):
        cfg = Config.model_validate(
            compose(config_name=args.config, overrides=args.override)
        )
    print(
        f"model config {args.config} + {args.override}: restype_msa_only={getattr(cfg.model.trunk, 'restype_msa_only', None)}",
        flush=True,
    )
    nb = cfg.model.shared.n_distogram_bins
    cen = 2.25 + 0.25 * (np.arange(nb) - 0.5)
    cen[0], cen[-1] = 2.0, 26.0
    cen_t = torch.from_numpy(cen).float().to(dev)
    for spec_ in args.ckpts:
        name, path = spec_.split("=", 1)
        st = torch.load(path, map_location="cpu", weights_only=False)
        key = (
            "ema_state_dict"
            if args.weights == "ema" and "ema_state_dict" in st
            else "model_state_dict"
        )
        m = apply_precision(MiniSWAModel(cfg.model), "bf16-mixed")
        r = m.load_state_dict(st[key], strict=False)
        print(
            f"{name}: {path} epoch {st.get('epoch')} step {st.get('global_step')}, {key}: missing {len(r.missing_keys)} unexpected {len(r.unexpected_keys)}",
            flush=True,
        )
        if r.missing_keys:
            sys.exit(
                f"{name}: {len(r.missing_keys)} model weights missing from the checkpoint, e.g. {r.missing_keys[:3]}"
            )
        models[name] = m.to(dev).eval()
        del st


# answer CIF
def read_answer(path: Path):
    d = MMCIF2Dict(str(path))
    n = len(d["_atom_site.label_asym_id"])
    asym, seq, atom, comp = (
        d[f"_atom_site.{k}"]
        for k in ("label_asym_id", "label_seq_id", "label_atom_id", "label_comp_id")
    )
    auth_seq = d.get("_atom_site.auth_seq_id", seq)
    elem = d.get("_atom_site.type_symbol", ["C"] * n)
    model = d.get("_atom_site.pdbx_PDB_model_num", ["1"] * n)
    alt = d.get("_atom_site.label_alt_id", ["."] * n)
    xyz = np.stack(
        [np.asarray(d[f"_atom_site.Cartn_{c}"], dtype=np.float64) for c in "xyz"], axis=1
    )
    poly = {}  # (chain, label_seq_id, atom) -> (comp, xyz)
    lig = defaultdict(
        dict
    )  # chain -> {(auth_seq_id, comp): {atom: xyz}} in order of appearance
    for i in range(n):
        if (
            model[i] not in ("1", "?", ".")
            or alt[i] not in (".", "?", "A")
            or elem[i] in ("H", "D")
        ):
            continue
        if seq[i] in (".", "?"):
            lig[asym[i]].setdefault((auth_seq[i], comp[i]), {}).setdefault(
                atom[i], xyz[i]
            )
        else:
            poly.setdefault((asym[i], seq[i], atom[i]), (comp[i], xyz[i]))
    return poly, lig


def residue_rep_atom(comp: str, protein: bool) -> str | None:
    if protein:
        return "CA" if comp == "GLY" else "CB"
    return "C4" if comp in PURINE else ("C2" if comp in PYRIMIDINE else None)


# main loop
t0 = time.time()
ccd = None
for ti, t in enumerate(targets):
    outp = args.out / f"{t}{args.tag}.npz"
    if outp.exists() and not args.dry_run:
        continue
    ydoc = yaml.safe_load(open(args.fb / "inputs" / t / "data.yaml"))
    spec = InferenceSpec.from_yaml(args.fb / "inputs" / t / "data.yaml")
    if not spec.no_pairing_msa:
        spec = spec.model_copy(update={"no_pairing_msa": True})
    name2idx = {v: int(k) for k, v in ydoc["chain_names"].items()}
    ccd = ccd or CCDLookup(spec.ccd_db)
    try:
        batch = build_inference_batch(
            spec,
            max_msa_depth=args.max_msa_depth,
            missing_policy="query",
            seed=0,
            msa_subsample=True,
        )
    except Exception as e:  # noqa: BLE001
        print(
            f"[{ti + 1}/{len(targets)}] {t}: input build failed {type(e).__name__}: {str(e)[:120]}",
            flush=True,
        )
        if not args.dry_run:
            np.savez(outp, skipped=f"build {type(e).__name__}: {str(e)[:200]}")
        continue
    ltok = int(batch.token_length)
    asym = batch.scheme.token_asym_id[0].cpu().numpy()
    poly, lig = read_answer(args.fb / "ground_truth" / f"{t}.cif")
    cache: dict = {}

    def chain_xyz(c: str):
        """(token indices, representative-atom xyz with NaN where unresolved) of a protein / nucleic / ligand chain, or None."""
        if c in cache:
            return cache[c]
        cache[c] = None
        if c not in name2idx:
            return None
        idx = np.nonzero(asym == name2idx[c])[0]
        et, n_used, off = chain_meta.get((t, c), (None, 0, 0))
        if et is None or len(idx) == 0:
            return None
        pos = np.full((len(idx), 3), np.nan)
        if (
            "peptide" in et or "ribo" in et
        ):  # polymer: one token per residue, numbered like the answer (label_seq_id + trim offset)
            if len(idx) != n_used:
                return None
            for k in range(len(idx)):
                s = str(k + 1 + off)
                anchors = (
                    ("CA",) if "peptide" in et else ("C1'", "P", "C4", "C2")
                )  # as the original: no CA, no protein residue
                anchor = next(
                    (poly[(c, s, a)] for a in anchors if (c, s, a) in poly), None
                )
                if anchor is None:
                    continue
                atom = residue_rep_atom(anchor[0], "peptide" in et)
                v = poly.get((c, s, atom)) if atom else None
                if v is not None:
                    pos[k] = v[1]
        elif et in (
            "non-polymer",
            "branched",
        ):  # ligand: residues as in the input fasta, one token per heavy atom
            letter = ydoc["chain_letters"][str(name2idx[c])]
            comps = parse_fasta_file(
                Path(ydoc["fasta"][letter]), chain_index=name2idx[c]
            ).chemcomp_ids
            answer_res = list(lig.get(c, {}).items())
            reps = []  # (residue k, atom name) per token
            for k, comp in enumerate(comps):
                if comp in CANONICAL_CHEMCOMPS:
                    reps.append(
                        (k, residue_rep_atom(comp, comp not in PURINE | PYRIMIDINE))
                    )
                else:
                    reps.extend((k, a) for a in ccd[comp].atom_ids)
            if len(reps) != len(idx) or len(answer_res) != len(comps):
                return None
            for j, (k, atom) in enumerate(reps):
                (_, comp_answer), atoms = answer_res[k]
                if comp_answer == comps[k] and atom in atoms:
                    pos[j] = atoms[atom]
        else:
            return None
        cache[c] = (idx, pos)
        return cache[c]

    def pair_geometry(c1: str, c2: str):
        """(token indices of chain 1, of chain 2, scored-pair mask, true distances), or why the pair is not scored."""
        g1, g2 = chain_xyz(c1), chain_xyz(c2)
        if g1 is None or g2 is None:
            return "layout"
        (i1, p1), (i2, p2) = g1, g2
        dist = np.linalg.norm(p1[:, None, :] - p2[None, :, :], axis=-1)
        valid = ~np.isnan(dist)
        if c1 == c2:  # monomer: pairs i < j at least --min-seq-sep apart in sequence
            k = np.arange(len(i1))
            valid &= k[None, :] - k[:, None] >= args.min_seq_sep
        return (i1, i2, valid, dist) if valid.any() else "unresolved"

    if args.dry_run:
        for cls, pairs in ifaces[t].items():
            for c1, c2 in sorted(pairs):
                g = pair_geometry(c1, c2)
                if isinstance(g, str):
                    print(f"  {t} {cls} {c1}-{c2}: not scored ({g})", flush=True)
                    continue
                i1, i2, ok, dd = g
                print(
                    f"  {t} {cls} {c1}-{c2}: tokens {len(i1)} x {len(i2)}, pairs {ok.sum()}, contacts < 8 A {(dd[ok] < 8).sum()},"
                    f" min d {dd[ok].min():.1f} A",
                    flush=True,
                )
        continue

    # interface geometry first; then one checkpoint at a time, its interface probabilities taken before the next one runs
    todo, info = (
        [],
        [],
    )  # todo: (class, token indices of chain 1, of chain 2, resolved-pair mask, true distance of the resolved pairs)
    for cls, pairs in ifaces[t].items():
        for c1, c2 in sorted(pairs):
            g = pair_geometry(c1, c2)
            if isinstance(g, str):
                info.append((cls, c1, c2, g))
                continue
            i1, i2, valid, dist = g
            todo.append((cls, i1, i2, valid, dist[valid]))
            info.append((cls, c1, c2, int((dist[valid] < 8.0).sum())))
    rec: dict = {}
    for cls, _, _, _, dtrue in todo:
        n_prev = len(rec.setdefault(f"{cls}|n", []))
        rec[f"{cls}|n"].append(np.full(len(dtrue), n_prev, dtype=np.int32))
        rec.setdefault(f"{cls}|y", []).append(dtrue < 8.0)
        rec.setdefault(f"{cls}|d", []).append(dtrue.astype(np.float32))
    if todo:
        padded = _pad_inference_batch(batch, 8).to(device=dev)
        try:
            for mname, m in models.items():
                m._forced_n_recycle = args.recycles
                with torch.no_grad(), model_autocast(m):
                    lg = m(
                        padded.msa,
                        padded.reference,
                        padded.scheme,
                        padded.sequence,
                        padded.structure,
                        padded.template,
                    )[0, :ltok, :ltok].float()
                with torch.no_grad():
                    for cls, i1, i2, valid, _ in todo:
                        ii, jj, vt = (
                            torch.from_numpy(x).to(dev) for x in (i1, i2, valid)
                        )
                        prob = torch.softmax(lg[ii][:, jj], -1)
                        rec.setdefault(f"{cls}|{mname}|p", []).append(
                            prob[..., : CB_BIN + 1]
                            .sum(-1)[vt]
                            .cpu()
                            .numpy()
                            .astype(np.float32)
                        )
                        rec.setdefault(f"{cls}|{mname}|e", []).append(
                            (prob * cen_t).sum(-1)[vt].cpu().numpy().astype(np.float32)
                        )
                del lg, prob
        except torch.cuda.OutOfMemoryError:
            print(
                f"[{ti + 1}/{len(targets)}] {t}: {ltok} tokens, CUDA OOM, skipped",
                flush=True,
            )
            np.savez(outp, skipped=f"oom tokens {ltok}")
            lg = prob = None
            del padded
            torch.cuda.empty_cache()
            continue
        del padded
    np.savez_compressed(
        outp,
        **{k: np.concatenate(v) for k, v in rec.items()},
        info=json.dumps(info),
        tokens=ltok,
    )
    n_ok = sum(isinstance(x[3], int) for x in info)
    print(
        f"[{ti + 1}/{len(targets)}] {t}: {ltok} tokens, interfaces scored {n_ok}/{len(info)}  {time.time() - t0:.0f} s",
        flush=True,
    )
print(f"SHARD_DONE {args.shard}", flush=True)

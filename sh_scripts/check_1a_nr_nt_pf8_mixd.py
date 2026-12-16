"""CPU check of the no-restype phase 1a "pf8 mix D" (pairformer 8, no templates, no recycling, distillation chain fix on NFS data,
protein-ligand sampler weight 200 = 35 % of all training draws; asked 2026-12-10). Copy of check_1a_nr_nt_pf16.py with those two checks.

    $MW_PY sh_scripts/check_1a_nr_nt_pf8_mixd.py --config phase1a_distogram_medium_v240_nr_nt_pf8 --draws 40 -- <overrides...>

1. composes the config with the overrides and requires: restype_msa_only, use_template false, n_recycle_max 1, pairformer 8 blocks, sampler.protein_ligand 200 (others as main),
   crop 384, 800 epochs, 4 x 64 = 256 per step at --gpus 4, the corrected train_item table, chain 'A' for protein_monomer /
   short_protein_monomer and '1' for disordered_pdb, every data path readable, the catalog under the run base;
2. builds the item catalog (or loads it when it exists with the config's fingerprint) and prints the rows per source and the
   distillation rows' chain ids;
3. draws --draws items of every source and runs the training preprocessing (crop, MSA, features) on each one, WITHOUT the loader's
   silent redraw: a WrongCroppingError is counted as a failure. A source with > 10 % failures fails the check (the old table failed 100 %).
Exit 0 = pass, 1 = fail.
"""

from __future__ import annotations

import argparse
import collections
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path("/home/bsoohyuncd/software/MiniWorld")
DISTFIX = "/home/psk6950/data/filtering/edge_node/train_item_20210930_distfix.tsv"
# main's sampler (sum 105) with protein_ligand 25 -> 200: 200 / 280 of the pdb draws (49.0 %) = 35.0 % of all draws
SAMPLER = {"protein_protein": 25.0, "protein_ligand": 200.0, "protein_dna": 10.0, "protein_rna": 20.0, "antibody_protein": 10.0, "dna_dna": 5.0,
           "rna_rna": 5.0, "dna_rna": 0.5, "antibody_antibody": 0.5, "antibody_ligand": 1.0, "na_ligand": 1.0, "etc_interface": 1.0, "sole": 1.0}
CHAINS = {"protein_monomer": ["A"], "short_protein_monomer": ["A"], "disordered_pdb": ["1"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="phase1a_distogram_medium_v240_nr_nt_pf8")
    ap.add_argument("--gpus", type=int, default=4)
    ap.add_argument("--draws", type=int, default=40)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    sys.path.insert(0, str(REPO / "scripts"))
    from hydra import compose, initialize_config_dir
    from run_miniworld_distogram_train import Config

    with initialize_config_dir(str(REPO / "configs/miniworld"), version_base=None):
        cfg = Config.model_validate(compose(config_name=args.config, overrides=args.overrides))
    tr, t, db, c = cfg.model.trunk, cfg.train, cfg.data.train_db, cfg.data.crop
    srcs = {s.name: s for s in db.distillation_sources}
    print(
        f"[1a] {args.config}: restype_msa_only {tr.restype_msa_only} | use_template {tr.use_template} | n_recycle_max {tr.n_recycle_max} | "
        f"pairformer {tr.pairformer.n_block} | crop {c.max_tokens}/{c.max_atoms} | epochs {t.num_epoch} | {args.gpus} GPUs x "
        f"{t.num_batch if hasattr(t, 'num_batch') else 1} x grad_accum {t.grad_accum_steps} | precision {t.precision} | "
        f"run_dir {t.run_dir}",
        flush=True,
    )
    print(f"[1a] data: train_item {db.train_item_path} | catalog {db.catalog_cache_path} | source weights {db.source_weights}", flush=True)
    for name, s in srcs.items():
        print(f"     {name}: chain_ids {s.chain_ids} | cif {s.cif_db_path}", flush=True)
    per_step = args.gpus * getattr(t, "num_batch", 1) * t.grad_accum_steps
    checks = [
        (tr.restype_msa_only, "restype_msa_only is off"),
        (tr.use_template is False, "the template module is on"),
        (tr.n_recycle_max == 1, f"n_recycle_max {tr.n_recycle_max} (recycling on)"),
        (tr.pairformer.n_block == 8, f"pairformer {tr.pairformer.n_block} blocks"),
        (cfg.data.sampler.model_dump() == SAMPLER, f"sampler {cfg.data.sampler.model_dump()}"),
        ((c.max_tokens, c.max_atoms) == (384, 4096), "crop is not 384 / 4096"),
        (t.num_epoch == 800, f"num_epoch {t.num_epoch}"),
        (per_step == 256, f"{per_step} samples per optimizer step, not 256"),
        (str(db.train_item_path) == DISTFIX, "not the corrected (distfix) train_item table"),
        (all(srcs.get(k) is not None and list(srcs[k].chain_ids) == v for k, v in CHAINS.items()), "distillation chain ids are not A / A / 1"),
        (str(db.catalog_cache_path).startswith(str(REPO / "runs")), "the catalog is not under your runs/"),
    ]
    paths = [db.train_item_path, db.resources_index_path, db.antibody_seq_id_path, db.ccd_preprocessed_path,
             db.pdb.cif_db_path, db.pdb.a3m_db_path, db.pdb.a3m_rna_db_path]
    for s in srcs.values():
        paths += [s.cif_db_path, *s.a3m_db_paths]
    checks += [(Path(p).exists() and os.access(p, os.R_OK), f"cannot read {p}") for p in paths if p]
    problems = [msg for ok, msg in checks if not ok]

    from miniworld.data.dataloader.dataloader import BioMolData, WrongCroppingError

    Path(db.catalog_cache_path).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ds = BioMolData(BioMolData.BioMolConfig(crop_config=cfg.data.crop, msa_config=cfg.data.msa, DB_config=db,
                                            sampler_config=cfg.data.sampler, tokenizer_config=cfg.data.tokenizer))
    n = len(ds)
    print(f"[1a] catalog: {n:,} items in {time.time() - t0:.0f} s ({db.catalog_cache_path})", flush=True)
    source = np.array([r.source for r in ds.items])
    weights = np.asarray(ds.weights, dtype=float)
    for s in sorted(set(source)):
        m = source == s
        chains = collections.Counter(",".join(ds.items[i].chain_ids) for i in np.flatnonzero(m)[:2000])
        print(f"     {s:24s} {m.sum():12,d} rows | sampling share {weights[m].sum() / weights.sum():6.3f} | chain_ids of the first 2,000 "
              f"{dict(chains.most_common(3))}", flush=True)

    rng = np.random.default_rng(0)
    for s in sorted(set(source)):
        idx = rng.choice(np.flatnonzero(source == s), size=min(args.draws, int((source == s).sum())), replace=False)
        ok, fail, t1 = 0, collections.Counter(), time.time()
        for i in idx:
            try:
                ds.preprocessor.process(ds.items[int(i)], rng=np.random.default_rng(int(i)))
                ok += 1
            except WrongCroppingError as exc:  # what the loader would silently redraw
                fail[f"WrongCroppingError: {str(exc)[:80]}"] += 1
            except Exception as exc:  # noqa: BLE001
                fail[f"{type(exc).__name__}: {str(exc)[:80]}"] += 1
        print(f"[1a] draw {s:24s} {ok}/{len(idx)} loaded ({(time.time() - t1) / max(len(idx), 1):.2f} s each) {dict(fail)}", flush=True)
        if ok < 0.9 * len(idx):  # an odd record may fail (the loader redraws it); a broken source fails all
            problems.append(f"{s}: {len(idx) - ok} of {len(idx)} draws failed")

    # control: the same protein_monomer records with the OLD table's chain '1' must fail (shows what the fix changes)
    import dataclasses

    old_ok = 0
    pm = np.flatnonzero(source == "protein_monomer")[:5]
    for i in pm:
        rec = dataclasses.replace(ds.items[int(i)], chain_ids=("1",))
        try:
            ds.preprocessor.process(rec, rng=np.random.default_rng(int(i)))
            old_ok += 1
        except Exception:  # noqa: BLE001, S110
            pass
    print(f"[1a] control: protein_monomer with the old chain '1': {old_ok}/{len(pm)} loaded (expected 0)", flush=True)

    for p in problems:
        print(f"[1a] PROBLEM: {p}", flush=True)
    print("[1a] OK" if not problems else "[1a] FAILED", flush=True)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

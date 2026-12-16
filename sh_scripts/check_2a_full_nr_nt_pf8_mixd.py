"""CPU check before phase 2a_full (trunk unfrozen) of the no-restype "pf8 mix D" run (pairformer 8, protein-ligand 35 %). Copy of check_2a_full_nr_nt_pf16.py. No GPU, no data loading.
Run from the code checkout with its environment:

    $MW_PY sh_scripts/check_2a_full_nr_nt_pf8_mixd.py --seed <seed.pt> -- <overrides...>

Composes configs/miniworld/phase2a_full_medium_v240_fp32logit.yaml (main's unfrozen 2a recipe) with the overrides and requires:
  * every module trainable: model.freeze_trunk false, param_policy freeze [] and default load_existing, every model parameter requires grad;
  * main's recipe: fp32 pair-bias logits, distogram loss 0.03, trunk_lr_scale 1.0, 100 epochs;
  * this run's trunk: restype_msa_only, no template module, n_recycle_max 1, pairformer 8 blocks;
  * this run's data: the distfix train_item table, distillation chains [A] / [A], sampler.protein_ligand 200 (1a's);
  * the catalog fingerprint matches the config (the trainer reads it as is, never rebuilds it);
  * every seed tensor fits the 2a model, and every trunk tensor of the 2a model is in the seed (only the new diffusion head is new).
Exit status 0 = pass, 1 = fail.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

DISTFIX = "/home/psk6950/data/filtering/edge_node/train_item_20210930_distfix.tsv"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--config", default="phase2a_full_medium_v240_fp32logit")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    repo = Path.cwd()
    sys.path.insert(0, str(repo / "scripts"))
    from hydra import compose, initialize_config_dir
    from run_miniworld_diffusion_train import Config

    with initialize_config_dir(str(repo / "configs/miniworld"), version_base=None):
        cfg = Config.model_validate(compose(config_name=args.config, overrides=args.overrides))
    m, t, d = cfg.model, cfg.train, cfg.data
    pol = t.param_policy
    print(
        f"[2a_full] {args.config}: epochs {t.num_epoch} | crop {d.crop.max_tokens}/{d.crop.max_atoms} | freeze_trunk {m.freeze_trunk} | "
        f"param_policy freeze {list(pol.freeze)} default {pol.default} | trunk_lr_scale {t.trunk_lr_scale} | "
        f"distogram_head_lr_scale {t.distogram_head_lr_scale} | distogram_loss {cfg.loss.distogram_loss} | "
        f"fp32_pair_bias {m.diffusion.token_dit.fp32_pair_bias} | restype_msa_only {m.trunk.restype_msa_only} | "
        f"use_template {m.trunk.use_template} | n_recycle_max {m.trunk.n_recycle_max} | pairformer {m.trunk.pairformer.n_block} | "
        f"grad_accum {t.grad_accum_steps} | precision {t.precision} | run_dir {t.run_dir}",
        flush=True,
    )
    problems = []
    want = {
        "model.freeze_trunk": (m.freeze_trunk, False),
        "train.param_policy.default": (pol.default, "load_existing"),
        "train.param_policy.freeze": (list(pol.freeze), []),
        "train.trunk_lr_scale": (t.trunk_lr_scale, 1.0),
        "train.distogram_head_lr_scale": (t.distogram_head_lr_scale, 1.0),
        "loss.distogram_loss": (cfg.loss.distogram_loss, 0.03),
        "token_dit.fp32_pair_bias": (m.diffusion.token_dit.fp32_pair_bias, True),
        "train.num_epoch": (t.num_epoch, 100),
        "model.trunk.restype_msa_only": (m.trunk.restype_msa_only, True),
        "model.trunk.use_template": (m.trunk.use_template, False),
        "model.trunk.n_recycle_max": (m.trunk.n_recycle_max, 1),
        "model.trunk.pairformer.n_block": (m.trunk.pairformer.n_block, 8),
        "data.sampler.protein_ligand": (d.sampler.protein_ligand, 200.0),
        "data.train_db.train_item_path": (str(d.train_db.train_item_path), DISTFIX),
    }
    for k, (got, exp) in want.items():
        if got != exp:
            problems.append(f"{k} = {got!r}, expected {exp!r}")
    srcs = list(d.train_db.distillation_sources or [])
    chains = [list(getattr(s, "chain_ids", None) or []) for s in srcs]
    print(f"[2a_full] distillation sources: {[(getattr(s, 'name', '?'), c) for s, c in zip(srcs, chains)]}", flush=True)
    if len(chains) < 2 or chains[0] != ["A"] or chains[1] != ["A"]:
        problems.append(f"distillation_sources.0/1 chain_ids {chains[:2]}, expected [A] / [A]")

    import pyarrow as pa

    from miniworld.data.dataloader.dataloader import _catalog_fingerprint

    cache = d.train_db.catalog_cache_path
    if cache is None or not Path(cache).is_file():
        problems.append(f"catalog {cache} does not exist (the trainer would rebuild it)")
    else:
        with pa.memory_map(str(cache), "r") as source:
            meta = pa.ipc.open_file(source).schema.metadata or {}
        expected = _catalog_fingerprint(d.train_db, d.sampler)
        found = (meta.get(b"build_fingerprint") or b"").decode()
        print(f"[2a_full] catalog {cache}: fingerprint {found[:12]} vs config {expected[:12]}", flush=True)
        if found != expected:
            problems.append("the catalog fingerprint does not match the config (the trainer would try to rebuild it)")

    from miniworld.models.diffusion import Model

    model = Model(m)
    model.train()
    msd = model.state_dict()
    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[2a_full] model: {n_par / 1e6:.1f} M parameters, {len(frozen)} not requiring grad {frozen[:3]}", flush=True)
    if frozen:
        problems.append(f"{len(frozen)} parameters do not require grad")
    seed = torch.load(args.seed, map_location="cpu", weights_only=False)["model_state_dict"]
    bad = [k for k, v in seed.items() if k not in msd or msd[k].shape != v.shape]
    new_keys = [k for k in msd if k not in seed]
    new_mods = sorted({k.split(".")[0] for k in new_keys})
    print(
        f"[2a_full] seed {args.seed}: {len(seed)} tensors, {len(bad)} absent or mismatched in the model {bad[:3]}; "
        f"{len(new_keys)} model tensors not in the seed, in modules {new_mods}",
        flush=True,
    )
    if bad:
        problems.append(f"{len(bad)} seed tensors do not fit the 2a model")
    trunk_names = set(getattr(model, "_TRUNK_MODULE_NAMES", ()))
    trunk_new = [k for k in new_keys if k.split(".")[0] in trunk_names]
    if trunk_new:
        problems.append(f"{len(trunk_new)} trunk tensors of the model are not in the seed, e.g. {trunk_new[:3]}")

    for p in problems:
        print(f"[2a_full] PROBLEM: {p}", flush=True)
    print("[2a_full] OK" if not problems else "[2a_full] FAILED", flush=True)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

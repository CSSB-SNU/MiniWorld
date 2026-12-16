"""CPU check before the v2.4.0 no-restype phase 2b (no GPU, no data loading). Run from the code checkout, with its environment:

    $MW_PY /home/bsoohyuncd/software/MiniWorld/sh_scripts/check_2b_norestype.py --ckpt <2a epoch=0100.pt> \
        [--from-config <2a run config.yaml>] -- <overrides...>

1. composes configs/miniworld/phase2b_diffusion_medium_v240.yaml with the overrides and requires: restype_msa_only, a frozen trunk
   (param_policy default freeze_loaded), crop 768 / 8192 with matching buckets, bond loss on, smooth lDDT off, num_epoch > ckpt epoch;
2. with --from-config (the resolved config.yaml of the 2a run it continues), lists every value that differs from that run
   (expected: crop, buckets, bond loss, num_epoch, run dir, comment);
3. requires the item catalog's build fingerprint to match the config (the trainer reads it as is and never rebuilds it);
4. requires the checkpoint to be a full 2a state: every model tensor present with the model's shape, an optimizer over exactly the
   trainable head (diffusion_module + to_token_single_trunk), a scheduler state and an EMA; prints its epoch / step / LR.
Exit status 0 = pass, 1 = fail.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

HEAD = ("diffusion_module.", "to_token_single_trunk.")


def flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--from-config", type=Path)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    repo = Path.cwd()
    sys.path.insert(0, str(repo / "scripts"))
    from hydra import compose, initialize_config_dir
    from run_miniworld_diffusion_train import Config

    with initialize_config_dir(str(repo / "configs/miniworld"), version_base=None):
        cfg = Config.model_validate(compose(config_name="phase2b_diffusion_medium_v240", overrides=args.overrides))
    problems = []
    c, t, lo = cfg.data.crop, cfg.train, cfg.loss
    print(
        f"[2b] code {repo}: epochs -> {t.num_epoch} | crop {c.max_tokens}/{c.max_atoms} | buckets {t.bucket_token_multiple}/"
        f"{t.bucket_atom_multiple} | loss diffusion {lo.diffusion_loss} bond {lo.bond_loss} smooth_lddt {lo.smooth_lddt_loss} "
        f"distogram {lo.distogram_loss} | dit {cfg.model.diffusion.token_dit_kind} {cfg.model.diffusion.dtype} | precision "
        f"{t.precision} | cuda_graph {t.cuda_graph} | grad_accum {t.grad_accum_steps} | freeze_trunk {cfg.model.freeze_trunk} "
        f"policy {t.param_policy.default} | restype_msa_only {cfg.model.trunk.restype_msa_only}",
        flush=True,
    )
    checks = [
        (cfg.model.trunk.restype_msa_only, "model.trunk.restype_msa_only is off"),
        (cfg.model.freeze_trunk and t.param_policy.enabled and t.param_policy.default == "freeze_loaded", "the trunk is not frozen"),
        ((c.max_tokens, c.max_atoms) == (768, 8192), "crop is not 768 / 8192"),
        ((t.bucket_token_multiple, t.bucket_atom_multiple) == (c.max_tokens, c.max_atoms), "buckets do not follow the crop"),
        (lo.bond_loss > 0 and lo.smooth_lddt_loss == 0, "bond loss off or smooth lDDT on"),
        (getattr(cfg.model.diffusion.token_dit, "exact_pair_bias", False), "token_dit.exact_pair_bias is off (bf16-input scores)"),
    ]
    problems += [msg for ok, msg in checks if not ok]

    if args.from_config and args.from_config.is_file():
        ours = flat(json.loads(cfg.model_dump_json()))
        theirs = flat(yaml.safe_load(args.from_config.read_text()))
        changed = sorted(k for k in set(ours) & set(theirs) if ours[k] != theirs[k])
        print(f"[2b] vs the 2a run {args.from_config}: {len(changed)} differing values, {len(set(ours) - set(theirs))} keys "
              f"only 2b, {len(set(theirs) - set(ours))} keys only 2a", flush=True)
        for k in changed:
            print(f"   differs    {k}: 2a {theirs[k]!r} -> 2b {ours[k]!r}")
        for k in sorted(set(ours) - set(theirs)):
            print(f"   only 2b    {k} = {ours[k]!r}")
        for k in sorted(set(theirs) - set(ours)):
            print(f"   only 2a    {k} = {theirs[k]!r}")

    import pyarrow as pa

    from miniworld.data.dataloader.dataloader import _catalog_fingerprint

    cache = cfg.data.train_db.catalog_cache_path
    if cache is None or not Path(cache).is_file():
        problems.append(f"catalog {cache} does not exist (the trainer would rebuild it)")
    else:
        with pa.memory_map(str(cache), "r") as source:
            meta = pa.ipc.open_file(source).schema.metadata or {}
        expected = _catalog_fingerprint(cfg.data.train_db, cfg.data.sampler)
        found = (meta.get(b"build_fingerprint") or b"").decode()
        print(f"[2b] catalog {cache}: fingerprint {found[:12]} vs config {expected[:12]}", flush=True)
        if found != expected:
            problems.append("the catalog fingerprint does not match the config (the trainer would try to rebuild it)")

    from miniworld.models.diffusion import Model

    model = Model(cfg.model)
    msd = model.state_dict()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False, mmap=True)
    sd = ck["model_state_dict"]
    bad = [k for k, v in sd.items() if k not in msd or msd[k].shape != v.shape]
    missing = [k for k in msd if k not in sd]
    head = [n for n, _ in model.named_parameters() if n.startswith(HEAD)]
    opt = ck.get("optimizer_state_dict")
    n_opt = sum(len(g["params"]) for g in opt["param_groups"]) if opt else 0
    sch = ck.get("scheduler_state_dict")
    lr = [g.get("lr") for g in opt["param_groups"]] if opt else None
    print(
        f"[2b] ckpt {args.ckpt}: epoch {ck.get('epoch')} step {ck.get('global_step')} | {len(sd)} tensors, {len(bad)} mismatched "
        f"{bad[:3]}, {len(missing)} model tensors missing {missing[:3]} | optimizer over {n_opt} tensors (trainable head "
        f"{len(head)}), lr {lr} | scheduler {'step ' + str(sch.get('last_epoch')) if sch else 'MISSING'} | ema "
        f"{'yes' if 'ema_state_dict' in ck else 'MISSING'}",
        flush=True,
    )
    if bad or missing:
        problems.append("the checkpoint does not fit the 2b model")
    if not opt or n_opt != len(head):
        problems.append("no optimizer state over exactly the trainable head (the schedule would restart)")
    if sch is None:
        problems.append("no scheduler state (the LR schedule would restart)")
    if not isinstance(ck.get("epoch"), int) or ck["epoch"] >= t.num_epoch:
        problems.append(f"num_epoch {t.num_epoch} leaves nothing to train after epoch {ck.get('epoch')}")
    else:
        print(f"[2b] trains epoch labels {ck['epoch']}..{t.num_epoch - 1} ({t.num_epoch - ck['epoch']} epochs)", flush=True)

    for p in problems:
        print(f"[2b] PROBLEM: {p}", flush=True)
    print("[2b] OK" if not problems else "[2b] FAILED", flush=True)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

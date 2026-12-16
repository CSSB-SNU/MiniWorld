"""CPU check before the v2.4.0 no-restype phase 2a (no GPU, no data loading). Run from the code checkout, with its environment:

    $MW_PY /home/bsoohyuncd/software/MiniWorld/sh_scripts/check_2a_norestype.py --seed <seed.pt> [--psk-config <config.yaml>] -- <overrides...>

1. composes configs/miniworld/phase2a_diffusion_medium_v240.yaml with the given overrides and requires model.trunk.restype_msa_only;
2. with --psk-config (psk6950's resolved 2a config.yaml), lists every value that differs from his run after mapping his node02 local data
   paths to the NFS ones (expected: the run dir, the comment and the restype flag only);
3. requires the item catalog's build fingerprint to match the config, so the trainer reads it as is and never rebuilds it;
4. requires every seed tensor (make_seed_v240.py output) to exist in the 2a model with the same shape, like
   docs/operations/v2.4.0/check_2a_v240.py; the model-only modules should be the new diffusion head and to_token_single_trunk.
Exit status 0 = pass, 1 = fail.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

LOCAL, NFS = (
    "/local_data1/psk6950/BioMolDB_20261014",
    "/home/psk6950/data/BioMolDB_20261014",
)
CATALOG_LOCAL = "catalog_trainitem_no_disordered_unified_v240_local.arrow"
CATALOG_NFS = "catalog_trainitem_no_disordered_unified_v240.arrow"


def flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def to_nfs(v):
    if isinstance(v, str):
        return v.replace(LOCAL, NFS).replace(CATALOG_LOCAL, CATALOG_NFS)
    if isinstance(v, list):
        return [to_nfs(x) for x in v]
    if isinstance(v, dict):
        return {k: to_nfs(x) for k, x in v.items()}
    return v


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--psk-config", type=Path)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    repo = Path.cwd()
    sys.path.insert(0, str(repo / "scripts"))
    from hydra import compose, initialize_config_dir
    from run_miniworld_diffusion_train import Config

    with initialize_config_dir(str(repo / "configs/miniworld"), version_base=None):
        cfg = Config.model_validate(
            compose(
                config_name="phase2a_diffusion_medium_v240", overrides=args.overrides
            )
        )
    problems = []
    print(
        f"[2a] code {repo}: epochs {cfg.train.num_epoch} | crop {cfg.data.crop.max_tokens}/{cfg.data.crop.max_atoms} | "
        f"dit {cfg.model.diffusion.token_dit_kind} {cfg.model.diffusion.dtype} | precision {cfg.train.precision} | "
        f"cuda_graph {cfg.train.cuda_graph} | grad_accum {cfg.train.grad_accum_steps} | "
        f"sampler ab/rna {cfg.data.sampler.antibody_protein}/{cfg.data.sampler.protein_rna} | "
        f"restype_msa_only {cfg.model.trunk.restype_msa_only}",
        flush=True,
    )
    if not cfg.model.trunk.restype_msa_only:
        problems.append("model.trunk.restype_msa_only is off")

    if args.psk_config and args.psk_config.is_file():
        ours = flat(json.loads(cfg.model_dump_json()))
        theirs = {
            k: to_nfs(v)
            for k, v in flat(yaml.safe_load(args.psk_config.read_text())).items()
        }
        changed = sorted(k for k in set(ours) & set(theirs) if ours[k] != theirs[k])
        print(
            f"[2a] vs {args.psk_config} (local data paths mapped to NFS): {len(changed)} differing values, "
            f"{len(set(ours) - set(theirs))} keys only ours, {len(set(theirs) - set(ours))} keys only psk's",
            flush=True,
        )
        for k in changed:
            print(f"   differs    {k}: psk {theirs[k]!r} -> ours {ours[k]!r}")
        for k in sorted(set(ours) - set(theirs)):
            print(f"   only ours  {k} = {ours[k]!r}")
        for k in sorted(set(theirs) - set(ours)):
            print(f"   only psk's {k} = {theirs[k]!r}")
    elif args.psk_config:
        print(
            f"[2a] {args.psk_config} is not readable: no comparison with psk's run",
            flush=True,
        )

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
        print(
            f"[2a] catalog {cache}: fingerprint {found[:12]} vs config {expected[:12]}",
            flush=True,
        )
        if found != expected:
            problems.append(
                "the catalog fingerprint does not match the config (the trainer would try to rebuild it)"
            )

    from miniworld.models.diffusion import Model

    msd = Model(cfg.model).state_dict()
    seed = torch.load(args.seed, map_location="cpu", weights_only=False)[
        "model_state_dict"
    ]
    bad = [k for k, v in seed.items() if k not in msd or msd[k].shape != v.shape]
    new = sorted({k.split(".")[0] for k in msd if k not in seed})
    print(
        f"[2a] seed {args.seed}: {len(seed)} tensors, {len(bad)} absent or mismatched in the 2a model {bad[:3]}; model-only modules {new}"
    )
    if bad:
        problems.append(f"{len(bad)} seed tensors do not fit the 2a model")

    for p in problems:
        print(f"[2a] PROBLEM: {p}", flush=True)
    print("[2a] OK" if not problems else "[2a] FAILED", flush=True)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

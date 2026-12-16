"""CPU check before FoldBench inference with a phase-2 checkpoint (no GPU, no data). Run from the code checkout, with its environment:

    $MW_PY /home/bsoohyuncd/software/MiniWorld/sh_scripts/check_fb_2a_ckpt.py --config <phase2 yaml> --ckpt <ckpt.pt> -- <overrides...>

scripts/run_miniworld_diffusion_inference.py loads the checkpoint with strict=False: a parameter that is missing, renamed or reshaped
keeps its random init and only a warning is logged, so a config that does not match the trained model (e.g. a forgotten
+model.trunk.restype_msa_only=true) would silently run a broken model. This composes the config exactly as the inference does (its own
Config class), builds the model and requires:
1. every model_state_dict tensor to exist in the model with the same shape, and every model tensor to be in the checkpoint;
2. an ema_state_dict whose keys are all model tensors (--use-ema swaps it in at inference);
3. model.trunk.restype_msa_only on, unless --allow-restype-off.
Exit status 0 = pass, 1 = fail.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--allow-restype-off", action="store_true")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    repo = Path.cwd()
    sys.path.insert(0, str(repo / "scripts"))
    from hydra import compose, initialize_config_dir
    from run_miniworld_diffusion_inference import Config  # the inference's own config class

    from miniworld.models.diffusion import Model

    config = args.config.resolve()
    with initialize_config_dir(str(config.parent), version_base=None):
        cfg = Config.model_validate(compose(config_name=config.stem, overrides=args.overrides))
    problems = []
    restype = cfg.model.trunk.restype_msa_only
    if not restype and not args.allow_restype_off:
        problems.append("model.trunk.restype_msa_only is off")

    msd = Model(cfg.model).state_dict()
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ck = sd["model_state_dict"]
    missing = [k for k in msd if k not in ck]
    unexpected = [k for k in ck if k not in msd]
    reshaped = [k for k in ck if k in msd and tuple(ck[k].shape) != tuple(msd[k].shape)]
    ema = sd.get("ema_state_dict") or {}
    ema_extra = [k for k in ema if k not in msd]
    print(
        f"[ckpt] {args.ckpt}: epoch {sd.get('epoch')}, step {sd.get('global_step')} | restype_msa_only {restype}\n"
        f"[ckpt] model {len(msd)} tensors, checkpoint {len(ck)}: {len(missing)} missing {missing[:3]}, "
        f"{len(unexpected)} unexpected {unexpected[:3]}, {len(reshaped)} reshaped {reshaped[:3]}\n"
        f"[ckpt] EMA {len(ema)} tensors, {len(ema_extra)} not in the model {ema_extra[:3]}",
        flush=True,
    )
    if missing or unexpected or reshaped:
        problems.append("the checkpoint does not match the model built from this config")
    if not ema:
        problems.append("no ema_state_dict: --use-ema would run the live weights")
    if ema_extra:
        problems.append("EMA keys absent from the model")
    for p in problems:
        print(f"[ckpt] PROBLEM: {p}", flush=True)
    print("[ckpt] OK" if not problems else "[ckpt] FAILED", flush=True)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

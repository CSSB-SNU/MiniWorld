"""Start phase 1b from a phase-1a checkpoint in a run directory of its own. CPU only, a few seconds.

Copies 1a's full training state (weights, EMA, Adam, step-decay scheduler, per-rank RNG, epoch, global step) to
<root>/<date>/<time>_from1a-epNNNN/checkpoints/last.pt and points <root>/latest_run.txt at it. 1a's W&B run id is left out of
the copy, so the trainer continues it as a new W&B run (MW_WANDB_NEW_RUN=1) and never writes into the 1a run directory: 1b from
an epoch before 1a's last would otherwise overwrite 1a's later epoch=*.pt and last.pt, and W&B drops steps below a run's last one.
submit/train_v240_norestype.sh (MW_PHASE=1b) runs it on the first launch only; resubmitting continues the seeded run.

  python seed_1b_v240.py --src <1a run>/checkpoints/epoch=0600.pt --root runs/v2.4.0_norestype/phase1b/medium_distogram --epoch 600
"""

import argparse
import os
import time
from pathlib import Path

import torch

ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
ap.add_argument("--src", type=Path, required=True, help="phase-1a checkpoint (full state)")
ap.add_argument("--root", type=Path, required=True, help="phase-1b run root")
ap.add_argument("--epoch", type=int, required=True, help="the epoch --src must hold")
args = ap.parse_args()

root = args.root.resolve()
if (root / "latest_run.txt").exists() or (root / "wandb_run_id.txt").exists():
    raise SystemExit(f"{root} already holds a run: not seeding (resubmit to continue it)")
state = torch.load(args.src, map_location="cpu", weights_only=False)
if int(state["epoch"]) != args.epoch:
    raise SystemExit(f"{args.src} holds epoch {state['epoch']}, not {args.epoch}")
missing = [
    k
    for k in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "ema_state_dict")
    if not state.get(k)
]
if missing:
    raise SystemExit(f"{args.src} has no {missing}: not a full training state")

run = root / time.strftime("%Y-%m-%d") / f"{time.strftime('%H%M%S')}_from1a-ep{args.epoch:04d}"
(run / "checkpoints").mkdir(parents=True)
old_id = state.pop("wandb_run_id", None)
state["run_dir"] = str(run)
tmp = run / "checkpoints" / "last.pt.tmp"
torch.save(state, tmp)
os.replace(tmp, run / "checkpoints" / "last.pt")
(run / "seeded_from.txt").write_text(
    f"{args.src.resolve()}\nepoch {state['epoch']}, global step {state['global_step']}, 1a W&B run id {old_id}\n"
)
(root / "latest_run.txt").write_text(f"{run}\n")
print(
    f"[seed 1b] {run}: from {args.src} (epoch {state['epoch']}, global step {state['global_step']}); 1a W&B id {old_id} not carried over"
)

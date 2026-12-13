"""Re-log a graph-trainer run's W&B history from its stdout job logs.

The graph trainer (random_recycle_graph_trainer.py) logs per step train/{distogram,total,main}_loss_step and per epoch
epoch, train/{distogram,total,main}_loss and train/epoch_time; all of it is printed to stdout too ("Step N (Epoch E) |
train/distogram_loss=..." and "Epoch E time=...s"). This script replays those lines into a W&B run (resume="allow"),
up to the global_step of the checkpoint the training resumes from, so the live run continues the history with
monotonically increasing steps. Later lines for the same step (restarts) replace earlier ones.

    python scripts/wandb_backfill_from_log.py --id ID --name NAME --ckpt last.pt LOG [LOG ...]
"""

import argparse
import re

import torch

STEP = re.compile(r"Step\s+(\d+) \(Epoch\s+(\d+)\) \| train/distogram_loss=([-+0-9.eE]+|nan|inf)")
EPOCH = re.compile(r"Epoch (\d+) time=([0-9.]+)s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--project", default="MiniWorld")
    ap.add_argument("--ckpt", required=True, help="checkpoint the training resumes from: its global_step bounds the replay")
    ap.add_argument("--dry-run", action="store_true", help="parse and report only, no W&B")
    ap.add_argument("logs", nargs="+")
    a = ap.parse_args()

    state = torch.load(a.ckpt, map_location="cpu", weights_only=False, mmap=True)
    max_step = int(state["global_step"])
    config = state.get("config")
    del state

    steps = {}  # global_step -> (epoch printed on the step line, loss)
    epoch_time = {}  # epoch number logged at the epoch end -> seconds
    for path in a.logs:
        with open(path, errors="replace") as f:
            for line in f:
                m = STEP.search(line)
                if m:
                    steps[int(m.group(1))] = (int(m.group(2)), float(m.group(3)))
                    continue
                m = EPOCH.search(line)
                if m:
                    epoch_time[int(m.group(1))] = float(m.group(2))
    steps = {s: v for s, v in steps.items() if s <= max_step}
    if not steps:
        raise SystemExit("no step lines at or below the checkpoint step")

    # epoch-end record of epoch N (logged after the increment) = the steps printed with epoch N-1, at their last step
    by_epoch = {}
    for s, (e, loss) in steps.items():
        by_epoch.setdefault(e, []).append((s, loss))
    epoch_rows = {}
    for e, rows in by_epoch.items():
        if e + 1 in epoch_time:
            last = max(s for s, _ in rows)
            mean = sum(loss for _, loss in rows) / len(rows)
            epoch_rows[last] = dict(epoch=e + 1, mean=mean, time=epoch_time[e + 1])
    if a.dry_run:
        e = epoch_rows[max(epoch_rows)] if epoch_rows else None
        print(f"dry run: {len(steps)} steps ({min(steps)}..{max(steps)}), {len(epoch_rows)} epochs, checkpoint step {max_step}, last epoch row {e}")
        return

    import wandb

    run = wandb.init(project=a.project, id=a.id, name=a.name, resume="allow", config=config)
    for s in sorted(steps):
        loss = steps[s][1]
        row = {
            "train/distogram_loss_step": loss,
            "train/total_loss_step": loss,
            "train/main_loss_step": loss,
        }
        if s in epoch_rows:
            r = epoch_rows[s]
            row.update(
                {
                    "epoch": r["epoch"],
                    "train/distogram_loss": r["mean"],
                    "train/total_loss": r["mean"],
                    "train/main_loss": r["mean"],
                    "train/epoch_time": r["time"],
                }
            )
        wandb.log(row, step=s)
    run.finish()
    print(f"backfilled {len(steps)} steps ({min(steps)}..{max(steps)}), {len(epoch_rows)} epochs, into W&B run {a.id}", flush=True)


if __name__ == "__main__":
    main()

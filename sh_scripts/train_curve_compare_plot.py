"""Training loss per epoch of two (or more) runs, phase by phase, in the style of /home/bsoohyuncd/train_by_epoch.png: gray page,
one panel per phase, runs in red / blue. The epochs where a run was restarted from a checkpoint are printed, not drawn.

Reads the train.log of the MiniWorld trainers: lines "Step N (Epoch E) | train/<loss>=x ..." (GraphTrainer, distogram phases)
or "... │ ..." (Client, diffusion phase). Epoch value = mean of that epoch's logged steps. The epoch of a step is
(step - 1) // steps_per_epoch (steps_per_epoch = the usual number of step lines per epoch label in the run's first log), not the
printed label, because a resumed diffusion run prints its label one behind (the first epoch after the restart repeats the last
label). A step logged twice (restart from an earlier checkpoint) counts once, with its later value; an epoch with fewer than
90 % of its steps (a run stopped mid-epoch) is left out. Writes <out>.png and <out>.csv (run, phase, epoch, loss, n_steps).

Usage (from /home/bsoohyuncd/software/MiniWorld):
  python sh_scripts/train_curve_compare_plot.py --out <dir>/<stem> \
      --log Baseline 1a <train.log> --log Baseline 2a <first log> --log Baseline 2a <resumed log> ... \
      --log "Restype ablation" 1a <train.log> ...
Runs are coloured in the order they first appear (red, blue, ...); several logs of one run and phase are read in the given
order. --panels: comma list of panels; "1a+1b" = phase 1a up to the epoch where phase 1b starts (the checkpoint 1b was started
from), then 1b on the same axis, with a line between them; "...@100" = from epoch 100 on (y range fitted to that part).
2 panels = one per row; 3 = the first across the top row and two below; 4 = 2 x 2. --zoom: a second figure <out>_zoom.png
with another panel list. --until RUN PHASE EPOCH: draw that run's phase only up to that epoch (the CSV keeps every epoch).
"""

import argparse
import collections
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

STEP = re.compile(r"Step\s+(\d+) \(Epoch\s+(\d+)\) [|│] (.*)")
START = re.compile(r"Graph training epoch=|\] Start training")
LOSS = {"1a": "train/distogram_loss", "1b": "train/distogram_loss", "2a": "train/diffusion_loss"}
LOSS_NAME = {"train/distogram_loss": "distogram loss", "train/diffusion_loss": "diffusion loss"}
COLORS = ["#e34948", "#2a78d6", "#2a9d6f", "#9a5bd0"]  # first two sampled from the reference figure
PAGE, AX_BG, GRID, INK, TICK, LABEL = "#f2f5f3", "#fbfcfb", "#e8ece9", "#10161a", "#7b8a8e", "#4e5b60"
MIN_FRACTION = 0.9


def read_run(paths: list[str], key: str) -> tuple[pd.DataFrame, list[int]]:
    """Epoch means of `key` over the logs of one run and phase, and the epochs where it was restarted."""
    values: dict[int, float] = {}
    first_log_labels: collections.Counter = collections.Counter()
    start_steps: list[int] = []
    for i, path in enumerate(paths):
        pending = True  # a new log is a (re)start; so is a start line inside a log
        for line in open(path, errors="replace"):
            if START.search(line):
                pending = True
                continue
            m = STEP.search(line)
            if not m:
                continue
            step, label = int(m.group(1)), int(m.group(2))
            if pending:
                start_steps.append(step)
                pending = False
            if i == 0:
                first_log_labels[label] += 1
            kv = dict(x.split("=", 1) for x in m.group(3).split() if "=" in x)
            if key in kv:
                values[step] = float(kv[key])
    spe = collections.Counter(first_log_labels.values()).most_common(1)[0][0]
    d = pd.DataFrame({"step": list(values), "loss": list(values.values())})
    d["epoch"] = (d.step - 1) // spe
    g = d.groupby("epoch").loss.agg(["mean", "size"]).rename(columns={"mean": "loss", "size": "n_steps"}).reset_index()
    g = g[g.n_steps >= MIN_FRACTION * spe]
    restarts = sorted({(s - 1) // spe for s in start_steps[1:]})
    return g, restarts


def style(ax, title: str) -> None:
    ax.set_facecolor(AX_BG)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TICK, labelsize=11, length=3, color=GRID)
    ax.set_xlabel("epoch", color=LABEL, fontsize=13)
    ax.text(0.97, 0.95, title, transform=ax.transAxes, ha="right", va="top", fontsize=16, color=INK)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", nargs=3, action="append", metavar=("RUN", "PHASE", "PATH"), required=True)
    ap.add_argument("--out", required=True, help="output path without extension (.png and .csv are written)")
    ap.add_argument("--panels", default="1a+1b,2a")
    ap.add_argument("--zoom", default=None, help='optional second figure <out>_zoom.png with these panels, e.g. "1a+1b@100,2a@10"')
    ap.add_argument("--until", nargs=3, action="append", default=[], metavar=("RUN", "PHASE", "EPOCH"),
                    help="draw that run's phase only up to this epoch (inclusive); the CSV keeps every epoch")
    ap.add_argument("--title", default=None)
    a = ap.parse_args()

    logs: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    runs: list[str] = []
    for run, phase, path in a.log:
        if phase not in LOSS:
            ap.error(f"phase {phase!r}: one of {list(LOSS)}")
        logs[(run, phase)].append(path)
        if run not in runs:
            runs.append(run)
    until = {(r, p): int(e) for r, p, e in a.until}
    for key in until:
        if key not in logs:
            ap.error(f"--until {key}: no such run and phase among the --log arguments")
    color = dict(zip(runs, COLORS))
    data, restarts, rows = {}, {}, []
    for (run, phase), paths in logs.items():
        data[(run, phase)], restarts[(run, phase)] = read_run(paths, LOSS[phase])
        rows.append(data[(run, phase)].assign(run=run, phase=phase))
        g = data[(run, phase)]
        print(f"{run:>18s} {phase}: epochs {g.epoch.min()}-{g.epoch.max()} ({len(g)}), restarts at {restarts[(run, phase)]}")

    def draw(spec: str, png: Path) -> None:
        panels = [(p.split("@")[0].split("+"), int(p.split("@")[1]) if "@" in p else None) for p in spec.split(",")]
        if len(panels) > 4:
            ap.error("at most 4 panels")
        fig = plt.figure(figsize=(10.4, 6.8), dpi=200, facecolor=PAGE)
        gs = fig.add_gridspec(2, 2, left=0.06, right=0.985, top=0.848, bottom=0.085, hspace=0.3, wspace=0.13)
        cells = {1: [gs[:, :]], 2: [gs[0, :], gs[1, :]], 3: [gs[0, :], gs[1, 0], gs[1, 1]]}.get(
            len(panels), [gs[i // 2, i % 2] for i in range(len(panels))])
        for cell, (phases, xmin) in zip(cells, panels):
            ax = fig.add_subplot(cell)
            loss = " / ".join(dict.fromkeys(LOSS_NAME[LOSS[p]] for p in phases))
            style(ax, f"phase {' → '.join(phases)}  {loss}" + (f", epoch ≥ {xmin}" if xmin else ""))
            lo, hi = [], []
            for run in runs:
                for i, phase in enumerate(phases):
                    if (run, phase) not in data:
                        continue
                    g = data[(run, phase)]
                    if (run, phase) in until:
                        g = g[g.epoch <= until[(run, phase)]]
                    nxt = (run, phases[i + 1]) if i + 1 < len(phases) else None
                    if nxt in data:  # this phase only up to where the next one starts (the checkpoint it started from)
                        g = g[g.epoch < data[nxt].epoch.min()]
                    if xmin:
                        g = g[g.epoch >= xmin]
                    if g.empty:
                        continue
                    ax.plot(g.epoch, g.loss, color=color[run], lw=1.3)
                    lo.append(g.loss.min())
                    hi.append(g.loss.max())
            for before, after in zip(phases, phases[1:]):  # dividing line + phase names at the switch
                x = min(data[(r, after)].epoch.min() for r in runs if (r, after) in data) - 0.5
                ax.axvline(x, ymax=0.85, color=TICK, lw=1.2, zorder=1)
                for text, ha in ((f"phase {before}  ", "right"), (f"  phase {after}", "left")):
                    ax.text(x, 0.76, text, transform=ax.get_xaxis_transform(), ha=ha, va="center", fontsize=12,
                            color=LABEL)
            if xmin:
                pad = 0.06 * (max(hi) - min(lo))
                ax.set_ylim(min(lo) - pad, max(hi) + pad)
        fig.suptitle(a.title or "Training loss (epoch mean) — " + " vs ".join(runs), y=0.975, fontsize=15.5, color=INK)
        handles = [Line2D([], [], color=color[r], lw=1.6) for r in runs]
        fig.legend(handles, runs, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=len(handles), frameon=False,
                   fontsize=14, handlelength=2.8, columnspacing=3.0, labelcolor=INK)
        fig.savefig(png, facecolor=PAGE)
        plt.close(fig)
        print(f"wrote {png}")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    draw(a.panels, out.with_suffix(".png"))
    if a.zoom:
        draw(a.zoom, out.with_name(out.name + "_zoom.png"))
    pd.concat(rows)[["run", "phase", "epoch", "loss", "n_steps"]].to_csv(out.with_suffix(".csv"), index=False,
                                                                           float_format="%.5f")
    print(f"wrote {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()

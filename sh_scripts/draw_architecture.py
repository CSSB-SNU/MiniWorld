"""Architecture picture of the MiniWorld v2.4.0 no-restype model (medium), in the style of model_architecture_v1.2.7.png.

Navy = single / pair representations, orange = input features, red = losses and their gradients (dashed), green = noise and
diffusion steps. Facts (checked in code and the run configs):
  input embedder (3 blocks) reads the reference conformers and the MSA profile / deletion mean, NOT the residue type
  single 449 (atom read-out 384 + residue type 32 + MSA profile 32 + deletion mean 1) -> MSA module and diffusion module;
    the residue type is filled in only for the MSA module (trunk.restype_msa_only)
  pair 128 -> (+ recycled pair) -> template module (2) -> MSA module (4) -> Pairformer (16, pair only) -> distogram head,
    recycling (1-4 random in training, 10 at prediction), diffusion module (3 + 24 + 3 blocks, 200 steps at prediction)
  phase 1a / 1b: distogram loss only, trains the whole trunk; phase 2a: trunk frozen, MSE (diffusion) loss weight 4 trains
    the diffusion module (and its input linear layer); distogram, smooth lDDT and bond losses weight 0

Usage: draw_architecture.py --out <png>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

BG, INK, MUTED = "#ffffff", "#111111", "#8a8a8a"
BOX_FC, BOX_EC = "#f2f2f2", "#8c8c8c"
NAVY, ORANGE, RED, GREEN = "#1f3c88", "#e39b1b", "#b5382d", "#1e8a3c"
LW = 2.2
DASH = (0, (3.2, 2.2))
FS_BOX, FS_IN, FS_LAB, FS_SMALL = 12.5, 12.5, 11.5, 11.0
XLIM, YLIM = (0.0, 146.0), (0.0, 48.0)
UNIT_IN = 0.1  # inches per data unit


def box(ax, x0, x1, y0, y1, text, fs=FS_BOX):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=BOX_FC, ec=BOX_EC, lw=1.4, zorder=3))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center", fontsize=fs, color=INK, zorder=4,
            linespacing=1.2)


def label(ax, x, y, s, color=INK, fs=FS_LAB, ha="center", va="center"):
    ax.text(x, y, s, ha=ha, va=va, fontsize=fs, color=color, zorder=6, linespacing=1.15)


def path(ax, pts, color, dashed=False, head=True):
    """Polyline through pts, with an arrow head at the last point unless head=False."""
    (xa, ya), (xb, yb) = pts[-2], pts[-1]
    d = ((xb - xa) ** 2 + (yb - ya) ** 2) ** 0.5
    ux, uy = (xb - xa) / d, (yb - ya) / d
    body = [*pts[:-1], (xb - 0.4 * ux, yb - 0.4 * uy)] if head else list(pts)
    xs, ys = zip(*body, strict=True)
    ax.plot(xs, ys, color=color, lw=LW, ls=DASH if dashed else "-", zorder=2, solid_joinstyle="miter",
            dash_joinstyle="miter", solid_capstyle="butt", dash_capstyle="butt")
    if head:
        ax.annotate("", xy=(xb, yb), xytext=(xb - 0.1 * ux, yb - 0.1 * uy), zorder=5,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.28", color=color, lw=LW,
                                    mutation_scale=15, shrinkA=0, shrinkB=0))


def plus(ax, x, y, color, r=1.0):
    ax.add_patch(Circle((x, y), r, fc=BG, ec=color, lw=LW * 0.85, zorder=5))
    k = 0.55 * r
    ax.plot([x - k, x + k], [y, y], color=color, lw=LW * 0.75, zorder=6, solid_capstyle="butt")
    ax.plot([x, x], [y - k, y + k], color=color, lw=LW * 0.75, zorder=6, solid_capstyle="butt")


def diagram(ax):
    yp = 26.5  # pair line
    emb, tmp, msa, pf, dif = (15.0, 27.0), (43.0, 54.0), (58.0, 72.0), (76.0, 90.0), (106.0, 128.0)
    box(ax, *emb, 13.0, 32.0, "Input\nembedder\n(3 blocks)")
    box(ax, *tmp, 20.5, 32.5, "Template\nmodule\n(2 blocks)")
    box(ax, *msa, 20.5, 32.5, "MSA\nmodule\n(4 blocks)")
    box(ax, *pf, 13.0, 32.0, "Pairformer\n(16 blocks)")
    box(ax, *pf, 35.0, 38.5, "Distogram head", fs=12.0)
    box(ax, *dif, 13.0, 32.0, "Diffusion\nmodule\n(3 + 24 + 3 blocks)")

    # input features
    label(ax, 12.2, 28.0, "MSA profile", NAVY, FS_IN, ha="right")
    path(ax, [(12.6, 28.0), (emb[0], 28.0)], ORANGE)
    label(ax, 12.2, 18.5, "Reference\nconformer", NAVY, FS_IN, ha="right")
    path(ax, [(12.6, 18.5), (emb[0], 18.5)], ORANGE)
    xt = (tmp[0] + tmp[1]) / 2
    label(ax, xt, 36.3, "Templates", NAVY, FS_IN)
    path(ax, [(xt, 35.3), (xt, 32.5)], ORANGE)
    label(ax, 68.5, 36.3, "MSA", NAVY, FS_IN)
    path(ax, [(68.5, 35.3), (68.5, 32.5)], ORANGE)

    # single: input embedder -> MSA module and diffusion module
    path(ax, [(emb[1], 30.0), (37.0, 30.0), (37.0, 46.0), (122.0, 46.0), (122.0, 32.0)], NAVY)
    path(ax, [(61.5, 46.0), (61.5, 32.5)], NAVY)
    label(ax, 27.8, 29.4, "Single 449", ha="left", va="top")

    # pair through the trunk
    path(ax, [(emb[1], yp), (39.0, yp)], NAVY)
    label(ax, 27.8, 25.9, "Pair 128", ha="left", va="top")
    plus(ax, 40.0, yp, NAVY)
    path(ax, [(41.0, yp), (tmp[0], yp)], NAVY)
    path(ax, [(tmp[1], yp), (msa[0], yp)], NAVY)
    path(ax, [(msa[1], yp), (pf[0], yp)], NAVY)
    path(ax, [(pf[1], yp), (93.0, yp), (93.0, 40.5), (111.0, 40.5), (111.0, 32.0)], NAVY)
    label(ax, 102.0, 41.1, "Pair 128", va="bottom")
    path(ax, [(79.5, 32.0), (79.5, 35.0)], NAVY)  # Pairformer -> distogram head
    path(ax, [(91.5, yp), (91.5, 3.5), (40.0, 3.5), (40.0, yp - 1.0)], NAVY, dashed=True)
    label(ax, 65.75, 1.5, "Recycling ×1–4 (training), ×10 (prediction)", NAVY, FS_LAB)

    # distogram loss: phases 1a and 1b, trains the whole trunk
    label(ax, 83.0, 42.6, "Distogram loss", RED, FS_IN)
    path(ax, [(79.5, 38.5), (79.5, 41.5)], RED)
    path(ax, [(86.5, 41.5), (86.5, 38.5)], RED, dashed=True)
    path(ax, [(86.5, 35.0), (86.5, 32.0)], RED, dashed=True)
    path(ax, [(83.0, 13.0), (83.0, 9.0), (21.0, 9.0), (21.0, 13.0)], RED, dashed=True)
    path(ax, [(65.0, 9.0), (65.0, 20.5)], RED, dashed=True)
    path(ax, [(xt, 9.0), (xt, 20.5)], RED, dashed=True)
    label(ax, 22.6, 10.2, "phase 1a, 1b", RED, FS_SMALL, ha="left", va="bottom")

    # diffusion: noise in, structure out, 200 steps
    label(ax, 99.2, 22.5, "Noise", INK, FS_IN, ha="right")
    path(ax, [(99.6, 22.5), (102.3, 22.5)], GREEN)
    plus(ax, 103.3, 22.5, GREEN)
    path(ax, [(104.3, 22.5), (dif[0], 22.5)], GREEN)
    path(ax, [(dif[1], 22.5), (132.4, 22.5)], GREEN)
    label(ax, 133.0, 22.5, "Structure", INK, FS_IN, ha="left")
    path(ax, [(130.2, 22.5), (130.2, 9.0), (103.3, 9.0), (103.3, 21.5)], GREEN, dashed=True)
    label(ax, 109.9, 7.4, "×200 steps", GREEN, FS_LAB)

    # MSE loss: phase 2a, trunk frozen, so its gradient reaches only the diffusion module
    xs = 138.0
    path(ax, [(xs, 21.0), (xs, 17.8)], RED)
    label(ax, xs, 16.9, "MSE loss", RED, FS_IN, va="top")
    label(ax, xs, 14.9, "smooth LDDT,\nbond: off", MUTED, FS_SMALL, va="top")
    path(ax, [(xs, 10.8), (xs, 5.0), (116.5, 5.0), (116.5, 13.0)], RED, dashed=True)
    label(ax, 127.3, 3.6, "phase 2a, trunk frozen", RED, FS_SMALL, va="top")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=((XLIM[1] - XLIM[0]) * UNIT_IN, (YLIM[1] - YLIM[0]) * UNIT_IN), facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_aspect("equal")
    ax.axis("off")
    diagram(ax)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, facecolor=BG)
    print(args.out)


if __name__ == "__main__":
    main()

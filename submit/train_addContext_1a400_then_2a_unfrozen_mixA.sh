#!/bin/bash
#SBATCH -J mw_addContext_1a400_2a_mixA
#SBATCH -p h100
#SBATCH -c 48
#SBATCH --mem=256g
#SBATCH -o /home/bsoohyuncd/software/MiniWorld_addContext/logs/%x_%j.out
#SBATCH -e /home/bsoohyuncd/software/MiniWorld_addContext/logs/%x_%j.err
#SBATCH --gres=gpu:h100:4
#SBATCH --qos=cssb_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=10-00:00:00
#
# Combined single-allocation 4-GPU pipeline (avoids queueing a second pending 4-GPU job against the 4-GPU cap):
#   1. Phase 1a mixA (0 -> 400 epochs, L384, pf8, nr, nt, restype ON, 0% distill, 35.03% ligand, Stage-1 c_l bond ON)
#   2. Direct EMA seed extraction: epoch=0400.pt -> epoch=0400_ema.pt (NO Phase 1b)
#   3. Phase 2a_full mixA (0 -> 100 epochs, L384, TRUNK UNFROZEN, Stage-1 & Stage-3 c_l bond ON)
# Resubmitting resumes cleanly: if epoch=0400.pt already exists, Stage 1a is skipped and Stage 2a continues.
set -euo pipefail
SETUP=/home/bsoohyuncd/software/MiniWorld_addContext
echo "=== [1/2] Starting / resuming Phase 1a mixA (to 400 epochs) $(date '+%F %T')"
bash "$SETUP/submit/train_addContext_1a_400ep_mixA.sh"
echo "=== [2/2] Starting / resuming Phase 2a_full unfrozen mixA (from 1a epoch 400 EMA, 100 epochs) $(date '+%F %T')"
bash "$SETUP/submit/train_addContext_2a_unfrozen_from1a400_mixA.sh"
echo "=== Pipeline complete $(date '+%F %T')"

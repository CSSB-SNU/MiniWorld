#!/bin/bash
#SBATCH -J mw_queue_addContext_2a
#SBATCH -p h100
#SBATCH -c 1
#SBATCH --mem=1g
#SBATCH -o /home/bsoohyuncd/software/MiniWorld_addContext/logs/%x_%j.out
#SBATCH -e /home/bsoohyuncd/software/MiniWorld_addContext/logs/%x_%j.err
#SBATCH --qos=cssb_h100
#SBATCH --time=10-00:00:00
#
# CPU watcher (1 core, 0 GPUs — outside the strict 4-GPU cap):
#   1. Waits for Phase 1a job ($MW_WAIT_JOB) to finish;
#   2. Verifies Phase 1a produced checkpoints/epoch=0400.pt (or epoch=$(printf %04d $MW_FROM_1A_EPOCH).pt);
#   3. Verifies no other GPU job of $USER is running or pending (strict 4-GPU cap);
#   4. Submits submit/train_addContext_2a_unfrozen_from1a400_mixA.sh (Phase 2a trunk unfrozen, 100 epochs, mixA).
#
# Usage:
#   J1A=$(sbatch --parsable submit/train_addContext_1a_400ep_mixA.sh)
#   MW_WAIT_JOB=$J1A sbatch submit/queue_addContext_2a_after_1a.sh
set -uo pipefail
SETUP=/home/bsoohyuncd/software/MiniWorld_addContext
cd "$SETUP" || exit 1

if [[ -z "${MW_WAIT_JOB:-}" ]]; then
    echo "=== ERROR: MW_WAIT_JOB must be set to the Phase 1a SLURM job ID" >&2
    exit 2
fi

MW_RUN_BASE=${MW_RUN_BASE:-$SETUP/runs/v2.4.0_addContext_nr_nt_pf8_mixA}
FROM=${MW_FROM_1A_EPOCH:-400}

wait_job() {
    echo "=== $(date '+%F %T') waiting for job $1 ($2)"
    while [[ -n $(squeue -j "$1" -h 2>/dev/null) ]]; do
        sleep 120
    done
    sleep 30
    echo "=== $(date '+%F %T') job $1 ended: $(sacct -j "$1" -X -n -o State,ExitCode,Elapsed | head -1)"
}

no_other_gpu() {
    local others
    others=$(squeue -u "$USER" -h -o '%i %b' | grep -v "^${SLURM_JOB_ID:-x} " | grep -i gpu || true)
    if [[ -n "$others" ]]; then
        echo "=== another GPU job of yours is queued ($others): not submitting (4-GPU cap), stopping chain" >&2
        exit 1
    fi
}

wait_job "$MW_WAIT_JOB" "phase 1a (400 epochs, mixA, addContext)"

RUN_1A=$(sed -n 1p "$MW_RUN_BASE/phase1a/latest_run.txt" 2>/dev/null || true)
CKPT_1A="${RUN_1A}/checkpoints/epoch=$(printf %04d "$FROM").pt"
if [[ -z "$RUN_1A" || ! -f "$CKPT_1A" ]]; then
    echo "=== missing Phase 1a checkpoint $CKPT_1A: stopping chain without submitting Phase 2a" >&2
    exit 1
fi

no_other_gpu
J2A=$(sbatch --parsable "$SETUP/submit/train_addContext_2a_unfrozen_from1a400_mixA.sh") || {
    echo "=== sbatch train_addContext_2a_unfrozen_from1a400_mixA.sh failed" >&2
    exit 1
}
echo "=== $(date '+%F %T') verified $CKPT_1A and submitted Phase 2a_full (trunk unfrozen, 100 ep, mixA): job $J2A"
exit 0

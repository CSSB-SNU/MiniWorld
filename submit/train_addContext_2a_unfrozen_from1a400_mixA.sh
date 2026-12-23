#!/bin/bash
#SBATCH -J mw_addContext_2a_unfrozen_mixA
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
# Phase 2a_full (TRUNK UNFROZEN, 100 epochs, L384, restype ON, mixA: 0% distillation, 35.03% ligand)
# seeded directly from Phase 1a epoch=0400 online EMA weights (NO Phase 1b) + fresh EDM diffusion head,
# with atomic bond conditioning in both Stage-1 and Stage-3 c_l.
# Pass MW_EXTRA_OVERRIDES="model.shared.context.use_atom_bond_cond=false ..." to toggle methods on/off.
# STRICT 4-GPU CAP: submit only when no other GPU job of yours is running or pending.
set -uo pipefail
SETUP=/home/bsoohyuncd/software/MiniWorld_addContext
source "$SETUP/submit/env_addContext.sh" || exit 1

MW_RUN_BASE=${MW_RUN_BASE:-$SETUP/runs/v2.4.0_addContext_nr_nt_pf8_mixA}
FROM=${MW_FROM_1A_EPOCH:-400}
RUN_1A=$(sed -n 1p "$MW_RUN_BASE/phase1a/latest_run.txt" 2>/dev/null || true)
SRC=${MW_SRC_1A_CKPT:-${RUN_1A}/checkpoints/epoch=$(printf %04d "$FROM").pt}
ROOT=$MW_RUN_BASE/phase2a_full
SEED=$ROOT/seed_1a_ema$(printf %04d "$FROM")/epoch=$(printf %04d "$FROM")_ema.pt
CONFIG_2A=configs/miniworld/phase2a_full_medium_v240_nr_nt_pf8_mixA_addContext.yaml
NGPU=$(awk -F, '{print NF}' <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}")
FINAL_2A=${MW_FINAL_2A:-100}
WANDB=true
[[ ${MW_WANDB:-on} == off ]] && WANDB=false
read -r -a EXTRA_OVERRIDES <<< "${MW_EXTRA_OVERRIDES:-}"

NODELOCAL_CAT="/local_data1/psk6950/BioMolDB_20261014/catalog_trainitem_no_disordered_unified_v240_local_distfix_nodelocal_bucket.arrow"
DATA_OVERRIDES=()
if [[ ! -r "$NODELOCAL_CAT" || ! -r "/local_data1/psk6950/BioMolDB_20261014/metadata/resources.lmdb" ]]; then
    NFS_BUCKET_CAT="/home/psk6950/data/BioMolDB_20261014/catalog_trainitem_unified_bucket.arrow"
    [[ -r "$NFS_BUCKET_CAT" ]] || NFS_BUCKET_CAT="$MW_RUN_BASE/catalog/catalog_trainitem_v240_nfs_bucket.arrow"
    [[ -f "$NFS_BUCKET_CAT" ]] || { echo "=== missing NFS bucket_unit catalog $NFS_BUCKET_CAT" >&2; exit 2; }
    DATA_OVERRIDES=(
        data=BioMolDB_20261014
        "data.train_db.catalog_cache_path=$NFS_BUCKET_CAT"
        data.train_db.source_weights.pdb=0.971
        data.train_db.source_weights.disordered_pdb=0.029
        data.train_db.source_weights.protein_monomer=0.0
        data.train_db.source_weights.short_protein_monomer=0.0
    )
fi

OVERRIDES_2A=(
    "${DATA_OVERRIDES[@]}"
    "train.run_dir=$ROOT/runs"
    "train.num_epoch=$FINAL_2A"
    "train.grad_accum_steps=$((256 / NGPU))"
    "train.use_wandb=$WANDB"
    "train.wandb_project=${MW_WANDB_PROJECT:-MiniWorld}"
    "train.num_workers=${MW_NUM_WORKERS:-12}"
    "train.prefetch_factor=${MW_PREFETCH:-6}"
    "${EXTRA_OVERRIDES[@]}"
)

echo "=== job ${SLURM_JOB_ID:-?} on ${SLURM_JOB_NODELIST:-?}: phase 2a_full (unfrozen) from $SRC," \
    "$(git branch --show-current) @ $(git rev-parse --short HEAD)," \
    "engine $("$MW_PY" -c 'import importlib.metadata as m; print(m.version("foldjet-engine"))'), $NGPU GPUs, root $ROOT"

last_ckpt() { ls -t "$ROOT"/runs/*/*/checkpoints/last.pt 2>/dev/null | head -1; }

if [[ ! -f "$SEED" ]]; then
    [[ -f "$SRC" ]] || { echo "=== missing Phase 1a checkpoint $SRC" >&2; exit 2; }
    echo "=== making Phase 2a EMA seed from $SRC (epoch $FROM) -> $SEED"
    "$MW_PY" docs/operations/v2.4.0/make_seed_v240.py "$SRC" "$FROM" "$SEED" || exit 1
fi

if [[ ${MW_CHECK_ONLY:-0} == 1 ]]; then
    echo "=== MW_CHECK_ONLY=1: seed verified at $SEED $(date '+%F %T')"
    exit 0
fi

before=""
rc=1
for attempt in 1 2 3 4 5; do
    LAST=$(last_ckpt)
    if [[ -n "$LAST" && "$LAST" -nt "$SEED" ]]; then
        CKPT="$LAST"
    else
        CKPT="$SEED"
    fi
    echo "=== 2a_full attempt $attempt $(date '+%F %T'): --ckpt $CKPT"
    "$MW_PY" -m torch.distributed.run --standalone --nproc_per_node="$NGPU" \
        scripts/run_miniworld_diffusion_train.py train --config "$CONFIG_2A" \
        --job-name "${MW_JOB_NAME:-v240-addContext-p2a-full-nr-nt-pf8-mixA-from1a400}" \
        --ckpt "$CKPT" --no-ckpt-strict "${OVERRIDES_2A[@]}"
    rc=$?
    echo "=== 2a_full attempt $attempt exit $rc $(date '+%F %T')"
    [[ $rc -eq 0 ]] && break
    now=$(stat -c %Y "$(last_ckpt)" 2>/dev/null || echo none)
    if [[ "$now" == "$before" ]]; then
        echo "=== no new checkpoint since previous attempt; stopping"
        break
    fi
    before=$now
done
exit "$rc"

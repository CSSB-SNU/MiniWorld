#!/bin/bash
#SBATCH -J mw_addContext_1a_400ep_mixA
#SBATCH -p h100
#SBATCH -c 48
#SBATCH --mem=192g
#SBATCH -o /home/bsoohyuncd/software/MiniWorld_addContext/logs/%x_%j.out
#SBATCH -e /home/bsoohyuncd/software/MiniWorld_addContext/logs/%x_%j.err
#SBATCH --gres=gpu:h100:4
#SBATCH --qos=cssb_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=10-00:00:00
#
# Phase 1a (400 epochs, L384, pairformer 8, no recycle, no template, restype ON, mixA: 0% distillation, 35.03% ligand)
# with modular atomic bond conditioning in Stage-1 c_l (model.shared.context.use_atom_bond_cond=true).
# Pass MW_EXTRA_OVERRIDES="model.shared.context.use_atom_bond_cond=false ..." to toggle methods on/off.
# STRICT 4-GPU CAP: submit only when no other GPU job of yours is running or pending.
set -uo pipefail
SETUP=/home/bsoohyuncd/software/MiniWorld_addContext
source "$SETUP/submit/env_addContext.sh" || exit 1

MW_RUN_BASE=${MW_RUN_BASE:-$SETUP/runs/v2.4.0_addContext_nr_nt_pf8_mixA}
ROOT=$MW_RUN_BASE/phase1a
CONFIG=configs/miniworld/phase1a_distogram_medium_v240_nr_nt_pf8_mixA_addContext.yaml
NGPU=$(awk -F, '{print NF}' <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}")
FINAL=${MW_FINAL_1A:-400}
WANDB=true
[[ ${MW_WANDB:-on} == off ]] && WANDB=false
read -r -a EXTRA_OVERRIDES <<< "${MW_EXTRA_OVERRIDES:-}"

# Automatic fallback if node-local /local_data1/psk6950 is unreadable on this node:
NODELOCAL_CAT="/local_data1/psk6950/BioMolDB_20261014/catalog_trainitem_no_disordered_unified_v240_local_distfix_nodelocal_bucket.arrow"
DATA_OVERRIDES=()
if [[ ! -r "$NODELOCAL_CAT" || ! -r "/local_data1/psk6950/BioMolDB_20261014/metadata/resources.lmdb" ]]; then
    NFS_BUCKET_CAT="/home/psk6950/data/BioMolDB_20261014/catalog_trainitem_unified_bucket.arrow"
    if [[ ! -r "$NFS_BUCKET_CAT" ]]; then
        NFS_BUCKET_CAT="$MW_RUN_BASE/catalog/catalog_trainitem_v240_nfs_bucket.arrow"
        if [[ ! -f "$NFS_BUCKET_CAT" ]]; then
            echo "=== node-local data unreadable; building sampler-independent NFS bucket_unit catalog -> $NFS_BUCKET_CAT"
            mkdir -p "$(dirname "$NFS_BUCKET_CAT")"
            "$MW_PY" scripts/build_catalog_bucketed.py \
                /home/psk6950/data/BioMolDB_20261014/catalog_trainitem_no_disordered_unified_v240.arrow \
                "$NFS_BUCKET_CAT" \
                --train-item /home/psk6950/data/filtering/edge_node/train_item_20210930.tsv \
                --src-config phase1a_distogram_medium_v240 || exit 2
        fi
    fi
    DATA_OVERRIDES=(
        data=BioMolDB_20261014
        "data.train_db.catalog_cache_path=$NFS_BUCKET_CAT"
        data.train_db.source_weights.pdb=0.971
        data.train_db.source_weights.disordered_pdb=0.029
        data.train_db.source_weights.protein_monomer=0.0
        data.train_db.source_weights.short_protein_monomer=0.0
    )
fi

OVERRIDES=(
    "${DATA_OVERRIDES[@]}"
    "train.run_dir=$ROOT"
    "train.num_epoch=$FINAL"
    "train.grad_accum_steps=$((256 / NGPU))"
    "train.use_wandb=$WANDB"
    "train.wandb_project=${MW_WANDB_PROJECT:-MiniWorld}"
    "train.num_workers=${MW_NUM_WORKERS:-12}"
    "train.prefetch_factor=${MW_PREFETCH:-4}"
    "${EXTRA_OVERRIDES[@]}"
)

echo "=== job ${SLURM_JOB_ID:-?} on ${SLURM_JOB_NODELIST:-?}: $(git branch --show-current) @ $(git rev-parse --short HEAD)," \
    "engine $("$MW_PY" -c 'import importlib.metadata as m; print(m.version("foldjet-engine"))'), $NGPU GPUs, root $ROOT"

final_ckpt() { local run; run=$(sed -n 1p "$ROOT/latest_run.txt" 2>/dev/null); echo "$run/checkpoints/epoch=$(printf %04d "$1").pt"; }

rc=0
if [[ ! -f $(final_ckpt "$FINAL") ]]; then
    before=""
    rc=1
    for attempt in 1 2 3 4 5; do
        RESUME=()
        if [[ -s "$ROOT/latest_run.txt" ]]; then
            RUN=$(sed -n 1p "$ROOT/latest_run.txt")
            RESUME=(--ckpt "$RUN/checkpoints/last.pt" "+train.resume_run_subdir=$RUN")
            export MW_WANDB_NEW_RUN=1
        fi
        echo "=== 1a attempt $attempt $(date '+%F %T'): ${RESUME[*]:-fresh run}"
        "$MW_PY" -m torch.distributed.run --standalone --nproc_per_node="$NGPU" \
            scripts/run_miniworld_distogram_train.py train --config "$CONFIG" \
            --job-name "${MW_JOB_NAME:-v240-addContext-p1a-nr-nt-pf8-mixA-400ep}" \
            "${RESUME[@]}" "${OVERRIDES[@]}"
        rc=$?
        echo "=== 1a attempt $attempt exit $rc $(date '+%F %T')"
        [[ $rc -eq 0 ]] && break
        now=$(stat -c %Y "$(sed -n 1p "$ROOT/latest_run.txt" 2>/dev/null)/checkpoints/last.pt" 2>/dev/null || echo none)
        if [[ "$now" == "$before" ]]; then
            echo "=== no new checkpoint since previous attempt; stopping"
            break
        fi
        before=$now
    done
fi

[[ -f $(final_ckpt "$FINAL") ]] || { echo "=== missing epoch=$FINAL checkpoint (rc $rc)" >&2; exit "$((rc ? rc : 1))"; }
echo "=== Phase 1a epoch=$FINAL complete: $(final_ckpt "$FINAL") $(date '+%F %T')"
exit 0

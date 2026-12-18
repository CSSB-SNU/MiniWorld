#!/bin/bash
#SBATCH --job-name=mw_mix
#SBATCH --partition=h100
#SBATCH --qos=cssb_h100
#SBATCH --account=cssb
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:h100:4
#SBATCH --cpus-per-task=80
#SBATCH --mem=512G
#SBATCH --time=8-00:00:00
#SBATCH --output=/home/psk6950/MiniWorld-scratch/mix-exp/logs/train_%x_%j.out
#SBATCH --error=/home/psk6950/MiniWorld-scratch/mix-exp/logs/train_%x_%j.out
# v2.4.0 nr_nt pf8 ligand-mix experiment (2026-12-01): PHASE=1a (from scratch, 800 epochs), 1b (L768, 800 -> 900 from the 1a epoch=0800.pt), 2a (frozen epoch-900 EMA trunk of the same mix's phase 1b) or 2afull (same seed, TRUNK UNFROZEN); both 100 epochs (user 2026-12-18),
# 2a seeds from the same mix's phase-1b epoch=0900.pt EMA. MIX=A (no monomer distillation, ligand 35 %) or B (monomer distillation 49 %, ligand 20 %); configs/miniworld/phase{1a,2a}_..._nr_nt_pf8_mix{A,B}.yaml.
# Curriculum mixes (E, F; 2026-12-13): INIT_CKPT = the 1a checkpoint of another mix to continue from on the first 1a attempt (full resume: model, optimizer, EMA, epoch/step;
# the data mix is this MIX config); A1_EP = the 1a epoch 1b starts from (default 0800); B1_EP = the 1b epoch the 2a seed is made from (default 0900).
# 4 GPUs x grad_accum 64 = 256 samples per optimizer step (as the 8-GPU / 2-GPU runs of this line), 80 CPUs, 512G. Node on the command line (-w).
#   sbatch --job-name=mix_2a_A -w node02 --export=ALL,PHASE=2a,MIX=A docs/operations/v2.4.0/train_mix_v240_nr_nt_pf8.sbatch
# A2_EP: seed phase 2a from this mix's phase-1a epoch instead of its phase-1b epoch (skips phase 1b; root/config suffix _from1a$A2_EP),
#   e.g. --export=ALL,PHASE=2afull,MIX=A,A2_EP=0400
# A restart (crash, requeue) resumes from the newest last.pt of the run root (up to 5 attempts, stops when no new checkpoint appears).
# Env binaries via PATH (no `pixi run` on the shared env).
set -uo pipefail
: "${PHASE:?set PHASE=1a, 1b, 2a or 2afull}" "${MIX:?set MIX=A or B}"
cd /home/psk6950/MiniWorld
CAT=/local_data1/psk6950/BioMolDB_20261014/catalog_trainitem_no_disordered_unified_v240_local_distfix_nodelocal_bucket.arrow
for f in $CAT /local_data1/psk6950/BioMolDB_20261014/metadata/resources.lmdb /local_data1/psk6950/BioMolDB_20261014/metadata/ab_seq_id_train_20210930.tsv /local_data1/psk6950/CCD/preprocessed_CCD.lmdb; do [ -e "$f" ] || { echo "MISSING node-local file $f"; exit 1; }; done
NGPU=${NGPU:-4}; WORKERS=${WORKERS:-16}
E=/home/psk6950/MiniWorld/.pixi/envs/cu128
export PATH=$E/bin:$PATH LD_LIBRARY_PATH=$E/lib:${LD_LIBRARY_PATH:-} CONDA_PREFIX=$E
export NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=1 MW_COMPILE_TIMEOUT=1 PYTHONFAULTHANDLER=1
# numpy madvise(MADV_HUGEPAGE)s arrays >= 4 MB; with THP defrag=madvise every such page fault runs direct compaction, which on a
# fragmented node stalls for seconds (2026-12-09 node01: data workers 98.7 % sys time, PDB sample preprocess 0.2 s -> 20 s; a 64 MB
# copy up to 17.6 s with it, <= 40 ms without). Off: plain 4 KB pages, same results.
export NUMPY_MADVISE_HUGEPAGE=0
export WANDB_BASE_URL=https://api.forge.coreweave.com WANDB_ENTITY=team_gm WANDB_PROJECT=MiniWorld WANDB__SERVICE_WAIT=300
export TRITON_CACHE_DIR="/tmp/triton_cache_${USER}_v240"; mkdir -p "$TRITON_CACHE_DIR"
export PYTHONPATH=/home/psk6950/MiniWorld/scripts:${PYTHONPATH:-}
export MW_SAMPLE_TIMING_DIR=/home/psk6950/MiniWorld-scratch/mix-exp/sample_timing_${PHASE}_mix${MIX}_${SLURM_JOB_ID}; mkdir -p "$MW_SAMPLE_TIMING_DIR"
export MW_SKIP_SOURCES=""
if [ "$PHASE" = 1a ]; then
  ROOT=/home/psk6950/MiniWorld/runs/v2.4.0/phase1a/medium_distogram_L384_nr_nt_pf8_mix$MIX
  CFG=configs/miniworld/phase1a_distogram_medium_v240_nr_nt_pf8_mix$MIX.yaml
  export MW_PACKED_LOADER=1 MW_COMPACT_MSA=1 MW_SKIP_UNREAD_STRUCTURE=1
elif [ "$PHASE" = 1b ]; then
  # 1b: L768, 800 -> 900 epochs, from the phase-1a mix epoch=0800.pt (new run dir run1; resumes from its own last.pt after a crash)
  ROOT=/home/psk6950/MiniWorld/runs/v2.4.0/phase1b/medium_distogram_L768_nr_nt_pf8_mix$MIX
  CFG=configs/miniworld/phase1b_distogram_medium_v240_nr_nt_pf8_mix$MIX.yaml
  SRC=$(sed -n 1p /home/psk6950/MiniWorld/runs/v2.4.0/phase1a/medium_distogram_L384_nr_nt_pf8_mix$MIX/latest_run.txt)/checkpoints/epoch=${A1_EP:-0800}.pt
  RUN=$ROOT/run1
  [ -f "$RUN/checkpoints/last.pt" ] || [ -f "$SRC" ] || { echo "phase-1a epoch=${A1_EP:-0800}.pt missing ($SRC)"; exit 1; }
  export MW_PACKED_LOADER=1 MW_COMPACT_MSA=1 MW_SKIP_UNREAD_STRUCTURE=1
elif [ "$PHASE" = 2a ] || [ "$PHASE" = 2afull ]; then
  # 2a = frozen trunk; 2afull = TRUNK UNFROZEN, trunk + head train together. Both start from the same seed and stop at 100 epochs (user 2026-12-18).
  # A2_EP (weight experiment 2026-12-17): seed from this mix's phase-1a epoch=$A2_EP instead of its phase-1b epoch, i.e. skip phase 1b
  # entirely; run root and config take the suffix _from1a$A2_EP.
  if [ -n "${A2_EP:-}" ]; then SUF=_from1a$A2_EP; else SUF=""; fi
  if [ "$PHASE" = 2afull ]; then
    ROOT=/home/psk6950/MiniWorld/runs/v2.4.0/phase2a_full/medium_diffusion_L384_nr_nt_pf8_mix$MIX$SUF
    CFG=configs/miniworld/phase2a_full_medium_v240_nr_nt_pf8_mix$MIX$SUF.yaml; JN=v240-phase2a-full-medium-L384-nr-nt-pf8-mix$MIX$SUF
  else
    ROOT=/home/psk6950/MiniWorld/runs/v2.4.0/phase2a/medium_diffusion_L384_nr_nt_pf8_mix$MIX$SUF
    CFG=configs/miniworld/phase2a_diffusion_medium_v240_nr_nt_pf8_mix$MIX$SUF.yaml; JN=v240-phase2a-medium-L384-nr-nt-pf8-mix$MIX$SUF
  fi
  # seed = online EMA of this mix's own phase-1b epoch=0900.pt (made once by make_seed_v240.py; refuses if 1b did not reach epoch 900),
  # or of its phase-1a epoch=$A2_EP when A2_EP is set
  if [ -n "${A2_EP:-}" ]; then
    B1=$(sed -n 1p /home/psk6950/MiniWorld/runs/v2.4.0/phase1a/medium_distogram_L384_nr_nt_pf8_mix$MIX/latest_run.txt)/checkpoints/epoch=$A2_EP.pt
    SEED=/home/psk6950/MiniWorld/runs/v2.4.0/phase2a/medium_diffusion_L384_nr_nt_pf8_mix$MIX/seed_ema1a$A2_EP/epoch=${A2_EP}_ema.pt
    SEED_EP=$((10#$A2_EP)); SEED_WHAT="phase-1a epoch=$A2_EP"
  else
    B1=/home/psk6950/MiniWorld/runs/v2.4.0/phase1b/medium_distogram_L768_nr_nt_pf8_mix$MIX/run1/checkpoints/epoch=${B1_EP:-0900}.pt
    SEED=/home/psk6950/MiniWorld/runs/v2.4.0/phase2a/medium_diffusion_L384_nr_nt_pf8_mix$MIX/seed_ema1b${B1_EP:-0900}/epoch=${B1_EP:-0900}_ema.pt
    SEED_EP=$((10#${B1_EP:-0900})); SEED_WHAT="phase-1b epoch=${B1_EP:-0900}"
  fi
  if [ ! -f "$SEED" ]; then
    [ -f "$B1" ] || { echo "$SEED_WHAT checkpoint missing ($B1): not starting 2a"; exit 1; }
    python docs/operations/v2.4.0/make_seed_v240.py "$B1" "$SEED_EP" "$SEED" || { echo "seed from $B1 failed"; exit 2; }
  fi
else
  echo "PHASE must be 1a, 1b, 2a or 2afull"; exit 1
fi
echo "=== job $SLURM_JOB_ID node $SLURM_JOB_NODELIST commit $(git rev-parse --short HEAD) PHASE=$PHASE MIX=$MIX NGPU=$NGPU workers/rank=$WORKERS root $ROOT cfg $CFG"
# W&B identity: a curriculum 1a (INIT_CKPT) gets its own run id on its fresh start; the INIT_CKPT state carries the other mix's id,
# which would otherwise be resumed (E/F 2026-12-13 logged into mix B's run). Resumes keep the id from the run files / checkpoint state.
if [ "$PHASE" = 1a ] && [ -n "${INIT_CKPT:-}" ] && [ -z "${MW_WANDB_RUN_ID:-}" ] && [ ! -f "$ROOT/run1/checkpoints/last.pt" ]; then
  export MW_WANDB_RUN_ID=$(tr -dc a-z0-9 </dev/urandom | head -c 8); echo "new W&B run id $MW_WANDB_RUN_ID"
fi
# WANDB_BACKFILL_LOGS (space-separated job logs; needs MW_WANDB_RUN_ID): replay their logged history up to the resume checkpoint
# into that W&B run once, before training continues it (scripts/wandb_backfill_from_log.py)
if [ -n "${WANDB_BACKFILL_LOGS:-}" ]; then
  : "${MW_WANDB_RUN_ID:?WANDB_BACKFILL_LOGS needs MW_WANDB_RUN_ID}"
  case $PHASE in
    1a) BRUN=$ROOT/run1; BN=v240-phase1a-medium-L384-nr-nt-pf8-mix$MIX ;;
    1b) BRUN=$RUN; BN=v240-phase1b-medium-L768-nr-nt-pf8-mix$MIX ;;
    *) echo "WANDB_BACKFILL_LOGS: phases 1a / 1b only"; exit 1 ;;
  esac
  MARK=$BRUN/wandb_backfill_$MW_WANDB_RUN_ID.done
  if [ ! -f "$MARK" ]; then
    python scripts/wandb_backfill_from_log.py --id "$MW_WANDB_RUN_ID" --name "$BN" --project "$WANDB_PROJECT" --ckpt "$BRUN/checkpoints/last.pt" $WANDB_BACKFILL_LOGS \
      || { echo "W&B backfill failed"; exit 3; }
    touch "$MARK"
  fi
fi
before=""
for attempt in 1 2 3 4 5; do
  echo "=== attempt $attempt  $(date)"
  if [ "$PHASE" = 1a ]; then
    if [ -n "${INIT_CKPT:-}" ]; then
      # curriculum (E/F): fixed run dir run1 (the graph trainer needs --ckpt together with resume_run_subdir); latest_run.txt points at it
      # so phase 1b finds the 1a checkpoints; its own last.pt once one exists, else the other mix's INIT_CKPT
      RUN=$ROOT/run1; mkdir -p "$ROOT"; echo "$RUN" > "$ROOT/latest_run.txt"
      if [ -f "$RUN/checkpoints/last.pt" ]; then K="$RUN/checkpoints/last.pt"; else K="$INIT_CKPT"; fi
      CK="--ckpt $K +train.resume_run_subdir=$RUN"; export MW_WANDB_NEW_RUN=1; echo "ckpt $K (run $RUN; INIT_CKPT $INIT_CKPT: model + optimizer + EMA + epoch/step)"
    elif [ -s "$ROOT/latest_run.txt" ]; then
      RUN=$(sed -n 1p "$ROOT/latest_run.txt"); CK="--ckpt $RUN/checkpoints/last.pt +train.resume_run_subdir=$RUN"; export MW_WANDB_NEW_RUN=1; echo "resuming $RUN"
    else CK=""; fi
    torchrun --standalone --nproc_per_node=$NGPU scripts/run_miniworld_distogram_train.py train \
      --config $CFG --job-name v240-phase1a-medium-L384-nr-nt-pf8-mix$MIX $CK \
      train.run_dir="$ROOT" train.use_wandb=true train.num_workers=$WORKERS train.prefetch_factor=4 train.grad_accum_steps=$((256 / NGPU))
  elif [ "$PHASE" = 1b ]; then
    if [ -f "$RUN/checkpoints/last.pt" ]; then CK="$RUN/checkpoints/last.pt"; else CK="$SRC"; fi
    echo "ckpt $CK"; export MW_WANDB_NEW_RUN=1
    torchrun --standalone --nproc_per_node=$NGPU scripts/run_miniworld_distogram_train.py train \
      --config $CFG --job-name v240-phase1b-medium-L768-nr-nt-pf8-mix$MIX --ckpt "$CK" +train.resume_run_subdir="$RUN" \
      train.run_dir="$ROOT" train.use_wandb=true train.num_workers=$WORKERS train.prefetch_factor=4 train.grad_accum_steps=$((256 / NGPU))
  else
    LAST=$(ls -t "$ROOT"/*/*/checkpoints/last.pt 2>/dev/null | head -1)
    # resume only a last.pt written after this seed (a run from an older seed, e.g. the cancelled 2026-12-01 2a on the shared seed, is never picked up)
    if [ -n "$LAST" ] && [ "$LAST" -nt "$SEED" ]; then CK="--ckpt $LAST"; echo "resuming from $LAST"; else CK="--ckpt $SEED"; echo "starting from seed $SEED"; fi
    torchrun --standalone --nproc_per_node=$NGPU scripts/run_miniworld_diffusion_train.py train \
      --config $CFG --job-name $JN $CK --no-ckpt-strict \
      train.run_dir="$ROOT" train.use_wandb=true train.num_workers=$WORKERS train.prefetch_factor=8 train.grad_accum_steps=$((256 / NGPU))
  fi
  rc=$?
  echo "==== attempt $attempt EXIT $rc ===="
  [ $rc -eq 0 ] && break
  if [ "$PHASE" = 1a ]; then now=$(stat -c %Y "$(sed -n 1p "$ROOT/latest_run.txt" 2>/dev/null)/checkpoints/last.pt" 2>/dev/null || echo 0)
  elif [ "$PHASE" = 1b ]; then now=$(stat -c %Y "$RUN/checkpoints/last.pt" 2>/dev/null || echo 0)
  else now=$(stat -c %Y "$(ls -t "$ROOT"/*/*/checkpoints/last.pt 2>/dev/null | head -1)" 2>/dev/null || echo 0); fi
  [ "$now" = "$before" ] && { echo "no new checkpoint since the last attempt: stopping"; break; }
  before=$now
done
# the job's exit status = the last attempt's (a failed phase must not satisfy the next phase's afterok dependency)
exit "$rc"

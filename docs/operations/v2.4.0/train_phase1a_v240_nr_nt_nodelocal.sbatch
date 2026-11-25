#!/bin/bash
#SBATCH --job-name=mw_p1a_nodelocal
#SBATCH --partition=h100
#SBATCH --qos=cssb_h100
#SBATCH --account=cssb
#SBATCH --nodes=1
#SBATCH --nodelist=node02
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:h100:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=8-00:00:00
#SBATCH --output=/home/psk6950/MiniWorld-scratch/phase1a-nr-nt/train_nodelocal_%x_%j.out
#SBATCH --error=/home/psk6950/MiniWorld-scratch/phase1a-nr-nt/train_nodelocal_%x_%j.out
# MiniWorld v2.4.0 phase 1a (no recycling, no template module) on the CHAIN-FIXED catalog: protein_monomer / short_protein_monomer now load (distfix table + catalog, chain A), MW_SKIP_SOURCES empty. From scratch, 600 epochs, 2 GPUs, 32 CPUs, 128G.
# env: PF = pairformer blocks (8 or 16) -> configs/miniworld/phase1a_distogram_medium_v240_nr_nt_pf${PF}_chainfix.yaml, run root runs/v2.4.0/phase1a/medium_distogram_L384_nr_nt_pf${PF}.
# Submit one job per PF: sbatch --job-name=p1a_nr_nt_pf8 --export=ALL,PF=8,WORKERS=40 ... (MW_SKIP_SOURCES defaults to the two distillation sources whose every draw fails: chain_ids bug, see the loader notes) (--nodelist/--cpus-per-task on the command line override the header). Resumes from this run's last.pt when latest_run.txt exists; a crash restarts from it (up to 5 times).
set -uo pipefail
cd /home/psk6950/MiniWorld
: "${PF:?set PF=8 or 16}"
# every data file must be on THIS node's NVMe (scripts/copy_nodelocal_metadata.sh + the node-local catalog): fail early instead of silently reading NFS
for f in /local_data1/psk6950/BioMolDB_20261014/catalog_trainitem_no_disordered_unified_v240_local_distfix_nodelocal.arrow /local_data1/psk6950/BioMolDB_20261014/metadata/resources.lmdb /local_data1/psk6950/BioMolDB_20261014/metadata/ab_seq_id_train_20210930.tsv /local_data1/psk6950/CCD/preprocessed_CCD.lmdb; do [ -e "$f" ] || { echo "MISSING node-local file $f"; exit 1; }; done
ROOT=/home/psk6950/MiniWorld/runs/v2.4.0/phase1a/medium_distogram_L384_nr_nt_pf${PF}_chainfix
CFG=configs/miniworld/phase1a_distogram_medium_v240_nr_nt_pf${PF}_nodelocal.yaml
echo "=== job $SLURM_JOB_ID node $SLURM_JOB_NODELIST  commit $(git rev-parse --short HEAD)  PF=$PF  root $ROOT"
before=""
for attempt in 1 2 3 4 5; do
  echo "=== attempt $attempt  $(date)"
  if [ "$attempt" = 1 ] && [ ! -s "$ROOT/latest_run.txt" ]; then
    RESUME=""
  else
    RUN=$(sed -n 1p "$ROOT/latest_run.txt")
    RESUME="--ckpt $RUN/checkpoints/last.pt +train.resume_run_subdir=$RUN"
    echo "resuming $RUN"
  fi
  CONDA_OVERRIDE_CUDA=12.8 RESUME="$RESUME" ROOT=$ROOT CFG=$CFG PF=$PF WORKERS="${WORKERS:-16}" NGPU="${NGPU:-2}" PREFETCH="${PREFETCH:-4}" MW_PACKED_LOADER="${MW_PACKED_LOADER-1}" MW_COMPACT_MSA="${MW_COMPACT_MSA-1}" MW_SKIP_UNREAD_STRUCTURE="${MW_SKIP_UNREAD_STRUCTURE-1}" MW_SKIP_SOURCES="${MW_SKIP_SOURCES-}" pixi run --frozen -e cu128 bash -c '
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
    export NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=1 MW_COMPILE_TIMEOUT=1
    export PYTHONFAULTHANDLER=1
    export WANDB_BASE_URL=https://api.forge.coreweave.com WANDB_ENTITY=team_gm WANDB_PROJECT=MiniWorld WANDB__SERVICE_WAIT=300
    export MW_SAMPLE_TIMING_DIR=/home/psk6950/MiniWorld-scratch/phase1a-nr-nt/sample_timing_nodelocal_pf${PF}_${SLURM_JOB_ID}; mkdir -p "$MW_SAMPLE_TIMING_DIR"
    export TRITON_CACHE_DIR="/tmp/triton_cache_${USER}_v240"; mkdir -p "$TRITON_CACHE_DIR"
    export PYTHONPATH=/home/psk6950/MiniWorld/scripts:${PYTHONPATH:-}
    if [ -n "$RESUME" ]; then export MW_WANDB_NEW_RUN=1; fi
    torchrun --standalone --nproc_per_node=${NGPU:-2} scripts/run_miniworld_distogram_train.py train \
      --config $CFG \
      --job-name v240-phase1a-medium-L384-nr-nt-pf${PF} $RESUME \
      train.run_dir="$ROOT" train.use_wandb=true train.num_workers=${WORKERS:-16} train.prefetch_factor=${PREFETCH:-4} train.grad_accum_steps=$((256 / ${NGPU:-2}))
  '
  rc=$?
  echo "==== attempt $attempt EXIT $rc ===="
  [ $rc -eq 0 ] && break
  now=$(stat -c %Y "$(sed -n 1p "$ROOT/latest_run.txt")/checkpoints/last.pt" 2>/dev/null || echo 0)
  [ "$now" = "$before" ] && { echo "no new checkpoint since the last attempt: stopping"; break; }
  before=$now
done

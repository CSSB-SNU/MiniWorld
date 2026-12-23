# Sourced by submit/*.sh in MiniWorld_addContext: runs this worktree's code (src/, scripts/)
# on its own foldjet-engine 1.0.1 pixi environment (.pixi/envs/cu128).
MW_REPO=${MW_REPO:-/home/bsoohyuncd/software/MiniWorld_addContext}
MW_ENV=${MW_ENV:-$MW_REPO/.pixi/envs/cu128}
MW_CUTLASS=${MW_CUTLASS:-$MW_REPO/.cutlass}
MW_PY="$MW_ENV/bin/python"
if [[ ! -x "$MW_PY" ]]; then
    echo "env_addContext.sh: no python at $MW_PY (run: sbatch submit/build_env_addContext.sh)" >&2
    return 1 2>/dev/null || exit 1
fi

export CONDA_PREFIX="$MW_ENV"
export PATH="$MW_ENV/bin:$PATH"
export LD_LIBRARY_PATH="$MW_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUTLASS_PATH="$MW_CUTLASS"
export PYTHONPATH="$MW_REPO/src:$MW_REPO/scripts"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export NCCL_DEBUG=${NCCL_DEBUG:-WARN} TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export MW_COMPILE_TIMEOUT=1
# Prevent THP direct-compaction stalls in dataloader workers (commit d01660b9 on main):
export NUMPY_MADVISE_HUGEPAGE=0
export MW_PACKED_LOADER=${MW_PACKED_LOADER-1}
export MW_COMPACT_MSA=${MW_COMPACT_MSA-1}
export MW_SKIP_UNREAD_STRUCTURE=${MW_SKIP_UNREAD_STRUCTURE-1}
export TRITON_CACHE_DIR="/tmp/triton_cache_${USER}_addContext"
mkdir -p "$TRITON_CACHE_DIR"

export WANDB_BASE_URL=${WANDB_BASE_URL:-https://api.forge.coreweave.com}
export WANDB_ENTITY=${WANDB_ENTITY:-bsoohyuncd}
export WANDB__SERVICE_WAIT=300

cd "$MW_REPO" || { echo "env_addContext.sh: cannot cd to $MW_REPO" >&2; return 1 2>/dev/null || exit 1; }

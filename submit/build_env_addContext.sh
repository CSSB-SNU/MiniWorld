#!/bin/bash
#SBATCH -J mw_env_build_addContext
#SBATCH -p h100
#SBATCH -c 16
#SBATCH --mem=48g
#SBATCH -o /home/bsoohyuncd/software/MiniWorld_addContext/logs/%x_%j.out
#SBATCH -e /home/bsoohyuncd/software/MiniWorld_addContext/logs/%x_%j.err
#SBATCH --qos=cssb_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=03:00:00
#
# CPU only (no --gres: 0 GPUs, does not count toward the 4-GPU cap).
# Builds /home/bsoohyuncd/software/MiniWorld_addContext/.pixi/envs/cu128 (foldjet-engine 1.0.1 + foldjet)
# once for all experiments/toggles on the addContext branch, and verifies node-local mixA data readability.
set -euo pipefail
cd /home/bsoohyuncd/software/MiniWorld_addContext
echo "=== $(hostname) $(date '+%F %T'): $(git branch --show-current) @ $(git rev-parse --short HEAD)"
gcc --version | head -1

# Reuse existing .cutlass checkout from main repo if present to avoid redundant git clone:
if [[ ! -f .cutlass/include/cute/tensor.hpp && -d /home/bsoohyuncd/software/MiniWorld/.cutlass ]]; then
    ln -s /home/bsoohyuncd/software/MiniWorld/.cutlass .cutlass
fi

export CONDA_OVERRIDE_CUDA=12.9
export CMAKE_BUILD_PARALLEL_LEVEL=${SLURM_CPUS_PER_TASK:-16}
time ~/.pixi/bin/pixi install -e cu128 --frozen
~/.pixi/bin/pixi run -e cu128 --frozen setup-cutlass

echo "=== checking node-local mixA data readability on $(hostname)"
NODELOCAL_CAT="/local_data1/psk6950/BioMolDB_20261014/catalog_trainitem_no_disordered_unified_v240_local_distfix_nodelocal_bucket.arrow"
for f in "$NODELOCAL_CAT" \
         "/local_data1/psk6950/BioMolDB_20261014/metadata/resources.lmdb" \
         "/local_data1/psk6950/BioMolDB_20261014/metadata/ab_seq_id_train_20210930.tsv" \
         "/local_data1/psk6950/CCD/preprocessed_CCD.lmdb"; do
    if [[ -r "$f" ]]; then
        echo "  READABLE: $f"
    else
        echo "  NOT_READABLE: $f"
    fi
done

PYTHONPATH=src:scripts PYTHONNOUSERSITE=1 .pixi/envs/cu128/bin/python - <<'EOF'
import importlib.metadata as md
import sys

print("python", sys.version.split()[0])
for dist in ("torch", "foldjet-engine", "foldjet", "miniworld"):
    print(f"  {dist} {md.version(dist)}")
import foldjet.diffusion  # noqa: F401
import miniworld.models.diffusion.model  # noqa: F401
import miniworld.models.distogram_only.model_mini_swa  # noqa: F401
import random_recycle_graph_trainer  # noqa: F401

print("imports OK")
EOF
echo "=== done $(date '+%F %T')"

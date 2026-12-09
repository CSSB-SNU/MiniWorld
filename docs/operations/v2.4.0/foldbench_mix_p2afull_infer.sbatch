#!/bin/bash
#SBATCH --job-name=mw_fb_mix
#SBATCH --partition=h100
#SBATCH --qos=cssb_h100
#SBATCH --account=cssb
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=4-00:00:00
#SBATCH --output=/home/psk6950/MiniWorld/runs/foldbench/fb_mix_%x_%j.out
#SBATCH --error=/home/psk6950/MiniWorld/runs/foldbench/fb_mix_%x_%j.out
# FoldBench inference of the ligand-mix phase-2a_full model (trunk unfrozen), MIX=A|B at epoch EP (default 0150):
# same protocol as foldbench_p2afull_nr_nt_pf8_infer.sbatch (full 1,522 targets x 5 seeds x 5 samples, 200 steps, EMA, num-recycles 1),
# 4 stride shards as 4 parallel processes (one GPU each). Finished targets are skipped, so a rerun resumes. Env via PATH (no `pixi run`).
#   sbatch --job-name=fb_mixA -w node01 --dependency=afterany:<train> --export=ALL,MIX=A docs/operations/v2.4.0/foldbench_mix_p2afull_infer.sbatch
# Output runs/foldbench/v2.4.0-2afull-nr-nt-pf8-mix$MIX-ep$EP; scoring: foldbench_score_32cpu.sbatch (afterok on this job).
set -uo pipefail
cd /home/psk6950/MiniWorld
: "${MIX:?set MIX=A or B}"; EP=${EP:-0150}; NG=${MW_NGPU:-4}
CK=$(ls /home/psk6950/MiniWorld/runs/v2.4.0/phase2a_full/medium_diffusion_L384_nr_nt_pf8_mix$MIX/*/*/checkpoints/epoch=$EP.pt 2>/dev/null | head -1)
[ -n "$CK" ] && [ -f "$CK" ] || { echo "FATAL: no epoch=$EP.pt for mix $MIX"; exit 1; }
OUT=/home/psk6950/MiniWorld/runs/foldbench/v2.4.0-2afull-nr-nt-pf8-mix$MIX-ep$((10#$EP)); mkdir -p "$OUT"
E=/home/psk6950/MiniWorld/.pixi/envs/cu128
export PATH=$E/bin:$PATH LD_LIBRARY_PATH=$E/lib:${LD_LIBRARY_PATH:-} CONDA_PREFIX=$E
export MW_COMPILE_TIMEOUT=1 FOLDJET_ENGINE_TRANSITION_FORCE_SPLIT=1 PYTORCH_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR=/tmp/triton_${USER}_fb_shared; mkdir -p "$TRITON_CACHE_DIR"
echo "=== FoldBench mix $MIX 2a_full ep $EP | job $SLURM_JOB_ID node $SLURM_JOB_NODELIST commit $(git rev-parse --short HEAD) | ckpt $CK | out $OUT"
pids=()
for s in $(seq 0 $((NG - 1))); do
  CUDA_VISIBLE_DEVICES=$s python scripts/run_miniworld_diffusion_inference.py foldbench \
    --config configs/miniworld/phase2a_full_medium_v240_nr_nt_pf8_mix$MIX.yaml \
    --ckpt "$CK" \
    --index docs/operations/v2.4.0/foldbench_full_index.txt \
    --inputs-root /home/psk6950/data/foldbench_v240eval/inputs \
    --output-dir "$OUT" \
    --shard $s --n-shards $NG \
    --n-seeds 5 --n-samples 5 --num-recycles 1 --timesteps 200 --msa-subsample --use-ema > "$OUT/fb_${SLURM_JOB_ID}_shard$s.out" 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "==== EXIT $rc  CIFs=$(find "$OUT" -name '*_pred.cif' | wc -l) ===="
exit "$rc"

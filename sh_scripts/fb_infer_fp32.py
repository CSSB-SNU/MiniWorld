"""Run scripts/run_miniworld_diffusion_inference.py with fp32 matrix multiplies (asked 2026-12-04: "do prediction run in fp32").

The prediction script sets torch.set_float32_matmul_precision("medium") at import, under which an fp32 matmul may run on bf16 tensor
cores. This wrapper sets "highest" (IEEE fp32, TF32 off for torch matmuls and cuDNN), makes later calls to set_float32_matmul_precision
no-ops, then runs the script unchanged with the same arguments. The fp32 model itself comes from the overrides passed by the caller
(train.precision=native: no bf16 autocast; model.diffusion.dtype=fp32: fp32 diffusion module).
The engine's fused CUDA kernels keep their own arithmetic: the token-DiT attention scores are exact fp32 (LayerNorm + projection + softmax
in fp32), and its fp32 step uses TF32 tensor cores for its GEMMs (no switch in miniworld-engine 3.0.9).

    $MW_PY sh_scripts/fb_infer_fp32.py foldbench --config ... <the inference script's arguments>
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import torch

torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
_keep = torch.set_float32_matmul_precision
torch.set_float32_matmul_precision = lambda precision: None  # the script's "medium" is ignored

script = Path.cwd() / "scripts/run_miniworld_diffusion_inference.py"
sys.argv = [str(script), *sys.argv[1:]]
sys.path.insert(0, str(script.parent))
print(
    f"[fp32] float32 matmul precision {torch.get_float32_matmul_precision()}, TF32 matmul {torch.backends.cuda.matmul.allow_tf32}, "
    f"cuDNN TF32 {torch.backends.cudnn.allow_tf32}; running {script}",
    flush=True,
)
runpy.run_path(str(script), run_name="__main__")

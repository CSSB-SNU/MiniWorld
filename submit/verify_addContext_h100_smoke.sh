#!/bin/bash
#SBATCH -J mw_verify_addContext_h100
#SBATCH -p h100
#SBATCH -c 8
#SBATCH --mem=48g
#SBATCH -o /home/bsoohyuncd/software/MiniWorld_addContext/logs/%x_%j.out
#SBATCH -e /home/bsoohyuncd/software/MiniWorld_addContext/logs/%x_%j.err
#SBATCH --gres=gpu:h100:1
#SBATCH --qos=cssb_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:15:00
#
# 1-GPU H100 smoke test (<2 min): verifies FOLDJET_ENGINE fused CUDA kernels, bf16-mixed autocast,
# CUDA-graph capture + copy_static replay, and unfrozen Phase-2a DiffusionModel forward/backward
# with model.shared.context.use_atom_bond_cond toggled both False and True.
set -euo pipefail
SETUP=/home/bsoohyuncd/software/MiniWorld_addContext
source "$SETUP/submit/env_addContext.sh" || exit 1

echo "=== $(hostname) $(date '+%F %T'): GPU $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

"$MW_PY" - <<'EOF'
from pathlib import Path
import sys
import torch
from hydra import compose, initialize_config_dir

sys.path.insert(0, "scripts")
from run_miniworld_distogram_train import Config as DistConfig
from run_miniworld_diffusion_train import Config as DiffConfig
from random_recycle_graph_trainer import copy_static
from miniworld.data.features.batch import Batch
from miniworld.models.distogram_only.model_mini_swa import MiniSWAModel
from miniworld.models.diffusion.model import DiffusionModel
from miniworld.training.precision import apply_precision, model_autocast

assert torch.cuda.is_available(), "CUDA required"
dev = torch.device("cuda:0")
print("Device:", torch.cuda.get_device_name(dev), "capability:", torch.cuda.get_device_capability(dev))

def make_synthetic_gpu_batch(n_tokens: int = 128, n_atoms: int = 1024, msa_depth: int = 128) -> Batch:
    b = Batch.empty(n_temp=1, msa_depth=msa_depth, n_tokens=n_tokens, n_atoms=n_atoms)
    g = torch.Generator().manual_seed(123)
    atoms_per_tok = n_atoms // n_tokens
    tok_map = torch.arange(n_tokens).repeat_interleave(atoms_per_tok).unsqueeze(0)

    b.sequence.token_type = torch.randint(0, 20, (1, n_tokens), generator=g)
    b.structure.atom_pos = torch.randn(1, n_atoms, 3, generator=g)
    b.structure.atom_pos_mask = torch.ones(1, n_atoms, dtype=torch.bool)
    b.structure.atom_mask = torch.ones(1, n_atoms, dtype=torch.bool)
    b.structure.token_mask = torch.ones(1, n_tokens, dtype=torch.bool)
    b.structure.atom_is_rep = torch.zeros(1, n_atoms, dtype=torch.bool)
    b.structure.atom_is_rep[0, ::atoms_per_tok] = True
    assert b.structure.atom_bond_feat is not None
    # Mark peptide-like C -> N links across consecutive tokens except a mid-chain cut at token 15->16
    for t in range(n_tokens - 1):
        if t == 15:
            continue
        b.structure.atom_bond_feat[0, t * atoms_per_tok + 2, 1] = True
        b.structure.atom_bond_feat[0, (t + 1) * atoms_per_tok + 0, 0] = True

    b.reference.pos = torch.randn(1, n_atoms, 3, generator=g)
    b.reference.mask = torch.ones(1, n_atoms, dtype=torch.bool)
    b.reference.element = torch.randint(1, 16, (1, n_atoms), generator=g)
    b.reference.charge = torch.zeros(1, n_atoms, dtype=torch.long)
    b.reference.space_uid = tok_map.clone()

    b.scheme.token_residue_idx = torch.arange(n_tokens).unsqueeze(0)
    b.scheme.token_idx = torch.arange(n_tokens).unsqueeze(0)
    b.scheme.token_asym_id = torch.zeros(1, n_tokens, dtype=torch.long)
    b.scheme.token_entity_id = torch.zeros(1, n_tokens, dtype=torch.long)
    b.scheme.token_sym_id = torch.zeros(1, n_tokens, dtype=torch.long)
    b.scheme.atom_to_token_idx_map = tok_map
    b.scheme.atom_to_chain_id = torch.zeros(1, n_atoms, dtype=torch.long)

    b.msa.aligned_sequences = torch.randint(0, 20, (1, msa_depth, n_tokens), generator=g)
    b.msa.mask = torch.ones(1, msa_depth, dtype=torch.bool)
    b.msa.has_deletion = torch.zeros(1, msa_depth, n_tokens, dtype=torch.long)
    b.msa.deletion_value = torch.zeros(1, msa_depth, n_tokens)
    b.msa.profile = torch.full((1, n_tokens, 32), 1.0 / 32.0)
    b.msa.deletion_mean = torch.zeros(1, n_tokens)
    return b.to(dev)

with initialize_config_dir(str(Path("configs/miniworld").resolve()), version_base=None):
    cfg_1a_on = DistConfig.model_validate(compose(config_name="phase1a_distogram_medium_v240_nr_nt_pf8_mixA_addContext"))
    cfg_1a_off = DistConfig.model_validate(
        compose(
            config_name="phase1a_distogram_medium_v240_nr_nt_pf8_mixA_addContext",
            overrides=["model.shared.context.use_atom_bond_cond=false"],
        )
    )
    cfg_2a_on = DiffConfig.model_validate(compose(config_name="phase2a_full_medium_v240_nr_nt_pf8_mixA_addContext"))
    cfg_2a_off = DiffConfig.model_validate(
        compose(
            config_name="phase2a_full_medium_v240_nr_nt_pf8_mixA_addContext",
            overrides=["model.shared.context.use_atom_bond_cond=false"],
        )
    )

batch = make_synthetic_gpu_batch()

# 1. Stage-1 Phase 1a H100 FOLDJET_ENGINE forward + backward + CUDA graph capture/replay
for flag, cfg in (("OFF", cfg_1a_off), ("ON", cfg_1a_on)):
    m1 = apply_precision(MiniSWAModel(cfg.model), cfg.train.precision).to(dev)
    assert m1.distogram_head is not None
    with torch.no_grad():
        for p in m1.distogram_head.parameters():
            p.normal_(0.0, 0.02)
    with model_autocast(m1):
        logits = m1(batch.msa, batch.reference, batch.scheme, batch.sequence, batch.structure, None)
    loss = logits.float().square().mean()
    loss.backward()
    if flag == "ON":
        g_norm = m1.input_feature_embedder.atom_attention_encoder.atom_context.atom_bond_out.weight.grad.norm().item()
        print(f"[Phase 1a H100 {flag}] loss={loss.item():.6f}, atom_bond_out grad norm={g_norm:.6e}")
        assert g_norm > 0.0
    else:
        print(f"[Phase 1a H100 {flag}] loss={loss.item():.6f}")
    del logits, loss

    # CUDA-graph capture & copy_static replay test
    m1.zero_grad(set_to_none=True)
    static_b = make_synthetic_gpu_batch()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            m1.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out_w = m1(static_b.msa, static_b.reference, static_b.scheme, static_b.sequence, static_b.structure, None)
                l_w = out_w.float().square().mean()
            l_w.backward()
            del out_w, l_w
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    m1.zero_grad(set_to_none=True)
    with torch.cuda.graph(graph, stream=s):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            g_out = m1(static_b.msa, static_b.reference, static_b.scheme, static_b.sequence, static_b.structure, None)
            g_loss = g_out.float().square().mean()
        g_loss.backward()

    fresh_b = make_synthetic_gpu_batch()
    fresh_b.structure.atom_bond_feat.zero_()
    copy_static(static_b, fresh_b)
    graph.replay()
    torch.cuda.synchronize()
    print(f"[Phase 1a H100 {flag}] CUDA-graph replay OK, loss={g_loss.item():.6f}")
    del g_out, g_loss, graph, m1

# 2. Unfrozen Phase-2a DiffusionModel H100 FOLDJET_ENGINE forward + backward
for flag, cfg in (("OFF", cfg_2a_off), ("ON", cfg_2a_on)):
    m2 = apply_precision(DiffusionModel(cfg.model), cfg.train.precision).to(dev)
    m2.train()
    x_t = torch.randn(2, 1, batch.atom_length, 3, device=dev)
    x_mask = torch.ones(2, 1, batch.atom_length, dtype=torch.bool, device=dev)
    t_emb = torch.full((2, 1, 1, 1), 1.0, device=dev)
    # Give zero-init final_denoising small weights so dx_l immediately backprops into encoder & trunk
    with torch.no_grad():
        for p in m2.diffusion_module.atom_attention_decoder.final_denoising.parameters():
            p.normal_(0.0, 0.05)
    with model_autocast(m2):
        dx = m2(batch.msa, batch.template, batch.reference, batch.scheme, batch.sequence, batch.structure, x_t, x_mask, t_emb)
    loss2 = dx.float().square().mean()
    loss2.backward()
    if flag == "ON":
        # Step 0 updates zero-init DiffusionModule AdaLN / add_single_token_cond gates;
        # Step 1 verifies end-to-end gradient flow from dx_l into BOTH Stage-3 AND unfrozen Stage-1 atom_context!
        opt2 = torch.optim.Adam(m2.parameters(), lr=1e-3)
        opt2.step()
        opt2.zero_grad(set_to_none=True)
        with model_autocast(m2):
            dx2 = m2(batch.msa, batch.template, batch.reference, batch.scheme, batch.sequence, batch.structure, x_t, x_mask, t_emb)
        loss2_step1 = dx2.float().square().mean()
        loss2_step1.backward()
        g1 = m2.input_feature_embedder.atom_attention_encoder.atom_context.atom_bond_out.weight.grad.norm().item()
        g3 = m2.diffusion_module.atom_attention_encoder.atom_context.atom_bond_out.weight.grad.norm().item()
        print(f"[Phase 2a Unfrozen H100 {flag}] loss={loss2_step1.item():.6f}, Stage-1 grad={g1:.6e}, Stage-3 grad={g3:.6e}")
        assert g1 > 0.0 and g3 > 0.0
    else:
        print(f"[Phase 2a Unfrozen H100 {flag}] loss={loss2.item():.6f}")
    del m2

print("ALL H100 FOLDJET_ENGINE SMOKE TESTS PASSED")
EOF
echo "=== done $(date '+%F %T')"

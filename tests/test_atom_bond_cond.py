"""Unit and preflight tests for modular atomic bond context conditioning (``addContext``)."""

from __future__ import annotations

import importlib.util
import netrc
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

import numpy as np
import pyarrow as pa
import pytest
import torch
from hydra import compose, initialize_config_dir

from miniworld.configs import ContextConfig, SharedConfig
from miniworld.configs.models import AtomSWAConfig
from miniworld.data.dataloader.dataloader import (
    CATALOG_BUCKET_UNIT,
    _catalog_fingerprint,
    _catalog_fingerprint_unit,
)
from miniworld.data.features.batch import Batch
from miniworld.data.features.convert import _build_atom_bond_feat
from miniworld.data.features.features import (
    ReferenceFeatures,
    SchemeFeatures,
    StructureFeatures,
)
from miniworld.data.inference.build import (
    _build_inference_atom_bond_feat,
    _ChainExpansion,
)
from miniworld.data.inference.ccd import CCDResidue
from miniworld.data.inference.fasta import ChainSpec, EntityType
from miniworld.layers.implementation import ImplementationType
from miniworld.models.diffusion.model import DiffusionModel
from miniworld.models.distogram_only.model_mini_swa import MiniSWAModel
from miniworld.modules import DiffusionTransformer, SWAAtomTransformer
from miniworld.modules.diffusion_module import DiffusionConditioning, DiffusionModule
from miniworld.modules.input_feature_embedder_esmfold2_style import (
    ESMFold2InputAtomAttentionEncoder,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class _Val:
    def __init__(self, arr):
        self.value = np.asarray(arr)

    def __array__(self, dtype=None):
        return np.asarray(self.value, dtype=dtype)


class _StructConn:
    def __init__(self, rows: list[tuple[int, int, str]]):
        if not rows:
            self.src = np.empty(0, dtype=np.int64)
            self.dst = np.empty(0, dtype=np.int64)
            self.value = np.empty((0, 1), dtype=object)
        else:
            self.src = np.array([r[0] for r in rows], dtype=np.int64)
            self.dst = np.array([r[1] for r in rows], dtype=np.int64)
            self.value = np.array([[r[2]] for r in rows], dtype=object)


def _make_mock_cifmol(
    residues_spec: list[tuple[int, int, list[str]]],
    chain_seq_ids: list[str],
    chain_entity_types: list[str],
    covale_bonds: list[tuple[int, int, str]] | None = None,
):
    """Build a lightweight CIFMol-shaped mock from ``[(chain_idx, cif_idx, [atom_names]), ...]``."""
    atom_names: list[str] = []
    atom_to_res: list[int] = []
    res_to_chain: list[int] = []
    cif_indices: list[int] = []
    for r_idx, (c_idx, c_num, names) in enumerate(residues_spec):
        res_to_chain.append(c_idx)
        cif_indices.append(c_num)
        for nm in names:
            atom_names.append(nm)
            atom_to_res.append(r_idx)

    atoms = SimpleNamespace(
        id=np.array(atom_names, dtype=object),
        struct_conn=_StructConn(covale_bonds or []),
    )
    residues = SimpleNamespace(cif_idx=_Val(np.array(cif_indices, dtype=np.int64)))
    chains = SimpleNamespace(
        chain_id=np.array([f"C{i}" for i in range(len(chain_seq_ids))]),
        seq_id=_Val(np.array(chain_seq_ids, dtype=object)),
        entity_type=_Val(np.array(chain_entity_types, dtype=object)),
    )
    index_table = SimpleNamespace(
        atom_to_res=np.array(atom_to_res, dtype=np.int64),
        res_to_chain=np.array(res_to_chain, dtype=np.int64),
    )
    return SimpleNamespace(
        atoms=atoms,
        residues=residues,
        chains=chains,
        index_table=index_table,
    )


def test_build_atom_bond_feat_peptide_nucleic_covale_crop_and_ligand():
    # Chain 0 ("P_prot"):
    #   res 0: ALA 10 [N, CA, C, O, CB] (0..4)
    #   res 1: CYS 11 [N, CA, C, O, CB, SG] (5..10) -- peptide C(2)->N(5), then CROP CUT 11->80!
    #   res 2: GLY 80 [N, CA, C, O] (11..14)
    #   res 3: CYS 81 [N, CA, C, O, CB, SG] (15..20) -- peptide C(13)->N(15), disulfide SG(10)<->SG(20)
    # Chain 1 ("R_rna", cif_idx starts at 82 to verify cross-chain does NOT link even when Δcif_idx==1):
    #   res 4: A 82 [P, O5', C5', C4', C3', O3', C1'] (21..27)
    #   res 5: U 83 [P, O5', C5', C4', C3', O3', C1'] (28..34) -- phosphodiester O3'(26)->P(28)
    # Chain 2 ("L_lig", non-polymer ligand with atoms named C and N at cif_idx 84..85):
    #   res 6: LIG 84 [C, N, O1] (35..37)
    #   res 7: LIG 85 [C, N, O1] (38..40) -- non-polymer: must stay all False!
    cifmol = _make_mock_cifmol(
        residues_spec=[
            (0, 10, ["N", "CA", "C", "O", "CB"]),
            (0, 11, ["N", "CA", "C", "O", "CB", "SG"]),
            (0, 80, ["N", "CA", "C", "O"]),
            (0, 81, ["N", "CA", "C", "O", "CB", "SG"]),
            (1, 82, ["P", "O5'", "C5'", "C4'", "C3'", "O3'", "C1'"]),
            (1, 83, ["P", "O5'", "C5'", "C4'", "C3'", "O3'", "C1'"]),
            (2, 84, ["C", "N", "O1"]),
            (2, 85, ["C", "N", "O1"]),
        ],
        chain_seq_ids=["P_prot", "R_rna", "L_lig"],
        chain_entity_types=["polypeptide(L)", "polyribonucleotide", "non-polymer"],
        covale_bonds=[(10, 20, "covale")],
    )

    feat = _build_atom_bond_feat(cifmol)
    assert feat.shape == (41, 3)
    assert feat.dtype == np.bool_

    expected = np.zeros((41, 3), dtype=bool)
    # ALA 10 C (2) -> CYS 11 N (5)
    expected[2, 1] = True
    expected[5, 0] = True
    # Crop cut between CYS 11 C (7) and GLY 80 N (11): both remain False!
    # GLY 80 C (13) -> CYS 81 N (15)
    expected[13, 1] = True
    expected[15, 0] = True
    # Disulfide SG (10) <-> SG (20), |3 - 1| = 2 > 1 -> channel 2 (other)
    expected[10, 2] = True
    expected[20, 2] = True
    # RNA A 82 O3' (26) -> U 83 P (28)
    expected[26, 1] = True
    expected[28, 0] = True

    np.testing.assert_array_equal(feat, expected)


def test_train_vs_inference_atom_bond_feat_parity():
    # Build identical complex via convert._build_atom_bond_feat and inference._build_inference_atom_bond_feat
    prot_res_atoms = [
        ("ALA", ["N", "CA", "C", "O", "CB"]),
        ("SEP", ["N", "CA", "C", "O", "CB", "OG", "P", "O1P"]),  # inline modified residue
        ("GLY", ["N", "CA", "C", "O"]),  # after spatial-crop gap (11 -> 25)
        ("VAL", ["N", "CA", "C", "O", "CB"]),
    ]
    rna_res_atoms = [
        ("A", ["P", "O5'", "C5'", "O3'", "C1'"]),
        ("U", ["P", "O5'", "C5'", "O3'", "C1'"]),
    ]
    lig_res_atoms = [
        ("ATP", ["C", "N", "P", "O3'"]),
    ]

    cifmol = _make_mock_cifmol(
        residues_spec=[
            (0, 10, prot_res_atoms[0][1]),
            (0, 11, prot_res_atoms[1][1]),
            (0, 25, prot_res_atoms[2][1]),
            (0, 26, prot_res_atoms[3][1]),
            (1, 1, rna_res_atoms[0][1]),
            (1, 2, rna_res_atoms[1][1]),
            (2, 1, lig_res_atoms[0][1]),
        ],
        chain_seq_ids=["P_1", "R_1", "L_1"],
        chain_entity_types=["polypeptide(L)", "polyribonucleotide", "non-polymer"],
    )
    train_feat = torch.from_numpy(_build_atom_bond_feat(cifmol))

    def _mk_ccd(comp: str, atom_ids: list[str]) -> CCDResidue:
        n = len(atom_ids)
        return CCDResidue(
            chemcomp_id=comp,
            atom_ids=np.array(atom_ids, dtype=object),
            atom_elements=np.array(["C"] * n, dtype=object),
            atom_charges=np.zeros(n, dtype=np.int32),
            atom_xyz=np.zeros((n, 3), dtype=np.float32),
        )

    def _mk_exp(
        ci: int,
        et: EntityType,
        res_list: list[tuple[str, list[str]]],
        rel_idx: list[int],
        atom_off: int,
        tok_off: int,
    ) -> _ChainExpansion:
        ccd_res = [_mk_ccd(c, a) for c, a in res_list]
        n_res = len(ccd_res)
        n_atoms = sum(r.n_atoms for r in ccd_res)
        cs = ChainSpec(
            chain_index=ci,
            chain_letter=chr(ord("A") + ci),
            fasta_id=f"c{ci}",
            entity_type=et,
            chemcomp_ids=[c for c, _ in res_list],
            one_letter_seq=["A"] * n_res,
            branched_bonds=[],
        )
        dummy_msa = SimpleNamespace()
        return _ChainExpansion(
            spec=cs,
            residues=ccd_res,
            n_residues=n_res,
            n_atoms=n_atoms,
            n_tokens=n_res,
            atom_offset=atom_off,
            token_offset=tok_off,
            msa=dummy_msa,  # type: ignore[arg-type]
            atom_to_token_local=np.zeros(n_atoms, dtype=np.int64),
            token_to_residue_local=np.arange(n_res, dtype=np.int64),
            residue_token_offsets=np.arange(n_res + 1, dtype=np.int64),
            residue_idx_for_relpos=np.array(rel_idx, dtype=np.int64),
        )

    exp0 = _mk_exp(0, EntityType.PROTEIN, prot_res_atoms, [10, 11, 25, 26], 0, 0)
    exp1 = _mk_exp(1, EntityType.RNA, rna_res_atoms, [1, 2], exp0.n_atoms, 4)
    exp2 = _mk_exp(
        2,
        EntityType.NON_POLYMER,
        lig_res_atoms,
        [1],
        exp0.n_atoms + exp1.n_atoms,
        6,
    )
    total_atoms = exp0.n_atoms + exp1.n_atoms + exp2.n_atoms
    infer_feat = _build_inference_atom_bond_feat([exp0, exp1, exp2], total_atoms)

    assert torch.equal(train_feat, infer_feat)


def test_batch_empty_collate_and_cudagraph_copy_static():
    b_small = Batch.empty(n_temp=1, msa_depth=4, n_tokens=3, n_atoms=10)
    b_pad = Batch.empty(n_temp=1, msa_depth=4, n_tokens=4, n_atoms=16)
    assert b_small.structure.atom_bond_feat is not None
    assert b_small.structure.atom_bond_feat.shape == (1, 10, 3)
    b_small.structure.atom_bond_feat[0, 2, 1] = True
    b_small.structure.atom_bond_feat[0, 5, 0] = True

    collated = Batch.collate_fn([b_small, b_pad])
    assert collated.structure.atom_bond_feat is not None
    assert collated.structure.atom_bond_feat.shape == (2, 16, 3)
    assert bool(collated.structure.atom_bond_feat[0, 2, 1]) is True
    assert bool(collated.structure.atom_bond_feat[0, 5, 0]) is True
    assert not collated.structure.atom_bond_feat[0, 10:].any()

    spec = importlib.util.spec_from_file_location(
        "random_graph", REPO_ROOT / "scripts/random_recycle_graph_trainer.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    dst = Batch.empty(n_temp=1, msa_depth=4, n_tokens=4, n_atoms=16)
    src = Batch.empty(n_temp=1, msa_depth=4, n_tokens=4, n_atoms=16)
    assert dst.structure.atom_bond_feat is not None
    assert src.structure.atom_bond_feat is not None
    ptr = dst.structure.atom_bond_feat.data_ptr()
    src.structure.atom_bond_feat[0, 3, 1] = True
    src.structure.atom_bond_feat[0, 7, 0] = True
    mod.copy_static(dst, src)
    assert dst.structure.atom_bond_feat.data_ptr() == ptr
    assert torch.equal(dst.structure.atom_bond_feat, src.structure.atom_bond_feat)


def _mock_atom_inputs(n_tokens: int = 4, atoms_per_tok: int = 4):
    n_atoms = n_tokens * atoms_per_tok
    g = torch.Generator().manual_seed(42)
    atom_to_tok = torch.arange(n_tokens).repeat_interleave(atoms_per_tok).unsqueeze(0)
    ref = ReferenceFeatures(
        pos=torch.randn(1, n_atoms, 3, generator=g),
        mask=torch.ones(1, n_atoms, dtype=torch.bool),
        element=torch.randint(1, 15, (1, n_atoms), generator=g),
        charge=torch.zeros(1, n_atoms),
        space_uid=atom_to_tok.clone(),
    )
    scheme = SchemeFeatures(
        token_residue_idx=torch.arange(n_tokens).unsqueeze(0),
        token_idx=torch.arange(n_tokens).unsqueeze(0),
        token_asym_id=torch.zeros(1, n_tokens, dtype=torch.long),
        token_entity_id=torch.zeros(1, n_tokens, dtype=torch.long),
        token_sym_id=torch.zeros(1, n_tokens, dtype=torch.long),
        atom_to_token_idx_map=atom_to_tok,
        atom_to_chain_id=torch.zeros(1, n_atoms, dtype=torch.long),
    )
    abf = torch.zeros(1, n_atoms, 3, dtype=torch.bool)
    # Peptide-like links: C of tok 0 (atom 2) -> N of tok 1 (atom 4); crop cut after tok 1; C of tok 2 (atom 10) -> N of tok 3 (atom 12)
    abf[0, 2, 1] = True
    abf[0, 4, 0] = True
    abf[0, 10, 1] = True
    abf[0, 12, 0] = True
    struct = StructureFeatures(
        atom_pos=torch.zeros(1, n_atoms, 3),
        atom_pos_mask=torch.ones(1, n_atoms),
        atom_mask=torch.ones(1, n_atoms, dtype=torch.bool),
        token_bond=torch.zeros(1, 1, 2, dtype=torch.long),
        token_contacts=torch.zeros(1, 0, 3, dtype=torch.long),
        token_mask=torch.ones(1, n_tokens, dtype=torch.bool),
        atom_bond=torch.zeros(1, 0, 6, dtype=torch.long),
        token_bond_feat=torch.zeros(1, n_tokens, n_tokens, dtype=torch.bool),
        atom_bond_feat=abf,
    )
    return ref, scheme, struct


@pytest.mark.parametrize("input_features", ["esmfold2", "legacy"])
def test_stage1_toggle_off_zero_init_and_grad(input_features: str):
    ref, scheme, struct = _mock_atom_inputs()
    dit_cfg = DiffusionTransformer.Config(
        d_single=128, d_cond=128, d_pair=16, n_head=4, n_block=2,
        implementation=ImplementationType.PYTORCH,
    )
    swa_cfg = AtomSWAConfig(
        enabled=True,
        swa_window_size=1000000,
        input_features=input_features,  # type: ignore[arg-type]
        input_token_pool="relu",
    )

    shared_off = SharedConfig(
        d_single=64, d_single_atom=128, d_pair=32,
        implementation=ImplementationType.PYTORCH,
        context=ContextConfig(use_atom_bond_cond=False),
    )
    shared_on = SharedConfig(
        d_single=64, d_single_atom=128, d_pair=32,
        implementation=ImplementationType.PYTORCH,
        context=ContextConfig(use_atom_bond_cond=True),
    )

    enc_off = ESMFold2InputAtomAttentionEncoder(shared_off, dit_cfg, swa_cfg)
    enc_on = ESMFold2InputAtomAttentionEncoder(shared_on, dit_cfg, swa_cfg)

    assert not enc_off.atom_context.enabled
    assert enc_on.atom_context.enabled
    assert not any("atom_context" in k for k in enc_off.state_dict())
    assert any("atom_context.atom_bond_out.weight" in k for k in enc_on.state_dict())

    # Copy base weights -> step 0 output must match bit-for-bit due to zero-init outer Linear
    enc_on.load_state_dict(enc_off.state_dict(), strict=False)
    out_off = enc_off(ref, scheme, struct)
    out_on = enc_on(ref, scheme, struct)
    torch.testing.assert_close(out_on, out_off, atol=1e-6, rtol=1e-6)

    # Backward: outer zero-init weight receives non-zero gradient on step 1
    loss = (out_on.square().sum())
    loss.backward()
    assert enc_on.atom_context.atom_bond_out.weight.grad is not None
    assert enc_on.atom_context.atom_bond_out.weight.grad.abs().max().item() > 0.0

    opt = torch.optim.Adam(enc_on.parameters(), lr=1e-2)
    opt.step()
    opt.zero_grad()

    # After 1 update, changing atom_bond_feat changes Stage-1 token output and flows grad to atom_bond_in
    struct_no_bonds = StructureFeatures(**{**vars(struct), "atom_bond_feat": torch.zeros_like(struct.atom_bond_feat)})
    out_bonded = enc_on(ref, scheme, struct)
    out_unbonded = enc_on(ref, scheme, struct_no_bonds)
    assert (out_bonded - out_unbonded).abs().max().item() > 1e-5
    out_bonded.square().sum().backward()
    assert enc_on.atom_context.atom_bond_in.weight.grad is not None
    assert enc_on.atom_context.atom_bond_in.weight.grad.abs().max().item() > 0.0


def test_stage3_diffusion_toggle_off_zero_init_and_grad():
    ref, scheme, struct = _mock_atom_inputs(n_tokens=4, atoms_per_tok=4)
    n_atoms = ref.pos.shape[1]
    n_tokens = scheme.token_idx.shape[1]
    g = torch.Generator().manual_seed(99)

    atom_dit_cfg = DiffusionTransformer.Config(
        d_single=128, d_cond=128, d_pair=16, n_head=4, n_block=1,
        implementation=ImplementationType.PYTORCH,
    )
    tok_dit_cfg = DiffusionTransformer.Config(
        d_single=64, d_cond=32, d_pair=32, n_head=4, n_block=2,
        implementation=ImplementationType.PYTORCH,
    )
    swa_cfg = SWAAtomTransformer.Config(
        d_atom=128, d_cond=128, n_block=2, n_head=4, swa_window_size=128,
        implementation=ImplementationType.PYTORCH,
    )
    cond_cfg = DiffusionConditioning.Config(n_blocks=1)

    shared_off = SharedConfig(
        d_single=32, d_single_atom=128, d_single_token=64, d_single_token_input=48,
        d_pair=32, implementation=ImplementationType.PYTORCH,
        context=ContextConfig(use_atom_bond_cond=False),
    )
    shared_on = SharedConfig(
        d_single=32, d_single_atom=128, d_single_token=64, d_single_token_input=48,
        d_pair=32, implementation=ImplementationType.PYTORCH,
        context=ContextConfig(use_atom_bond_cond=False, use_diffusion_atom_bond_cond=True),
    )

    dm_off = DiffusionModule(
        shared_off, atom_dit_cfg, tok_dit_cfg, cond_cfg,
        swa_atom_config=swa_cfg, token_dit_kind="bias_only",
    )
    dm_on = DiffusionModule(
        shared_on, atom_dit_cfg, tok_dit_cfg, cond_cfg,
        swa_atom_config=swa_cfg, token_dit_kind="bias_only",
    )
    # Give final_denoising non-zero weights so gradients flow immediately from dx_l to encoder & decoder c_l
    with torch.no_grad():
        for p in dm_off.atom_attention_decoder.final_denoising.parameters():
            p.normal_(0.0, 0.1, generator=g)

    assert not any("atom_context" in k for k in dm_off.state_dict())
    dm_on.load_state_dict(dm_off.state_dict(), strict=False)

    x_t = torch.randn(2, 1, n_atoms, 3, generator=g)
    x_mask = torch.ones(2, 1, n_atoms, dtype=torch.bool)
    t_emb = torch.tensor([0.5, 1.2]).view(2, 1, 1, 1)
    s_in = torch.randn(1, n_tokens, 48, generator=g)
    s_tr = torch.randn(1, n_tokens, 32, generator=g)
    z_tr = torch.randn(1, n_tokens, n_tokens, 32, generator=g)

    dx_off = dm_off(ref, scheme, struct, x_t, x_mask, t_emb, s_in, s_tr, z_tr)
    dx_on = dm_on(ref, scheme, struct, x_t, x_mask, t_emb, s_in, s_tr, z_tr)
    torch.testing.assert_close(dx_on, dx_off, atol=1e-6, rtol=1e-6)

    enc_ctx = dm_on.atom_attention_encoder.atom_context
    dx_on.square().sum().backward()
    assert enc_ctx.atom_bond_out.weight.grad is not None
    assert enc_ctx.atom_bond_out.weight.grad.abs().max().item() > 0.0

    opt = torch.optim.Adam(dm_on.parameters(), lr=1e-2)
    opt.step()
    opt.zero_grad()

    struct_no_bonds = StructureFeatures(**{**vars(struct), "atom_bond_feat": torch.zeros_like(struct.atom_bond_feat)})
    dx_bonded = dm_on(ref, scheme, struct, x_t, x_mask, t_emb, s_in, s_tr, z_tr)
    dx_unbonded = dm_on(ref, scheme, struct_no_bonds, x_t, x_mask, t_emb, s_in, s_tr, z_tr)
    assert (dx_bonded - dx_unbonded).abs().max().item() > 1e-5


def test_mixA_configs_preflight_wandb_and_1a400_to_2a_unfrozen_handoff(tmp_path: Path):
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from run_miniworld_diffusion_train import Config as DiffTrainConfig
    from run_miniworld_distogram_train import Config as DistTrainConfig

    with initialize_config_dir(str(REPO_ROOT / "configs/miniworld"), version_base=None):
        cfg_1a = DistTrainConfig.model_validate(
            compose(config_name="phase1a_distogram_medium_v240_nr_nt_pf8_mixA_addContext")
        )
        cfg_2a = DiffTrainConfig.model_validate(
            compose(config_name="phase2a_full_medium_v240_nr_nt_pf8_mixA_addContext")
        )

    # Verify exact mixA distribution (0% distillation, 35.03% protein-ligand, restype ON)
    for tag, cfg in (("1a", cfg_1a), ("2a_full", cfg_2a)):
        sw = cfg.data.train_db.source_weights
        assert sw["protein_monomer"] == 0.0, tag
        assert sw["short_protein_monomer"] == 0.0, tag
        assert pytest.approx(sw["pdb"], rel=1e-6) == 0.971, tag
        assert pytest.approx(sw["disordered_pdb"], rel=1e-6) == 0.029, tag
        assert pytest.approx(cfg.data.sampler.protein_ligand, rel=1e-6) == 35.03, tag
        assert getattr(cfg.model.trunk, "restype_msa_only", False) is False, tag
        assert cfg.model.trunk.use_template is False, tag
        assert cfg.model.trunk.n_recycle_max == 1, tag
        assert cfg.model.trunk.pairformer.n_block == 8, tag
        assert cfg.model.shared.context.use_atom_bond_cond is True, tag

    assert cfg_1a.train.num_epoch == 400
    assert cfg_1a.train.grad_accum_steps == 64
    assert cfg_2a.train.num_epoch == 100
    assert cfg_2a.model.freeze_trunk is False
    assert list(cfg_2a.train.param_policy.freeze) == []
    assert cfg_2a.train.param_policy.default == "load_existing"
    assert cfg_2a.train.trunk_lr_scale == 1.0
    assert pytest.approx(cfg_2a.loss.distogram_loss, rel=1e-6) == 0.03
    assert cfg_2a.model.diffusion.token_dit.fp32_pair_bias is True

    # Verify catalog fingerprint & readability if running on a compute node with /local_data1
    cat_path = Path(str(cfg_1a.data.train_db.catalog_cache_path))
    if cat_path.exists():
        with pa.memory_map(str(cat_path), "r") as src:
            meta = pa.ipc.open_file(src).schema.metadata or {}
        kind = (meta.get(b"weight_kind") or b"").decode()
        fp_got = (meta.get(b"build_fingerprint") or b"").decode()
        fp_exp = (
            _catalog_fingerprint_unit(cfg_1a.data.train_db)
            if kind == CATALOG_BUCKET_UNIT
            else _catalog_fingerprint(cfg_1a.data.train_db, cfg_1a.data.sampler)
        )
        assert fp_got == fp_exp, f"Catalog fingerprint mismatch ({kind}): {fp_got} != {fp_exp}"

    # Verify W&B setup points to user's own entity (never team_gm)
    entity = os.environ.get("WANDB_ENTITY", "bsoohyuncd")
    base_url = os.environ.get("WANDB_BASE_URL", "https://api.forge.coreweave.com")
    assert entity != "team_gm"
    assert entity == "bsoohyuncd"
    host = urlparse(base_url).hostname or "api.forge.coreweave.com"
    if Path.home().joinpath(".netrc").exists():
        auth = netrc.netrc().authenticators(host)
        assert auth is not None, f"Missing ~/.netrc entry for {host}"

    # Simulate Phase 1a epoch=400 checkpoint -> make_seed_v240.py -> unfrozen Phase 2a DiffusionModel load
    m1_cfg = cfg_1a.model.model_copy(deep=True)
    m1_cfg.shared.implementation = ImplementationType.PYTORCH
    m1_cfg.input_feat_embbeder.implementation = ImplementationType.PYTORCH
    m1_cfg.trunk.pairformer.implementation = ImplementationType.PYTORCH
    m1_cfg.trunk.msa_module.implementation = ImplementationType.PYTORCH
    m1_cfg.trunk.pairformer.n_block = 2
    m1_cfg.trunk.msa_module.n_block = 1

    m2_cfg = cfg_2a.model.model_copy(deep=True)
    m2_cfg.shared.implementation = ImplementationType.PYTORCH
    m2_cfg.input_feat_embbeder.implementation = ImplementationType.PYTORCH
    m2_cfg.trunk.pairformer.implementation = ImplementationType.PYTORCH
    m2_cfg.trunk.msa_module.implementation = ImplementationType.PYTORCH
    m2_cfg.trunk.pairformer.n_block = 2
    m2_cfg.trunk.msa_module.n_block = 1
    m2_cfg.diffusion.token_dit.implementation = ImplementationType.PYTORCH
    m2_cfg.diffusion.token_dit.n_block = 2
    assert m2_cfg.diffusion.atom_swa is not None
    m2_cfg.diffusion.atom_swa.implementation = ImplementationType.PYTORCH

    m1 = MiniSWAModel(m1_cfg)
    live_sd = m1.state_dict()
    ema_sd = {k: (v.float() + 0.01).to(v.dtype) if v.is_floating_point() else v.clone() for k, v in live_sd.items()}
    ckpt_1a = tmp_path / "epoch=0400.pt"
    seed_2a = tmp_path / "epoch=0400_ema.pt"
    torch.save({"config": {}, "model_state_dict": live_sd, "ema_state_dict": ema_sd, "epoch": 400}, ckpt_1a)

    subprocess.run(
        [sys.executable, str(REPO_ROOT / "docs/operations/v2.4.0/make_seed_v240.py"), str(ckpt_1a), "400", str(seed_2a)],
        check=True,
    )
    seed_payload = torch.load(seed_2a, map_location="cpu", weights_only=False)
    assert seed_payload["epoch"] == 0
    assert "input_feature_embedder.atom_attention_encoder.atom_context.atom_bond_out.weight" in seed_payload["model_state_dict"]

    m2 = DiffusionModel(m2_cfg)
    missing, unexpected = m2.load_state_dict(seed_payload["model_state_dict"], strict=False)
    assert not unexpected
    # Every trunk key (including Stage-1 atom_context) loaded; only Phase-2 diffusion keys are missing
    assert all(
        k.startswith(("diffusion_module.", "to_token_single_trunk."))
        for k in missing
    ), f"Unexpected missing trunk keys: {missing}"
    assert "diffusion_module.atom_attention_encoder.atom_context.atom_bond_out.weight" in missing
    assert all(p.requires_grad for p in m2.parameters())

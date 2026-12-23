from dataclasses import dataclass

import torch
from jaxtyping import Bool, Float, Int

from miniworld.training.batch import BaseBatch
from miniworld.utils.typecheck import typecheck


@typecheck
@dataclass()
class SequenceFeatures(BaseBatch):
    """Sequence features."""

    token_type: Int[torch.Tensor, "B L_res"]


@typecheck
@dataclass()
class StructureFeatures(BaseBatch):
    """Structure features."""

    atom_pos: Float[torch.Tensor, "B L_atom 3"]
    atom_pos_mask: Float[torch.Tensor, "B L_atom"]
    atom_mask: Bool[torch.Tensor, "B L_atom"]
    token_bond: Int[torch.Tensor, "B n_token_bond 2"]
    token_contacts: Int[torch.Tensor, "B n_token_contact 3"]
    token_mask: Bool[torch.Tensor, "B L_res"]
    atom_bond: Int[torch.Tensor, "B n_atom_bond 6"]
    # Dense token-bond adjacency, precomputed in the dataloader (convert.py) so the
    # captured forward reads a fixed-shape (bucketed) field instead of scattering the
    # variable-length ``token_bond`` inside the CUDA graph (which the memoised
    # ``_gen_bond_feature`` cannot do correctly across replays with fresh batches).
    # ``None`` -> model falls back to ``_gen_bond_feature`` (legacy / eager path).
    token_bond_feat: Bool[torch.Tensor, "B L_res L_res"] | None = None
    # Per-atom inter-residue covalent linkage flags [prev_uid, next_uid, other_uid]:
    # True only on the physical atom forming a covalent bond across distinct residues
    # (peptide C-N, phosphodiester O3'-P, or inter-residue struct_conn == "covale").
    atom_bond_feat: Bool[torch.Tensor, "B L_atom 3"] | None = None
    # Per-atom "representative atom" flag for the CB/pseudo-beta distogram target:
    # exactly one atom per token is True (CB, or CA when CB is absent, e.g. glycine),
    # so masking atom_pos_mask by this leaves one atom/token and the token-token
    # "shortest" distance collapses to the CB-CB (pseudo-beta) distance. Tokens with
    # neither CB nor CA fall back to all their atoms (shortest). Optional (None ->
    # loss uses the all-atom shortest distance, the legacy target).
    atom_is_rep: Bool[torch.Tensor, "B L_atom"] | None = None
    # AF3 Eq.5 bonded-ligand bond-loss target: atom-index pairs (i, j) of covalent
    # bonds (< 2.4 A GT, both endpoints valid). Variable length; read in the eager
    # loss (not the captured forward). Optional (None -> bond loss is skipped).
    bond_atom_pairs: Int[torch.Tensor, "B n_bond 2"] | None = None
    # AF3 §4.3.2 PAE frames: per-token 3-atom frame indices (N/CA/C or C1'/C3'/C4')
    # and validity (False for single-atom ligand/ion tokens). Optional (None -> PAE
    # target skipped). Read in the eager confidence target, not the captured forward.
    token_frame_atoms: Int[torch.Tensor, "B L_res 3"] | None = None
    token_frame_mask: Bool[torch.Tensor, "B L_res"] | None = None


@typecheck
@dataclass()
class MultiStateStructureFeatures(BaseBatch):
    """Structure features."""

    atom_pos: Float[torch.Tensor, "B N_str L_atom 3"]
    atom_pos_mask: Float[torch.Tensor, "B N_str L_atom"]
    atom_mask: Bool[torch.Tensor, "B L_atom"]
    token_bond: Int[torch.Tensor, "B n_token_bond 3"]
    token_contacts: Int[torch.Tensor, "B n_token_contact 3"]
    token_mask: Bool[torch.Tensor, "B L_res"]
    atom_bond: Int[torch.Tensor, "B n_atom_bond 6"]


@typecheck
@dataclass()
class ReferenceFeatures(BaseBatch):
    """Reference features."""

    pos: Float[torch.Tensor, "B L_atom 3"]
    mask: Float[torch.Tensor, "B L_atom"]
    element: Float[torch.Tensor, "B L_atom"]
    charge: Float[torch.Tensor, "B L_atom"]
    space_uid: Int[torch.Tensor, "B L_atom"]


@typecheck
@dataclass()
class MSAFeatures(BaseBatch):
    """MSA features."""

    aligned_sequences: Int[torch.Tensor, "B N_msa L_token"]
    mask: Bool[torch.Tensor, "B N_msa"]
    has_deletion: Int[torch.Tensor, "B N_msa L_token"]
    deletion_value: Float[torch.Tensor, "B N_msa L_token"]
    profile: Float[torch.Tensor, "B L_token d_profile"]
    deletion_mean: Float[torch.Tensor, "B L_token"]


@typecheck
@dataclass()
class TemplateFeatures(BaseBatch):
    """Template features."""

    mask: Bool[torch.Tensor, "B N_temp"]
    ids: Int[torch.Tensor, "B N_temp L_res"]
    res_type: Int[torch.Tensor, "B N_temp L_res"]
    cb_xyz: Float[torch.Tensor, "B N_temp L_res 3"]
    cb_mask: Bool[torch.Tensor, "B N_temp L_res"]
    bb_xyz: Float[torch.Tensor, "B N_temp L_res 3 3"]
    bb_mask: Bool[torch.Tensor, "B N_temp L_res"]


@typecheck
@dataclass()
class ChainFeatures(BaseBatch):
    """Chain features."""

    entity_type: Int[torch.Tensor, "B L_chain"]


@typecheck
@dataclass()
class SchemeFeatures(BaseBatch):
    """Scheme features."""

    token_residue_idx: Int[torch.Tensor, "B L_token"]
    token_idx: Int[torch.Tensor, "B L_token"]
    token_asym_id: Int[torch.Tensor, "B L_token"]
    token_entity_id: Int[torch.Tensor, "B L_token"]
    token_sym_id: Int[torch.Tensor, "B L_token"]
    atom_to_token_idx_map: Int[torch.Tensor, "B L_atom"]
    atom_to_chain_id: Int[torch.Tensor, "B L_atom"]

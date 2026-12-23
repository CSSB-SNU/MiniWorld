"""Construct a ``Batch`` from an ``InferenceSpec`` without going through ``CIFMolAttached``.

The Batch is built directly from per-chain fasta + a3m + CCD lookups. Atom
positions (the GT structure) are filled with zeros; ``atom_pos_mask`` is also
zero (no GT to compute losses against), but the model only reads the *shape*
of ``atom_pos`` plus ``atom_mask`` (which atoms exist) for sampling.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import torch

from miniworld.data.constants import (
    CANONICAL_CHEMCOMPS,
    AtomMapping,
    EntityMapping,
    ResidueMapping,
)
from miniworld.data.features import Batch
from miniworld.data.features.convert import (
    _build_atom_is_rep,
    _build_token_frame_atoms,
    to_template_features,
)
from miniworld.data.features.features import (
    ChainFeatures,
    MSAFeatures,
    ReferenceFeatures,
    SchemeFeatures,
    SequenceFeatures,
    StructureFeatures,
    TemplateFeatures,
)
from miniworld.data.io.load import load_a3m, load_template
from miniworld.data.pipeline import MSA, ComplexMSA, ProteinTemplate, sample_msa
from miniworld.data.reference import augment_reference
from miniworld.utils.structure.se3 import SE3_oper

from .a3m import parse_a3m_file
from .ccd import CCDLookup, CCDResidue
from .fasta import ChainSpec, EntityType, parse_fasta_file
from .tokenization import TokenizationPolicy

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from .spec import InferenceSpec


# Mapping fasta entity type -> EntityMapping tag letter (see constants/mapping.py).
_ENTITY_TYPE_TO_TAG: dict[EntityType, str] = {
    EntityType.PROTEIN: "P",
    EntityType.RNA: "R",
    EntityType.DNA: "D",
    EntityType.NA_HYBRID: "N",
    EntityType.NON_POLYMER: "L",
    EntityType.BRANCHED: "B",
}

# Mapping fasta entity type -> a3m polymer view used for residue encoding.
_ENTITY_TYPE_TO_POLYMER: dict[EntityType, str] = {
    EntityType.PROTEIN: "protein",
    EntityType.RNA: "rna",
    EntityType.DNA: "dna",
    EntityType.NA_HYBRID: "na",
}

# Per-chain "terminal" atom that the dataloader strips via
# ``miniworld.data.pipeline.utils.remove_terminal_oxygen``. CCD canonical
# templates carry these atoms on every residue, but real cifmols only have
# them on the polymer terminus, so we mirror the dataloader and drop them
# from every residue of the corresponding entity type.
_TERMINAL_ATOM_BY_ENTITY: dict[EntityType, str] = {
    EntityType.PROTEIN: "OXT",
    EntityType.RNA: "OP3",
    EntityType.DNA: "OP3",
    EntityType.NA_HYBRID: "OP3",
}


@dataclass
class _ChainExpansion:
    """Per-chain quantities pre-computed before assembling the Batch."""

    spec: ChainSpec
    residues: list[CCDResidue]  # one CCDResidue per residue
    n_residues: int
    n_atoms: int
    n_tokens: int  # token count for this chain (>= n_residues)
    atom_offset: int  # global atom offset (start)
    token_offset: int  # global token offset (start)
    msa: MSA  # residue-level MSA for this chain
    atom_to_token_local: (
        np.ndarray
    )  # (n_atoms,) local atom -> local token [0..n_tokens-1]
    token_to_residue_local: (
        np.ndarray
    )  # (n_tokens,) local token -> local residue [0..n_residues-1]
    residue_token_offsets: (
        np.ndarray
    )  # (n_residues+1,) cum token count per residue (within chain)
    # Per-residue "original" residue index used by the relpos head (mirrors
    # the dataloader's ``cifmol.residues.cif_idx`` after spatial cropping).
    # Defaults to 0..n_residues-1 (contiguous within the chain); the user's
    # ``InferenceSpec.residue_indices`` override replaces it with the
    # original positions for a spatially-cropped chain.
    residue_idx_for_relpos: np.ndarray  # (n_residues,) int64


def build_inference_batch(
    spec: InferenceSpec,
    max_msa_depth: int = 256,
    missing_policy: str = "query",
    seed: int = 0,
    msa_subsample: bool = False,
) -> Batch:
    """Build a B=1 ``Batch`` from an ``InferenceSpec``.

    ``msa_subsample`` picks WHICH ``max_msa_depth`` rows to keep at random
    (query always kept) instead of taking the top rows. It is the only way a
    multi-seed ensemble gets different alignments; see the call site below.
    """
    rng = np.random.default_rng(seed)
    rm = ResidueMapping()

    chain_indices = spec.chain_indices()
    ccd_lookup = CCDLookup(spec.ccd_db)
    policy = (
        TokenizationPolicy.from_file(spec.tokenization)
        if spec.tokenization is not None
        else TokenizationPolicy()
    )

    # fasta is letter-keyed (homo-mer chains share one entry), so parse once
    # per unique letter and clone the result for each chain that uses it.
    # ``chain_letters`` is the authoritative source of per-chain letters; the
    # ``Chain:<X>`` header inside the fasta itself is informational only.
    final_chain_letter: dict[int, str] = {
        ci: spec.chain_letters[str(ci)] for ci in chain_indices
    }
    parsed_per_letter: dict[str, ChainSpec] = {}
    chain_specs: dict[int, ChainSpec] = {}
    for ci in chain_indices:
        letter = final_chain_letter[ci]
        if letter not in parsed_per_letter:
            parsed_per_letter[letter] = parse_fasta_file(
                spec.fasta[letter],
                chain_index=ci,
            )
        base = parsed_per_letter[letter]
        chain_specs[ci] = dataclasses.replace(
            base,
            chain_index=ci,
            chain_letter=letter,
        )
    letter_to_chains = _build_letter_to_chains(final_chain_letter, chain_indices)

    expansions: list[_ChainExpansion] = []
    atom_offset = 0
    token_offset = 0
    residue_offset = 0
    for ci in chain_indices:
        cs = chain_specs[ci]
        residues_full = [ccd_lookup[ccd] for ccd in cs.chemcomp_ids]
        n_res = len(residues_full)
        if n_res == 0:
            msg = f"Chain {ci} (Chain:{cs.chain_letter}) has zero residues."
            raise ValueError(msg)
        strip_atom = _TERMINAL_ATOM_BY_ENTITY.get(cs.entity_type)
        # Mirror dataloader.remove_terminal_oxygen: strip OXT (protein) /
        # OP3 (RNA/DNA) from every residue of polymer chains. Returns the
        # stripped CCDResidues plus per-residue boolean keep masks so we
        # can apply the same mask to the fragmentation atom-to-frag map.
        residues, keep_masks = _strip_terminal_atoms(residues_full, strip_atom)
        n_atoms = sum(r.n_atoms for r in residues)
        chain_msa = _load_or_build_chain_msa(spec, ci, cs, rm)
        atom_to_token_local, token_to_residue_local, residue_token_offsets = (
            _tokenize_chain(cs, residues, residues_full, keep_masks, ccd_lookup, policy)
        )
        n_tokens_chain = int(residue_token_offsets[-1])
        residue_idx_relpos = _resolve_residue_idx_for_relpos(
            spec=spec,
            chain_index=ci,
            n_res=n_res,
            chain_res_offset=residue_offset,
        )
        expansions.append(
            _ChainExpansion(
                spec=cs,
                residues=residues,
                n_residues=n_res,
                n_atoms=n_atoms,
                n_tokens=n_tokens_chain,
                atom_offset=atom_offset,
                token_offset=token_offset,
                msa=chain_msa,
                atom_to_token_local=atom_to_token_local,
                token_to_residue_local=token_to_residue_local,
                residue_token_offsets=residue_token_offsets,
                residue_idx_for_relpos=residue_idx_relpos,
            ),
        )
        atom_offset += n_atoms
        token_offset += n_tokens_chain
        residue_offset += n_res

    total_tokens = token_offset
    total_atoms = atom_offset
    n_chains = len(expansions)

    # chain residue offsets (global residue indices)
    chain_residue_offsets = np.zeros(n_chains + 1, dtype=np.int64)
    for i, exp in enumerate(expansions):
        chain_residue_offsets[i + 1] = chain_residue_offsets[i] + exp.n_residues

    # --- Scheme ---
    chain_entity_id = _compute_entity_ids(expansions)
    chain_sym_id = _compute_sym_ids(chain_entity_id)
    token_idx = np.arange(total_tokens, dtype=np.int64)
    token_to_residue_idx_map = np.empty(total_tokens, dtype=np.int64)
    # ``token_residue_idx`` (relpos input) is computed separately so a chain
    # with a ``residue_indices`` override can carry its original (possibly
    # non-contiguous) per-residue positions instead of the contiguous lookup
    # used by ``token_to_residue_idx_map``. Mirrors the dataloader's
    # ``cifmol.residues.cif_idx[token_to_residue_idx_map]`` path.
    token_residue_idx_arr = np.empty(total_tokens, dtype=np.int64)

    token_asym_id = np.empty(total_tokens, dtype=np.int64)
    token_entity_id_arr = np.empty(total_tokens, dtype=np.int64)
    token_sym_id_arr = np.empty(total_tokens, dtype=np.int64)
    atom_to_token_idx_map = np.empty(total_atoms, dtype=np.int64)
    atom_to_chain_id = np.empty(total_atoms, dtype=np.int64)
    atom_to_residue = np.empty(total_atoms, dtype=np.int64)

    for chain_local_idx, exp in enumerate(expansions):
        chain_res_offset = int(chain_residue_offsets[chain_local_idx])
        token_lo = exp.token_offset
        token_hi = exp.token_offset + exp.n_tokens
        token_asym_id[token_lo:token_hi] = chain_local_idx
        token_entity_id_arr[token_lo:token_hi] = chain_entity_id[chain_local_idx]
        token_sym_id_arr[token_lo:token_hi] = chain_sym_id[chain_local_idx]
        token_to_residue_idx_map[token_lo:token_hi] = (
            exp.token_to_residue_local + chain_res_offset
        )
        token_residue_idx_arr[token_lo:token_hi] = exp.residue_idx_for_relpos[
            exp.token_to_residue_local
        ]

        atom_lo = exp.atom_offset
        atom_hi = atom_lo + exp.n_atoms
        atom_to_token_idx_map[atom_lo:atom_hi] = (
            exp.atom_to_token_local + exp.token_offset
        )
        atom_to_chain_id[atom_lo:atom_hi] = chain_local_idx

        atom_cursor = atom_lo
        for res_local_idx, res in enumerate(exp.residues):
            global_residue = chain_res_offset + res_local_idx
            atom_to_residue[atom_cursor : atom_cursor + res.n_atoms] = global_residue
            atom_cursor += res.n_atoms

    # ``atom_to_chain_id`` doubles as the solver's ``atom_to_combine`` argument
    # (per-chain SE(3) frame). When the user wires up ``diffusion_groups``, remap
    # chain ids to group ids so multiple chains share one rigid frame; the
    # per-chain ``token_asym_id`` is left untouched, so chain-aware model
    # embeddings and the to_cif chain assignment are unaffected.
    if spec.diffusion_groups:
        chain_to_group = _build_chain_to_group(spec.diffusion_groups, n_chains)
        atom_to_chain_id = chain_to_group[atom_to_chain_id]

    scheme = SchemeFeatures.from_sample(
        token_residue_idx=torch.from_numpy(token_residue_idx_arr),
        token_idx=torch.from_numpy(token_idx),
        token_asym_id=torch.from_numpy(token_asym_id),
        token_entity_id=torch.from_numpy(token_entity_id_arr),
        token_sym_id=torch.from_numpy(token_sym_id_arr),
        atom_to_token_idx_map=torch.from_numpy(atom_to_token_idx_map),
        atom_to_chain_id=torch.from_numpy(atom_to_chain_id),
    )

    # --- Reference (CCD canonical coords + per-residue random SE(3)) ---
    ref_pos, ref_element, ref_charge = _build_reference_arrays(expansions, rng)
    reference = ReferenceFeatures.from_sample(
        pos=torch.from_numpy(ref_pos.astype(np.float32)),
        mask=torch.from_numpy(
            np.concatenate(
                [
                    res.atom_mask
                    if res.atom_mask is not None
                    else np.isfinite(res.atom_xyz).all(axis=1)
                    for exp in expansions
                    for res in exp.residues
                ]
            )
        ),
        element=torch.from_numpy(ref_element.astype(np.int64)),
        charge=torch.from_numpy(ref_charge.astype(np.float32)),
        space_uid=torch.from_numpy(atom_to_residue.astype(np.int64)),
    )

    # --- MSA: residue-level features expanded to per-token via token->residue map ---
    complex_msa = ComplexMSA(
        MSAs=[exp.msa for exp in expansions],
        missing_policy=missing_policy,
        pairing_mode=spec.msa_pairing_mode,
        condition_groups=spec.condition_groups,
    )
    # Inference always uses the FULL requested DEPTH. The default
    # sample_depth="uniform" is a TRAINING augmentation (draws a random depth
    # k ~ Uniform[1, min(n, max)] each call) — leaking it into inference randomly
    # truncates the MSA (e.g. 2048 -> 148 rows), destroying the evolutionary signal
    # and degrading structure/docking. Never use it here.
    #
    # "random" keeps the depth at max_msa_depth but randomises WHICH rows are kept.
    # FoldBench targets stack ~10k-16k rows and we can only feed 2048 (the cap the
    # trunk was trained under), so "fixed" hands every seed the identical top-2048
    # and the seeds then differ only in the reference conformers and the diffusion
    # noise. Subsampling is what makes a 5-seed ensemble actually sample the
    # alignment as well. Note AF3 does NOT do this — its MSA.compute_features takes
    # no random_state — so this is a deliberate deviation, not a fidelity fix.
    msa_residue = sample_msa(
        complex_msa,
        max_msa_depth=max_msa_depth,
        rng=rng,
        sample_depth="random" if msa_subsample else "fixed",
    )
    msa_features = MSAFeatures(
        aligned_sequences=msa_residue.aligned_sequences[
            :,
            :,
            token_to_residue_idx_map,
        ],
        mask=msa_residue.mask,
        has_deletion=msa_residue.has_deletion[:, :, token_to_residue_idx_map],
        deletion_value=msa_residue.deletion_value[:, :, token_to_residue_idx_map],
        profile=msa_residue.profile[:, token_to_residue_idx_map, :],
        deletion_mean=msa_residue.deletion_mean[:, token_to_residue_idx_map],
    )

    # --- Sequence (token_type from MSA query row) ---
    sequence = SequenceFeatures(token_type=msa_features.aligned_sequences[:, 0])

    # --- Structure ---
    token_bond = _build_token_bonds(expansions)
    contacts = spec.contacts
    # Run derive_contacts when at least one complex template's effective
    # ``as_contact`` is True. Per-entry override means we can no longer gate
    # on the single ``spec.template_as_contact`` flag alone.
    contact_template_count = sum(
        1
        for ct in spec.complex_templates
        if ct.resolves_as_contact(spec.template_as_contact)
    )
    if contact_template_count and spec.complex_templates:
        from .complex_template import derive_contacts_from_complex_templates
        from .spec import ContactsSpec

        extra_pos, extra_neg = derive_contacts_from_complex_templates(
            spec,
            expansions=expansions,
            mode="all",
        )
        if extra_pos or extra_neg:
            # Dedupe while preserving the user's explicit contacts first.
            merged_pos = list(dict.fromkeys([*contacts.positive, *extra_pos]))
            merged_neg = list(dict.fromkeys([*contacts.negative, *extra_neg]))
            contacts = ContactsSpec(positive=merged_pos, negative=merged_neg)
    token_contacts = _build_token_contacts(contacts, letter_to_chains, expansions)
    # Dense [L, L] token-bond adjacency, mirroring convert.py. The training path
    # (convert.py) always populates this fixed-shape field; build it here too so the
    # inference batch matches training / Batch.empty field types — required for the
    # bucketed-collate padding used to align sizes to the engine's fused-GEMM stride.
    _tb = token_bond.astype(np.int64).reshape(-1, 2)
    token_bond_feat = torch.zeros((total_tokens, total_tokens), dtype=torch.bool)
    if _tb.shape[0] > 0:
        _bi = torch.from_numpy(_tb[:, 0])
        _bj = torch.from_numpy(_tb[:, 1])
        _keep = (
            (_bi != _bj)
            & (_bi >= 0)
            & (_bj >= 0)
            & (_bi < total_tokens)
            & (_bj < total_tokens)
        )
        _bi, _bj = _bi[_keep], _bj[_keep]
        token_bond_feat[_bi, _bj] = True
        token_bond_feat[_bj, _bi] = True
    atom_bond_feat = _build_inference_atom_bond_feat(expansions, total_atoms)
    # No experimental coordinates exist in an inference input. Solvers/output
    # writers use atom_mask (existence), not atom_pos_mask (observed ground truth).
    structure = StructureFeatures.from_sample(
        atom_pos=torch.zeros(total_atoms, 3, dtype=torch.float32),
        atom_pos_mask=torch.zeros(total_atoms, dtype=torch.bool),
        atom_mask=torch.ones(total_atoms, dtype=torch.bool),
        atom_bond=torch.zeros(0, 6, dtype=torch.long),
        token_contacts=token_contacts,
        token_mask=torch.ones(total_tokens, dtype=torch.bool),
        token_bond=torch.from_numpy(token_bond.astype(np.int64)),
        token_bond_feat=token_bond_feat,
        atom_bond_feat=atom_bond_feat,
    )

    # --- Templates ---
    template = _build_template_features(
        spec=spec,
        expansions=expansions,
        token_to_residue_idx_map=token_to_residue_idx_map,
        rng=rng,
    )
    if template is None:
        template = to_template_features(
            ProteinTemplate.empty(total_tokens).padded(n_templates=spec.template_n),
            np.arange(total_tokens),
        )

    # --- Chain ---
    entity_mapping = EntityMapping()
    entity_tags = [_ENTITY_TYPE_TO_TAG[exp.spec.entity_type] for exp in expansions]
    entity_type_arr = entity_mapping.tag_to_idx(entity_tags).astype(np.int64)
    chain = ChainFeatures.from_sample(entity_type=torch.from_numpy(entity_type_arr))

    # --- Metadata for CIF output ---
    # ``chem_comp_ids`` and ``heteros`` are stored per-residue (indexed via
    # ``space_uid`` in to_cif.py), so we keep length = total_residues.
    total_residues = int(chain_residue_offsets[-1])
    atom_ids = np.empty(total_atoms, dtype=object)
    chem_comp_ids = np.empty(total_residues, dtype=object)
    hetero_per_residue = np.empty(total_residues, dtype=np.int64)
    for chain_local_idx, exp in enumerate(expansions):
        chain_res_offset = int(chain_residue_offsets[chain_local_idx])
        is_hetero = exp.spec.entity_type in (EntityType.NON_POLYMER, EntityType.BRANCHED)
        atom_cursor = exp.atom_offset
        for res_local_idx, res in enumerate(exp.residues):
            global_residue = chain_res_offset + res_local_idx
            chem_comp_ids[global_residue] = res.chemcomp_id
            hetero_per_residue[global_residue] = 1 if is_hetero else 0
            for atom_id in res.atom_ids:
                atom_ids[atom_cursor] = str(atom_id)
                atom_cursor += 1

    proxy = SimpleNamespace(
        atoms=SimpleNamespace(id=atom_ids),
        residues=SimpleNamespace(chem_comp_id=SimpleNamespace(value=chem_comp_ids)),
        index_table=SimpleNamespace(atom_to_res=atom_to_residue),
    )
    selection = dict(
        cifmol=proxy,
        atom_to_token_idx_map=atom_to_token_idx_map,
        atom_pos_mask=np.ones(total_atoms, dtype=bool),
        n_tokens=total_tokens,
    )
    structure.atom_is_rep = torch.from_numpy(_build_atom_is_rep(**selection)).unsqueeze(
        0
    )
    frames, frame_mask = _build_token_frame_atoms(**selection)
    structure.token_frame_atoms = torch.from_numpy(frames).unsqueeze(0)
    structure.token_frame_mask = torch.from_numpy(frame_mask).unsqueeze(0)
    name = spec.name or "inference"
    return Batch(
        name=[name],
        heteros=[SimpleNamespace(value=hetero_per_residue)],
        atom_ids=[atom_ids],
        chem_comp_ids=[chem_comp_ids],
        sequence=sequence,
        structure=structure,
        msa=msa_features,
        template=template,
        reference=reference,
        scheme=scheme,
        chain=chain,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_chain_refs(
    ref: str,
    letter_to_chains: dict[str, list[int]],
    n_chains: int,
    *,
    where: str,
) -> list[int]:
    """Resolve a single chain reference (numeric index or letter) to chain local indices.

    Numeric references map to a single chain (validated against ``n_chains``).
    Letter references can expand to multiple chains when the letter is shared
    by several chains via :attr:`InferenceSpec.chain_letters`.
    """
    s = ref.strip()
    if s.lstrip("-").isdigit():
        ci = int(s)
        if not (0 <= ci < n_chains):
            msg = f"{where}: chain index {ci} out of range [0, {n_chains})."
            raise IndexError(msg)
        return [ci]
    if s not in letter_to_chains:
        msg = (
            f"{where}: unknown chain reference {ref!r}. "
            f"Known letters: {sorted(letter_to_chains)}, "
            f"valid indices: 0..{n_chains - 1}."
        )
        raise KeyError(msg)
    return list(letter_to_chains[s])


def _build_chain_to_group(
    diffusion_groups: list[list[int]],
    n_chains: int,
) -> np.ndarray:
    """Map per-chain index to a combine-group id.

    Each entry in ``diffusion_groups`` is a list of **numeric chain indices**
    (0-based). Explicit groups become ids 0..K-1 in order; chains not
    listed each get their own singleton group with ids K, K+1, ... in
    chain-local order.
    """
    chain_to_group = np.full(n_chains, -1, dtype=np.int64)
    for group_idx, indices in enumerate(diffusion_groups):
        for ci in indices:
            if not (0 <= ci < n_chains):
                msg = (
                    f"diffusion_groups[{group_idx}]: chain index {ci} out of "
                    f"range [0, {n_chains})."
                )
                raise IndexError(msg)
            if chain_to_group[ci] != -1:
                msg = (
                    f"chain index {ci} appears in multiple diffusion_groups "
                    f"(in group {int(chain_to_group[ci])} and {group_idx})."
                )
                raise ValueError(msg)
            chain_to_group[ci] = group_idx
    next_id = len(diffusion_groups)
    for ci in range(n_chains):
        if chain_to_group[ci] == -1:
            chain_to_group[ci] = next_id
            next_id += 1
    return chain_to_group


def _build_letter_to_chains(
    final_chain_letter: dict[int, str],
    chain_indices: list[int],
) -> dict[str, list[int]]:
    """Inverse map ``letter -> [chain_local_idx, ...]`` (1-to-many).

    Letters may repeat across chains (homo-mer copies). The order of
    chain indices in each list follows ``chain_indices`` order.
    """
    letter_to_chains: dict[str, list[int]] = {}
    for local_idx, ci in enumerate(chain_indices):
        letter = final_chain_letter[ci]
        letter_to_chains.setdefault(letter, []).append(local_idx)
    return letter_to_chains


def _resolve_residue_idx_for_relpos(
    spec: InferenceSpec,
    chain_index: int,
    n_res: int,
    chain_res_offset: int,
) -> np.ndarray:
    """Per-chain residue indices used by ``RelativePositionEmbedding``.

    Defaults to ``np.arange(chain_res_offset, chain_res_offset + n_res)``
    — the same cumulative-across-chains numbering that
    ``token_to_residue_idx_map`` uses — so a chain without override
    keeps the *exact* label_seq_id values the to_cif writer emitted
    before this knob existed. Downstream scripts that index relaxed
    PDBs by 0-indexed-cumulative resi (see CLAUDE.md "PDB chain id vs
    query letter") thus see no change.

    When ``spec.residue_indices`` declares an override for this chain
    (spatial-crop mode), validate length-equals-n_res and return the
    user's values verbatim. The relpos head only consumes *within-chain
    differences* (cross-chain bins are gated by ``b_same_chain``), so
    losing the global offset on a single chain is harmless even when
    its values collide with another chain's range — and the
    user-supplied positions then propagate to the output mmCIF
    ``label_seq_id`` for the cropped chain, which is what makes the
    crop reviewable.
    """
    override = spec.residue_indices.get(str(chain_index))
    if override is None:
        return np.arange(chain_res_offset, chain_res_offset + n_res, dtype=np.int64)
    if len(override) != n_res:
        msg = (
            f"residue_indices[{chain_index!r}] has length {len(override)} "
            f"but chain {chain_index} has {n_res} residues in its fasta. "
            "Lengths must match — pass the original residue position for "
            "every residue in the cropped fasta."
        )
        raise ValueError(msg)
    return np.asarray(override, dtype=np.int64)


def _load_or_build_chain_msa(
    spec: InferenceSpec,
    chain_index: int,
    cs: ChainSpec,
    rm: ResidueMapping,
) -> MSA:
    """Resolve the chain's MSA: ``a3m_db`` key, then a3m file, then query-only.

    ``a3m_db``/``a3m_key`` is chain-index-keyed and holds already-featurized MSAs
    (the same ``msa_dict`` the training dataloader reads), so it is preferred when
    set — round-tripping such an MSA through a3m text would only lose information.
    ``a3m`` stays letter-keyed, so chains sharing a letter (homo-mers) resolve to
    the same file. A key absent from the LMDB falls through instead of raising,
    keeping partially covered sets usable.
    """
    polymer_kind = _ENTITY_TYPE_TO_POLYMER.get(cs.entity_type)
    if spec.a3m_db is not None and polymer_kind is not None:
        key = spec.a3m_key.get(str(chain_index))
        if key:
            dbs = spec.a3m_db if isinstance(spec.a3m_db, list) else [spec.a3m_db]
            for db in dbs:
                msa = load_a3m(key=key, env_path=Path(db))
                if msa is not None:
                    return msa
            logger.warning(
                "chain %d: a3m_key %s not found in %s; falling back",
                chain_index,
                key,
                [str(d) for d in dbs],
            )
    letter = spec.chain_letters[str(chain_index)]
    a3m_path = spec.a3m.get(letter)
    if a3m_path is not None and polymer_kind is not None:
        return parse_a3m_file(Path(a3m_path), polymer=polymer_kind)
    return MSA.from_query(
        query_sequence=_encode_query_only(cs, rm),
        seq_id=cs.fasta_id,
    )


def _encode_query_only(cs: ChainSpec, rm: ResidueMapping) -> np.ndarray:
    """Encode the chain's query sequence to integer tokens."""
    if cs.entity_type == EntityType.PROTEIN:
        return rm.protein.map(cs.one_letter_seq).astype(np.int32)
    if cs.entity_type == EntityType.RNA:
        return rm.rna.map(cs.one_letter_seq).astype(np.int32)
    if cs.entity_type == EntityType.DNA:
        return rm.dna.map(cs.one_letter_seq).astype(np.int32)
    if cs.entity_type == EntityType.NA_HYBRID:
        # as the dataloader's get_query_sequence for molecule type N: the NA view of the CCD codes
        return rm.na.map(cs.chemcomp_ids).astype(np.int32)
    return np.full(len(cs.chemcomp_ids), rm.LIGAND_INDEX, dtype=np.int32)


def _compute_entity_ids(expansions: list[_ChainExpansion]) -> np.ndarray:
    """Group chains by (entity_type, chemcomp tuple) and assign unique entity ids."""
    sig_to_id: dict[tuple, int] = {}
    out = np.empty(len(expansions), dtype=np.int64)
    next_id = 0
    for i, exp in enumerate(expansions):
        sig = (exp.spec.entity_type.value, tuple(exp.spec.chemcomp_ids))
        if sig not in sig_to_id:
            sig_to_id[sig] = next_id
            next_id += 1
        out[i] = sig_to_id[sig]
    return out


def _compute_sym_ids(chain_entity_id: np.ndarray) -> np.ndarray:
    """For each chain, count of preceding chains with the same entity_id."""
    same = chain_entity_id[:, None] == chain_entity_id[None, :]
    return np.triu(same, k=0).sum(axis=0) - 1


def _build_reference_arrays(
    expansions: list[_ChainExpansion],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate per-residue CCD reference coords, applying random SE(3) per residue.

    Mirrors ``to_reference_features`` (convert.py) for the standard SE(3)
    randomization that the model expects on the reference frame.
    """
    total_atoms = sum(exp.n_atoms for exp in expansions)
    ref_pos = np.zeros((total_atoms, 3), dtype=np.float32)
    ref_element_str = np.empty(total_atoms, dtype=object)
    ref_charge = np.zeros(total_atoms, dtype=np.float32)

    n_residues = sum(exp.n_residues for exp in expansions)
    Rs, Ts = SE3_oper(n_residues, rng=rng)

    res_global = 0
    atom_cursor = 0
    for exp in expansions:
        for res in exp.residues:
            R, T = Rs[res_global], Ts[res_global]
            xyz = res.atom_xyz.astype(np.float32, copy=False)
            valid = (
                res.atom_mask
                if res.atom_mask is not None
                else np.isfinite(xyz).all(axis=1)
            )
            ref_pos[atom_cursor : atom_cursor + res.n_atoms] = augment_reference(
                np.where(valid[:, None], xyz, 0.0),
                valid,
                R,
                T,
            )
            ref_element_str[atom_cursor : atom_cursor + res.n_atoms] = res.atom_elements
            ref_charge[atom_cursor : atom_cursor + res.n_atoms] = res.atom_charges
            atom_cursor += res.n_atoms
            res_global += 1

    ref_element = AtomMapping().atom_to_index(ref_element_str.tolist())
    return ref_pos, ref_element, ref_charge


# Entity types that the StructCooker template DB indexes; non-polymer / branched
# / antibody-NA chains contribute empty slots since template_mols don't apply.
_TEMPLATE_ELIGIBLE_ENTITIES: set[EntityType] = {
    EntityType.PROTEIN,
    EntityType.RNA,
    EntityType.DNA,
}


def _build_single_chain_template_layers(
    spec: InferenceSpec,
    expansions: list[_ChainExpansion],
    rng: np.random.Generator,
) -> list[ProteinTemplate]:
    """Per-chain single-chain templates loaded from ``spec.template_db``.

    Always returns ``len(expansions)`` ``ProteinTemplate`` objects (empty
    slots for chains without a configured seq_id). The slot count of each
    output equals the number of valid templates loaded for that chain
    (0..spec.template_n).
    """
    out: list[ProteinTemplate] = []
    if spec.template_db is None or not spec.template:
        return [ProteinTemplate.empty(exp.n_residues) for exp in expansions]

    for chain_local_idx, exp in enumerate(expansions):
        chain_idx_str = str(exp.spec.chain_index)
        seq_id = spec.template.get(chain_idx_str)
        if seq_id is None or exp.spec.entity_type not in _TEMPLATE_ELIGIBLE_ENTITIES:
            out.append(ProteinTemplate.empty(exp.n_residues))
            continue
        loaded = load_template(
            seq_id=seq_id,
            template_id=chain_local_idx,
            env_path=spec.template_db,
            crop_indices=None,  # no crop in inference
            n_templates=spec.template_n,
            rng=None,  # Keep database ranking at inference; only training samples templates.
        )
        # ``load_template`` returns a template at the cluster's canonical
        # length; on length mismatch fall back to an empty slot so the rest
        # of the batch still builds.
        if loaded.res_num != exp.n_residues:
            out.append(ProteinTemplate.empty(exp.n_residues))
            continue
        out.append(loaded)
    return out


def _build_template_features(
    spec: InferenceSpec,
    expansions: list[_ChainExpansion],
    token_to_residue_idx_map: np.ndarray,
    rng: np.random.Generator,
) -> TemplateFeatures | None:
    """Load templates (single-chain + complex) and project to tokens.

    Single-chain templates come from ``spec.template_db`` keyed by
    ``spec.template[chain_idx]`` (one slot per template, multiple chains
    contribute independent slots). Complex templates from
    ``spec.complex_templates`` add one shared slot across the chains they
    cover, with NaN coords / mask=False for non-participating chains. The
    two are stacked along the slot axis per chain, then concatenated along
    the residue axis to produce one global ``ProteinTemplate``.
    """
    from .complex_template import load_complex_template_layers, stack_slots

    if (spec.template_db is None or not spec.template) and not spec.complex_templates:
        return None

    single_chain_layers = _build_single_chain_template_layers(spec, expansions, rng)
    complex_layers = load_complex_template_layers(spec, expansions)

    per_chain_combined: list[ProteinTemplate] = []
    for ci, exp in enumerate(expansions):
        layers: list[ProteinTemplate] = []
        if single_chain_layers[ci].slot_num > 0:
            layers.append(single_chain_layers[ci])
        if complex_layers[ci].slot_num > 0:
            layers.append(complex_layers[ci])
        if not layers:
            per_chain_combined.append(ProteinTemplate.empty(exp.n_residues))
        elif len(layers) == 1:
            per_chain_combined.append(layers[0])
        else:
            per_chain_combined.append(stack_slots(layers))

    merged = ProteinTemplate.concat(per_chain_combined)
    if merged.slot_num == 0:
        return None
    merged = merged.padded(n_templates=max(spec.template_n, merged.slot_num))
    return to_template_features(merged, token_to_residue_idx_map)


def _strip_terminal_atoms(
    residues_full: list[CCDResidue],
    strip_atom: str | None,
) -> tuple[list[CCDResidue], list[np.ndarray]]:
    """Apply ``remove_terminal_oxygen``-equivalent stripping to each CCDResidue.

    Returns the stripped residues plus per-residue boolean ``keep`` masks
    aligned with the original CCD atom order. When ``strip_atom`` is ``None``
    (ligand / branched chain), the masks are all-True and residues are returned
    unchanged.
    """
    if strip_atom is None:
        masks = [np.ones(r.n_atoms, dtype=bool) for r in residues_full]
        return list(residues_full), masks

    stripped: list[CCDResidue] = []
    masks: list[np.ndarray] = []
    for r in residues_full:
        keep = np.array([str(a) != strip_atom for a in r.atom_ids], dtype=bool)
        masks.append(keep)
        if keep.all():
            stripped.append(r)
            continue
        stripped.append(
            CCDResidue(
                chemcomp_id=r.chemcomp_id,
                atom_ids=r.atom_ids[keep],
                atom_elements=r.atom_elements[keep],
                atom_charges=r.atom_charges[keep],
                atom_xyz=r.atom_xyz[keep],
                atom_mask=r.atom_mask[keep] if r.atom_mask is not None else None,
            ),
        )
    return stripped, masks


def _tokenize_chain(
    cs: ChainSpec,
    residues: list[CCDResidue],
    residues_full: list[CCDResidue],
    keep_masks: list[np.ndarray],
    ccd_lookup: CCDLookup,
    policy: TokenizationPolicy,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (atom_to_token_local, token_to_residue_local, residue_token_offsets).

    Per-residue resolution from ``policy``. Resolution=1 keeps the residue as
    one token; 0 atomizes it; intermediate values pick a fragment merge level
    via ``CCDLookup.fragments`` (mirroring ``dynamic_tokenize``). Fragments are
    looked up using the *full* CCD atom set, then projected through the keep
    mask so the resulting local indices align with the *stripped* atom set.
    """
    n_atoms_chain = sum(r.n_atoms for r in residues)
    atom_to_token_local = np.empty(n_atoms_chain, dtype=np.int64)
    token_to_residue_local: list[int] = []
    residue_token_offsets: list[int] = [0]

    atom_cursor = 0
    for r_local, (residue, residue_full, keep) in enumerate(
        zip(residues, residues_full, keep_masks),
    ):
        res_1based = r_local + 1
        # Mirror the training tokenizer (`atom_tokenize`, level="atom"): canonical
        # polymer residues -> residue-level (1 token), everything non-canonical
        # (ligands / ions / modified residues) -> atomize (1 token per atom). An
        # explicit user override in the tokenization policy still takes precedence.
        explicit = policy.per_residue.get((cs.chain_letter, res_1based))
        if explicit is not None:
            resolution = explicit
        else:
            is_canonical = residue.chemcomp_id in CANONICAL_CHEMCOMPS
            resolution = policy.default if is_canonical else 0.0
        atom_to_frag_local, n_frags = _residue_token_assignment(
            residue=residue,
            residue_full=residue_full,
            keep=keep,
            resolution=resolution,
            ccd_lookup=ccd_lookup,
        )
        atom_to_token_local[atom_cursor : atom_cursor + residue.n_atoms] = (
            atom_to_frag_local + residue_token_offsets[-1]
        )
        token_to_residue_local.extend([r_local] * n_frags)
        residue_token_offsets.append(residue_token_offsets[-1] + n_frags)
        atom_cursor += residue.n_atoms

    return (
        atom_to_token_local,
        np.asarray(token_to_residue_local, dtype=np.int64),
        np.asarray(residue_token_offsets, dtype=np.int64),
    )


def _residue_token_assignment(
    residue: CCDResidue,
    residue_full: CCDResidue,
    keep: np.ndarray,
    resolution: float,
    ccd_lookup: CCDLookup,
) -> tuple[np.ndarray, int]:
    """Return ``(atom_to_frag_local, n_frags)`` for a single residue.

    ``atom_to_frag_local[i]`` is the fragment (= token) index within this
    residue for the i-th *stripped* atom (length == ``residue.n_atoms``).
    """
    if resolution >= 1.0 - 1e-9:
        return np.zeros(residue.n_atoms, dtype=np.int64), 1
    if resolution <= 1e-9:
        # Full atomize (merge=0): one token per kept atom. Bypass the fragment
        # graph (which needs bond features unavailable for raw CCD ligands) —
        # this is exactly the training `atom_tokenize` behaviour for ligands.
        return np.arange(residue.n_atoms, dtype=np.int64), residue.n_atoms
    fragments = ccd_lookup.fragments(residue.chemcomp_id)
    available = sorted(fragments.keys())
    idx = max(0, min(round(resolution * (len(available) - 1)), len(available) - 1))
    merge_val = available[idx]
    frag_mol = fragments[merge_val]
    local_frag_full = np.asarray(frag_mol.index_table.atom_to_res, dtype=np.int64)
    n_frags = len(frag_mol.residues)
    if local_frag_full.shape[0] != residue_full.n_atoms:
        # Atom-count mismatch CCD-template vs the residue we built; fall back
        # to one token per residue (mirrors dataloader's safety branch).
        return np.zeros(residue.n_atoms, dtype=np.int64), 1
    # Project the per-CCD-atom fragment indices through the keep mask, then
    # compact any fragments that lost all of their atoms.
    local_frag = local_frag_full[keep]
    unique = np.unique(local_frag)
    if unique.shape[0] != n_frags:
        remap = np.full(n_frags, -1, dtype=np.int64)
        remap[unique] = np.arange(unique.shape[0], dtype=np.int64)
        local_frag = remap[local_frag]
        n_frags = int(unique.shape[0])
    return local_frag, n_frags


def _build_inference_atom_bond_feat(
    expansions: list[_ChainExpansion],
    total_atoms: int,
) -> torch.Tensor:
    """Per-atom inter-residue covalent linkage flags ``[total_atoms, 3]`` (prev, next, other).

    Mirrors ``convert._build_atom_bond_feat`` for inference inputs:
      * polypeptide consecutive residues (``residue_idx_for_relpos[r+1] - [r] == 1``): ``C(r) -> N(r+1)``;
      * nucleic-acid consecutive residues (``residue_idx_for_relpos[r+1] - [r] == 1``): ``O3'(r) -> P(r+1)``;
      * explicit ``branched_bonds`` residue pairs ``(ra, rb)`` within a chain.
    """
    out = np.zeros((total_atoms, 3), dtype=bool)
    if total_atoms == 0:
        return torch.from_numpy(out)

    def _find_atom(res: CCDResidue, res_start: int, target: str) -> int:
        for idx, aid in enumerate(res.atom_ids):
            if str(aid).strip().upper() == target:
                return res_start + idx
        return -1

    for exp in expansions:
        n_res = exp.n_residues
        if n_res == 0:
            continue
        res_starts = np.empty(n_res, dtype=np.int64)
        cursor = exp.atom_offset
        for r, res in enumerate(exp.residues):
            res_starts[r] = cursor
            cursor += res.n_atoms

        et = exp.spec.entity_type
        if n_res > 1 and et in (
            EntityType.PROTEIN,
            EntityType.RNA,
            EntityType.DNA,
            EntityType.NA_HYBRID,
        ):
            src_name, dst_name = (
                ("C", "N") if et == EntityType.PROTEIN else ("O3'", "P")
            )
            rel_idx = exp.residue_idx_for_relpos
            for r in range(n_res - 1):
                if int(rel_idx[r + 1] - rel_idx[r]) != 1:
                    continue
                a_src = _find_atom(exp.residues[r], int(res_starts[r]), src_name)
                a_dst = _find_atom(
                    exp.residues[r + 1], int(res_starts[r + 1]), dst_name
                )
                if a_src >= 0 and a_dst >= 0:
                    out[a_src, 1] = True  # next
                    out[a_dst, 0] = True  # prev

        for ra, rb in exp.spec.branched_bonds:
            if not (0 <= ra < n_res and 0 <= rb < n_res) or ra == rb:
                continue
            if exp.residues[ra].n_atoms == 0 or exp.residues[rb].n_atoms == 0:
                continue
            ga = _find_atom(exp.residues[ra], int(res_starts[ra]), "C1")
            if ga < 0:
                ga = int(res_starts[ra])
            gb = _find_atom(exp.residues[rb], int(res_starts[rb]), "C1")
            if gb < 0:
                gb = int(res_starts[rb])
            dr = int(rb - ra)
            if dr == 1:
                out[ga, 1] = True
                out[gb, 0] = True
            elif dr == -1:
                out[ga, 0] = True
                out[gb, 1] = True
            else:
                out[ga, 2] = True
                out[gb, 2] = True

    return torch.from_numpy(out)


def _build_token_bonds(expansions: list[_ChainExpansion]) -> np.ndarray:
    """Token-level inter-residue bonds (branched / explicit covalent edges).

    Each branched bond is between two residues; we anchor the token-level
    edge at each residue's *first* token (``residue_token_offsets[r]``).
    """
    pairs: list[tuple[int, int]] = []
    for exp in expansions:
        for a, b in exp.spec.branched_bonds:
            ga = exp.token_offset + int(exp.residue_token_offsets[a])
            gb = exp.token_offset + int(exp.residue_token_offsets[b])
            pairs.append((min(ga, gb), max(ga, gb)))
    if not pairs:
        # Match convert.py's "to avoid empty bond, add [0,0]" placeholder.
        return np.array([[0, 0]], dtype=np.int64)
    return np.asarray(pairs, dtype=np.int64)


def _build_token_contacts(
    contacts,
    letter_to_chains: dict[str, list[int]],
    expansions: list[_ChainExpansion],
) -> torch.Tensor:
    """Translate user contacts into ``(n, 3)`` global token triples.

    Each pair is ``"<chain_ref_a>:<res_a>-<chain_ref_b>:<res_b>"`` where
    ``chain_ref`` is either a letter (resolved through ``letter_to_chains``;
    duplicates expand the contact via Cartesian product) or a numeric chain
    index. Residue indices are 1-based.

    Output rows: ``[token_i_global, token_j_global, type]`` with type
    0=contact, 1=non-contact. Leading batch dim added by
    ``StructureFeatures.from_sample``.
    """
    triples: set[tuple[int, int, int]] = set()
    n_chains = len(expansions)
    n_residues_per_chain = [exp.n_residues for exp in expansions]
    for kind, pairs in (
        ("positive", contacts.positive),
        ("negative", contacts.negative),
    ):
        type_id = 0 if kind == "positive" else 1
        for s in pairs:
            chain_a, res_a, tok_a, chain_b, res_b, tok_b = contacts.parse_pair(s)
            chains_a = _resolve_chain_refs(
                chain_a,
                letter_to_chains,
                n_chains,
                where=f"contact {s!r}",
            )
            chains_b = _resolve_chain_refs(
                chain_b,
                letter_to_chains,
                n_chains,
                where=f"contact {s!r}",
            )
            for ci_a in chains_a:
                ti = _resolve_global_token(
                    ci_a,
                    res_a,
                    expansions,
                    n_residues_per_chain,
                    s,
                    local_tok=tok_a,
                )
                for ci_b in chains_b:
                    tj = _resolve_global_token(
                        ci_b,
                        res_b,
                        expansions,
                        n_residues_per_chain,
                        s,
                        local_tok=tok_b,
                    )
                    if ti == tj:
                        # Skip rather than raise — Cartesian expansion may
                        # legitimately hit the same token (e.g. chain ref
                        # letter expands to one chain on both sides at the
                        # same residue index).
                        continue
                    a, b = (ti, tj) if ti < tj else (tj, ti)
                    triples.add((a, b, type_id))

    if not triples:
        return torch.zeros(0, 3, dtype=torch.long)
    rows = sorted(triples)
    return torch.tensor(rows, dtype=torch.long)


def _resolve_global_token(
    chain_local: int,
    res_1based: int,
    expansions: list[_ChainExpansion],
    n_residues_per_chain: list[int],
    raw: str,
    *,
    local_tok: int | None = None,
) -> int:
    """Map ``(chain_local, res_1based[, local_tok])`` to a global token id.

    ``chain_local`` is already a numeric chain index (letter-to-chain
    resolution happens in the caller). ``local_tok`` is the 0-based token
    index inside the residue; ``None`` means "first token", which is the
    only token for residue-level tokens.
    """
    if not (1 <= res_1based <= n_residues_per_chain[chain_local]):
        msg = (
            f"Contact {raw!r}: residue index {res_1based} out of range for "
            f"chain index {chain_local} (length {n_residues_per_chain[chain_local]})."
        )
        raise ValueError(msg)
    exp = expansions[chain_local]
    res_start = int(exp.residue_token_offsets[res_1based - 1])
    res_end = int(exp.residue_token_offsets[res_1based])
    if local_tok is None:
        offset_in_residue = 0
    else:
        n_tokens_in_residue = res_end - res_start
        if not (0 <= local_tok < n_tokens_in_residue):
            msg = (
                f"Contact {raw!r}: local token index {local_tok} out of range for "
                f"chain {chain_local} residue {res_1based} "
                f"({n_tokens_in_residue} token(s))."
            )
            raise ValueError(msg)
        offset_in_residue = local_tok
    return exp.token_offset + res_start + offset_in_residue

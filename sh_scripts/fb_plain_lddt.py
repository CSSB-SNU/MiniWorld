"""All-atom lDDT of FoldBench predictions, computed here (numpy + scipy) without OpenStructure and without its
stereochemistry filter.

The FoldBench 'lddt' column comes from OpenStructure 2.8 (compare-structures --lddt), which scores a stereo-checked copy of
the model. Every residue with a bond or angle more than 12 standard deviations off, or a clash, is deleted first: the whole
residue if a backbone atom is involved, otherwise its side chain. The deleted atoms' distances then count as wrong at every
threshold. A prediction with stretched bonds therefore loses whole residues even where its fold is right. Here every atom is
scored by its distances alone, so a stretched bond costs only what its displaced atoms really cost.

Definition. This follows OpenStructure 2.8 (ost/mol/alg/lddt.py + scoring.py) defaults, minus the stereo check:
  atoms      heavy atoms of polymer residues (label_seq_id set), first model, first alt loc. OXT is removed, as is any atom
             a standard residue does not have. MSE is read as MET (SE -> SD). In any other modified reference residue, the
             atoms the model's residue lacks are not scored (OpenStructure maps such a residue to its standard parent and
             keeps the atoms the two share). Ligands, ions and water are not scored.
  pairs      reference atom pairs from different residues, both within a chain and between chains, closer than 15 A (the
             inclusion radius; OST uses < within a chain and <= between chains)
  conserved  |d_model - d_reference| <= t for each t in 0.5, 1, 2, 4 A. A reference atom with no model atom counts as not
             conserved (this includes a whole reference chain that no model chain stands for).
  score      conserved / (4 x pairs) over all polymer chains of the complex. FoldBench gives this one value per target, and
             every interface of a target carries it.
  symmetry   ASP OD1/OD2, GLU OE1/OE2, LEU CD1/CD2, VAL CG1/CG2, ARG NH1/NH2, PHE and TYR CD1/CD2 + CE1/CE2, nucleotide
             OP1/OP2: a residue's names are swapped when the swap scores better against the non-symmetric atoms (as OST).
  residues   matched by label_seq_id (the predictions are numbered along the full input sequence, like the reference).
             Where the names then disagree (about 4 % of targets, whose input sequence is numbered differently from the
             reference's), one constant shift is used, else a global sequence alignment. OpenStructure always aligns.
  chains     a model chain can stand for a reference chain with the same sequence (>= 90 % of the reference residues'
             names agree). Among copies of one sequence, the mapping with the highest backbone lDDT is used: all mappings
             are tried when there are at most 720; otherwise each anchor chain is superposed, the remaining chains are
             assigned optimally, and pairwise swaps are tried. OpenStructure picks its mapping from interface contacts
             (QS-score). It also leaves some short nucleic-acid chains (4-7 residues seen) unmapped and then counts all
             their distances as wrong; here they are mapped and scored. With OpenStructure's own chain mapping this code
             reproduces its lDDT without stereo checks (--lddt-no-stereochecks) to 3 decimals.
  bb_lddt    the backbone lDDT of that mapping (CA for amino acids, C3' for nucleotides), also stereo-free

Output: one CSV row per prediction: pdb_id, seed, sample, lddt, bb_lddt, pairs, ref_atoms, missing_atoms (reference atoms
with no model atom), unmapped_chains, sym_swaps, mapping (reference:model), map_mode (unique / all / search), resname_mismatch
(residues whose names differ between model and reference), seconds, error.

Usage (a CPU job, not the login node):
  fb_plain_lddt.py --pred-ref <foldbench_eval>/<name>/prediction_reference.csv --gt /home/psk6950/data/foldbench/ground_truth
      --out <dir>/plain_lddt.csv [--workers 32] [--targets a,b] [--same-targets-as <other prediction_reference.csv>]
Resumable: targets already complete in --out are kept and skipped.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import os
import sys
import time
import traceback
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

R0 = 15.0
THRESHOLDS = (0.5, 1.0, 2.0, 4.0)
MAX_ALL = 720  # try every chain mapping up to this many, otherwise search
MIN_SEQ_MATCH = 0.9
PAIR_BLOCK = 4_000_000  # pairs per block when scoring a model (bounds memory on large complexes)

_BB = ["N", "CA", "C", "O"]
STD = {
    "ALA": _BB + ["CB"],
    "ARG": _BB + ["CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"],
    "ASN": _BB + ["CB", "CG", "OD1", "ND2"],
    "ASP": _BB + ["CB", "CG", "OD1", "OD2"],
    "CYS": _BB + ["CB", "SG"],
    "GLN": _BB + ["CB", "CG", "CD", "OE1", "NE2"],
    "GLU": _BB + ["CB", "CG", "CD", "OE1", "OE2"],
    "GLY": _BB,
    "HIS": _BB + ["CB", "CG", "ND1", "CD2", "CE1", "NE2"],
    "ILE": _BB + ["CB", "CG1", "CG2", "CD1"],
    "LEU": _BB + ["CB", "CG", "CD1", "CD2"],
    "LYS": _BB + ["CB", "CG", "CD", "CE", "NZ"],
    "MET": _BB + ["CB", "CG", "SD", "CE"],
    "PHE": _BB + ["CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "PRO": _BB + ["CB", "CG", "CD"],
    "SER": _BB + ["CB", "OG"],
    "THR": _BB + ["CB", "OG1", "CG2"],
    "TRP": _BB + ["CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"],
    "TYR": _BB + ["CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"],
    "VAL": _BB + ["CB", "CG1", "CG2"],
}
_RNA_BB = ["OP3", "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'"]
_DNA_BB = [a for a in _RNA_BB if a != "O2'"]
_BASES = {
    "A": ["N9", "C8", "N7", "C5", "C6", "N6", "N1", "C2", "N3", "C4"],
    "G": ["N9", "C8", "N7", "C5", "C6", "O6", "N1", "C2", "N2", "N3", "C4"],
    "C": ["N1", "C2", "O2", "N3", "C4", "N4", "C5", "C6"],
    "U": ["N1", "C2", "O2", "N3", "C4", "O4", "C5", "C6"],
    "T": ["N1", "C2", "O2", "N3", "C4", "O4", "C5", "C7", "C6"],
}
for _b in "ACGU":
    STD[_b] = _RNA_BB + _BASES[_b]
for _b in "ACGT":
    STD["D" + _b] = _DNA_BB + _BASES[_b]
STD_SET = {k: set(v) for k, v in STD.items()}
ONE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
       "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
       "A": "A", "C": "C", "G": "G", "U": "U", "DA": "A", "DC": "C", "DG": "G", "DT": "T"}
SYM = {
    "ASP": [("OD1", "OD2")],
    "GLU": [("OE1", "OE2")],
    "LEU": [("CD1", "CD2")],
    "VAL": [("CG1", "CG2")],
    "ARG": [("NH1", "NH2")],
    "PHE": [("CD1", "CD2"), ("CE1", "CE2")],
    "TYR": [("CD1", "CD2"), ("CE1", "CE2")],
    **{n: [("OP1", "OP2")] for n in ("A", "C", "G", "U", "DA", "DC", "DG", "DT")},
}
OUT_COLS = ["pdb_id", "seed", "sample", "lddt", "bb_lddt", "pairs", "ref_atoms", "missing_atoms", "unmapped_chains",
            "sym_swaps", "mapping", "map_mode", "resname_mismatch", "seconds", "error"]


# ----------------------------------------------------------------------------------------------------------------- reading
def _cif_tokens(line: str) -> list[str]:
    """mmCIF tokens of one loop row (quotes open only at a token start and close before white space)."""
    out, i, n = [], 0, len(line)
    while i < n:
        c = line[i]
        if c.isspace():
            i += 1
        elif c in "'\"":
            j = i + 1
            while j < n and not (line[j] == c and (j + 1 == n or line[j + 1].isspace())):
                j += 1
            out.append(line[i + 1:j])
            i = j + 1
        else:
            j = i
            while j < n and not line[j].isspace():
                j += 1
            out.append(line[i:j])
            i = j
    return out


def read_polymer_atoms(path: Path) -> dict[str, dict[int, tuple[str, dict[str, tuple[float, float, float]]]]]:
    """chain (label_asym_id) -> label_seq_id -> (residue name, {atom name: xyz}): polymer heavy atoms of the first model,
    first alt loc, first residue name at a position; MSE read as MET (SE -> SD)."""
    with open(path) as f:
        lines = f.read().split("\n")
    start = next(i for i, ln in enumerate(lines) if ln.startswith("_atom_site."))
    cols = []
    i = start
    while i < len(lines) and lines[i].startswith("_atom_site."):
        cols.append(lines[i].split()[0][len("_atom_site."):])
        i += 1
    c = {k: cols.index(k) for k in cols}
    ia, ialt, ires, ich, iseq = c["label_atom_id"], c.get("label_alt_id"), c["label_comp_id"], c["label_asym_id"], c["label_seq_id"]
    ix, iy, iz, iel, imod = c["Cartn_x"], c["Cartn_y"], c["Cartn_z"], c.get("type_symbol"), c.get("pdbx_PDB_model_num")
    nc = len(cols)
    chains: dict[str, dict[int, tuple[str, dict]]] = {}
    model0 = None
    for ln in lines[i:]:
        if not ln or ln[0] in "#_" or ln.startswith("loop_") or ln.startswith("data_"):
            break
        t = ln.split()
        if len(t) != nc:
            t = _cif_tokens(ln)
            if len(t) != nc:
                continue
        if imod is not None:
            if model0 is None:
                model0 = t[imod]
            elif t[imod] != model0:
                continue
        seq = t[iseq]
        if seq in (".", "?"):
            continue  # not a polymer residue
        el = t[iel].upper() if iel is not None else ""
        name = t[ia]
        if len(name) > 1 and name[0] in "'\"" and name[-1] == name[0]:
            name = name[1:-1]
        if el in ("H", "D") or (not el and name[0] == "H"):
            continue
        res = t[ires]
        if res == "MSE":
            res = "MET"
            if name == "SE":
                name = "SD"
        residues = chains.setdefault(t[ich], {})
        s = int(seq)
        r = residues.get(s)
        if r is None:
            r = residues[s] = (res, {})
        elif r[0] != res:
            continue  # second residue name at one position (microheterogeneity): keep the first
        if name in r[1]:
            continue  # alt loc: keep the first
        r[1][name] = (float(t[ix]), float(t[iy]), float(t[iz]))
    return chains


def _agree(ref_name: str, mdl_name: str) -> int:
    """2 = same residue (by name, or by one-letter code: DA = A), 1 = a modified or unknown residue on either side (e.g.
    DN in the input where the reference has U: not counted as a disagreement), 0 = different residues."""
    if ref_name == mdl_name:
        return 2
    a, b = ONE.get(ref_name), ONE.get(mdl_name)
    if a is None or b is None:
        return 1
    return 2 if a == b else 0


def residue_map(ref_res: dict[int, str], mdl: dict[int, tuple]) -> tuple[float, dict[int, int]]:
    """Model residue number for each reference residue (label_seq_id), and the share of reference residues whose names
    agree: the same number when that matches, else one constant shift, else a global alignment of the two sequences
    (OpenStructure always aligns)."""
    n = len(ref_res)
    if not n or not mdl:
        return 0.0, {}
    exact = wild = 0
    for s, nm in ref_res.items():
        if s in mdl:
            a = _agree(nm, mdl[s][0])
            exact += a == 2
            wild += a == 1
    if exact and exact + wild >= MIN_SEQ_MATCH * n:
        return (exact + wild) / n, {s: s for s in ref_res}
    # one constant shift (e.g. the input sequence lacks a tag that the reference numbering counts)
    names = {nm: k for k, nm in enumerate(sorted(set(ref_res.values()) | {r[0] for r in mdl.values()}))}
    rs = np.array(sorted(ref_res))
    rcode = np.array([names[ref_res[s]] for s in rs])
    ms = np.array(sorted(mdl))
    lo = int(ms.min())
    dense = np.full(int(ms.max()) - lo + 1, -1)
    dense[ms - lo] = [names[mdl[s][0]] for s in ms]
    best_off, best = 0, -1
    offs = np.arange(int(rs.min()) - int(ms.max()), int(rs.max()) - lo + 1)
    for k in range(0, len(offs), 256):
        o = offs[k:k + 256]
        idx = rs[None, :] - o[:, None] - lo
        ok = (idx >= 0) & (idx < len(dense))
        hit = (np.where(ok, dense[np.clip(idx, 0, len(dense) - 1)], -2) == rcode[None, :]).sum(1)
        if hit.max() > best:
            best, best_off = int(hit.max()), int(o[hit.argmax()])
    if best >= MIN_SEQ_MATCH * n:
        return best / n, {s: s - best_off for s in ref_res}
    if best < 0.3 * n:
        return best / n, {}  # unrelated sequences: not worth an alignment
    # a global alignment (insertions / deletions between the input sequence and the reference's)
    from Bio import Align

    al = Align.PairwiseAligner(mode="global", match_score=2, mismatch_score=-1, open_gap_score=-4, extend_gap_score=-0.5)
    al.end_gap_score = 0
    rseq = "".join(ONE.get(ref_res[s], "X") for s in rs)
    mseq = "".join(ONE.get(mdl[s][0], "X") for s in ms)
    aln = al.align(rseq, mseq)[0]
    out = {}
    for (a0, a1), (b0, _) in zip(*aln.aligned):
        for k in range(a1 - a0):
            out[int(rs[a0 + k])] = int(ms[b0 + k])
    same = sum(1 for s, t in out.items() if mdl[t][0] == ref_res[s])
    return same / n, out


def rep_atom(atoms: dict) -> str | None:
    """Backbone atom of a residue for the chain mapping: CA (amino acids) or C3' (nucleotides)."""
    for a in ("CA", "C3'"):
        if a in atoms:
            return a
    return None


# ----------------------------------------------------------------------------------------------------------------- reference
class Reference:
    """Reference atoms, their 15 A pairs and the symmetric-atom bookkeeping, computed once per target."""

    def __init__(self, path: Path):
        chains = read_polymer_atoms(path)
        keys, xyz, res_id, chain_of, optional = [], [], [], [], []
        self.resmap_cache: dict = {}  # (reference chain, model chain sequence) -> residue_map()
        self.chain_names = sorted(chains)
        self.chain_res = {}  # chain -> {seq: residue name}
        self.chain_atoms = {}  # chain -> (seqs, names) of its atoms in reference order
        self.rep = {}  # chain -> list of (seq, atom name) of its representative atoms
        sym_pairs: list[tuple[int, int, int]] = []  # (atom a, atom b, residue group)
        n_groups = 0
        rid = 0
        for ci, ch in enumerate(self.chain_names):
            residues = chains[ch]
            self.chain_res[ch] = {s: r[0] for s, r in residues.items()}
            seqs, names, rep = [], [], []
            for s in sorted(residues):
                res, atoms = residues[s]
                allowed = STD_SET.get(res)  # None = a modified residue: its atoms are optional (see score_model)
                first = len(keys)
                for a, p in atoms.items():
                    if a == "OXT" or (allowed is not None and a not in allowed):
                        continue
                    keys.append((ch, s, a))
                    xyz.append(p)
                    res_id.append(rid)
                    chain_of.append(ci)
                    optional.append(allowed is None)
                    seqs.append(s)
                    names.append(a)
                ra = rep_atom(atoms)
                if ra is not None:
                    rep.append((s, ra))
                if res in SYM:
                    local = {keys[k][2]: k for k in range(first, len(keys))}
                    pairs = [(local[a], local[b]) for a, b in SYM[res] if a in local and b in local]
                    if pairs:
                        sym_pairs += [(a, b, n_groups) for a, b in pairs]
                        n_groups += 1
                rid += 1
            self.chain_atoms[ch] = (seqs, names)
            self.rep[ch] = rep
        self.keys = keys
        self.n = len(keys)
        self.optional = np.asarray(optional, dtype=bool)
        self.xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        res_id = np.asarray(res_id, dtype=np.int64)
        chain_of = np.asarray(chain_of, dtype=np.int64)
        self.chain_start = {}
        k = 0
        for ch in self.chain_names:
            self.chain_start[ch] = k
            k += len(self.chain_atoms[ch][0])

        # all-atom pairs: within R0, different residues; < R0 inside a chain, <= R0 between chains (as OST)
        i, j, d = _pairs(self.xyz, R0)
        same_chain = chain_of[i] == chain_of[j]
        keep = (res_id[i] != res_id[j]) & ~(same_chain & (d >= R0))
        self.i, self.j, self.d = i[keep].astype(np.int32), j[keep].astype(np.int32), d[keep]
        self.n_pairs = len(self.i)

        # symmetry: partner of each symmetric atom and its residue group; pairs (symmetric atom, non-symmetric atom)
        self.partner = np.full(self.n, -1, dtype=np.int64)
        self.group = np.full(self.n, -1, dtype=np.int64)
        for a, b, g in sym_pairs:
            self.partner[a], self.partner[b] = b, a
            self.group[a] = self.group[b] = g
        self.n_groups = n_groups
        sym = self.partner >= 0
        si, sj = sym[self.i], sym[self.j]
        one = si ^ sj
        s_end = np.where(si, self.i, self.j)[one]
        x_end = np.where(si, self.j, self.i)[one]
        self.sym_s, self.sym_x, self.sym_d = s_end.astype(np.int64), x_end.astype(np.int64), self.d[one]

        # backbone (representative atom) pairs for the chain mapping and bb_lddt
        rep_xyz, self.rep_start = [], {}
        for ch in self.chain_names:
            self.rep_start[ch] = len(rep_xyz)
            atoms = chains[ch]
            rep_xyz += [atoms[s][1][a] for s, a in self.rep[ch]]
        self.rep_xyz = np.asarray(rep_xyz, dtype=np.float64).reshape(-1, 3)
        ri, rj, rd = _pairs(self.rep_xyz, R0)
        rep_chain = np.concatenate([np.full(len(self.rep[ch]), ci) for ci, ch in enumerate(self.chain_names)]) \
            if self.chain_names else np.zeros(0, dtype=np.int64)
        keep = ~((rep_chain[ri] == rep_chain[rj]) & (rd >= R0)) if len(ri) else np.zeros(0, dtype=bool)
        self.ri, self.rj, self.rd = ri[keep], rj[keep], rd[keep]


def _pairs(xyz: np.ndarray, r: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(xyz) < 2:
        z = np.zeros(0, dtype=np.int64)
        return z, z, np.zeros(0)
    p = cKDTree(xyz).query_pairs(r, output_type="ndarray")
    i, j = p[:, 0], p[:, 1]
    d = np.linalg.norm(xyz[i] - xyz[j], axis=1)
    return i, j, d


def _conserved(d_ref: np.ndarray, d_mdl: np.ndarray) -> np.ndarray:
    """Number of thresholds (0..4) each pair keeps; a NaN model distance keeps none."""
    diff = np.abs(d_ref - d_mdl)
    out = np.zeros(len(diff), dtype=np.int8)
    for t in THRESHOLDS:
        out += diff <= t
    return out


# ----------------------------------------------------------------------------------------------------------------- model
class Model:
    def __init__(self, path: Path):
        self.chains = read_polymer_atoms(path)
        self.seq_key = {mc: hash(tuple((s, r[0]) for s, r in sorted(res.items()))) for mc, res in self.chains.items()}

    def atom_xyz(self, ref: Reference, rc: str, mc: str, rmap: dict[int, int]) -> np.ndarray:
        """xyz of model chain mc at reference chain rc's atoms (NaN where the model has none)."""
        seqs, names = ref.chain_atoms[rc]
        residues = self.chains[mc]
        out = np.full((len(seqs), 3), np.nan)
        for k, (s, a) in enumerate(zip(seqs, names)):
            r = residues.get(rmap.get(s))
            if r is not None:
                p = r[1].get(a)
                if p is not None:
                    out[k] = p
        return out

    def rep_xyz(self, ref: Reference, rc: str, mc: str, rmap: dict[int, int]) -> np.ndarray:
        residues = self.chains[mc]
        out = np.full((len(ref.rep[rc]), 3), np.nan)
        for k, (s, a) in enumerate(ref.rep[rc]):
            r = residues.get(rmap.get(s))
            if r is not None:
                p = r[1].get(a)
                if p is not None:
                    out[k] = p
        return out


# ----------------------------------------------------------------------------------------------------------------- mapping
class Mapper:
    """Chooses the model chain for each reference chain: the mapping with the highest backbone lDDT."""

    def __init__(self, ref: Reference, model: Model):
        self.ref, self.model = ref, model
        self.rmap: dict[tuple[str, str], dict[int, int]] = {}
        self.cand: dict[str, list[str]] = {}
        for rc in ref.chain_names:
            self.cand[rc] = []
            for mc in model.chains:
                key = (rc, model.seq_key[mc])
                if key not in ref.resmap_cache:
                    ref.resmap_cache[key] = residue_map(ref.chain_res[rc], model.chains[mc])
                frac, rmap = ref.resmap_cache[key]
                self.rmap[(rc, mc)] = rmap
                if frac >= MIN_SEQ_MATCH:
                    self.cand[rc].append(mc)
        self._rep = {}

    def rep(self, rc: str, mc: str) -> np.ndarray:
        k = (rc, mc)
        if k not in self._rep:
            self._rep[k] = self.model.rep_xyz(self.ref, rc, mc, self.rmap[k])
        return self._rep[k]

    def bb_score(self, mapping: dict[str, str | None]) -> float:
        ref = self.ref
        if len(ref.ri) == 0:
            return 0.0
        x = np.full_like(ref.rep_xyz, np.nan)
        for rc, mc in mapping.items():
            if mc is not None and ref.rep[rc]:
                s = ref.rep_start[rc]
                x[s:s + len(ref.rep[rc])] = self.rep(rc, mc)
        dm = np.linalg.norm(x[ref.ri] - x[ref.rj], axis=1)
        return float(_conserved(ref.rd, dm).sum()) / (len(THRESHOLDS) * len(ref.ri))

    def groups(self) -> list[tuple[list[str], list[str]]]:
        """Connected groups of reference chains and the model chains that can stand for them."""
        seen, out = set(), []
        for rc in self.ref.chain_names:
            if rc in seen:
                continue
            rs, ms, todo = {rc}, set(), [rc]
            while todo:
                r = todo.pop()
                for m in self.cand[r]:
                    if m not in ms:
                        ms.add(m)
                        for r2 in self.ref.chain_names:
                            if m in self.cand[r2] and r2 not in rs:
                                rs.add(r2)
                                todo.append(r2)
            seen |= rs
            out.append((sorted(rs), sorted(ms)))
        return out

    def _group_options(self, rs: list[str], ms: list[str]) -> list[tuple[str | None, ...]]:
        """Every assignment of model chains to the group's reference chains (fewer model chains: some stay unmapped)."""
        k = min(len(rs), len(ms))
        opts = []
        for chosen in itertools.combinations(range(len(rs)), k):
            for perm in itertools.permutations(ms, k):
                o: list[str | None] = [None] * len(rs)
                for i, m in zip(chosen, perm):
                    o[i] = m
                if all(m is None or m in self.cand[r] for r, m in zip(rs, o)):
                    opts.append(tuple(o))
        return opts

    @staticmethod
    def _n_options(nr: int, nm: int) -> int:
        k = min(nr, nm)
        return math.comb(nr, k) * math.perm(nm, k)

    def best(self) -> tuple[dict[str, str | None], str, float]:
        groups = self.groups()
        fixed: dict[str, str | None] = {}
        open_groups = []
        for rs, ms in groups:
            if len(rs) == 1 and len(ms) <= 1:
                fixed[rs[0]] = ms[0] if ms else None
            else:
                open_groups.append((rs, ms))
        if not open_groups:
            return fixed, "unique", self.bb_score(fixed)
        total = 1
        for rs, ms in open_groups:
            total *= self._n_options(len(rs), len(ms))
            if total > MAX_ALL:
                break
        if total <= MAX_ALL:
            best, best_s = None, -1.0
            for combo in itertools.product(*[self._group_options(rs, ms) for rs, ms in open_groups]):
                m = dict(fixed)
                for (rs, _), perm in zip(open_groups, combo):
                    m.update(zip(rs, perm))
                s = self.bb_score(m)
                if best is None or s > best_s:
                    best, best_s = m, s
            return best, "all", best_s
        return self._search(fixed, open_groups)

    def _search(self, fixed, open_groups) -> tuple[dict[str, str | None], str, float]:
        starts = []
        # same chain names
        same = dict(fixed)
        for rs, ms in open_groups:
            for r in rs:
                same[r] = r if r in ms and r in self.cand[r] else None
        starts.append(same)
        # superpose each model chain on each reference chain of the biggest group, assign the rest by distance
        rs0, ms0 = max(open_groups, key=lambda g: len(g[0]) * max(len(self.ref.rep[r]) for r in g[0]))
        anchors = sorted(rs0, key=lambda r: -len(self.ref.rep[r]))[:10]
        for ra in anchors:
            for ma in self.cand[ra]:
                rot = self._superpose(ra, ma)
                if rot is None:
                    continue
                m = dict(fixed)
                for rs, ms in open_groups:
                    m.update(self._assign(rs, ms, rot))
                starts.append(m)
        scored = sorted(((self.bb_score(m), i, m) for i, m in enumerate(starts)), key=lambda t: (-t[0], t[1]))
        best, best_s = scored[0][2], scored[0][0]
        for s0, _, m in scored[:3]:
            m, s = self._swaps(m, s0, open_groups)
            if s > best_s:
                best, best_s = m, s
        return best, "search", best_s

    def _superpose(self, rc: str, mc: str):
        a = self.ref.rep_xyz[self.ref.rep_start[rc]:self.ref.rep_start[rc] + len(self.ref.rep[rc])]
        b = self.rep(rc, mc)
        ok = ~np.isnan(b[:, 0])
        if ok.sum() < 3:
            return None
        a, b = a[ok], b[ok]
        ca, cb = a.mean(0), b.mean(0)
        h = (b - cb).T @ (a - ca)
        u, _, vt = np.linalg.svd(h)
        dd = np.sign(np.linalg.det(vt.T @ u.T))
        rmat = vt.T @ np.diag([1, 1, dd]) @ u.T
        return rmat, ca - cb @ rmat.T

    def _assign(self, rs, ms, rot) -> dict[str, str | None]:
        rmat, t = rot
        cost = np.full((len(rs), len(ms)), 1e9)
        for i, r in enumerate(rs):
            a = self.ref.rep_xyz[self.ref.rep_start[r]:self.ref.rep_start[r] + len(self.ref.rep[r])]
            for j, m in enumerate(ms):
                if m not in self.cand[r]:
                    continue
                b = self.rep(r, m) @ rmat.T + t
                d = np.linalg.norm(a - b, axis=1)
                d = d[~np.isnan(d)]
                if len(d):
                    cost[i, j] = float(np.sqrt((d ** 2).mean()))
        rows, cols = linear_sum_assignment(cost)
        out = {r: None for r in rs}
        for i, j in zip(rows, cols):
            if cost[i, j] < 1e9:
                out[rs[i]] = ms[j]
        return out

    def _swaps(self, m, s, open_groups, passes: int = 3):
        for _ in range(passes):
            better = False
            for rs, ms in open_groups:
                for a, b in itertools.combinations(rs, 2):
                    if m[a] == m[b]:
                        continue
                    if (m[b] is not None and m[b] not in self.cand[a]) or (m[a] is not None and m[a] not in self.cand[b]):
                        continue
                    m2 = dict(m)
                    m2[a], m2[b] = m[b], m[a]
                    s2 = self.bb_score(m2)
                    if s2 > s:
                        m, s, better = m2, s2, True
                spare = [x for x in ms if x not in m.values()]
                for a in rs:
                    for x in spare:
                        if x in self.cand[a]:
                            m2 = dict(m)
                            m2[a] = x
                            s2 = self.bb_score(m2)
                            if s2 > s:
                                m, s, better = m2, s2, True
                                spare = [y for y in ms if y not in m.values()]
            if not better:
                break
        return m, s


# ----------------------------------------------------------------------------------------------------------------- scoring
def score_model(ref: Reference, model: Model) -> dict:
    mapper = Mapper(ref, model)
    mapping, mode, bb = mapper.best()
    x = np.full((ref.n, 3), np.nan)
    for rc, mc in mapping.items():
        if mc is not None:
            s = ref.chain_start[rc]
            x[s:s + len(ref.chain_atoms[rc][0])] = model.atom_xyz(ref, rc, mc, mapper.rmap[(rc, mc)])
    present = ~np.isnan(x[:, 0])
    # a modified reference residue: atoms the model's residue does not have are not scored (OpenStructure maps such a
    # residue to its standard parent and keeps the atoms the two share)
    skip = ref.optional & ~present if ref.optional.any() else None

    # symmetric names: swap a residue's pairs when that scores better against the non-symmetric atoms (OST rule: only
    # pairs with both atoms in the model, ties keep the names)
    swaps = 0
    if ref.n_groups and len(ref.sym_s):
        valid = present & (ref.partner >= 0)
        valid &= valid[np.maximum(ref.partner, 0)]
        use = valid[ref.sym_s]
        s_, x_, d_ = ref.sym_s[use], ref.sym_x[use], ref.sym_d[use]
        c0 = _conserved(d_, np.linalg.norm(x[s_] - x[x_], axis=1))
        c1 = _conserved(d_, np.linalg.norm(x[ref.partner[s_]] - x[x_], axis=1))
        g = ref.group[s_]
        diff = np.bincount(g, weights=c1.astype(np.float64) - c0, minlength=ref.n_groups)
        flip = np.flatnonzero(diff > 0)
        if len(flip):
            atoms = np.flatnonzero(valid & np.isin(ref.group, flip))
            a = atoms[atoms < ref.partner[atoms]]
            b = ref.partner[a]
            x[a], x[b] = x[b].copy(), x[a].copy()
            swaps = len(flip)

    cons, n_pairs = 0, 0
    for k in range(0, ref.n_pairs, PAIR_BLOCK):
        i, j = ref.i[k:k + PAIR_BLOCK], ref.j[k:k + PAIR_BLOCK]
        c = _conserved(ref.d[k:k + PAIR_BLOCK], np.linalg.norm(x[i] - x[j], axis=1))
        if skip is not None:
            keep = ~(skip[i] | skip[j])
            c = c[keep]
        cons += int(c.sum(dtype=np.int64))
        n_pairs += len(c)
    lddt = cons / (len(THRESHOLDS) * n_pairs) if n_pairs else float("nan")
    mism = 0
    for rc, mc in mapping.items():
        if mc is not None:
            mres, rmap = model.chains[mc], mapper.rmap[(rc, mc)]
            mism += sum(1 for s, n in ref.chain_res[rc].items() if rmap.get(s) in mres and mres[rmap[s]][0] != n)
    return {
        "lddt": round(lddt, 5), "bb_lddt": round(bb, 5), "pairs": n_pairs, "ref_atoms": ref.n,
        "missing_atoms": int((~present).sum() - (0 if skip is None else skip.sum())),
        "unmapped_chains": sum(1 for v in mapping.values() if v is None),
        "sym_swaps": swaps, "mapping": ";".join(f"{r}:{m}" for r, m in sorted(mapping.items()) if m is not None and r != m) or "same",
        "map_mode": mode, "resname_mismatch": mism,
    }


def process_target(task: tuple[str, str, list[tuple[str, str, str]]]) -> list[dict]:
    pdb_id, gt, preds = task
    rows = []
    try:
        ref = Reference(Path(gt) / f"{pdb_id}.cif")
    except Exception as e:  # noqa: BLE001
        err = f"reference: {type(e).__name__}: {e}"
        return [{"pdb_id": pdb_id, "seed": s, "sample": k, "error": err} for s, k, _ in preds]
    for seed, sample, path in preds:
        t0 = time.time()
        row = {"pdb_id": pdb_id, "seed": seed, "sample": sample}
        try:
            row.update(score_model(ref, Model(Path(path))))
        except Exception as e:  # noqa: BLE001
            row["error"] = f"{type(e).__name__}: {e} | " + traceback.format_exc(limit=2).replace("\n", " ")[-300:]
        row["seconds"] = round(time.time() - t0, 3)
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred-ref", type=Path, required=True, help="prediction_reference.csv (pdb_id, seed, sample, prediction_path)")
    ap.add_argument("--gt", type=Path, required=True, help="directory with <pdb_id>.cif reference structures")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--targets", default="", help="comma-separated pdb_ids (default: all)")
    ap.add_argument("--same-targets-as", type=Path, help="another prediction_reference.csv: score only targets in both")
    ap.add_argument("--max-preds", type=int, default=0, help="per target, only the first N predictions (tests)")
    ap.add_argument("--redo", default="", help="comma-separated pdb_ids to score again even if complete in --out")
    a = ap.parse_args()

    preds: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    with a.pred_ref.open() as f:
        for r in csv.DictReader(f):
            preds[r["pdb_id"]].append((r["seed"], r["sample"], r["prediction_path"]))
    want = set(preds)
    if a.targets:
        want &= set(a.targets.split(","))
    if a.same_targets_as:
        with a.same_targets_as.open() as f:
            want &= {r["pdb_id"] for r in csv.DictReader(f)}
    for t in preds:
        preds[t].sort(key=lambda p: (int(p[0]), int(p[1])))
        if a.max_preds:
            preds[t] = preds[t][:a.max_preds]

    # resume: keep complete targets
    done: dict[str, list[dict]] = defaultdict(list)
    if a.out.exists():
        with a.out.open() as f:
            for r in csv.DictReader(f):
                done[r["pdb_id"]].append(r)
    redo = set(a.redo.split(",")) if a.redo else set()
    keep = {t: rows for t, rows in done.items() if t in want and len(rows) == len(preds[t]) and t not in redo}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=OUT_COLS)
        w.writeheader()
        for rows in keep.values():
            w.writerows(rows)
    tmp.replace(a.out)

    todo = sorted(want - set(keep), key=lambda t: -(a.gt / f"{t}.cif").stat().st_size if (a.gt / f"{t}.cif").exists() else 0)
    n_pred = sum(len(preds[t]) for t in todo)
    print(f"{a.pred_ref}: {len(want)} targets, {len(keep)} already done, {len(todo)} to score ({n_pred} predictions), "
          f"{a.workers} workers -> {a.out}", flush=True)
    t0, n_done, n_err = time.time(), 0, 0
    tasks = [(t, str(a.gt), preds[t]) for t in todo]
    with a.out.open("a", newline="") as f, Pool(a.workers, maxtasksperchild=50) as pool:
        w = csv.DictWriter(f, fieldnames=OUT_COLS)
        for k, rows in enumerate(pool.imap_unordered(process_target, tasks, chunksize=1), 1):
            w.writerows(rows)
            f.flush()
            n_done += len(rows)
            n_err += sum(1 for r in rows if r.get("error"))
            if k % 50 == 0 or k == len(tasks):
                el = time.time() - t0
                print(f"  {k}/{len(tasks)} targets, {n_done}/{n_pred} predictions, {n_err} errors, {el / 60:.1f} min", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min, {n_err} errors", flush=True)


if __name__ == "__main__":
    sys.exit(main())

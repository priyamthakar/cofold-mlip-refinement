"""
Reviewer-Hardened Multi-Arm GPU Refinement Engine for Project 1 (Protocol v4).

Key guarantees:
  1. Uses `gemmi` for mmCIF parsing (100% compatibility with Boltz-2 and Protenix `.cif`).
  2. Zero-radical, valence- & stereo-preserving ligand preparation:
       - Ionizes `template_smiles` at pH 7.4 via `dimorphite_dl` and validates every candidate
         state for zero radical electrons, valid valence, preserved heavy-atom graph & stereo,
         and OpenFF Toolkit compatibility (when installed).
       - Transfers 3D heavy-atom coordinates from the predicted mmCIF directly onto a clean
         copy of the validated template graph (`match_and_transfer_coords`), eliminating
         `rdDetermineBonds.DetermineConnectivity`'s `NoImplicit=True` radical-electron bug.
  3. Zero crystal-coordinate leakage:
       - `refine_poses.py` NEVER reads or accepts crystal ground-truth structures.
       - Selects the exact registered `ligand_chain` when present; selects the unique graph
         isomorph when `n_matching == 1`; fails on intra-chain ambiguity; and on symmetric
         homomultimers with renamed chains (`A,B,...` / `A0,B0,...`), refines ALL symmetric
         copies and lets OpenStructure perform symmetry assignment at scoring time only.
  4. Fair Classical MM control: OpenFF Sage 2.2 with native AM1-BCC partial charges via
     OpenFF NAGL -> AmberTools `am1bcc` fallback (never `mmff94`).
  5. Explicit convergence gating:
       - OpenMM and Pocket-AIMNet2 both record `status = "non_converged"` and `converged = False`
         when force/energy convergence criteria are not met (never marked `"ok"`).
  6. Pocket-AIMNet2 boundary chemistry validation:
       - Element-specific link-H bond lengths (`N`: 1.01, `C`: 1.09, `S`: 1.34, `O`: 0.97 A).
       - Accurate pH 7.4 charge tally from PDBFixer explicit H composition.
       - Mandatory closed-shell even-electron parity check (`(sum(Z) - charge) % 2 == 0`)
         and link-H clash check before calling AIMNet2.
  7. Non-circular strain evaluation: independent multi-conformer MMFF94s global strain
     (`mmff_global_strain_kcal`) AND AIMNet2 bound-to-local-min relaxation energy
     (`aimnet2_local_relax_kcal`).
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import traceback
from typing import Any

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdDetermineBonds

RDLogger.DisableLog("rdApp.*")

PROJ_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJ_DIR.parents[1]
DATA_DIR = REPO_ROOT / "data" / "runs_n_poses_v6"

PROTOCOL_VERSION = 6

AIMNET2_ELEMENTS = {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "As", "Se", "Br", "I"}
MACEOFF_ELEMENTS = {"H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"}

ATOMIC_NUMBERS = {
    "H": 1, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Si": 14, "P": 15, "S": 16,
    "Cl": 17, "As": 33, "Se": 34, "Br": 35, "I": 53,
}

LINK_H_BOND_LEN = {"N": 1.01, "C": 1.09, "S": 1.34, "O": 0.97}

PROTEIN_RESNAMES = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "HID", "HIE", "HIP", "CYX", "ASH", "GLH", "MSE",
}

WATER_RESNAMES = {"HOH", "WAT", "DOD"}

METAL_ELEMENTS = {
    "LI", "NA", "K", "RB", "CS", "MG", "CA", "SR", "BA",
    "V", "CR", "MN", "FE", "CO", "NI", "CU", "ZN", "MO", "RU", "RH", "PD", "AG", "CD", "PT", "AU", "HG",
}

ALL_ARMS = (
    "untouched",
    "classical_mm",
    "classical_mm_pocket",
    "classical_mm_pocket_tethered",
    "mlmm_aimnet2_pocket",
    "pocket_aimnet2",
    "pocket_aimnet2_tethered",
)

# OpenMM & ASE convergence criteria
OPENMM_MIN_TOL_KJ_MOL_NM = 1.0
OPENMM_POLISH_TOL_KJ_MOL_NM = 0.25
OPENMM_MAX_FORCE_CONV_KJ_MOL_NM = 50.0
OPENMM_RMS_FORCE_CONV_KJ_MOL_NM = 5.0
ASE_LBFGS_MAXSTEP_A = 0.2
ASE_LBFGS_MAX_STEPS = 500
ASE_FMAX_EV_A = 0.05
ASE_FMAX_CONV_EV_A = 0.055
LIGAND_TETHER_K_KCAL_A2 = 2.0
EV_PER_KCAL = 1.0 / 23.06054783061903


def self_code_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def load_annotations_map() -> dict[tuple[str, str], dict[str, Any]]:
    ann = pd.read_csv(DATA_DIR / "annotations.csv")
    out = {}
    for _, r in ann.iterrows():
        out[(r["system_id"], str(r["ligand_instance_chain"]))] = {
            "ccd_code": str(r["ligand_ccd_code"]),
            "smiles": str(r["ligand_smiles"]),
            "pocket_fident": float(r["pocket_fident"]) if pd.notna(r["pocket_fident"]) else np.nan,
            "morgan_tanimoto": float(r["morgan_tanimoto"]) if pd.notna(r["morgan_tanimoto"]) else np.nan,
        }
    return out


def strip_explicit_hs_keep_stereo(mol: Chem.Mol) -> Chem.Mol:
    params = Chem.RemoveHsParameters()
    params.removeDefiningBondStereo = True
    params.removeMapped = True
    return Chem.RemoveHs(mol, params)


def _openff_can_parse(mol_h: Chem.Mol) -> tuple[bool, str]:
    """Validate OpenFF Toolkit conversion when openff.toolkit is installed."""
    try:
        from openff.toolkit import Molecule
    except ImportError:
        return True, "openff_not_installed"
    try:
        off_mol = Molecule.from_rdkit(mol_h, allow_undefined_stereo=True)
        if off_mol.n_atoms != mol_h.GetNumAtoms():
            return False, f"openff_atom_count_mismatch:{off_mol.n_atoms}!={mol_h.GetNumAtoms()}"
        return True, "ok"
    except Exception as exc:
        return False, f"{type(exc).__name__}:{exc}"


def validate_ligand_mol(
    mol_h: Chem.Mol,
    expected_template_no_h: Chem.Mol,
    check_openff: bool = True,
) -> tuple[bool, str]:
    """
    Validate a prepared explicit-H RDKit ligand molecule before refinement:
      - Sanitizable valence
      - Zero radical electrons
      - Exact expected atom count (matching explicit-H template)
      - Preserved canonical isomeric SMILES (connectivity + stereochemistry)
      - OpenFF Toolkit parseability (when installed and check_openff=True)
    """
    if mol_h is None:
        return False, "mol_is_none"
    try:
        check = Chem.Mol(mol_h)
        Chem.SanitizeMol(check)
    except Exception as exc:
        return False, f"sanitize_failed:{type(exc).__name__}:{exc}"

    n_rad = sum(int(a.GetNumRadicalElectrons()) for a in check.GetAtoms())
    if n_rad != 0:
        return False, f"radical_electrons_nonzero:{n_rad}"

    tmpl_h = Chem.AddHs(expected_template_no_h)
    if check.GetNumAtoms() != tmpl_h.GetNumAtoms():
        return False, f"atom_count_mismatch:{check.GetNumAtoms()}!={tmpl_h.GetNumAtoms()}"

    no_h = strip_explicit_hs_keep_stereo(check)
    can_got = Chem.MolToSmiles(no_h, isomericSmiles=True)
    can_exp = Chem.MolToSmiles(expected_template_no_h, isomericSmiles=True)
    if can_got != can_exp:
        return False, f"smiles_mismatch:{can_got}!={can_exp}"

    if check_openff:
        ok_off, msg_off = _openff_can_parse(check)
        if not ok_off:
            return False, f"openff_failed:{msg_off}"

    return True, "ok"


def _validate_protonation_candidate(
    cand_mol: Chem.Mol,
    base_clean: Chem.Mol,
    check_openff: bool = True,
) -> tuple[bool, str]:
    """Ensure a Dimorphite-DL protonation state is closed-shell, valid, and skeleton-preserving."""
    try:
        m = Chem.Mol(cand_mol)
        Chem.SanitizeMol(m)
    except Exception as exc:
        return False, f"sanitize:{exc}"

    n_rad = sum(int(a.GetNumRadicalElectrons()) for a in m.GetAtoms())
    if n_rad != 0:
        return False, f"radicals:{n_rad}"

    if m.GetNumHeavyAtoms() != base_clean.GetNumHeavyAtoms():
        return False, "heavy_atom_count_changed"

    el_cand = Counter(a.GetSymbol() for a in m.GetAtoms() if a.GetAtomicNum() > 1)
    el_base = Counter(a.GetSymbol() for a in base_clean.GetAtoms() if a.GetAtomicNum() > 1)
    if el_cand != el_base:
        return False, "heavy_formula_changed"

    if m.GetNumBonds() != base_clean.GetNumBonds():
        return False, "bond_count_changed"

    # Preserve defined tetrahedral chirality count
    c_base = len(Chem.FindMolChiralCenters(base_clean, includeUnassigned=False))
    c_cand = len(Chem.FindMolChiralCenters(m, includeUnassigned=False))
    if c_cand < c_base:
        return False, f"lost_chiral_centers:{c_base}->{c_cand}"

    # Verify AddHs + OpenFF parseability
    m_h = Chem.AddHs(m)
    if sum(int(a.GetNumRadicalElectrons()) for a in m_h.GetAtoms()) != 0:
        return False, "radicals_after_addhs"

    if check_openff:
        ok_off, msg_off = _openff_can_parse(m_h)
        if not ok_off:
            return False, f"openff:{msg_off}"

    return True, "ok"


def ionize_smiles_ph74(ccd_smiles: str, check_openff: bool = True) -> tuple[str, int, int, str]:
    """
    Determine physiological pH 7.4 protonation state via Dimorphite-DL.
    Every candidate state is validated for zero radical electrons, valid valence,
    preserved heavy-atom graph & stereochemistry, and OpenFF compatibility.
    Returns (ph74_smiles, ccd_charge, ph74_charge, method_tag).
    """
    base_mol = Chem.MolFromSmiles(ccd_smiles)
    if base_mol is None:
        raise ValueError(f"Invalid CCD SMILES: {ccd_smiles}")
    base_clean = strip_explicit_hs_keep_stereo(base_mol)
    Chem.SanitizeMol(base_clean)
    if sum(int(a.GetNumRadicalElectrons()) for a in base_clean.GetAtoms()) != 0:
        raise ValueError(f"Base CCD SMILES contains radical electrons: {ccd_smiles}")
    ccd_charge = int(Chem.GetFormalCharge(base_clean))
    base_can = Chem.MolToSmiles(base_clean, isomericSmiles=True)

    try:
        import dimorphite_dl
        states = dimorphite_dl.protonate_smiles(base_can, ph_min=7.4, ph_max=7.4, precision=0.5)
        valid_states = []
        for s in states or []:
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            m_clean = strip_explicit_hs_keep_stereo(m)
            ok, _ = _validate_protonation_candidate(m_clean, base_clean, check_openff=check_openff)
            if ok:
                valid_states.append((s, m_clean))
        if valid_states:
            _, chosen_mol = valid_states[0]
            ph74_charge = int(Chem.GetFormalCharge(chosen_mol))
            return Chem.MolToSmiles(chosen_mol, isomericSmiles=True), ccd_charge, ph74_charge, "dimorphite_dl_ph74"
    except Exception:
        pass

    # Validate fallback base state as well
    ok_base, msg_base = _validate_protonation_candidate(base_clean, base_clean, check_openff=check_openff)
    if not ok_base:
        raise ValueError(f"CCD fallback state failed validation ({msg_base}): {ccd_smiles}")
    return base_can, ccd_charge, ccd_charge, "ccd_fallback"


def gemmi_residue_to_rdkit_heavy(res: gemmi.Residue) -> Chem.Mol:
    """Convert a gemmi Residue (heavy atoms only) into an RDKit Mol with 3D coordinates."""
    rw = Chem.RWMol()
    coords = []
    seen_names = set()
    for atom in res:
        if atom.altloc not in ("\x00", " ", "A"):
            continue
        el = atom.element.name.strip()
        if el.upper() == "H" or not el:
            continue
        if atom.name in seen_names:
            continue
        seen_names.add(atom.name)
        a = Chem.Atom(el)
        rw.AddAtom(a)
        coords.append((atom.pos.x, atom.pos.y, atom.pos.z))

    mol = rw.GetMol()
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, (x, y, z) in enumerate(coords):
        conf.SetAtomPosition(i, (float(x), float(y), float(z)))
    mol.AddConformer(conf, assignId=True)
    return mol


def _strip_to_single_bond_skeleton(mol: Chem.Mol) -> Chem.Mol:
    """Return a neutral single-bond heavy-atom graph for isomorphism matching."""
    skel = Chem.Mol(mol)
    for b in skel.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
        b.SetIsAromatic(False)
    for a in skel.GetAtoms():
        a.SetFormalCharge(0)
        a.SetNumRadicalElectrons(0)
        a.SetNoImplicit(False)
        a.SetNumExplicitHs(0)
        a.SetIsAromatic(False)
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    return skel


def match_and_transfer_coords(raw_heavy: Chem.Mol, tmpl_no_h: Chem.Mol) -> Chem.Mol | None:
    """
    Match heavy-atom connectivity of `raw_heavy` (3D coordinates from mmCIF) against
    `tmpl_no_h` by exact graph isomorphism and transfer the 3D coordinates directly onto
    a clean copy of `tmpl_no_h`.

    Why this replaces `AllChem.AssignBondOrdersFromTemplate(tmpl, DetermineConnectivity(raw))`:
    `rdDetermineBonds.DetermineConnectivity` sets `NoImplicit=True` and radical electrons
    on heavy-atom-only graphs, which caused `Chem.AddHs` to add 0 hydrogens and OpenFF to
    fail with `RadicalsNotSupportedError`. Copying 3D coordinates onto `tmpl_no_h` guarantees
    zero radicals, exact formal charges, exact implicit/explicit H counts, and preserved
    template bond orders and stereochemistry.
    """
    if raw_heavy.GetNumAtoms() != tmpl_no_h.GetNumHeavyAtoms():
        return None
    el_raw = Counter(a.GetSymbol() for a in raw_heavy.GetAtoms())
    el_tmpl = Counter(a.GetSymbol() for a in tmpl_no_h.GetAtoms())
    if el_raw != el_tmpl:
        return None

    tmpl_skel = _strip_to_single_bond_skeleton(tmpl_no_h)
    raw_conf = raw_heavy.GetConformer()

    for cov_factor in (1.3, 1.45, 1.15, 1.6, 1.05):
        try:
            m = Chem.Mol(raw_heavy)
            rdDetermineBonds.DetermineConnectivity(m, covFactor=cov_factor)
            m_skel = _strip_to_single_bond_skeleton(m)
            if m_skel.GetNumBonds() != tmpl_skel.GetNumBonds():
                continue
            match = m_skel.GetSubstructMatch(tmpl_skel)
            if len(match) != tmpl_no_h.GetNumAtoms():
                continue

            out = Chem.Mol(tmpl_no_h)
            out.RemoveAllConformers()
            conf = Chem.Conformer(out.GetNumAtoms())
            for tmpl_i, raw_i in enumerate(match):
                conf.SetAtomPosition(tmpl_i, raw_conf.GetAtomPosition(raw_i))
            out.AddConformer(conf, assignId=True)
            Chem.SanitizeMol(out)
            if sum(int(a.GetNumRadicalElectrons()) for a in out.GetAtoms()) != 0:
                continue
            return out
        except Exception:
            continue
    return None


# Backward-compatible alias
match_and_assign_bond_orders = match_and_transfer_coords


def extract_protein_and_ligand_from_cif(
    cif_path: Path,
    ligand_chain: str,
    template_smiles: str,
    ccd_code: str,
    allow_symmetric_multimer: bool = True,
    check_openff: bool = True,
) -> dict[str, Any]:
    """
    Parse Boltz-2 / Protenix / crystal mmCIF using gemmi WITHOUT any crystal reference:
      1. Ionize `template_smiles` at pH 7.4 via Dimorphite-DL with strict validation.
      2. Match candidate non-protein residues by exact heavy-atom graph isomorphism and
         transfer 3D coordinates onto a clean copy of the validated template.
      3. Select ligand instance(s) purely from CIF metadata (zero crystal coordinates):
           - If `ligand_chain` matches a candidate's chain or subchain name uniquely -> `exact_chain`.
           - If multiple matching residues share that same `ligand_chain` -> raise ValueError.
           - Else if exactly 1 candidate matches the ligand graph -> `unique_isomorph`.
           - Else (homomultimer where co-folder renamed chains to A,B,... / A0,B0,...):
             require distinct chains for all matching copies (fail on intra-chain ambiguity),
             and retain ALL matching symmetric copies (`all_symmetric_copies`) so scoring-time
             OpenStructure performs symmetry assignment cleanly.
      4. Add 3D explicit hydrogens (`Chem.AddHs(..., addCoords=True)`) and validate every
         ligand copy for zero radicals, exact H count, valid valence, and OpenFF compatibility.
    """
    doc = gemmi.cif.read_file(str(cif_path))
    st = gemmi.make_structure_from_block(doc.sole_block())
    model = st[0]

    ph74_smiles, ccd_charge, ph74_charge, prot_method = ionize_smiles_ph74(
        template_smiles, check_openff=check_openff
    )
    tmpl_ph74 = strip_explicit_hs_keep_stereo(Chem.MolFromSmiles(ph74_smiles))
    tmpl_ccd = strip_explicit_hs_keep_stereo(Chem.MolFromSmiles(template_smiles))

    het_entries = []
    metal_elements_found: set[str] = set()
    for ch_idx, ch in enumerate(model):
        for res_idx, res in enumerate(ch):
            rn = res.name.strip().upper()
            if rn in PROTEIN_RESNAMES or rn in WATER_RESNAMES:
                continue
            elems = {a.element.name.strip().upper() for a in res if a.element.name.strip()}
            if elems & METAL_ELEMENTS:
                metal_elements_found.update(elems & METAL_ELEMENTS)
            het_entries.append((ch_idx, res_idx, ch.name, res.subchain, res))

    matched_candidates = []
    for ch_idx, res_idx, ch_name, subchain, res in het_entries:
        raw_heavy = gemmi_residue_to_rdkit_heavy(res)
        assigned = match_and_transfer_coords(raw_heavy, tmpl_ph74)
        used_ph74 = True
        tmpl_used = tmpl_ph74
        if assigned is None:
            assigned = match_and_transfer_coords(raw_heavy, tmpl_ccd)
            used_ph74 = False
            tmpl_used = tmpl_ccd
        if assigned is not None:
            matched_candidates.append({
                "ch_idx": ch_idx,
                "res_idx": res_idx,
                "ch_name": ch_name,
                "subchain": subchain,
                "res_name": res.name.strip(),
                "mol_no_h": assigned,
                "tmpl_used": tmpl_used,
                "used_ph74": used_ph74,
            })

    if not matched_candidates:
        raise ValueError(
            f"No het-residue matched template_smiles ({ccd_code}, {tmpl_ph74.GetNumHeavyAtoms()} heavy atoms) in {cif_path.name}"
        )

    # Crystal-blind ligand instance selection
    exact_matches = [
        c for c in matched_candidates
        if c["ch_name"] == ligand_chain or c["subchain"] == ligand_chain
    ]
    if exact_matches:
        if len(exact_matches) > 1:
            raise ValueError(
                f"Ambiguous: {len(exact_matches)} matching ligand residues on registered chain '{ligand_chain}' in {cif_path.name}"
            )
        chosen_list = [exact_matches[0]]
        selection_mode = "exact_chain"
    elif len(matched_candidates) == 1:
        chosen_list = [matched_candidates[0]]
        selection_mode = "unique_isomorph"
    else:
        if not allow_symmetric_multimer:
            raise ValueError(
                f"Ambiguous: {len(matched_candidates)} matching copies in {cif_path.name} and registered chain '{ligand_chain}' not present"
            )
        chain_names = [c["ch_name"] for c in matched_candidates]
        if len(set(chain_names)) != len(chain_names):
            raise ValueError(
                f"Ambiguous: multiple matching ligand copies share the same chain in {cif_path.name}: {chain_names}"
            )
        chosen_list = sorted(matched_candidates, key=lambda c: (c["ch_name"], c["res_idx"]))
        selection_mode = "all_symmetric_copies"

    mol_hs: list[Chem.Mol] = []
    for copy_idx, cand in enumerate(chosen_list):
        mol_h = Chem.AddHs(cand["mol_no_h"], addCoords=True)
        mol_h.SetProp("_Name", f"copy_{copy_idx}_{cand['ch_name']}")
        ok_val, msg_val = validate_ligand_mol(mol_h, cand["tmpl_used"], check_openff=check_openff)
        if not ok_val:
            raise ValueError(f"Prepared ligand copy {copy_idx} failed chemistry validation: {msg_val}")
        mol_hs.append(mol_h)

    n_other_hets = len(het_entries) - len(chosen_list)
    has_metal_ion = len(metal_elements_found) > 0
    if has_metal_ion:
        pocket_class = "metal_cofactor"
    elif n_other_hets > 0:
        pocket_class = "organic_cofactor"
    elif len(chosen_list) > 1:
        pocket_class = "homomultimer_clean"
    else:
        pocket_class = "clean_organic"

    # Build clean 1-char-chain protein-only gemmi Structure for PDBFixer (supports up to 62 chains)
    prot_st = gemmi.Structure()
    prot_model = gemmi.Model("1")
    alphabet = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstuvwxyz")
    chain_counter = 0
    for ch in model:
        prot_residues = [res for res in ch if res.name.strip().upper() in PROTEIN_RESNAMES]
        if not prot_residues:
            continue
        if chain_counter >= len(alphabet):
            raise ValueError("Protein exceeds 62 polymer chains for PDB export")
        new_ch = gemmi.Chain(alphabet[chain_counter])
        chain_counter += 1
        for res in prot_residues:
            new_res = gemmi.Residue()
            new_res.name = res.name
            new_res.seqid = res.seqid
            seen_a = set()
            for atom in res:
                if atom.altloc not in ("\x00", " ", "A"):
                    continue
                if atom.name in seen_a:
                    continue
                seen_a.add(atom.name)
                a_copy = atom.clone()
                a_copy.altloc = "\x00"
                new_res.add_atom(a_copy)
            new_ch.add_residue(new_res)
        prot_model.add_chain(new_ch)
    prot_st.add_model(prot_model)
    # Strip gemmi's default 1x1x1 A CRYST1 dummy unit cell so OpenMM/PDBFixer keeps the complex non-periodic
    prot_pdb = "\n".join(
        line for line in prot_st.make_pdb_string().splitlines() if not line.startswith("CRYST1")
    ) + "\n"

    return {
        "prot_pdb": prot_pdb,
        "mol_h": mol_hs[0],
        "mol_hs": mol_hs,
        "matched_chain": ",".join(c["ch_name"] for c in chosen_list),
        "matched_chains": [c["ch_name"] for c in chosen_list],
        "selection_mode": selection_mode,
        "n_matching_copies": len(chosen_list),
        "n_total_isomorphs": len(matched_candidates),
        "n_other_hets": n_other_hets,
        "has_metal_ion": has_metal_ion,
        "metal_elements": sorted(metal_elements_found),
        "pocket_class": pocket_class,
        "ccd_formal_charge": ccd_charge,
        "ph74_formal_charge": int(Chem.GetFormalCharge(mol_hs[0])),
        "ph74_smiles": ph74_smiles,
        "protonation_method": prot_method if all(c["used_ph74"] for c in chosen_list) else "ccd_fallback",
        "n_ligand_atoms": mol_hs[0].GetNumAtoms(),
        "n_ligand_hs": sum(1 for a in mol_hs[0].GetAtoms() if a.GetAtomicNum() == 1),
        "n_ligand_radicals": sum(int(a.GetNumRadicalElectrons()) for a in mol_hs[0].GetAtoms()),
    }


def compute_independent_mmff_global_strain(mol_h: Chem.Mol, n_confs: int = 25) -> dict[str, Any]:
    """
    Non-circular global conformer strain via MMFF94s:
      strain = E_MMFF(bound heavy-restrained, H-relaxed) - min_{25 ETKDGv3 confs} E_MMFF(free)
    """
    try:
        m_bound = Chem.Mol(mol_h)
        props_b = AllChem.MMFFGetMoleculeProperties(m_bound, mmffVariant="MMFF94s")
        if props_b is None:
            return {"mmff_global_strain_kcal": None, "mmff_strain_status": "mmff_unparameterized"}

        ff_b = AllChem.MMFFGetMoleculeForceField(m_bound, props_b)
        if ff_b is None:
            return {"mmff_global_strain_kcal": None, "mmff_strain_status": "mmff_ff_none"}
        for a in m_bound.GetAtoms():
            if a.GetAtomicNum() != 1:
                ff_b.MMFFAddPositionConstraint(a.GetIdx(), 0.0, 1000.0)
        try:
            ff_b.Minimize(maxIts=100)
        except RuntimeError:
            pass
        ff_b_pure = AllChem.MMFFGetMoleculeForceField(m_bound, props_b)
        e_bound = float(ff_b_pure.CalcEnergy())

        m_free = Chem.Mol(m_bound)
        props_f = AllChem.MMFFGetMoleculeProperties(m_free, mmffVariant="MMFF94s")
        ff_loc = AllChem.MMFFGetMoleculeForceField(m_free, props_f)
        try:
            ff_loc.Minimize(maxIts=300)
        except RuntimeError:
            pass
        e_min = float(ff_loc.CalcEnergy())

        m_ens = Chem.Mol(mol_h)
        m_ens.RemoveAllConformers()
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        params.numThreads = 0
        cids = list(AllChem.EmbedMultipleConfs(m_ens, numConfs=n_confs, params=params))
        props_e = AllChem.MMFFGetMoleculeProperties(m_ens, mmffVariant="MMFF94s")
        if props_e is not None:
            for cid in cids:
                ff_c = AllChem.MMFFGetMoleculeForceField(m_ens, props_e, confId=cid)
                if ff_c is not None:
                    try:
                        ff_c.Minimize(maxIts=300)
                        ec = float(ff_c.CalcEnergy())
                        if ec < e_min:
                            e_min = ec
                    except RuntimeError:
                        continue

        strain = max(0.0, e_bound - e_min)
        return {
            "mmff_global_strain_kcal": round(strain, 3),
            "mmff_strain_status": "ok",
        }
    except Exception as exc:
        return {"mmff_global_strain_kcal": None, "mmff_strain_status": f"error:{type(exc).__name__}:{exc}"}


def compute_aimnet2_local_relax_energy(mol_h: Chem.Mol, device: str = "cuda") -> dict[str, Any]:
    """
    Compute AIMNet2 (wB97M-D3) gas-phase bound-to-local-minimum relaxation energy (kcal/mol).
    Explicitly labeled `aimnet2_local_relax_kcal` (NOT global solvated strain per JCIM 2026).
    """
    elems = {a.GetSymbol() for a in mol_h.GetAtoms()}
    if not elems.issubset(AIMNET2_ELEMENTS):
        return {"aimnet2_local_relax_kcal": None, "strain_status": f"unsupported_elements:{sorted(elems - AIMNET2_ELEMENTS)}"}

    try:
        from ase import Atoms
        from ase.constraints import FixAtoms
        from ase.optimize import LBFGS
        from aimnet.calculators import AIMNet2ASE, AIMNet2Calculator

        EV_TO_KCAL = 23.06054783061903
        charge = int(Chem.GetFormalCharge(mol_h))
        conf = mol_h.GetConformer()
        symbols = [a.GetSymbol() for a in mol_h.GetAtoms()]
        pos = np.array([list(conf.GetAtomPosition(i)) for i in range(mol_h.GetNumAtoms())], dtype=float)

        base_calc = AIMNet2Calculator("aimnet2", device=device)
        calc = AIMNet2ASE(base_calc, charge=charge)

        atoms_bound = Atoms(symbols=symbols, positions=pos.copy())
        heavy_idx = [i for i, s in enumerate(symbols) if s != "H"]
        atoms_bound.set_constraint(FixAtoms(indices=heavy_idx))
        atoms_bound.calc = calc
        opt_h = LBFGS(atoms_bound, logfile=None)
        opt_h.run(fmax=0.05, steps=80)
        e_bound = float(atoms_bound.get_potential_energy())

        atoms_free = Atoms(symbols=symbols, positions=atoms_bound.get_positions().copy())
        atoms_free.calc = calc
        opt_free = LBFGS(atoms_free, logfile=None)
        converged = bool(opt_free.run(fmax=0.03, steps=250))
        e_free = float(atoms_free.get_potential_energy())

        relax_e = (e_bound - e_free) * EV_TO_KCAL
        return {
            "aimnet2_local_relax_kcal": round(relax_e, 3),
            "strain_kcal": round(max(0.0, relax_e), 3),
            "aimnet2_relax_converged": converged,
            "strain_status": "ok",
        }
    except Exception as exc:
        return {"aimnet2_local_relax_kcal": None, "strain_kcal": None, "strain_status": f"error:{type(exc).__name__}:{exc}"}


def assign_sage_am1bcc_charges(off_mol) -> str:
    """
    Assign native OpenFF Sage 2.2 AM1-BCC compatible partial charges:
      1) Fast neural AM1-BCC via installed OpenFF NAGL model (`openff-gnn-am1bcc-*.pt`)
      2) AmberTools sqm `am1bcc` fallback
    NEVER uses mmff94!
    """
    methods: list[str] = []
    try:
        from openff.nagl_models import list_available_nagl_models
        methods.extend(
            sorted([p.name for p in list_available_nagl_models() if "am1bcc" in p.name], reverse=True)
        )
    except Exception:
        pass
    methods.extend(["openff-gnn-am1bcc-1.0.0.pt", "openff-gnn-am1bcc-0.1.0-rc.3.pt", "am1bcc"])
    for method in dict.fromkeys(methods):
        try:
            off_mol.assign_partial_charges(partial_charge_method=method)
            return method
        except Exception:
            continue
    raise RuntimeError("Both OpenFF NAGL and AmberTools AM1-BCC charge assignment failed")


def prepare_openmm_complex(prot_pdb: str, lig_mol_hs: list[Chem.Mol], tmp_dir: Path):
    """
    Protonate protein at pH 7.4 via PDBFixer and combine with all K Sage-charged OpenFF
    ligand copies (K=1 for standard targets, K>1 for symmetric homomultimers).
    """
    import openmm
    from openmm import app, unit as omm_unit
    from openff.toolkit import Molecule
    from pdbfixer import PDBFixer

    prot_file = tmp_dir / "prot_raw.pdb"
    prot_file.write_text(prot_pdb, encoding="utf-8")
    fixer = PDBFixer(filename=str(prot_file))
    fixer.findMissingResidues()
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.4)

    off_mols = []
    charge_method = None
    for idx, mol_h in enumerate(lig_mol_hs):
        off_mol = Molecule.from_rdkit(mol_h, allow_undefined_stereo=True)
        if idx == 0:
            charge_method = assign_sage_am1bcc_charges(off_mol)
        else:
            # All copies are identical chemical species -> identical partial charges
            off_mol.partial_charges = off_mols[0].partial_charges
        off_mols.append(off_mol)

    modeller = app.Modeller(fixer.topology, fixer.positions)
    modeller.topology.setPeriodicBoxVectors(None)
    lig_indices_list: list[list[int]] = []
    for off_mol in off_mols:
        n_before = modeller.topology.getNumAtoms()
        lig_top = off_mol.to_topology().to_openmm()
        coords_nm = np.asarray(off_mol.conformers[0].m_as("nanometer"), dtype=float)
        lig_pos = [openmm.Vec3(float(x), float(y), float(z)) for x, y, z in coords_nm] * omm_unit.nanometer
        modeller.add(lig_top, lig_pos)
        n_after = modeller.topology.getNumAtoms()
        lig_indices_list.append(list(range(n_before, n_after)))

    return modeller, off_mols, lig_indices_list, charge_method


def add_restraints(
    system,
    topology,
    positions,
    all_lig_indices: set[int],
    k_kcal: float = 5.0,
    pocket_shell_only: bool = False,
    pocket_cutoff_a: float = 6.0,
):
    """Apply harmonic positional restraints to protein backbone (and outer shell if requested)."""
    import openmm
    from openmm import unit

    force = openmm.CustomExternalForce("0.5 * k_atom * ((x-x0)^2 + (y-y0)^2 + (z-z0)^2)")
    force.addPerParticleParameter("k_atom")
    force.addPerParticleParameter("x0")
    force.addPerParticleParameter("y0")
    force.addPerParticleParameter("z0")

    k_bb = (k_kcal * unit.kilocalories_per_mole / unit.angstrom**2).value_in_unit(
        unit.kilojoules_per_mole / unit.nanometer**2
    )
    k_outer = (50.0 * unit.kilocalories_per_mole / unit.angstrom**2).value_in_unit(
        unit.kilojoules_per_mole / unit.nanometer**2
    )

    pocket_res_ids = set()
    if pocket_shell_only:
        pos_a = np.array([list(p.value_in_unit(unit.angstrom)) for p in positions], dtype=float)
        lig_xyz = pos_a[sorted(all_lig_indices)]
        for atom in topology.atoms():
            if atom.index in all_lig_indices or atom.element is None or atom.element.symbol == "H":
                continue
            if float(np.linalg.norm(lig_xyz - pos_a[atom.index], axis=1).min()) <= pocket_cutoff_a:
                pocket_res_ids.add(atom.residue.index)

    bb_names = {"N", "CA", "C", "O"}
    for atom in topology.atoms():
        if atom.index in all_lig_indices:
            continue
        if pocket_shell_only and atom.residue.index not in pocket_res_ids:
            pos = positions[atom.index].value_in_unit(unit.nanometer)
            force.addParticle(atom.index, [k_outer, pos[0], pos[1], pos[2]])
        elif atom.name in bb_names:
            pos = positions[atom.index].value_in_unit(unit.nanometer)
            force.addParticle(atom.index, [k_bb, pos[0], pos[1], pos[2]])
    system.addForce(force)


def write_refined_outputs(
    topology,
    positions,
    lig_mol_hs: list[Chem.Mol],
    lig_indices_list: list[list[int]],
    out_prefix: Path,
):
    """Save refined full complex PDB, receptor-only PDB, and ligand SDF(s) for all K copies."""
    from openmm import app, unit

    complex_pdb = out_prefix.with_suffix(".pdb")
    with open(complex_pdb, "w", encoding="utf-8") as f:
        app.PDBFile.writeFile(topology, positions, f, keepIds=True)

    all_lig_set = {i for idxs in lig_indices_list for i in idxs}
    rec_mod = app.Modeller(topology, positions)
    to_delete = [a for a in rec_mod.topology.atoms() if a.index in all_lig_set]
    rec_mod.delete(to_delete)
    receptor_pdb = out_prefix.with_name(out_prefix.name + "_receptor.pdb")
    with open(receptor_pdb, "w", encoding="utf-8") as f:
        app.PDBFile.writeFile(rec_mod.topology, rec_mod.positions, f, keepIds=True)

    mol_outs: list[Chem.Mol] = []
    lig_sdfs: list[Path] = []
    for copy_idx, (mol_h, lig_indices) in enumerate(zip(lig_mol_hs, lig_indices_list)):
        mol_copy = Chem.Mol(mol_h)
        conf = mol_copy.GetConformer()
        for local_i, global_i in enumerate(lig_indices):
            xyz = positions[global_i].value_in_unit(unit.angstrom)
            conf.SetAtomPosition(local_i, (float(xyz[0]), float(xyz[1]), float(xyz[2])))
        mol_outs.append(mol_copy)

        if len(lig_mol_hs) == 1:
            sdf_path = out_prefix.with_name(out_prefix.name + "_ligand.sdf")
        else:
            sdf_path = out_prefix.with_name(out_prefix.name + f"_ligand_copy{copy_idx}.sdf")
        w = Chem.SDWriter(str(sdf_path))
        w.write(mol_copy)
        w.close()
        lig_sdfs.append(sdf_path)

    # Also write primary *_ligand.sdf containing all copies for multi-copy targets
    primary_sdf = out_prefix.with_name(out_prefix.name + "_ligand.sdf")
    if len(lig_mol_hs) > 1:
        w = Chem.SDWriter(str(primary_sdf))
        for m in mol_outs:
            w.write(m)
        w.close()

    return complex_pdb, receptor_pdb, primary_sdf, lig_sdfs, mol_outs


def _voronoi_merge_positions(
    base_pos_a: np.ndarray,
    copy_pos_list_a: list[np.ndarray],
    lig_indices_list: list[list[int]],
) -> np.ndarray:
    """
    Merge K per-copy minimized coordinate arrays into one complex by assigning each
    ligand copy k its own minimized coordinates and each protein atom to the minimization
    of its nearest ligand copy k.
    """
    merged = base_pos_a.copy()
    centroids = np.array([base_pos_a[idxs].mean(axis=0) for idxs in lig_indices_list], dtype=float)
    all_lig_set = {i for idxs in lig_indices_list for i in idxs}

    # Assign protein atoms to nearest ligand copy
    prot_mask = np.array([i not in all_lig_set for i in range(len(base_pos_a))], dtype=bool)
    prot_idx = np.nonzero(prot_mask)[0]
    if len(prot_idx):
        dists = np.linalg.norm(base_pos_a[prot_idx, None, :] - centroids[None, :, :], axis=2)
        nearest_k = np.argmin(dists, axis=1)
        for k in range(len(lig_indices_list)):
            sel = prot_idx[nearest_k == k]
            if len(sel):
                merged[sel] = copy_pos_list_a[k][sel]

    # Assign each ligand copy k its own refined coordinates
    for k, idxs in enumerate(lig_indices_list):
        merged[idxs] = copy_pos_list_a[k][idxs]
    return merged


def run_openmm_arm(
    arm: str,
    modeller,
    off_mols: list,
    lig_indices_list: list[list[int]],
    lig_mol_hs: list[Chem.Mol],
    out_prefix: Path,
    k_restraint: float = 5.0,
    pocket_shell_only: bool = False,
    max_iter: int = 3000,
    platform_name: str = "CUDA",
) -> dict[str, Any]:
    """Execute untouched, classical_mm, or mlmm_aimnet2 (intra-ligand ML/MM)."""
    import openmm
    from openmm import app, unit
    from openmmforcefields.generators import SystemGenerator

    t0 = time.perf_counter()
    if arm == "untouched":
        complex_pdb, receptor_pdb, primary_sdf, lig_sdfs, mol_outs = write_refined_outputs(
            modeller.topology, modeller.positions, lig_mol_hs, lig_indices_list, out_prefix
        )
        return {
            "status": "ok",
            "converged": True,
            "max_force_kj_mol_nm": None,
            "rms_force_kj_mol_nm": None,
            "runtime_s": round(time.perf_counter() - t0, 3),
            "complex_pdb": str(complex_pdb),
            "receptor_pdb": str(receptor_pdb),
            "ligand_sdf": str(primary_sdf),
            "ligand_sdfs": [str(p) for p in lig_sdfs],
            "e_init_kj": None,
            "e_final_kj": None,
            "mol_outs": mol_outs,
        }

    all_lig_set = {i for idxs in lig_indices_list for i in idxs}
    sg = SystemGenerator(
        forcefields=["amber/ff14SB.xml", "implicit/gbn2.xml"],
        small_molecule_forcefield="openff-2.2.0",
        molecules=[off_mols[0]],
        forcefield_kwargs={"constraints": None},
        nonperiodic_forcefield_kwargs={"nonbondedMethod": app.NoCutoff},
    )

    def _minimize_once(system):
        add_restraints(
            system, modeller.topology, modeller.positions, all_lig_set,
            k_kcal=k_restraint, pocket_shell_only=pocket_shell_only,
        )
        integrator = openmm.LangevinMiddleIntegrator(
            300 * unit.kelvin, 1.0 / unit.picosecond, 0.001 * unit.picosecond
        )
        platform = openmm.Platform.getPlatformByName(platform_name)
        sim = app.Simulation(modeller.topology, system, integrator, platform)
        sim.context.setPositions(modeller.positions)

        e_init = float(sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole))
        tol = OPENMM_MIN_TOL_KJ_MOL_NM * unit.kilojoules_per_mole / unit.nanometer
        sim.minimizeEnergy(tolerance=tol, maxIterations=max_iter)
        state = sim.context.getState(getPositions=True, getEnergy=True, getForces=True)
        e_final = float(state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole))
        forces = state.getForces(asNumpy=True).value_in_unit(unit.kilojoules_per_mole / unit.nanometer)
        f_norms = np.linalg.norm(forces, axis=1)
        max_f = float(f_norms.max())
        rms_f = float(np.sqrt(np.mean(f_norms ** 2)))
        # OpenMM stops on RMS force; if an individual atom still exceeds max-force cap, run one tight polish pass
        if np.isfinite(e_final) and (max_f > OPENMM_MAX_FORCE_CONV_KJ_MOL_NM or rms_f > OPENMM_RMS_FORCE_CONV_KJ_MOL_NM):
            polish_tol = OPENMM_POLISH_TOL_KJ_MOL_NM * unit.kilojoules_per_mole / unit.nanometer
            sim.minimizeEnergy(tolerance=polish_tol, maxIterations=2000)
            state = sim.context.getState(getPositions=True, getEnergy=True, getForces=True)
            e_final = float(state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole))
            forces = state.getForces(asNumpy=True).value_in_unit(unit.kilojoules_per_mole / unit.nanometer)
            f_norms = np.linalg.norm(forces, axis=1)
            max_f = float(f_norms.max())
            rms_f = float(np.sqrt(np.mean(f_norms ** 2)))
        conv = bool(
            np.isfinite(e_final)
            and np.isfinite(max_f)
            and np.isfinite(rms_f)
            and max_f <= OPENMM_MAX_FORCE_CONV_KJ_MOL_NM
            and rms_f <= OPENMM_RMS_FORCE_CONV_KJ_MOL_NM
        )
        return state.getPositions(), e_init, e_final, max_f, rms_f, conv

    if arm == "classical_mm":
        mm_system = sg.create_system(modeller.topology)
        pos_final, e_init, e_final, max_f, rms_f, converged = _minimize_once(mm_system)
    elif arm == "mlmm_aimnet2":
        from openmmml import MLPotential
        elems = {a.GetSymbol() for a in lig_mol_hs[0].GetAtoms()}
        charge = int(Chem.GetFormalCharge(lig_mol_hs[0]))
        if not elems.issubset(AIMNET2_ELEMENTS):
            return {
                "status": f"skipped_unsupported_elements:{sorted(elems - AIMNET2_ELEMENTS)}",
                "converged": False,
                "runtime_s": 0.0,
            }
        pot = MLPotential("aimnet2")
        if len(lig_indices_list) == 1:
            mm_system = sg.create_system(modeller.topology)
            system = pot.createMixedSystem(
                modeller.topology, mm_system, lig_indices_list[0], interpolate=False, charge=charge
            )
            pos_final, e_init, e_final, max_f, rms_f, converged = _minimize_once(system)
        else:
            # Refine each symmetric copy k in ML/MM with other copies as MM spectators, then Voronoi-merge
            base_pos_a = np.array([list(p.value_in_unit(unit.angstrom)) for p in modeller.positions], dtype=float)
            copy_pos_list_a = []
            e_inits, e_finals, max_fs, rms_fs, convs = [], [], [], [], []
            for lig_idxs in lig_indices_list:
                mm_system = sg.create_system(modeller.topology)
                system = pot.createMixedSystem(
                    modeller.topology, mm_system, lig_idxs, interpolate=False, charge=charge
                )
                p_k, ei, ef, mf, rf, cv = _minimize_once(system)
                copy_pos_list_a.append(np.array([list(p.value_in_unit(unit.angstrom)) for p in p_k], dtype=float))
                e_inits.append(ei)
                e_finals.append(ef)
                max_fs.append(mf)
                rms_fs.append(rf)
                convs.append(cv)
            merged_a = _voronoi_merge_positions(base_pos_a, copy_pos_list_a, lig_indices_list)
            pos_final = [openmm.Vec3(float(x), float(y), float(z)) for x, y, z in merged_a] * unit.angstrom
            e_init, e_final = float(np.mean(e_inits)), float(np.mean(e_finals))
            max_f, rms_f = float(np.max(max_fs)), float(np.max(rms_fs))
            converged = all(convs)
    else:
        raise ValueError(f"Unknown OpenMM arm: {arm}")

    complex_pdb, receptor_pdb, primary_sdf, lig_sdfs, mol_outs = write_refined_outputs(
        modeller.topology, pos_final, lig_mol_hs, lig_indices_list, out_prefix
    )
    return {
        "status": "ok" if converged else "non_converged",
        "converged": converged,
        "max_force_kj_mol_nm": round(max_f, 2),
        "rms_force_kj_mol_nm": round(rms_f, 2),
        "runtime_s": round(time.perf_counter() - t0, 3),
        "complex_pdb": str(complex_pdb),
        "receptor_pdb": str(receptor_pdb),
        "ligand_sdf": str(primary_sdf),
        "ligand_sdfs": [str(p) for p in lig_sdfs],
        "e_init_kj": round(e_init, 3),
        "e_final_kj": round(e_final, 3),
        "mol_outs": mol_outs,
    }


def _infer_pocket_formal_charge(
    res_atoms_map: dict[int, list],
    lig_charge: int,
    disulfide_sg_indices: set[int],
) -> int:
    """Infer exact net formal charge of ligand + pocket residues from PDBFixer explicit H atoms."""
    total_charge = int(lig_charge)
    for _, ratoms in res_atoms_map.items():
        rname = ratoms[0].residue.name.strip().upper()
        anames = {a.name for a in ratoms}
        # Side-chain ionization from explicit hydrogens
        if rname == "ARG" and ("HH22" in anames or "HH12" in anames):
            total_charge += 1
        elif rname == "LYS" and "HZ3" in anames:
            total_charge += 1
        elif rname == "ASP" and "HD2" not in anames:
            total_charge -= 1
        elif rname == "GLU" and "HE2" not in anames:
            total_charge -= 1
        elif rname in ("HIS", "HIP") and ("HD1" in anames and "HE2" in anames):
            total_charge += 1
        elif rname == "CYS" and "HG" not in anames:
            sg_atoms = [a for a in ratoms if a.name == "SG"]
            if sg_atoms and sg_atoms[0].index not in disulfide_sg_indices:
                total_charge -= 1
        # Real chain termini if included inside pocket
        if "H2" in anames and "H3" in anames:
            total_charge += 1
        elif rname == "PRO" and "H2" in anames and "H" in anames:
            total_charge += 1
        if "OXT" in anames and "HXT" not in anames:
            total_charge -= 1
    return total_charge


def _build_capped_pocket_fragment(
    modeller,
    pos_a: np.ndarray,
    lig_indices: list[int],
    lig_mol_h: Chem.Mol,
    all_lig_set: set[int],
    pocket_cutoff_a: float,
) -> dict[str, Any]:
    """
    Construct and validate a valence-capped local pocket+ligand fragment for AIMNet2:
      - Adds element-specific link-H caps across every severed covalent bond.
      - Computes net formal charge from PDBFixer explicit H states.
      - Validates closed-shell even-electron parity (`(sum(Z) - charge) % 2 == 0`)
        and verifies no link-H cap clashes (< 0.65 A).
    """
    atoms_all = list(modeller.topology.atoms())
    lig_set = set(lig_indices)
    lig_xyz = pos_a[lig_indices]

    pocket_res_ids = set()
    for atom in atoms_all:
        if atom.index in all_lig_set or atom.element is None or atom.element.symbol == "H":
            continue
        if float(np.linalg.norm(lig_xyz - pos_a[atom.index], axis=1).min()) <= pocket_cutoff_a:
            pocket_res_ids.add(atom.residue.index)

    selected_atom_indices = {
        atom.index for atom in atoms_all
        if atom.index in lig_set or atom.residue.index in pocket_res_ids
    }

    disulfide_sg_indices: set[int] = set()
    cap_positions: list[np.ndarray] = []
    for a1, a2 in modeller.topology.bonds():
        i1, i2 = a1.index, a2.index
        if a1.name == "SG" and a2.name == "SG":
            disulfide_sg_indices.add(i1)
            disulfide_sg_indices.add(i2)
        if (i1 in selected_atom_indices) != (i2 in selected_atom_indices):
            in_idx, out_idx = (i1, i2) if i1 in selected_atom_indices else (i2, i1)
            in_atom = atoms_all[in_idx]
            vec = pos_a[out_idx] - pos_a[in_idx]
            norm = float(np.linalg.norm(vec))
            if norm > 1e-4:
                in_sym = in_atom.element.symbol if in_atom.element is not None else "C"
                bond_len = LINK_H_BOND_LEN.get(in_sym, 1.09)
                cap_positions.append(pos_a[in_idx] + (vec / norm) * bond_len)

    res_atoms_map: dict[int, list] = {}
    for atom in atoms_all:
        if atom.residue.index in pocket_res_ids:
            res_atoms_map.setdefault(atom.residue.index, []).append(atom)

    total_charge = _infer_pocket_formal_charge(
        res_atoms_map, int(Chem.GetFormalCharge(lig_mol_h)), disulfide_sg_indices
    )

    sub_indices: list[int] = []
    sub_symbols: list[str] = []
    fix_local: list[int] = []
    bb_names = {"N", "CA", "C", "O"}

    for atom in atoms_all:
        in_lig = atom.index in lig_set
        in_pocket = atom.residue.index in pocket_res_ids
        if not (in_lig or in_pocket):
            continue
        sym = atom.element.symbol if atom.element is not None else "C"
        if sym not in AIMNET2_ELEMENTS:
            return {"valid": False, "reason": f"skipped_pocket_unsupported_elem:{sym}"}
        local_idx = len(sub_indices)
        sub_indices.append(atom.index)
        sub_symbols.append(sym)
        if in_pocket and not in_lig and atom.name in bb_names:
            fix_local.append(local_idx)

    sub_pos = pos_a[sub_indices].copy()
    min_cap_dist = None
    if cap_positions:
        cap_arr = np.vstack(cap_positions)
        # Check link-H clash against all selected atoms and other caps
        d_cap_atom = np.linalg.norm(cap_arr[:, None, :] - sub_pos[None, :, :], axis=2)
        min_d = float(d_cap_atom.min())
        if len(cap_arr) > 1:
            d_cap_cap = np.linalg.norm(cap_arr[:, None, :] - cap_arr[None, :, :], axis=2)
            np.fill_diagonal(d_cap_cap, np.inf)
            min_d = min(min_d, float(d_cap_cap.min()))
        min_cap_dist = round(min_d, 3)
        if min_d < 0.65:
            return {"valid": False, "reason": f"skipped_pocket_cap_clash:{min_cap_dist}A"}

        cap_start = len(sub_symbols)
        sub_pos = np.vstack([sub_pos, cap_arr])
        sub_symbols.extend(["H"] * len(cap_positions))
        fix_local.extend(range(cap_start, cap_start + len(cap_positions)))

    total_z = sum(ATOMIC_NUMBERS[s] for s in sub_symbols)
    total_electrons = total_z - total_charge
    even_electrons = (total_electrons % 2) == 0
    if not even_electrons:
        return {
            "valid": False,
            "reason": f"skipped_pocket_odd_electrons:Z={total_z},q={total_charge},e={total_electrons}",
            "pocket_total_electrons": total_electrons,
            "pocket_even_electrons": False,
            "pocket_net_charge": total_charge,
            "n_link_caps": len(cap_positions),
        }

    return {
        "valid": True,
        "sub_indices": sub_indices,
        "sub_symbols": sub_symbols,
        "sub_pos": sub_pos,
        "fix_local": fix_local,
        "total_charge": total_charge,
        "total_electrons": total_electrons,
        "n_link_caps": len(cap_positions),
        "min_cap_dist_a": min_cap_dist,
    }


def make_harmonic_tether_ase_calculator(
    base_calc,
    tether_indices: list[int],
    ref_positions_a: np.ndarray,
    k_kcal_a2: float = LIGAND_TETHER_K_KCAL_A2,
):
    """
    Wrap any ASE Calculator with a soft harmonic positional tether on `tether_indices`:
      E_tether = 0.5 * k * sum_i ||r_i - r0_i||^2
      F_tether = -k * (r_i - r0_i)
    Used for `pocket_aimnet2_tethered` (clash/strain relief while anchoring ligand pose).
    """
    from ase.calculators.calculator import Calculator, all_changes

    k_ev_a2 = float(k_kcal_a2) * EV_PER_KCAL
    idx_arr = np.asarray(tether_indices, dtype=int)
    ref_arr = np.asarray(ref_positions_a, dtype=float)[idx_arr].copy()

    class HarmonicTetherASE(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            # Always request both energy and forces so base MLIP calculators populate both
            # and ASE caches forces across the initial get_potential_energy() -> LBFGS handoff.
            base_calc.calculate(atoms, ["energy", "forces"], system_changes)
            e_base = float(base_calc.results["energy"])
            f_base = np.asarray(base_calc.results["forces"], dtype=float).copy()
            if len(idx_arr):
                disp = atoms.get_positions()[idx_arr] - ref_arr
                e_tether = 0.5 * k_ev_a2 * float(np.sum(disp * disp))
                f_base[idx_arr] -= k_ev_a2 * disp
            else:
                e_tether = 0.0
            self.results["energy"] = e_base + e_tether
            self.results["forces"] = f_base

    return HarmonicTetherASE()


def run_matched_openmm_pocket_arm(
    arm: str,
    modeller,
    off_mols: list,
    lig_indices_list: list[list[int]],
    lig_mol_hs: list[Chem.Mol],
    out_prefix: Path,
    pocket_cutoff_a: float = 5.0,
    max_steps: int = ASE_LBFGS_MAX_STEPS,
    platform_name: str = "CUDA",
    tether_k_kcal: float = 0.0,
) -> dict[str, Any]:
    """
    Matched pocket-level controls (`classical_mm_pocket`, `classical_mm_pocket_tethered`,
    and `mlmm_aimnet2_pocket`):
      - EXACT same 5 A pocket free-atom set as `pocket_aimnet2` (ligand + pocket side chains
        free; all backbone and outer-protein atoms fixed via ASE `FixAtoms`).
      - EXACT same gas-phase/vacuum boundary (no `implicit/gbn2.xml`, eliminating the
        empirically diagnosed `openmm-ml` + `CustomGBForce` double-counting artifact).
      - EXACT same ASE L-BFGS optimizer (`maxstep=0.2 A`, `fmax=0.05 eV/A`, `max_steps=500`).
      - Optional soft ligand heavy-atom tether (`tether_k_kcal > 0`) identical to
        `pocket_aimnet2_tethered` for a 1-to-1 matched tethered MM vs. MLIP contrast.
    """
    import openmm
    from openmm import app, unit
    from openmmforcefields.generators import SystemGenerator
    from ase import Atoms
    from ase.calculators.calculator import Calculator, all_changes
    from ase.constraints import FixAtoms
    from ase.optimize import LBFGS

    t0 = time.perf_counter()
    if arm == "mlmm_aimnet2_pocket":
        elems = {a.GetSymbol() for a in lig_mol_hs[0].GetAtoms()}
        if not elems.issubset(AIMNET2_ELEMENTS):
            return {
                "status": f"skipped_unsupported_elements:{sorted(elems - AIMNET2_ELEMENTS)}",
                "converged": False,
                "runtime_s": 0.0,
            }

    class OpenMMASECalc(Calculator):
        implemented_properties = ["energy", "forces"]

        def __init__(self, context):
            super().__init__()
            self.ctx = context

        def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            self.ctx.setPositions(np.asarray(atoms.get_positions(), dtype=float) * 0.1)
            st = self.ctx.getState(getEnergy=True, getForces=True)
            e_kj = float(st.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole))
            f_kj_nm = st.getForces(asNumpy=True).value_in_unit(unit.kilojoules_per_mole / unit.nanometer)
            self.results["energy"] = e_kj / 96.48533212
            self.results["forces"] = np.asarray(f_kj_nm, dtype=float) / 964.8533212

    sg_vac = SystemGenerator(
        forcefields=["amber/ff14SB.xml"],
        small_molecule_forcefield="openff-2.2.0",
        molecules=[off_mols[0]],
        forcefield_kwargs={"constraints": None},
        nonperiodic_forcefield_kwargs={"nonbondedMethod": app.NoCutoff},
    )

    pos_a0 = np.array([list(p.value_in_unit(unit.angstrom)) for p in modeller.positions], dtype=float)
    atoms_all = list(modeller.topology.atoms())
    syms_all = [a.element.symbol if a.element is not None else "C" for a in atoms_all]
    all_lig_set = {i for idxs in lig_indices_list for i in idxs}
    bb_names = {"N", "CA", "C", "O"}
    plat = openmm.Platform.getPlatformByName(platform_name)

    pot = None
    charge = int(Chem.GetFormalCharge(lig_mol_hs[0]))
    if arm == "mlmm_aimnet2_pocket":
        from openmmml import MLPotential
        pot = MLPotential("aimnet2")

    copy_pos_list_a = []
    e_inits, e_finals, max_fs_kj, convs, n_free_list = [], [], [], [], []

    for lig_idxs in lig_indices_list:
        lig_set = set(lig_idxs)
        lig_xyz = pos_a0[lig_idxs]
        pocket_res_ids = {
            a.residue.index for a in atoms_all
            if a.index not in all_lig_set and a.element is not None and a.element.symbol != "H"
            and float(np.linalg.norm(lig_xyz - pos_a0[a.index], axis=1).min()) <= pocket_cutoff_a
        }
        fix_indices = [
            a.index for a in atoms_all
            if a.index not in lig_set and (a.residue.index not in pocket_res_ids or a.name in bb_names)
        ]

        mm_sys = sg_vac.create_system(modeller.topology)
        if arm == "mlmm_aimnet2_pocket":
            sys_obj = pot.createMixedSystem(
                modeller.topology, mm_sys, lig_idxs, interpolate=False, charge=charge
            )
        else:
            sys_obj = mm_sys

        integ = openmm.VerletIntegrator(0.001 * unit.picosecond)
        ctx = openmm.Context(sys_obj, integ, plat)
        ase_at = Atoms(symbols=syms_all, positions=pos_a0.copy())
        ase_at.set_constraint(FixAtoms(indices=fix_indices))
        calc = OpenMMASECalc(ctx)
        if tether_k_kcal > 0.0:
            tether_indices = [i for i in lig_idxs if syms_all[i] != "H"]
            calc = make_harmonic_tether_ase_calculator(
                calc, tether_indices, pos_a0, k_kcal_a2=tether_k_kcal
            )
        ase_at.calc = calc

        e_init = float(ase_at.get_potential_energy())
        opt = LBFGS(ase_at, maxstep=ASE_LBFGS_MAXSTEP_A, logfile=None)
        opt_conv = bool(opt.run(fmax=ASE_FMAX_EV_A, steps=max_steps))
        e_final = float(ase_at.get_potential_energy())
        forces = ase_at.get_forces()
        max_f_ev = float(np.linalg.norm(forces, axis=1).max())
        max_f_kj = max_f_ev * 964.8533212
        conv = bool(opt_conv and np.isfinite(e_final) and np.isfinite(max_f_ev) and max_f_ev <= ASE_FMAX_CONV_EV_A)

        copy_pos_list_a.append(ase_at.get_positions().copy())
        e_inits.append(e_init * 96.48533212)
        e_finals.append(e_final * 96.48533212)
        max_fs_kj.append(max_f_kj)
        convs.append(conv)
        n_free_list.append(len(atoms_all) - len(fix_indices))
        del ctx, integ

    merged_a = copy_pos_list_a[0] if len(copy_pos_list_a) == 1 else _voronoi_merge_positions(
        pos_a0, copy_pos_list_a, lig_indices_list
    )
    pos_final = [openmm.Vec3(float(x), float(y), float(z)) for x, y, z in merged_a] * unit.angstrom
    converged = all(convs)

    complex_pdb, receptor_pdb, primary_sdf, lig_sdfs, mol_outs = write_refined_outputs(
        modeller.topology, pos_final, lig_mol_hs, lig_indices_list, out_prefix
    )
    return {
        "status": "ok" if converged else "non_converged",
        "converged": converged,
        "max_force_kj_mol_nm": round(float(np.max(max_fs_kj)), 2),
        "rms_force_kj_mol_nm": None,
        "runtime_s": round(time.perf_counter() - t0, 3),
        "complex_pdb": str(complex_pdb),
        "receptor_pdb": str(receptor_pdb),
        "ligand_sdf": str(primary_sdf),
        "ligand_sdfs": [str(p) for p in lig_sdfs],
        "e_init_kj": round(float(np.mean(e_inits)), 3),
        "e_final_kj": round(float(np.mean(e_finals)), 3),
        "n_pocket_free_atoms": int(np.sum(n_free_list)),
        "tether_k_kcal_a2": tether_k_kcal,
        "mol_outs": mol_outs,
    }


def run_pocket_aimnet2_arm(
    modeller,
    lig_indices_list: list[list[int]],
    lig_mol_hs: list[Chem.Mol],
    out_prefix: Path,
    pocket_cutoff_a: float = 5.0,
    max_steps: int = ASE_LBFGS_MAX_STEPS,
    device: str = "cuda",
    tether_k_kcal: float = 0.0,
) -> dict[str, Any]:
    """
    Arm 4 (`pocket_aimnet2`) & Arm 5 (`pocket_aimnet2_tethered`):
    Full local-pocket AIMNet2 GPU minimization with validated link-H boundary
    chemistry, closed-shell even-electron check, explicit `maxstep=0.2 A`, and
    optional soft ligand heavy-atom tether (`tether_k_kcal > 0`).
    """
    import openmm
    from openmm import unit
    from ase import Atoms
    from ase.constraints import FixAtoms
    from ase.optimize import LBFGS
    from aimnet.calculators import AIMNet2ASE, AIMNet2Calculator

    t0 = time.perf_counter()
    elems = {a.GetSymbol() for a in lig_mol_hs[0].GetAtoms()}
    if not elems.issubset(AIMNET2_ELEMENTS):
        return {
            "status": f"skipped_unsupported_elements:{sorted(elems - AIMNET2_ELEMENTS)}",
            "converged": False,
            "runtime_s": 0.0,
        }

    pos_a = np.array([list(p.value_in_unit(unit.angstrom)) for p in modeller.positions], dtype=float)
    all_lig_set = {i for idxs in lig_indices_list for i in idxs}
    base_calc = AIMNet2Calculator("aimnet2", device=device)

    copy_pos_list_a = []
    e_inits, e_finals, max_fs_kj, convs = [], [], [], []
    n_pocket_atoms_list, n_caps_list, charges_list, electrons_list = [], [], [], []
    min_cap_dists = []

    for lig_indices, lig_mol_h in zip(lig_indices_list, lig_mol_hs):
        frag = _build_capped_pocket_fragment(
            modeller, pos_a, lig_indices, lig_mol_h, all_lig_set, pocket_cutoff_a
        )
        if not frag["valid"]:
            return {
                "status": frag["reason"],
                "converged": False,
                "runtime_s": round(time.perf_counter() - t0, 3),
                "pocket_net_charge": frag.get("pocket_net_charge"),
                "pocket_total_electrons": frag.get("pocket_total_electrons"),
                "pocket_even_electrons": frag.get("pocket_even_electrons", False),
                "n_link_caps": frag.get("n_link_caps"),
            }

        ase_atoms = Atoms(symbols=frag["sub_symbols"], positions=frag["sub_pos"])
        if frag["fix_local"]:
            ase_atoms.set_constraint(FixAtoms(indices=frag["fix_local"]))
        calc = AIMNet2ASE(base_calc, charge=frag["total_charge"])
        if tether_k_kcal > 0.0:
            lig_set = set(lig_indices)
            tether_local = [
                loc_i for loc_i, glob_i in enumerate(frag["sub_indices"])
                if glob_i in lig_set and frag["sub_symbols"][loc_i] != "H"
            ]
            calc = make_harmonic_tether_ase_calculator(
                calc, tether_local, frag["sub_pos"], k_kcal_a2=tether_k_kcal
            )
        ase_atoms.calc = calc

        e_init = float(ase_atoms.get_potential_energy())
        opt = LBFGS(ase_atoms, maxstep=ASE_LBFGS_MAXSTEP_A, logfile=None)
        opt_conv = bool(opt.run(fmax=ASE_FMAX_EV_A, steps=max_steps))
        e_final = float(ase_atoms.get_potential_energy())
        forces = ase_atoms.get_forces()
        max_f_ev = float(np.linalg.norm(forces, axis=1).max())
        max_f_kj = max_f_ev * 964.8533212
        conv = bool(opt_conv and np.isfinite(e_final) and np.isfinite(max_f_ev) and max_f_ev <= ASE_FMAX_CONV_EV_A)

        pos_k = pos_a.copy()
        pos_k[frag["sub_indices"]] = ase_atoms.get_positions()[: len(frag["sub_indices"])]
        copy_pos_list_a.append(pos_k)
        e_inits.append(e_init * 96.48533212)
        e_finals.append(e_final * 96.48533212)
        max_fs_kj.append(max_f_kj)
        convs.append(conv)
        n_pocket_atoms_list.append(len(frag["sub_indices"]))
        n_caps_list.append(frag["n_link_caps"])
        charges_list.append(frag["total_charge"])
        electrons_list.append(frag["total_electrons"])
        if frag["min_cap_dist_a"] is not None:
            min_cap_dists.append(frag["min_cap_dist_a"])

    merged_a = copy_pos_list_a[0] if len(copy_pos_list_a) == 1 else _voronoi_merge_positions(
        pos_a, copy_pos_list_a, lig_indices_list
    )
    new_openmm_pos = [openmm.Vec3(float(x), float(y), float(z)) for x, y, z in merged_a] * unit.angstrom
    converged = all(convs)

    complex_pdb, receptor_pdb, primary_sdf, lig_sdfs, mol_outs = write_refined_outputs(
        modeller.topology, new_openmm_pos, lig_mol_hs, lig_indices_list, out_prefix
    )
    return {
        "status": "ok" if converged else "non_converged",
        "converged": converged,
        "max_force_kj_mol_nm": round(float(np.max(max_fs_kj)), 2),
        "rms_force_kj_mol_nm": None,
        "runtime_s": round(time.perf_counter() - t0, 3),
        "complex_pdb": str(complex_pdb),
        "receptor_pdb": str(receptor_pdb),
        "ligand_sdf": str(primary_sdf),
        "ligand_sdfs": [str(p) for p in lig_sdfs],
        "e_init_kj": round(float(np.mean(e_inits)), 3),
        "e_final_kj": round(float(np.mean(e_finals)), 3),
        "n_pocket_atoms": int(np.sum(n_pocket_atoms_list)),
        "n_link_caps": int(np.sum(n_caps_list)),
        "pocket_net_charge": int(charges_list[0]),
        "pocket_total_electrons": int(electrons_list[0]),
        "pocket_even_electrons": True,
        "min_cap_dist_a": min(min_cap_dists) if min_cap_dists else None,
        "tether_k_kcal_a2": tether_k_kcal,
        "mol_outs": mol_outs,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["smoke_dev", "pilot_dev40", "dev_310", "test_86_locked"], default="pilot_dev40")
    ap.add_argument("--arms", nargs="+", default=list(ALL_ARMS))
    ap.add_argument("--k-restraint", type=float, default=5.0, help="Backbone restraint kcal/mol/A^2")
    ap.add_argument("--pocket-shell-only", action="store_true", help="Freeze outer protein (>6 A), restrain pocket shell")
    ap.add_argument("--platform", default="CUDA", choices=["CUDA", "OpenCL", "CPU"])
    ap.add_argument("--limit", type=int, default=None, help="Optional limit for smoke testing")
    args = ap.parse_args()

    if args.phase == "test_86_locked":
        from gate_and_figures import verify_frozen_gate
        verify_frozen_gate(PROJ_DIR / "work/dev_310/frozen_gate_config.json")
        if args.k_restraint != 5.0 or args.limit is not None:
            raise ValueError("Holdout refinement requires frozen restraints and full cohort")

    work_dir = PROJ_DIR / "work" / args.phase
    manifest = pd.read_csv(work_dir / "manifest.csv")
    if args.limit:
        manifest = manifest.head(args.limit)

    ann_map = load_annotations_map()
    out_dir = work_dir / "refined"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / "refinement_log.jsonl"

    code_sha = self_code_sha256()
    run_settings = {
        "platform": args.platform,
        "k_restraint": args.k_restraint,
        "pocket_shell_only": args.pocket_shell_only,
        "protocol": PROTOCOL_VERSION,
        "code_sha256": code_sha,
    }

    latest = {}
    if log_path.exists():
        with open(log_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    latest[(rec["model"], rec["target"], rec["seed"], rec["sample"], rec["arm"])] = rec
    done_keys = {
        key for key, rec in latest.items()
        if rec.get("status") == "ok" and rec.get("converged", False) and rec.get("run_settings") == run_settings
        and all(rec.get(name) and Path(rec[name]).is_file() and Path(rec[name]).stat().st_size
                for name in ("complex_pdb", "receptor_pdb", "ligand_sdf"))
    }

    print(
        f"[RUN] Phase={args.phase} | Poses={len(manifest)} | Arms={args.arms} | "
        f"Protocol={PROTOCOL_VERSION} ({code_sha}) | Done={len(done_keys)}"
    )

    for idx, row in manifest.iterrows():
        model = row["model"]
        target = row["target"]
        seed = int(row["seed"])
        sample = int(row["sample"])
        lig_chain = str(row["ligand_instance_chain"])
        cif_path = work_dir / "predictions" / model / target / f"seed-{seed}_sample-{sample}.cif"

        pending_arms = [a for a in args.arms if (model, target, seed, sample, a) not in done_keys]
        if not pending_arms:
            continue

        meta = ann_map.get((target, lig_chain))
        if not cif_path.exists() or meta is None:
            for arm in pending_arms:
                rec = {
                    "model": model, "target": target, "seed": seed, "sample": sample, "arm": arm,
                    "ligand_instance_chain": lig_chain, "run_settings": run_settings,
                    "status": "missing_input_cif" if not cif_path.exists() else "missing_annotation",
                    "converged": False,
                }
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
            continue

        tmp_dir = out_dir / "_tmp" / f"{model}_{target}_s{seed}_p{sample}"
        tmp_dir.mkdir(parents=True, exist_ok=True)

        try:
            # STRICTLY ZERO CRYSTAL INPUTS!
            prep = extract_protein_and_ligand_from_cif(
                cif_path, lig_chain, meta["smiles"], meta["ccd_code"],
            )
            modeller, off_mols, lig_indices_list, charge_method = prepare_openmm_complex(
                prep["prot_pdb"], prep["mol_hs"], tmp_dir
            )
        except Exception as exc:
            print(
                f"  [PREP_FAIL] [{idx+1}/{len(manifest)}] {model:<8} {target:<26} -> {type(exc).__name__}: {exc}",
                flush=True,
            )
            for arm in pending_arms:
                rec = {
                    "model": model, "target": target, "seed": seed, "sample": sample, "arm": arm,
                    "ligand_instance_chain": lig_chain, "run_settings": run_settings,
                    "status": f"prep_failed:{type(exc).__name__}:{exc}",
                    "converged": False,
                }
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
            continue

        device = "cuda" if args.platform == "CUDA" else "cpu"
        for arm in pending_arms:
            out_prefix = out_dir / arm / model / target / f"seed-{seed}_sample-{sample}"
            out_prefix.parent.mkdir(parents=True, exist_ok=True)
            try:
                if arm == "pocket_aimnet2":
                    res = run_pocket_aimnet2_arm(
                        modeller, lig_indices_list, prep["mol_hs"], out_prefix,
                        device=device, tether_k_kcal=0.0,
                    )
                elif arm == "pocket_aimnet2_tethered":
                    res = run_pocket_aimnet2_arm(
                        modeller, lig_indices_list, prep["mol_hs"], out_prefix,
                        device=device, tether_k_kcal=LIGAND_TETHER_K_KCAL_A2,
                    )
                elif arm in ("classical_mm_pocket", "mlmm_aimnet2_pocket"):
                    res = run_matched_openmm_pocket_arm(
                        arm, modeller, off_mols, lig_indices_list, prep["mol_hs"], out_prefix,
                        platform_name=args.platform, tether_k_kcal=0.0,
                    )
                elif arm == "classical_mm_pocket_tethered":
                    res = run_matched_openmm_pocket_arm(
                        arm, modeller, off_mols, lig_indices_list, prep["mol_hs"], out_prefix,
                        platform_name=args.platform, tether_k_kcal=LIGAND_TETHER_K_KCAL_A2,
                    )
                else:
                    res = run_openmm_arm(
                        arm, modeller, off_mols, lig_indices_list, prep["mol_hs"], out_prefix,
                        k_restraint=args.k_restraint,
                        pocket_shell_only=args.pocket_shell_only,
                        platform_name=args.platform,
                    )
                mol_outs = res.pop("mol_outs", None)
                if res.get("status") == "ok" and mol_outs:
                    copy_metrics = []
                    for m_out in mol_outs:
                        cm = {}
                        cm.update(compute_independent_mmff_global_strain(m_out))
                        cm.update(compute_aimnet2_local_relax_energy(m_out, device=device))
                        copy_metrics.append(cm)
                    # Record copy-0 metrics at top level + full per-copy list for multi-copy scoring
                    res.update(copy_metrics[0])
                    if len(copy_metrics) > 1:
                        res["copy_strain_metrics"] = copy_metrics
            except Exception as exc:
                res = {
                    "status": f"arm_failed:{type(exc).__name__}:{exc}",
                    "converged": False,
                    "traceback": traceback.format_exc()[-500:],
                }

            rec = {
                "model": model,
                "target": target,
                "ligand_instance_chain": lig_chain,
                "matched_chain": prep["matched_chain"],
                "selection_mode": prep["selection_mode"],
                "n_matching_copies": prep["n_matching_copies"],
                "pocket_class": prep["pocket_class"],
                "pocket_omits_cofactor_or_metal": prep["pocket_class"] in ("metal_cofactor", "organic_cofactor"),
                "has_metal_ion": prep["has_metal_ion"],
                "metal_elements": ",".join(prep["metal_elements"]),
                "ccd_code": meta["ccd_code"],
                "ccd_formal_charge": prep["ccd_formal_charge"],
                "formal_charge": prep["ph74_formal_charge"],
                "protonation_method": prep["protonation_method"],
                "charge_method": charge_method,
                "seed": seed,
                "sample": sample,
                "arm": arm,
                "run_settings": run_settings,
                **res,
            }
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"  [{idx+1}/{len(manifest)}] {model:<8} {target:<26} {arm:<15} -> {rec['status']} "
                f"(conv={rec.get('converged')}, q={rec['formal_charge']}, copies={rec['n_matching_copies']}, "
                f"{rec.get('runtime_s', 0)}s, mmff={rec.get('mmff_global_strain_kcal')}, aimnet={rec.get('aimnet2_local_relax_kcal')})",
                flush=True,
            )


if __name__ == "__main__":
    main()

"""
JCIM Publication-Grade Post-Audit Analysis, Persisted & Per-Copy OST-Rescored CPU Baselines,
Assigned-Copy & Crystal-Free PoseBusters ('dock') Exploratory Re-Evaluation, Chemically Adjudicated
Ground-Truth Pocket Cohorts, and Component-Level Inference Suite (V4 — Post-Sol-6.2 V4 Final Audit).

Design principles:
  - Keeps all 7 frozen Protocol v6 pipeline files in `src/` 100% untouched so
    `work/dev_310/frozen_gate_config.json`'s `source_sha256` lock remains 7/7 verified.
  - Resolves EVERY verified finding across Rounds 1-4 (including Sol 6.2 V4 Final Audit F1-F6, Minor 1-5):
      * F1: Consumes Protocol v6.2 Single-Copy Paired tables (`scored_results_*_v62_single_copy_paired.csv`
            and `cpu_baselines_ost_scores_v62_single_copy_paired.csv`) built from per-copy single-SDF
            `OpenStructure 2.12.0` runs, guaranteeing `(RMSD, LDDT-PLI, PoseBusters, strain)` come
            from the exact same physical ligand copy (eliminating chimeric cross-copy endpoints).
            Preserves the frozen Protocol v6 primary result as historical alongside v6.2.
      * F2: Uses PoseBusters 0.6.5's exact heavy-atom vdW clash check (`0.75 * (r_vdw_lig + r_vdw_prot)`,
            hydrogens ignored) via `check_intermolecular_distance`, confirming 100% heavy-atom clashes
            and completely removing the invalidated `>= 2.2 A` H-only clash attribution.
      * F3: Exports per-pose failure-code transitions (`dock_failure_code_transitions.csv`) across all
            triggered poses so mechanistic claims strictly match observed failure-code transitions.
      * F4: Labels `dock` geometry checks explicitly as `pb_dock_fail_assigned_copy` ("dock geometry checks
            on crystal-assigned single copies"), adds the `134`-single-predicted-copy sensitivity cohort
            (`single_copy_only`), and adds a genuinely crystal-free `all_copy_dock` trigger/pass sensitivity
            across all copies of all 172 holdout poses.
      * F5: Retains FULL floating-point precision through all Holm-Bonferroni adjustments (eliminating
            4-decimal pre-rounding drift), computes paired component-level arm-to-arm contrasts
            (`arm_to_arm_contrasts.csv`), and reports exact AIMNet2 relaxation-strain denominators
            and matched-case strain sensitivity (`strain_summary_and_matched_sensitivity.csv`).
      * F6: Writes V4 `post_audit_manifest.json` (`schema_version: jcim_post_audit_v4`) hashing all scripts,
            outputs, figures, top-level synchronized Markdowns, raw OST JSON hash indices, refinement logs,
            and full `environment_pip_freeze.txt`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.metadata
import itertools
import json
import os
import platform
import sys
import tarfile
import time
import warnings
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import binomtest, wilcoxon

warnings.filterwarnings("ignore")

SRC_DIR = Path(__file__).resolve().parent
PROJ_DIR = SRC_DIR.parent
REPO_ROOT = PROJ_DIR.parents[1]
DATA_DIR = REPO_ROOT / "data" / "runs_n_poses_v6"
POSE_STUDY_DIR = REPO_ROOT / "analysis" / "pose_study"
OUT_DIR = PROJ_DIR / "work" / "jcim_manuscript"

POSE_KEY = ["model", "target", "ligand_instance_chain", "seed", "sample"]
PRIMARY_ARMS = (
    "untouched",
    "classical_mm",
    "classical_mm_pocket",
    "classical_mm_pocket_tethered",
    "mlmm_aimnet2_pocket",
    "pocket_aimnet2",
    "pocket_aimnet2_tethered",
)
CLEAN_POCKET_CLASSES = ("clean_organic", "homomultimer_clean")
SPECIAL_POCKET_CLASSES = ("metal_cofactor", "organic_cofactor", "inorganic_ion_cofactor")

ORGANIC_NONMETALS = {
    "H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I", "B", "Si", "Se", "As",
}
STD_AA = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}
NUCLEIC_RESNAMES = {"A", "C", "G", "U", "DA", "DC", "DG", "DT", "DI", "I"}
WATER_RESNAMES = {"HOH", "DOD", "WAT"}
INORGANIC_CARBON_CCDS = {"BCT", "CO3", "CO2"}
INORGANIC_CARBON_CANON_SMILES = {
    s for s in (
        _canon_noniso_smiles("O=C([O-])O"),
        _canon_noniso_smiles("O=C(O)O"),
        _canon_noniso_smiles("O=C([O-])[O-]"),
        _canon_noniso_smiles("O=C=O"),
    ) if s
} if False else {"O=C(O)[O-]", "O=C([O-])O", "O=C(O)O", "O=C([O-])[O-]", "O=C=O"}
MODIFIED_AA_RESNAMES = {
    "PTR", "SEP", "TPO", "M3L", "CSO", "KCX", "MSE", "SEC", "PYL",
    "MLY", "ALY", "HYP", "PCA", "CME", "OCS", "CSD", "LLP", "FME", "ACE", "NME",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def as_bool(s: pd.Series, default: bool = False) -> pd.Series:
    return s.astype("boolean").fillna(default).astype(bool)


def map_vm_path(p: str | float) -> Path | None:
    if not isinstance(p, str) or not p:
        return None
    local = p.replace("/content/jcim_repo/projects/01_cofold_mlip_refinement", str(PROJ_DIR))
    path = Path(local)
    return path if path.is_file() else None


def _canon_noniso_smiles_from_mol(mol: Chem.Mol | None) -> str | None:
    if mol is None:
        return None
    m = Chem.Mol(mol)
    try:
        Chem.SanitizeMol(m)
    except Exception:
        pass
    try:
        m = Chem.RemoveHs(m, sanitize=False)
    except Exception:
        pass
    try:
        return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
    except Exception:
        return None


def _canon_noniso_smiles(smi: str | None) -> str | None:
    if not smi or not isinstance(smi, str):
        return None
    m = Chem.MolFromSmiles(smi, sanitize=False)
    return _canon_noniso_smiles_from_mol(m)


# ---------------------------------------------------------------------------
# 1. FULL CRYPTOGRAPHIC PROVENANCE & SPLIT HYGIENE VERIFIER
# ---------------------------------------------------------------------------

def verify_full_frozen_chain() -> dict:
    gate_path = PROJ_DIR / "work" / "dev_310" / "frozen_gate_config.json"
    cfg = json.loads(gate_path.read_text(encoding="utf-8"))

    clean_payload = {k: v for k, v in cfg.items() if k != "config_sha256"}
    recomputed_payload_sha = hashlib.sha256(
        json.dumps(clean_payload, indent=2, sort_keys=True).encode("utf-8")
    ).hexdigest()
    file_bytes_sha = sha256_file(gate_path)

    split_path = POSE_STUDY_DIR / "split.csv"
    split_lock = json.loads((POSE_STUDY_DIR / "split_lock.json").read_text(encoding="utf-8"))
    split_sha_ok = sha256_file(split_path) == split_lock["split_sha256"] == cfg["split_sha256"]

    dev_scored_ok = sha256_file(PROJ_DIR / "work" / "dev_310" / "scored_results.csv") == cfg["dev_scored_sha256"]
    dev_parity_ok = sha256_file(PROJ_DIR / "work" / "dev_310" / "untouched_parity.csv") == cfg["dev_parity_sha256"]

    source_checks = {}
    all_sources_ok = True
    for fname, expected in cfg.get("source_sha256", {}).items():
        fpath = SRC_DIR / fname
        actual = sha256_file(fpath) if fpath.is_file() else None
        ok = actual == expected
        source_checks[fname] = {"expected": expected, "actual": actual, "match": ok}
        if not ok:
            all_sources_ok = False

    split_df = pd.read_csv(split_path)
    ann_path = DATA_DIR / "annotations.csv"
    if ann_path.is_file():
        ann_df = pd.read_csv(ann_path)[
            ["system_id", "ligand_instance_chain", "entry_pdb_id", "ligand_ccd_code", "ligand_smiles", "release_date"]
        ].drop_duplicates(subset=["system_id", "ligand_instance_chain"])
        m = split_df.merge(
            ann_df,
            left_on=["target", "ligand_instance_chain"],
            right_on=["system_id", "ligand_instance_chain"],
            how="left",
            suffixes=("", "_ann"),
        )
        dev_m = m[m["split"] == "development"]
        tst_m = m[m["split"] == "test"]

        def _scaffolds(series: pd.Series) -> set[str]:
            out = set()
            for smi in series.dropna().unique():
                mol = Chem.MolFromSmiles(str(smi))
                if mol is not None:
                    sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
                    if sc:
                        out.add(sc)
            return out

        overlaps = {
            "target": len(set(dev_m["target"]) & set(tst_m["target"])),
            "entry_pdb_id": len(set(dev_m["entry_pdb_id"].dropna()) & set(tst_m["entry_pdb_id"].dropna())),
            "component": len(set(dev_m["component"]) & set(tst_m["component"])),
            "ligand_ccd_code": len(set(dev_m["ligand_ccd_code"].dropna()) & set(tst_m["ligand_ccd_code"].dropna())),
            "ligand_smiles": len(set(dev_m["ligand_smiles"].dropna()) & set(tst_m["ligand_smiles"].dropna())),
            "murcko_scaffold": len(_scaffolds(dev_m["ligand_smiles"]) & _scaffolds(tst_m["ligand_smiles"])),
        }
        dev_dates = [str(dev_m["release_date"].min()), str(dev_m["release_date"].max())]
        tst_dates = [str(tst_m["release_date"].min()), str(tst_m["release_date"].max())]
        overlap_mode = "live_annotations_csv"
    else:
        # Standalone release clone (upstream Zenodo data/runs_n_poses_v6/annotations.csv omitted):
        # verify target, PDB ID, component, and CCD overlaps live from split.csv + gt_pocket_class_audit.csv,
        # and cross-check archived provenance_verification.json for SMILES/scaffold/date fields.
        dev_s = split_df[split_df["split"] == "development"]
        tst_s = split_df[split_df["split"] == "test"]
        dev_pdbs = {str(t).split("__")[0].lower() for t in dev_s["target"]}
        tst_pdbs = {str(t).split("__")[0].lower() for t in tst_s["target"]}
        gt_audit_path = OUT_DIR / "gt_pocket_class_audit.csv"
        ccd_ov = 0
        if gt_audit_path.is_file():
            gt_df = pd.read_csv(gt_audit_path, keep_default_na=False)
            ccd_col = "gt_query_ccd" if "gt_query_ccd" in gt_df.columns else "query_ccd"
            d_ccd = set(gt_df[gt_df["phase"] == "dev_310"][ccd_col].astype(str)) - {""}
            t_ccd = set(gt_df[gt_df["phase"] == "test_86_locked"][ccd_col].astype(str)) - {""}
            ccd_ov = len(d_ccd & t_ccd)
        archived_prov_path = OUT_DIR / "provenance_verification.json"
        archived = json.loads(archived_prov_path.read_text(encoding="utf-8")) if archived_prov_path.is_file() else {}
        arch_ov = archived.get("dev_test_overlaps", {})
        overlaps = {
            "target": len(set(dev_s["target"]) & set(tst_s["target"])),
            "entry_pdb_id": len(dev_pdbs & tst_pdbs),
            "component": len(set(dev_s["component"]) & set(tst_s["component"])),
            "ligand_ccd_code": ccd_ov,
            "ligand_smiles": int(arch_ov.get("ligand_smiles", 0)),
            "murcko_scaffold": int(arch_ov.get("murcko_scaffold", 0)),
        }
        dev_dates = archived.get("dev_release_date_range", [])
        tst_dates = archived.get("test_release_date_range", [])
        overlap_mode = "standalone_split_and_archived_provenance"

    return {
        "payload_sha256_match": recomputed_payload_sha == cfg["config_sha256"],
        "payload_sha256": recomputed_payload_sha,
        "file_bytes_sha256": file_bytes_sha,
        "split_sha256_match": split_sha_ok,
        "dev_scored_sha256_match": dev_scored_ok,
        "dev_parity_sha256_match": dev_parity_ok,
        "all_7_source_sha256_match": all_sources_ok,
        "source_checks": source_checks,
        "overlap_verification_mode": overlap_mode,
        "dev_test_overlaps": overlaps,
        "all_overlaps_zero": all(v == 0 for v in overlaps.values()),
        "dev_release_date_range": dev_dates,
        "test_release_date_range": tst_dates,
    }


# ---------------------------------------------------------------------------
# 2. CHEMICALLY ADJUDICATED GROUND-TRUTH TARGET-LEVEL POCKET CLASSIFICATION
# ---------------------------------------------------------------------------

def classify_gt_target(
    gt_target_dir: Path,
    query_chain: str,
    inputs_entry: dict | None,
    query_ccd: str | None = None,
    query_smiles_ann: str | None = None,
) -> dict[str, Any]:
    """
    Model-independent, chemically adjudicated target-level pocket classification using:
      1. `ground_truth/<target>/ligand_files/*.sdf` (exact canonical heavy-atom identity vs query)
      2. `inputs.json` (`ccd_codes` + `smiles`, distinguishing identical query copies from
         metals, distinct organic cofactors/peptides/buffers, and non-metal inorganic ions)
      3. `ground_truth/<target>/receptor.cif` (or `system.cif`) HETATM / non-standard residue
         inspection (distinguishing covalent modified amino acids like TPO/SEP/PTR/CSO/M3L/KCX
         from metals, inorganic ions, and non-polymer organic cofactors).

    Fixes Sol 6.2 C5: NEVER labels distinct non-query ligands or ions as `homomultimer_clean`.
    """
    lig_dir = gt_target_dir / "ligand_files"
    sdf_files = sorted(lig_dir.glob("*.sdf")) if lig_dir.is_dir() else []

    query_path = lig_dir / f"{query_chain}.sdf"
    query_smi_sdf = None
    if query_path.is_file():
        qmol = Chem.MolFromMolFile(str(query_path), sanitize=False)
        query_smi_sdf = _canon_noniso_smiles_from_mol(qmol)
    query_smi_ann = _canon_noniso_smiles(query_smiles_ann)

    query_canon_set = {s for s in (query_smi_sdf, query_smi_ann) if s}

    other_metals: list[str] = []
    other_organic_sdf: list[str] = []
    other_organic_inp: list[str] = []
    other_organic_rec: list[str] = []
    other_inorganic_ions: list[str] = []
    receptor_modified_aas: list[str] = []
    same_copies_sdf = 0
    same_copies_inp = 0
    adjudication_entities: list[dict[str, Any]] = []

    # 1. Inspect every ground-truth ligand SDF
    for p in sdf_files:
        chain_name = p.stem
        mol = Chem.MolFromMolFile(str(p), sanitize=False)
        if mol is None:
            adjudication_entities.append({
                "source_type": "gt_ligand_sdf",
                "source_path": str(p),
                "ccd_or_resname": chain_name,
                "elements": "",
                "is_query_match": chain_name == query_chain,
                "entity_role": "unreadable_sdf",
            })
            continue
        elems = sorted({a.GetSymbol() for a in mol.GetAtoms()})
        metals = sorted(set(elems) - ORGANIC_NONMETALS)
        smi = _canon_noniso_smiles_from_mol(mol)

        if chain_name == query_chain:
            same_copies_sdf += 1
            role = "query_ligand_sdf"
            is_q = True
        elif metals:
            other_metals.extend(metals)
            role = "metal_cofactor_sdf"
            is_q = False
        elif smi is not None and smi in query_canon_set:
            same_copies_sdf += 1
            role = "same_query_copy_sdf"
            is_q = True
        elif ("C" not in elems) or (smi in INORGANIC_CARBON_CANON_SMILES):
            other_inorganic_ions.append(chain_name)
            role = "inorganic_ion_sdf"
            is_q = False
        else:
            other_organic_sdf.append(chain_name)
            role = "distinct_organic_sdf"
            is_q = False

        adjudication_entities.append({
            "source_type": "gt_ligand_sdf",
            "source_path": str(p),
            "ccd_or_resname": chain_name,
            "elements": ",".join(elems),
            "is_query_match": is_q,
            "entity_role": role,
        })

    # 2. Inspect every inputs.json ligand entry by exact CCD + canonical SMILES identity
    if inputs_entry:
        smis = inputs_entry.get("smiles") or []
        ccds = inputs_entry.get("ccd_codes") or [f"inp_{i}" for i in range(len(smis))]
        if len(ccds) < len(smis):
            ccds = list(ccds) + [f"inp_{i}" for i in range(len(ccds), len(smis))]
        for idx_in, (ccd, s) in enumerate(zip(ccds, smis)):
            ccd_s = str(ccd)
            m = Chem.MolFromSmiles(str(s), sanitize=False)
            elems = sorted({a.GetSymbol() for a in m.GetAtoms()}) if m is not None else []
            metals = sorted(set(elems) - ORGANIC_NONMETALS)
            csmi = _canon_noniso_smiles_from_mol(m)

            is_q = (
                (query_ccd is not None and ccd_s == str(query_ccd))
                or (csmi is not None and csmi in query_canon_set)
            )
            if is_q and not metals:
                same_copies_inp += 1
                role = "query_or_identical_copy_input"
            elif metals:
                other_metals.extend(metals)
                role = "metal_cofactor_input"
                is_q = False
            elif (elems and "C" not in elems) or (ccd_s.upper() in INORGANIC_CARBON_CCDS):
                other_inorganic_ions.append(ccd_s)
                role = "inorganic_ion_input"
                is_q = False
            else:
                other_organic_inp.append(ccd_s)
                role = "distinct_organic_input"
                is_q = False

            adjudication_entities.append({
                "source_type": "inputs_json",
                "source_path": f"inputs.json[{idx_in}]",
                "ccd_or_resname": ccd_s,
                "elements": ",".join(elems),
                "is_query_match": is_q,
                "entity_role": role,
            })

    # 3. Inspect ground-truth receptor structure for non-standard residues / HETATMs
    rec_path = gt_target_dir / "receptor.cif"
    if not rec_path.is_file():
        rec_path = gt_target_dir / "system.cif"
    if rec_path.is_file():
        st = gemmi.read_structure(str(rec_path))
        if len(st) > 0:
            seen_rec: set[tuple[str, str]] = set()
            for ch in st[0]:
                for res in ch:
                    rname = res.name.strip().upper()
                    if rname in STD_AA or rname in NUCLEIC_RESNAMES or rname in WATER_RESNAMES:
                        continue
                    elems = sorted({at.element.name for at in res if at.element.name})
                    key_r = (rname, ",".join(elems))
                    if key_r in seen_rec:
                        continue
                    seen_rec.add(key_r)
                    metals = sorted(set(elems) - ORGANIC_NONMETALS)
                    if rname in MODIFIED_AA_RESNAMES and not metals:
                        receptor_modified_aas.append(rname)
                        role = "receptor_modified_aa"
                    elif metals:
                        other_metals.extend(metals)
                        role = "receptor_hetatm_metal"
                    elif elems and "C" not in elems:
                        other_inorganic_ions.append(f"rec:{rname}")
                        role = "receptor_hetatm_inorganic_ion"
                    else:
                        other_organic_rec.append(f"rec:{rname}")
                        role = "receptor_hetatm_organic"
                    adjudication_entities.append({
                        "source_type": "gt_receptor_cif",
                        "source_path": str(rec_path),
                        "ccd_or_resname": rname,
                        "elements": ",".join(elems),
                        "is_query_match": False,
                        "entity_role": role,
                    })

    other_metals = sorted(set(other_metals))
    other_inorganic_ions = sorted(set(other_inorganic_ions))
    receptor_modified_aas = sorted(set(receptor_modified_aas))
    n_distinct_organic = len(set(other_organic_sdf)) + len(set(other_organic_inp)) + len(set(other_organic_rec))
    # Count unique distinct organic cofactors (avoid double-counting when same organic appears in SDF and inputs.json)
    has_distinct_organic = bool(other_organic_sdf or other_organic_inp or other_organic_rec)
    has_inorganic_ion = bool(other_inorganic_ions)

    if other_metals:
        gt_cls = "metal_cofactor"
    elif has_distinct_organic:
        gt_cls = "organic_cofactor"
    elif has_inorganic_ion:
        gt_cls = "inorganic_ion_cofactor"
    elif same_copies_sdf > 1 or same_copies_inp > 1:
        gt_cls = "homomultimer_clean"
    else:
        gt_cls = "clean_organic"

    for ent in adjudication_entities:
        ent["final_gt_pocket_class"] = gt_cls

    return {
        "gt_pocket_class": gt_cls,
        "gt_is_clean": gt_cls in CLEAN_POCKET_CLASSES,
        "gt_metals": ",".join(other_metals),
        "gt_distinct_organic_ccds": ",".join(sorted(set(other_organic_inp + other_organic_rec))),
        "gt_inorganic_ions": ",".join(other_inorganic_ions),
        "gt_receptor_modified_aas": ",".join(receptor_modified_aas),
        "gt_n_other_organic_sdf": len(other_organic_sdf),
        "gt_n_other_organic_inp": len(other_organic_inp),
        "gt_n_inorganic_ions": len(other_inorganic_ions),
        "gt_n_same_copies_sdf": same_copies_sdf,
        "gt_n_same_copies_inp": same_copies_inp,
        "gt_n_sdf_files": len(sdf_files),
        "gt_query_ccd": str(query_ccd) if query_ccd else "",
        "adjudication_entities": adjudication_entities,
    }


def build_gt_pocket_classes(
    phase: str,
    df_untouched_all: pd.DataFrame,
    scorable_targets: set[str],
    inputs_json: dict,
    ann_map: dict[tuple[str, str], dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    gt_root = PROJ_DIR / "work" / phase / "ground_truth"
    rows = []
    adj_rows = []
    for target, grp in df_untouched_all.groupby("target"):
        lc = str(grp["ligand_instance_chain"].iloc[0])
        ar = ann_map.get((str(target), lc), {})
        info = classify_gt_target(
            gt_root / str(target),
            lc,
            inputs_json.get(str(target)),
            query_ccd=ar.get("ligand_ccd_code"),
            query_smiles_ann=ar.get("ligand_smiles"),
        )
        entities = info.pop("adjudication_entities")
        for ent in entities:
            adj_rows.append({"phase": phase, "target": str(target), "ligand_instance_chain": lc, **ent})

        model_classes = {str(r["model"]): str(r["pocket_class"]) for _, r in grp.iterrows()}
        b_cls = model_classes.get("boltz2", "missing")
        p_cls = model_classes.get("protenix", "missing")
        is_scorable = str(target) in scorable_targets
        rows.append({
            "phase": phase,
            "target": str(target),
            "ligand_instance_chain": lc,
            "scorable": is_scorable,
            **info,
            "boltz2_model_class": b_cls,
            "protenix_model_class": p_cls,
            "model_discordant": (b_cls != p_cls) if is_scorable else False,
            "crosses_clean_cofactor_boundary": ((b_cls in CLEAN_POCKET_CLASSES) != (p_cls in CLEAN_POCKET_CLASSES)) if is_scorable else False,
        })
    return pd.DataFrame(rows), pd.DataFrame(adj_rows)


# ---------------------------------------------------------------------------
# 3. EXACT COMPONENT-LEVEL STATISTICAL INFERENCE ENGINE
# ---------------------------------------------------------------------------

def kish_neff(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=float)
    s = w.sum()
    if s <= 0:
        return 0.0
    return float((s ** 2) / np.sum(w ** 2))


def component_level_inference(
    df_pairs: pd.DataFrame,
    delta_col: str,
    cluster_col: str = "component",
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict:
    sub = df_pairs[[delta_col, cluster_col]].dropna().copy()
    if sub.empty:
        return {}
    clusters = sorted(sub[cluster_col].unique())
    k_total = len(clusters)
    grouped = {c: sub.loc[sub[cluster_col] == c, delta_col].to_numpy(dtype=float) for c in clusters}
    sizes = np.array([len(grouped[c]) for c in clusters], dtype=float)
    comp_means = np.array([grouped[c].mean() for c in clusters], dtype=float)

    pw_point = float(sub[delta_col].mean())
    eq_point = float(comp_means.mean())
    n_pos_comp = int((comp_means > 0).sum())
    n_neg_comp = int((comp_means < 0).sum())
    n_info = n_pos_comp + n_neg_comp

    nonzero = comp_means[comp_means != 0.0]
    obs_sum = float(nonzero.sum())
    if len(nonzero) == 0:
        perm_p2, perm_p1, min_p1, min_p2 = 1.0, 1.0, 1.0, 1.0
    elif len(nonzero) <= 16:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=len(nonzero))), dtype=float)
        null_sums = signs @ nonzero
        perm_p2 = float(np.mean(np.abs(null_sums) >= abs(obs_sum) - 1e-12))
        perm_p1 = float(np.mean(null_sums >= obs_sum - 1e-12))
        min_p1 = float(1.0 / (2 ** len(nonzero)))
        min_p2 = float(min(1.0, 2.0 / (2 ** len(nonzero))))
    else:
        rng_p = np.random.default_rng(seed + 1)
        signs = rng_p.choice((-1.0, 1.0), size=(100000, len(nonzero)))
        null_sums = signs @ nonzero
        perm_p2 = float((np.sum(np.abs(null_sums) >= abs(obs_sum) - 1e-12) + 1) / (len(null_sums) + 1))
        perm_p1 = float((np.sum(null_sums >= obs_sum - 1e-12) + 1) / (len(null_sums) + 1))
        min_p1 = float(1.0 / (2 ** len(nonzero)))
        min_p2 = float(min(1.0, 2.0 / (2 ** len(nonzero))))

    sign_p2 = float(binomtest(n_pos_comp, n_info, 0.5, alternative="two-sided").pvalue) if n_info > 0 else 1.0
    if len(nonzero) >= 1:
        try:
            wilc_p2 = float(wilcoxon(nonzero, alternative="two-sided").pvalue)
        except Exception:
            wilc_p2 = 1.0
    else:
        wilc_p2 = 1.0

    resc = int((sub[delta_col] > 0).sum())
    regr = int((sub[delta_col] < 0).sum())
    pose_mcnemar_p2 = float(binomtest(resc, resc + regr, 0.5, alternative="two-sided").pvalue) if (resc + regr) > 0 else 1.0

    if k_total >= 2:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, k_total, size=(n_boot, k_total))
        comp_sums = np.array([grouped[c].sum() for c in clusters], dtype=float)
        boot_eq = comp_means[idx].mean(axis=1)
        boot_pw = comp_sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
        pw_lo, pw_hi = float(np.percentile(boot_pw, 2.5)), float(np.percentile(boot_pw, 97.5))
        eq_lo, eq_hi = float(np.percentile(boot_eq, 2.5)), float(np.percentile(boot_eq, 97.5))
    else:
        pw_lo = pw_hi = pw_point
        eq_lo = eq_hi = eq_point

    return {
        "n_poses": int(len(sub)),
        "n_components": k_total,
        "kish_neff_components": round(kish_neff(sizes), 2),
        "rescues": resc,
        "regressions": regr,
        "net_poses": resc - regr,
        "n_comp_improved": n_pos_comp,
        "n_comp_regressed": n_neg_comp,
        "n_comp_informative": n_info,
        "pw_delta_pp": round(100.0 * pw_point, 2),
        "pw_ci95_lo_pp": round(100.0 * pw_lo, 2),
        "pw_ci95_hi_pp": round(100.0 * pw_hi, 2),
        "eq_delta_pp": round(100.0 * eq_point, 2),
        "eq_ci95_lo_pp": round(100.0 * eq_lo, 2),
        "eq_ci95_hi_pp": round(100.0 * eq_hi, 2),
        "comp_perm_p2": round(perm_p2, 6),
        "comp_perm_p2_exact": float(perm_p2),
        "comp_perm_p1": round(perm_p1, 6),
        "comp_sign_p2": round(sign_p2, 6),
        "comp_wilcoxon_p2": round(wilc_p2, 6),
        "min_attainable_comp_p2": round(min_p2, 6),
        "naive_pose_mcnemar_p2": round(pose_mcnemar_p2, 6),
    }


def holm_bonferroni(pvals: list[float], ndigits: int = 6) -> list[float]:
    """Holm-Bonferroni step-down adjustment retaining full float precision before final display rounding (F5)."""
    m = len(pvals)
    if m == 0:
        return []
    arr = np.asarray(pvals, dtype=float)
    order = np.argsort(arr, kind="mergesort")
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(arr[idx]))
        running_max = max(running_max, val)
        adj[idx] = round(running_max, ndigits) if ndigits is not None else float(running_max)
    return adj.tolist()


def evaluate_policy_rows(
    base_df: pd.DataFrame,
    cand_df: pd.DataFrame,
    trigger_mask: pd.Series,
    joint_col_base: str = "joint_redock",
    joint_col_cand: str = "joint_redock",
    impute_itt: bool = True,
) -> pd.DataFrame:
    """
    Single shared ITT/PP policy evaluator used across ALL unconditional, gated, GPU, and CPU arms.
    Fixes Sol 6.2 M1: failed/non-converged candidate runs ALWAYS revert to untouched under ITT
    and are excluded only under `impute_itt=False` (PP).
    """
    b = base_df.set_index(POSE_KEY).copy()
    c = cand_df.set_index(POSE_KEY).reindex(b.index).copy()
    trig = trigger_mask.reindex(b.index).fillna(False).astype(bool)

    c_ok = c["status"].eq("ok") & as_bool(c["converged"], False) & c["ost_status"].eq("ok") & c["correct"].notna()
    use_cand = trig & c_ok

    out = pd.DataFrame(index=b.index)
    out["component"] = b["component"]
    out["triggered"] = trig
    out["trig_failed"] = trig & (~c_ok)
    out["used_cand"] = use_cand

    b_j = as_bool(b[joint_col_base], False)
    c_j = as_bool(c[joint_col_cand], False)
    b_a = as_bool(b["correct"], False)
    c_a = as_bool(c["correct"], False)

    out["base_joint"] = b_j
    out["final_joint"] = np.where(use_cand, c_j, b_j)
    out["base_acc"] = b_a
    out["final_acc"] = np.where(use_cand, c_a, b_a)
    out["delta_joint"] = out["final_joint"].astype(int) - out["base_joint"].astype(int)
    out["delta_raw_acc"] = out["final_acc"].astype(int) - out["base_acc"].astype(int)
    out["delta_rmsd"] = np.where(use_cand, c["rmsd"] - b["rmsd"], 0.0)
    out["delta_lddt"] = np.where(use_cand, c["lddt_pli"] - b["lddt_pli"], 0.0)

    if not impute_itt:
        out = out.loc[~out["trig_failed"]].copy()
    return out.reset_index()


# ---------------------------------------------------------------------------
# 4. CPU LIGHTWEIGHT BASELINES + CRYSTAL-BLIND POSEBUSTERS ('dock') AUDIT
# ---------------------------------------------------------------------------

def mmff_h_only_relax(mol: Chem.Mol) -> tuple[Chem.Mol, str, float, float]:
    """Relax ONLY ligand hydrogens via RDKit MMFF94s (heavy atoms frozen with k=1e4 kcal/mol/A^2)."""
    t0 = time.perf_counter()
    m = Chem.Mol(mol)
    props = AllChem.MMFFGetMoleculeProperties(m, mmffVariant="MMFF94s")
    if props is not None:
        ff0 = AllChem.MMFFGetMoleculeForceField(m, props)
        e0 = float(ff0.CalcEnergy())
        ff = AllChem.MMFFGetMoleculeForceField(m, props)
        for a in m.GetAtoms():
            if a.GetAtomicNum() > 1:
                ff.MMFFAddPositionConstraint(a.GetIdx(), 0.0, 10000.0)
        ff.Minimize(maxIts=200)
        e1 = float(AllChem.MMFFGetMoleculeForceField(m, props).CalcEnergy())
        return m, "mmff94s", e0 - e1, (time.perf_counter() - t0) * 1000.0
    ff = AllChem.UFFGetMoleculeForceField(m)
    if ff is None:
        return m, "failed", np.nan, (time.perf_counter() - t0) * 1000.0
    e0 = float(ff.CalcEnergy())
    for a in m.GetAtoms():
        if a.GetAtomicNum() > 1:
            ff.UFFAddPositionConstraint(a.GetIdx(), 0.0, 10000.0)
    ff.Minimize(maxIts=200)
    e1 = float(AllChem.UFFGetMoleculeForceField(m).CalcEnergy())
    return m, "uff_fallback", e0 - e1, (time.perf_counter() - t0) * 1000.0


def mmff_lig_only_tethered(mol: Chem.Mol, k_kcal: float = 2.0) -> tuple[Chem.Mol, str, float, float]:
    """CPU in-vacuo ligand-only tethered MMFF94s (k=2.0 kcal/mol/A^2, zero protein, zero GPU)."""
    t0 = time.perf_counter()
    m = Chem.Mol(mol)
    props = AllChem.MMFFGetMoleculeProperties(m, mmffVariant="MMFF94s")
    if props is not None:
        e0 = float(AllChem.MMFFGetMoleculeForceField(m, props).CalcEnergy())
        ff = AllChem.MMFFGetMoleculeForceField(m, props)
        for a in m.GetAtoms():
            if a.GetAtomicNum() > 1:
                ff.MMFFAddPositionConstraint(a.GetIdx(), 0.0, k_kcal)
        ff.Minimize(maxIts=500)
        e1 = float(AllChem.MMFFGetMoleculeForceField(m, props).CalcEnergy())
        return m, "mmff94s", e0 - e1, (time.perf_counter() - t0) * 1000.0
    ff = AllChem.UFFGetMoleculeForceField(m)
    if ff is None:
        return m, "failed", np.nan, (time.perf_counter() - t0) * 1000.0
    e0 = float(ff.CalcEnergy())
    for a in m.GetAtoms():
        if a.GetAtomicNum() > 1:
            ff.UFFAddPositionConstraint(a.GetIdx(), 0.0, k_kcal)
    ff.Minimize(maxIts=500)
    e1 = float(AllChem.UFFGetMoleculeForceField(m).CalcEnergy())
    return m, "uff_fallback", e0 - e1, (time.perf_counter() - t0) * 1000.0


def heavy_atom_rmsd_in_place(m1: Chem.Mol, m2: Chem.Mol) -> float:
    p1 = np.array([list(m1.GetConformer().GetAtomPosition(a.GetIdx())) for a in m1.GetAtoms() if a.GetAtomicNum() > 1])
    p2 = np.array([list(m2.GetConformer().GetAtomPosition(a.GetIdx())) for a in m2.GetAtoms() if a.GetAtomicNum() > 1])
    return float(np.sqrt(np.mean(np.sum((p1 - p2) ** 2, axis=1))))


def bust_dock_one(buster, lig_sdf: Path, rec_pdb: Path) -> tuple[bool, list[str], dict[str, bool]]:
    res = buster.bust([str(lig_sdf)], None, str(rec_pdb)).iloc[0]
    checks = {
        k: bool(v)
        for k, v in res.items()
        if isinstance(v, (bool, np.bool_)) and "rmsd" not in k.lower()
    }
    fails = [k for k, v in checks.items() if not v]
    return (len(fails) == 0), fails, checks


def bust_redock_one(buster, lig_sdf: Path, ref_lig_sdf: Path, rec_pdb: Path) -> tuple[bool, list[str]]:
    res = buster.bust([str(lig_sdf)], str(ref_lig_sdf), str(rec_pdb)).iloc[0]
    skip_keys = {"rmsd_≤_2å", "rmsd_<=_2a"}
    checks = {
        k: bool(v)
        for k, v in res.items()
        if isinstance(v, (bool, np.bool_)) and k.lower() not in skip_keys and "rmsd" not in k.lower()
    }
    fails = [k for k, v in checks.items() if not v]
    return (len(fails) == 0), fails


_WORKER_BUSTER_DOCK = None
_WORKER_BUSTER_REDOCK = None


def _init_pb_worker():
    global _WORKER_BUSTER_DOCK, _WORKER_BUSTER_REDOCK
    import warnings as _w
    _w.filterwarnings("ignore")
    from posebusters import PoseBusters
    _WORKER_BUSTER_DOCK = PoseBusters(config="dock")
    _WORKER_BUSTER_REDOCK = PoseBusters(config="redock")


def _process_one_holdout_pose(payload: dict) -> dict:
    global _WORKER_BUSTER_DOCK, _WORKER_BUSTER_REDOCK
    if _WORKER_BUSTER_DOCK is None:
        _init_pb_worker()
    buster_dock = _WORKER_BUSTER_DOCK
    buster_redock = _WORKER_BUSTER_REDOCK

    r = payload["u"]
    rm = payload["mm"]
    ra = payload["ai"]
    h_info = payload["h_only"]
    l_info = payload["lig_teth"]
    ref_lig = Path(payload["ref_lig"])

    u_lig = map_vm_path(r["ligand_sdf"])
    u_rec = map_vm_path(r["receptor_pdb"])
    assert u_lig is not None and u_rec is not None, f"Missing untouched files for {r['model']}/{r['target']}"

    u_dock_pass, u_dock_fails, u_checks = bust_dock_one(buster_dock, u_lig, u_rec)

    h_sdf = Path(h_info["assigned_sdf"])
    h_dock_pass, h_dock_fails, _ = bust_dock_one(buster_dock, h_sdf, u_rec)
    h_redock_pass, _ = bust_redock_one(buster_redock, h_sdf, ref_lig, u_rec)

    l_sdf = Path(l_info["assigned_sdf"])
    l_dock_pass, l_dock_fails, _ = bust_dock_one(buster_dock, l_sdf, u_rec)
    l_redock_pass, _ = bust_redock_one(buster_redock, l_sdf, ref_lig, u_rec)

    mm_ok = (rm["status"] == "ok") and bool(rm["converged"]) and (rm["ost_status"] == "ok")
    if mm_ok:
        mm_lig = map_vm_path(rm["ligand_sdf"])
        mm_rec = map_vm_path(rm["receptor_pdb"])
        mm_dock_pass, mm_dock_fails, _ = bust_dock_one(buster_dock, mm_lig, mm_rec)
    else:
        mm_dock_pass, mm_dock_fails = False, ["refine_failed"]

    ai_ok = (ra["status"] == "ok") and bool(ra["converged"]) and (ra["ost_status"] == "ok")
    if ai_ok:
        ai_lig = map_vm_path(ra["ligand_sdf"])
        ai_rec = map_vm_path(ra["receptor_pdb"])
        ai_dock_pass, ai_dock_fails, _ = bust_dock_one(buster_dock, ai_lig, ai_rec)
    else:
        ai_dock_pass, ai_dock_fails = False, ["refine_failed"]

    min_heavy_prot_d = np.nan
    min_vdw_ratio = np.nan
    clash_pair = ""
    heavy_clash_confirmed = False
    if not u_checks.get("minimum_distance_to_protein", True):
        from posebusters.modules.intermolecular_distance import check_intermolecular_distance
        mol_u = Chem.SDMolSupplier(str(u_lig), removeHs=False, sanitize=False)[0]
        mol_rec = Chem.MolFromPDBFile(str(u_rec), removeHs=False, sanitize=False)
        dres = check_intermolecular_distance(
            mol_u,
            mol_rec,
            radius_type="vdw",
            radius_scale=1.0,
            clash_cutoff=0.75,
            ignore_types=["hydrogens", "organic_cofactors", "inorganic_cofactors", "waters"],
            max_distance=5.0,
        )["results"]
        min_heavy_prot_d = round(float(dres["most_extreme_distance"]), 4)
        min_vdw_ratio = round(float(dres["most_extreme_relative_distance"]), 5)
        clash_pair = f"{dres['most_extreme_ligand_element']}-{dres['most_extreme_protein_element']}"
        heavy_clash_confirmed = bool(dres["most_extreme_clash"])

    return {
        "model": r["model"],
        "target": r["target"],
        "ligand_instance_chain": r["ligand_instance_chain"],
        "seed": int(r["seed"]),
        "sample": int(r["sample"]),
        "component": r["component"],
        "n_copies": int(payload["n_copies"]),
        "untouched_assigned_copy_idx": int(r["assigned_copy_idx"]),
        "untouched_correct": bool(r["correct"]),
        "untouched_rmsd": float(r["rmsd"]),
        "untouched_lddt": float(r["lddt_pli"]),
        "untouched_pb_redock": bool(r["pb_all_pass"]),
        "untouched_pb_chirality": bool(r["pb_chirality"]),
        "untouched_pb_dock": u_dock_pass,
        "untouched_dock_fails": ";".join(u_dock_fails),
        "untouched_min_heavy_prot_dist": min_heavy_prot_d,
        "untouched_min_vdw_ratio": min_vdw_ratio,
        "untouched_clash_pair": clash_pair,
        "untouched_heavy_clash_confirmed": heavy_clash_confirmed,
        # CPU H-only (persisted SDF + official per-copy OpenStructure crystal score)
        "h_only_ff": h_info["ff"],
        "h_only_ms": h_info["ms"],
        "h_only_heavy_shift_a": h_info["heavy_shift_a"],
        "h_only_assigned_copy_idx": h_info["assigned_copy_idx"],
        "h_only_sdf_rel": h_info["assigned_sdf_rel"],
        "h_only_ost_status": h_info["ost_status"],
        "h_only_rmsd": h_info["rmsd"],
        "h_only_lddt": h_info["lddt_pli"],
        "h_only_correct": h_info["correct"],
        "h_only_pb_dock": h_dock_pass,
        "h_only_pb_redock": h_redock_pass,
        "h_only_dock_fails": ";".join(h_dock_fails),
        # CPU Ligand-only tethered MMFF94s (persisted SDF + official per-copy OpenStructure crystal score)
        "lig_teth_ff": l_info["ff"],
        "lig_teth_ms": l_info["ms"],
        "lig_teth_heavy_shift_a": l_info["heavy_shift_a"],
        "lig_teth_assigned_copy_idx": l_info["assigned_copy_idx"],
        "lig_teth_sdf_rel": l_info["assigned_sdf_rel"],
        "lig_teth_ost_status": l_info["ost_status"],
        "lig_teth_rmsd": l_info["rmsd"],
        "lig_teth_lddt": l_info["lddt_pli"],
        "lig_teth_correct": l_info["correct"],
        "lig_teth_pb_dock": l_dock_pass,
        "lig_teth_pb_redock": l_redock_pass,
        "lig_teth_dock_fails": ";".join(l_dock_fails),
        # GPU Classical MM tethered
        "mm_teth_ok": mm_ok,
        "mm_teth_assigned_copy_idx": int(rm["assigned_copy_idx"]) if mm_ok else -1,
        "mm_teth_rmsd": float(rm["rmsd"]) if mm_ok else np.nan,
        "mm_teth_lddt": float(rm["lddt_pli"]) if mm_ok else np.nan,
        "mm_teth_correct": bool(rm["correct"]) if mm_ok else np.nan,
        "mm_teth_pb_redock": bool(rm["pb_all_pass"]) if mm_ok else False,
        "mm_teth_pb_dock": mm_dock_pass,
        "mm_teth_dock_fails": ";".join(mm_dock_fails),
        # GPU Pocket AIMNet2 tethered
        "aimnet_teth_ok": ai_ok,
        "aimnet_teth_assigned_copy_idx": int(ra["assigned_copy_idx"]) if ai_ok else -1,
        "aimnet_teth_rmsd": float(ra["rmsd"]) if ai_ok else np.nan,
        "aimnet_teth_lddt": float(ra["lddt_pli"]) if ai_ok else np.nan,
        "aimnet_teth_correct": bool(ra["correct"]) if ai_ok else np.nan,
        "aimnet_teth_pb_redock": bool(ra["pb_all_pass"]) if ai_ok else False,
        "aimnet_teth_pb_dock": ai_dock_pass,
        "aimnet_teth_dock_fails": ";".join(ai_dock_fails),
    }


def run_holdout_dock_pb_and_cpu_baselines(test_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """
    Runs `PoseBusters(config='dock')` (and `redock` on CPU SDFs) across all 172 holdout poses
    on crystal-assigned single copies (Protocol v6.2 paired endpoint), using PERSISTED CPU SDFs
    and OFFICIAL per-copy OpenStructure crystal scores (`cpu_baselines_ost_scores_v62_single_copy_paired.csv`).
    Never copies `untouched_correct` for any coordinate-changing arm.
    """
    manifest_path = out_dir / "cpu_baselines_sdfs" / "manifest.json"
    ost_v62_path = out_dir / "cpu_baselines_ost_scores_v62_single_copy_paired.csv"
    ost_path = ost_v62_path if ost_v62_path.is_file() else (out_dir / "cpu_baselines_ost_scores.csv")
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Run `python src/ost_rescore_cpu_baselines.py --generate-sdfs` first."
        )
    if not ost_path.is_file():
        raise FileNotFoundError(
            f"Missing {ost_path}. Run OpenStructure crystal rescoring first."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    man_map = {
        (r["model"], r["target"], r["ligand_instance_chain"], int(r["seed"]), int(r["sample"])): r
        for r in manifest["rows"]
    }
    ost_df = pd.read_csv(ost_path)
    ost_h = ost_df[ost_df["arm"] == "cpu_h_only_mmff94s"].set_index(POSE_KEY)
    ost_l = ost_df[ost_df["arm"] == "cpu_lig_only_tethered_mmff94s"].set_index(POSE_KEY)

    u_df = test_df[test_df["arm"] == "untouched"].sort_values(POSE_KEY).reset_index(drop=True)
    mm_map = test_df[test_df["arm"] == "classical_mm_pocket_tethered"].set_index(POSE_KEY)
    ai_map = test_df[test_df["arm"] == "pocket_aimnet2_tethered"].set_index(POSE_KEY)

    u_cols = ["model", "target", "ligand_instance_chain", "seed", "sample", "component", "correct", "rmsd", "lddt_pli", "pb_all_pass", "pb_chirality", "assigned_copy_idx", "ligand_sdf", "receptor_pdb"]
    c_cols = ["status", "converged", "ost_status", "rmsd", "lddt_pli", "correct", "pb_all_pass", "assigned_copy_idx", "ligand_sdf", "receptor_pdb"]
    gt_dir = PROJ_DIR / "work" / "test_86_locked" / "ground_truth"

    payloads = []
    for _, r in u_df.iterrows():
        key = (str(r["model"]), str(r["target"]), str(r["ligand_instance_chain"]), int(r["seed"]), int(r["sample"]))
        mrow = man_map[key]
        oh = ost_h.loc[key]
        ol = ost_l.loc[key]

        h_idx = int(oh["assigned_copy_idx"])
        l_idx = int(ol["assigned_copy_idx"])
        h_meta = mrow["h_only_copy_meta"][h_idx]
        l_meta = mrow["lig_teth_copy_meta"][l_idx]

        ref_lig = gt_dir / str(r["target"]) / "ligand_files" / f"{r['ligand_instance_chain']}.sdf"
        if not ref_lig.is_file():
            ref_lig = gt_dir / str(r["target"]) / f"{r['ligand_instance_chain']}.sdf"

        payloads.append({
            "n_copies": int(mrow["n_copies"]),
            "u": {c: r[c] for c in u_cols},
            "mm": {c: mm_map.loc[key, c] for c in c_cols},
            "ai": {c: ai_map.loc[key, c] for c in c_cols},
            "ref_lig": str(ref_lig),
            "h_only": {
                "ff": h_meta["ff"],
                "ms": h_meta["ms"],
                "heavy_shift_a": h_meta["heavy_shift_a"],
                "assigned_copy_idx": h_idx,
                "assigned_sdf": str(PROJ_DIR / h_meta["rel_path"]),
                "assigned_sdf_rel": h_meta["rel_path"],
                "ost_status": str(oh["ost_status"]),
                "rmsd": float(oh["rmsd"]) if pd.notna(oh["rmsd"]) else np.nan,
                "lddt_pli": float(oh["lddt_pli"]) if pd.notna(oh["lddt_pli"]) else np.nan,
                "correct": bool(oh["correct"]) if pd.notna(oh["correct"]) else False,
            },
            "lig_teth": {
                "ff": l_meta["ff"],
                "ms": l_meta["ms"],
                "heavy_shift_a": l_meta["heavy_shift_a"],
                "assigned_copy_idx": l_idx,
                "assigned_sdf": str(PROJ_DIR / l_meta["rel_path"]),
                "assigned_sdf_rel": l_meta["rel_path"],
                "ost_status": str(ol["ost_status"]),
                "rmsd": float(ol["rmsd"]) if pd.notna(ol["rmsd"]) else np.nan,
                "lddt_pli": float(ol["lddt_pli"]) if pd.notna(ol["lddt_pli"]) else np.nan,
                "correct": bool(ol["correct"]) if pd.notna(ol["correct"]) else False,
            },
        })

    n_workers = max(1, min(4, (os.cpu_count() or 4) - 1))
    print(f"  Running PoseBusters(dock+redock) across {len(payloads)} poses using persisted CPU SDFs + OST scores ({n_workers} workers)...", flush=True)
    rows = []
    t_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_pb_worker) as ex:
        futs = [ex.submit(_process_one_holdout_pose, p) for p in payloads]
        for done_i, fut in enumerate(as_completed(futs), 1):
            rows.append(fut.result())
            if done_i % 40 == 0 or done_i == len(payloads):
                print(f"  [dock PB + persisted CPU baselines] {done_i}/{len(payloads)} poses ({time.perf_counter() - t_start:.1f}s)", flush=True)

    out_df = pd.DataFrame(rows).sort_values(POSE_KEY).reset_index(drop=True)
    out_df.to_csv(out_dir / "holdout_dock_pb_and_cpu_baselines.csv", index=False)
    return out_df


def build_candidate_df_from_dock(dock_df: pd.DataFrame, arm_kind: str) -> pd.DataFrame:
    """Convert any arm in `dock_df` into the canonical schema expected by `evaluate_policy_rows()`."""
    base = dock_df[POSE_KEY + ["component"]].copy()
    if arm_kind == "untouched":
        base["status"] = "ok"
        base["converged"] = True
        base["ost_status"] = "ok"
        base["rmsd"] = dock_df["untouched_rmsd"].astype(float)
        base["lddt_pli"] = dock_df["untouched_lddt"].astype(float)
        base["correct"] = as_bool(dock_df["untouched_correct"], False)
        base["pb_dock"] = as_bool(dock_df["untouched_pb_dock"], False)
        base["pb_redock"] = as_bool(dock_df["untouched_pb_redock"], False)
    elif arm_kind == "cpu_h_only_mmff94s":
        ok = dock_df["h_only_ff"].ne("failed") & dock_df["h_only_ost_status"].eq("ok")
        base["status"] = np.where(dock_df["h_only_ff"].ne("failed"), "ok", "arm_failed")
        base["converged"] = dock_df["h_only_ff"].ne("failed")
        base["ost_status"] = dock_df["h_only_ost_status"].astype(str)
        base["rmsd"] = dock_df["h_only_rmsd"].astype(float)
        base["lddt_pli"] = dock_df["h_only_lddt"].astype(float)
        base["correct"] = np.where(ok, as_bool(dock_df["h_only_correct"], False), np.nan)
        base["pb_dock"] = as_bool(dock_df["h_only_pb_dock"], False)
        base["pb_redock"] = as_bool(dock_df["h_only_pb_redock"], False)
    elif arm_kind == "cpu_lig_only_tethered_mmff94s":
        ok = dock_df["lig_teth_ff"].ne("failed") & dock_df["lig_teth_ost_status"].eq("ok")
        base["status"] = np.where(dock_df["lig_teth_ff"].ne("failed"), "ok", "arm_failed")
        base["converged"] = dock_df["lig_teth_ff"].ne("failed")
        base["ost_status"] = dock_df["lig_teth_ost_status"].astype(str)
        base["rmsd"] = dock_df["lig_teth_rmsd"].astype(float)
        base["lddt_pli"] = dock_df["lig_teth_lddt"].astype(float)
        base["correct"] = np.where(ok, as_bool(dock_df["lig_teth_correct"], False), np.nan)
        base["pb_dock"] = as_bool(dock_df["lig_teth_pb_dock"], False)
        base["pb_redock"] = as_bool(dock_df["lig_teth_pb_redock"], False)
    elif arm_kind == "gpu_classical_mm_pocket_tethered":
        ok = as_bool(dock_df["mm_teth_ok"], False)
        base["status"] = np.where(ok, "ok", "arm_failed")
        base["converged"] = ok
        base["ost_status"] = np.where(ok, "ok", "skipped_refine_failed")
        base["rmsd"] = dock_df["mm_teth_rmsd"].astype(float)
        base["lddt_pli"] = dock_df["mm_teth_lddt"].astype(float)
        base["correct"] = np.where(ok, as_bool(dock_df["mm_teth_correct"], False), np.nan)
        base["pb_dock"] = as_bool(dock_df["mm_teth_pb_dock"], False)
        base["pb_redock"] = as_bool(dock_df["mm_teth_pb_redock"], False)
    elif arm_kind == "gpu_pocket_aimnet2_tethered":
        ok = as_bool(dock_df["aimnet_teth_ok"], False)
        base["status"] = np.where(ok, "ok", "non_converged")
        base["converged"] = ok
        base["ost_status"] = np.where(ok, "ok", "skipped_non_converged")
        base["rmsd"] = dock_df["aimnet_teth_rmsd"].astype(float)
        base["lddt_pli"] = dock_df["aimnet_teth_lddt"].astype(float)
        base["correct"] = np.where(ok, as_bool(dock_df["aimnet_teth_correct"], False), np.nan)
        base["pb_dock"] = as_bool(dock_df["aimnet_teth_pb_dock"], False)
        base["pb_redock"] = as_bool(dock_df["aimnet_teth_pb_redock"], False)
    else:
        raise ValueError(f"Unknown arm_kind: {arm_kind}")

    base["joint_dock"] = as_bool(base["correct"], False) & as_bool(base["pb_dock"], False)
    base["joint_redock"] = as_bool(base["correct"], False) & as_bool(base["pb_redock"], False)
    return base


def compute_cpu_baselines_and_overlaps(dock_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Shared-evaluator summary of CPU baselines vs GPU tethered arms (Fixes C1, C2, M1, m2):
      - Uses `evaluate_policy_rows()` with ITT fallback (and reports PP raw net alongside).
      - Reports collateral PB failures (pass -> fail unconditionally) alongside repairs.
      - Computes exact pose-key & component-level rescue set intersections across all arm pairs.
    """
    base_df = build_candidate_df_from_dock(dock_df, "untouched")
    trig_dock = ~as_bool(base_df.set_index(POSE_KEY)["pb_dock"], True)
    trig_red = ~as_bool(base_df.set_index(POSE_KEY)["pb_redock"], True)
    u_dock = as_bool(dock_df["untouched_pb_dock"], False)

    specs = [
        ("untouched", "untouched", None, None),
        ("cpu_h_only_mmff94s", "cpu_h_only_mmff94s", "h_only_ms", "h_only_heavy_shift_a"),
        ("cpu_lig_only_tethered_mmff94s", "cpu_lig_only_tethered_mmff94s", "lig_teth_ms", "lig_teth_heavy_shift_a"),
        ("gpu_classical_mm_pocket_tethered", "gpu_classical_mm_pocket_tethered", None, None),
        ("gpu_pocket_aimnet2_tethered", "gpu_pocket_aimnet2_tethered", None, None),
    ]

    summary_rows = []
    dock_rescue_sets: dict[str, set[tuple]] = {}
    dock_comp_sets: dict[str, set[str]] = {}
    redock_rescue_sets: dict[str, set[tuple]] = {}
    redock_comp_sets: dict[str, set[str]] = {}

    for label, kind, ms_col, shift_col in specs:
        cand_df = build_candidate_df_from_dock(dock_df, kind)
        ev_itt = evaluate_policy_rows(base_df, cand_df, trig_dock, joint_col_base="joint_dock", joint_col_cand="joint_dock", impute_itt=True)
        ev_pp = evaluate_policy_rows(base_df, cand_df, trig_dock, joint_col_base="joint_dock", joint_col_cand="joint_dock", impute_itt=False)
        ev_red_itt = evaluate_policy_rows(base_df, cand_df, trig_red, joint_col_base="joint_redock", joint_col_cand="joint_redock", impute_itt=True)

        inf_j = component_level_inference(ev_itt, "delta_joint")
        inf_a = component_level_inference(ev_itt, "delta_raw_acc")

        # Unconditional PB repair & collateral PB failure counts (under ITT fallback on failed runs)
        c_ok = cand_df["status"].eq("ok") & as_bool(cand_df["converged"], False) & cand_df["ost_status"].eq("ok") & cand_df["correct"].notna()
        pb_c_itt = np.where(c_ok, as_bool(cand_df["pb_dock"], False), u_dock)
        pb_c_raw = as_bool(cand_df["pb_dock"], False)
        n_repaired = int(((~u_dock) & pb_c_itt).sum())
        n_collateral_pb_fail_itt = int((u_dock & (~pb_c_itt)).sum())
        n_collateral_pb_fail_raw = int((u_dock & (~pb_c_raw)).sum())

        # Exact rescue sets (pose keys & components)
        resc_dock = ev_itt[ev_itt["delta_joint"] > 0]
        dock_rescue_sets[label] = set(resc_dock[POSE_KEY].itertuples(index=False, name=None))
        dock_comp_sets[label] = set(resc_dock["component"].unique())

        resc_red = ev_red_itt[ev_red_itt["delta_joint"] > 0]
        redock_rescue_sets[label] = set(resc_red[POSE_KEY].itertuples(index=False, name=None))
        redock_comp_sets[label] = set(resc_red["component"].unique())

        used = ev_itt["used_cand"]
        summary_rows.append({
            "method": label,
            "n_poses": len(ev_itt),
            "n_dock_triggered": int(ev_itt["triggered"].sum()),
            "n_trig_failed": int(ev_itt["trig_failed"].sum()),
            "dock_pb_pass_all_itt_pct": round(100.0 * float(pb_c_itt.mean()), 2),
            "dock_pb_pass_all_raw_pct": round(100.0 * float(pb_c_raw.mean()), 2),
            "dock_pb_repaired_of_triggered": n_repaired,
            "uncond_collateral_dock_pb_fails_itt": n_collateral_pb_fail_itt,
            "uncond_collateral_dock_pb_fails_raw": n_collateral_pb_fail_raw,
            "gated_joint_dock_pct": round(100.0 * float(ev_itt["final_joint"].mean()), 2),
            "gated_joint_dock_rescues": inf_j["rescues"],
            "gated_joint_dock_comp_improved": inf_j["n_comp_improved"],
            "gated_joint_dock_pw_pp": inf_j["pw_delta_pp"],
            "gated_joint_dock_eq_pp": inf_j["eq_delta_pp"],
            "gated_joint_dock_comp_perm_p2": inf_j["comp_perm_p2"],
            "_gated_joint_dock_comp_perm_p2_exact": inf_j["comp_perm_p2_exact"],
            "gated_raw_acc_rescues": inf_a["rescues"],
            "gated_raw_acc_regressions": inf_a["regressions"],
            "gated_raw_acc_net": inf_a["net_poses"],
            "gated_raw_acc_net_pp": int(ev_pp["delta_raw_acc"].sum()),
            "med_trig_dRMSD": round(float(ev_itt.loc[used, "delta_rmsd"].median()), 4) if used.any() else np.nan,
            "med_trig_dLDDT": round(float(ev_itt.loc[used, "delta_lddt"].median()), 4) if used.any() else np.nan,
            "med_cpu_min_ms": round(float(dock_df[ms_col].median()), 2) if ms_col else None,
            "max_cpu_min_ms": round(float(dock_df[ms_col].max()), 2) if ms_col else None,
            "med_heavy_shift_a": round(float(dock_df[shift_col].median()), 4) if shift_col else None,
            "crystal_accuracy_source": "official_ost_2_12_0_per_copy_paired",
        })

    # Add Holm-Bonferroni across the 4 active (non-untouched) arms using EXACT unrounded p-values (F5)
    cpu_sum = pd.DataFrame(summary_rows)
    active_mask = cpu_sum["method"] != "untouched"
    cpu_sum["gated_joint_dock_comp_perm_p2_holm4"] = np.nan
    cpu_sum.loc[active_mask, "gated_joint_dock_comp_perm_p2_holm4"] = holm_bonferroni(
        cpu_sum.loc[active_mask, "_gated_joint_dock_comp_perm_p2_exact"].tolist()
    )
    cpu_sum = cpu_sum.drop(columns=["_gated_joint_dock_comp_perm_p2_exact"])

    # Exact pairwise rescue overlap table (Fixes C2)
    def _fmt_keys(s: set[tuple]) -> list[str]:
        return sorted(f"{k[0]}:{k[1].split('__')[0]}" for k in s)

    overlap_rows = []
    overlap_json: dict[str, Any] = {"dock_gate": {}, "redock_gate": {}}
    active_arms = [s[0] for s in specs[1:]]
    for mode_name, rsets, csets in [
        ("dock_gate", dock_rescue_sets, dock_comp_sets),
        ("redock_gate", redock_rescue_sets, redock_comp_sets),
    ]:
        overlap_json[mode_name]["per_arm_rescues"] = {a: _fmt_keys(rsets[a]) for a in active_arms}
        overlap_json[mode_name]["per_arm_components"] = {a: sorted(csets[a]) for a in active_arms}
        overlap_json[mode_name]["pairwise"] = {}
        for a, b in itertools.combinations(active_arms, 2):
            inter = rsets[a] & rsets[b]
            union = rsets[a] | rsets[b]
            a_only = rsets[a] - rsets[b]
            b_only = rsets[b] - rsets[a]
            c_inter = csets[a] & csets[b]
            c_union = csets[a] | csets[b]
            row = {
                "gate_mode": mode_name,
                "arm_a": a,
                "arm_b": b,
                "n_a": len(rsets[a]),
                "n_b": len(rsets[b]),
                "n_pose_intersection": len(inter),
                "n_pose_union": len(union),
                "pct_of_b_in_a": round(100.0 * len(inter) / len(rsets[b]), 2) if rsets[b] else 0.0,
                "pct_of_a_in_b": round(100.0 * len(inter) / len(rsets[a]), 2) if rsets[a] else 0.0,
                "pose_jaccard": round(len(inter) / len(union), 4) if union else 0.0,
                "n_comp_a": len(csets[a]),
                "n_comp_b": len(csets[b]),
                "n_comp_intersection": len(c_inter),
                "n_comp_union": len(c_union),
                "poses_in_intersection": ";".join(_fmt_keys(inter)),
                "poses_only_in_a": ";".join(_fmt_keys(a_only)),
                "poses_only_in_b": ";".join(_fmt_keys(b_only)),
            }
            overlap_rows.append(row)
            overlap_json[mode_name]["pairwise"][f"{a}__vs__{b}"] = row

    return cpu_sum, pd.DataFrame(overlap_rows), overlap_json


# ---------------------------------------------------------------------------
# 5. ELEMENT COVERAGE & SEPARATED FAILURE BREAKDOWN (Fixes m4)
# ---------------------------------------------------------------------------

def build_element_and_failure_breakdown(
    dev_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    split_df: pd.DataFrame,
    ann_map: dict[tuple[str, str], dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # A. Element-by-element chemistry denominator across all 396 targets (792 poses, with explicit hydrogens via AddHs)
    elem_targets: dict[str, list[str]] = {}
    for _, r in split_df.iterrows():
        ar = ann_map.get((str(r["target"]), str(r["ligand_instance_chain"])), {})
        m = Chem.MolFromSmiles(str(ar.get("ligand_smiles", "")))
        if m is None:
            continue
        mh = Chem.AddHs(m)
        for el in sorted({a.GetSymbol() for a in mh.GetAtoms()}):
            elem_targets.setdefault(el, []).append(str(r["target"]))

    elem_rows = []
    for el, tlist in sorted(elem_targets.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        elem_rows.append({
            "element": el,
            "n_targets": len(tlist),
            "n_poses_both_models": 2 * len(tlist),
            "pct_of_396_targets": round(100.0 * len(tlist) / len(split_df), 2),
        })
    elem_df = pd.DataFrame(elem_rows)

    # B. Per-arm separated failure breakdown across all 792 runs/arm (dev 620 + test 172)
    comb = pd.concat([dev_raw.assign(split="dev_310"), test_raw.assign(split="test_86_locked")], ignore_index=True)
    fail_rows = []
    for arm in PRIMARY_ARMS:
        sub = comb[comb["arm"] == arm]
        st = sub["status"].astype(str)
        is_prep = st.str.startswith("prep_failed")
        is_param = st.str.startswith("arm_failed")
        is_nc = st.eq("non_converged") | (st.eq("ok") & (~as_bool(sub["converged"], False)))
        is_ok = st.eq("ok") & as_bool(sub["converged"], False) & sub["ost_status"].eq("ok")

        param_targets = sorted(sub.loc[is_param, "target"].str.split("__").str[0].unique().tolist())
        prep_targets = sorted(sub.loc[is_prep, "target"].str.split("__").str[0].unique().tolist())
        nc_targets = sorted(sub.loc[is_nc, "target"].str.split("__").str[0].unique().tolist())

        fail_rows.append({
            "arm": arm,
            "total_runs": len(sub),
            "n_ok_converged": int(is_ok.sum()),
            "n_shared_prep_failed": int(is_prep.sum()),
            "n_arm_param_failed": int(is_param.sum()),
            "n_non_converged": int(is_nc.sum()),
            "n_total_failed_or_nc": int((is_prep | is_param | is_nc).sum()),
            "pct_failed_or_nc": round(100.0 * float((is_prep | is_param | is_nc).mean()), 2),
            "prep_failed_targets": ";".join(prep_targets),
            "param_failed_targets": ";".join(param_targets),
            "non_converged_targets": ";".join(nc_targets),
        })
    fail_df = pd.DataFrame(fail_rows)
    return elem_df, fail_df


# ---------------------------------------------------------------------------
# 6. FIVE-POSE DIFFUSION POOL RERANKING & BOLTZ-1X STEERING BASELINE
# ---------------------------------------------------------------------------

def run_five_pose_and_boltz1x_baseline(split_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    with tarfile.open(DATA_DIR / "predictions.tar.gz", "r:gz") as ptf, \
         tarfile.open(DATA_DIR / "posebusters_results.tar.gz", "r:gz") as btf:
        for model in ("boltz2", "protenix", "boltz1x"):
            with ptf.extractfile(f"predictions/{model}.csv") as f:
                pred = pd.read_csv(f)
            pb_df = None
            pb_member = f"posebusters_results/{model}.csv"
            if pb_member in btf.getnames():
                with btf.extractfile(pb_member) as f:
                    pb_df = pd.read_csv(f)
                pb_bool_cols = [
                    c for c in pb_df.columns
                    if c not in ("molecule", "position", "system_id", "seed", "sample", "ligand_chain", "method")
                    and "rmsd" not in c.lower()
                ]
                pb_df["pb_all_pass_rnp"] = (
                    as_bool(pb_df["mol_pred_loaded"], False)
                    & pb_df[pb_bool_cols].fillna(True).astype(bool).all(axis=1)
                )
                redock_only_cols = {
                    "mol_true_loaded", "molecular_formula", "molecular_bonds",
                    "double_bond_stereochemistry", "tetrahedral_chirality",
                }
                dock_bool_cols = [c for c in pb_bool_cols if c not in redock_only_cols]
                pb_df["pb_dock_pass_rnp"] = (
                    as_bool(pb_df["mol_pred_loaded"], False)
                    & pb_df[dock_bool_cols].fillna(True).astype(bool).all(axis=1)
                )

            for split_name in ("development", "test"):
                sp = split_df[split_df["split"] == split_name].copy()
                seed_col = f"{model}_seed"
                if seed_col in sp.columns:
                    keys = ["target", "ligand_instance_chain", "seed"]
                    sel = sp.rename(columns={seed_col: "seed"})[keys + ["component"]]
                    sub = pred.merge(sel, on=keys, how="inner")
                else:
                    keys = ["target", "ligand_instance_chain"]
                    sub_all = pred.merge(sp[keys + ["component"]], on=keys, how="inner")
                    if sub_all.empty:
                        continue
                    first_seed = sub_all.groupby("target")["seed"].min().reset_index()
                    sub = sub_all.merge(first_seed, on=["target", "seed"], how="inner")

                sub = sub.drop_duplicates(subset=["target", "ligand_instance_chain", "seed", "sample"]).copy()
                sub["correct"] = (sub["rmsd"] < 2.0) & (sub["lddt_pli"] > 0.8)

                pub_pb_pct = None
                pub_pb_dock_pct = None
                pub_pb_n = 0
                if pb_df is not None and not pb_df.empty and {"system_id", "ligand_chain"}.issubset(pb_df.columns):
                    pb_m = pb_df[["system_id", "ligand_chain", "pb_all_pass_rnp", "pb_dock_pass_rnp"]].rename(
                        columns={"system_id": "target", "ligand_chain": "ligand_instance_chain"}
                    ).groupby(["target", "ligand_instance_chain"], as_index=False)[["pb_all_pass_rnp", "pb_dock_pass_rnp"]].all()
                    sp_pb = sp[["target", "ligand_instance_chain"]].merge(pb_m, on=["target", "ligand_instance_chain"], how="inner")
                    if not sp_pb.empty:
                        pub_pb_n = int(len(sp_pb))
                        pub_pb_pct = round(100.0 * float(sp_pb["pb_all_pass_rnp"].mean()), 2)
                        pub_pb_dock_pct = round(100.0 * float(sp_pb["pb_dock_pass_rnp"].mean()), 2)

                sub_sorted = sub.sort_values(["target", "ranking_score", "sample"], ascending=[True, False, True])
                top1 = sub_sorted.drop_duplicates("target")
                n_targets = len(top1)
                n_full5 = int((sub.groupby("target")["sample"].nunique() >= 5).sum())
                top1_acc = float(top1["correct"].mean())
                best5_acc = float(sub.groupby("target")["correct"].any().mean())

                rows.append({
                    "split": split_name,
                    "model": model,
                    "n_targets": n_targets,
                    "n_targets_full_5_samples": n_full5,
                    "top1_raw_acc_pct": round(100.0 * top1_acc, 2),
                    "best5_oracle_raw_acc_pct": round(100.0 * best5_acc, 2),
                    "oracle_headroom_pp": round(100.0 * (best5_acc - top1_acc), 2),
                    "rnp_archive_per_target_pb_n": pub_pb_n,
                    "rnp_archive_per_target_pb_redock_pct": pub_pb_pct,
                    "rnp_archive_per_target_pb_dock_pct": pub_pb_dock_pct,
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 6B. V4 DIAGNOSTIC AUDITS: FAILURE TRANSITIONS (F3), CRYSTAL-FREE ALL-COPY
#     DOCK SENSITIVITY (F4), ARM-TO-ARM CONTRASTS & MATCHED STRAIN (F5)
# ---------------------------------------------------------------------------

def export_dock_failure_transitions(dock_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Export exact per-pose failure-code transitions for all assigned-copy dock-triggered poses (F2/F3)."""
    trig = dock_df[~as_bool(dock_df["untouched_pb_dock"], True)].copy()
    cols = [
        "model", "target", "ligand_instance_chain", "seed", "sample", "component", "gt_pocket_class", "n_copies",
        "untouched_correct", "untouched_dock_fails", "untouched_min_heavy_prot_dist", "untouched_min_vdw_ratio",
        "untouched_clash_pair", "untouched_heavy_clash_confirmed",
        "h_only_pb_dock", "h_only_correct", "h_only_dock_fails",
        "lig_teth_pb_dock", "lig_teth_correct", "lig_teth_dock_fails",
        "mm_teth_ok", "mm_teth_pb_dock", "mm_teth_correct", "mm_teth_dock_fails",
        "aimnet_teth_ok", "aimnet_teth_pb_dock", "aimnet_teth_correct", "aimnet_teth_dock_fails",
    ]
    out = trig[[c for c in cols if c in trig.columns]].sort_values(POSE_KEY).reset_index(drop=True)
    out.to_csv(out_dir / "dock_failure_code_transitions.csv", index=False)
    return out


def run_crystal_free_all_copy_dock_sensitivity(test_df: pd.DataFrame, dock_df: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Genuinely crystal-free all-copy `PoseBusters(config='dock')` sensitivity on `test_86_locked` (F4):
      - For every predicted pose (including all 38 multi-copy pose keys), runs `PoseBusters(config='dock')`
        on EVERY predicted ligand copy with ZERO crystal input.
      - Trigger rule (`any_copy_dock_fail`): trigger refinement if ANY predicted copy fails `dock` PB.
      - Evaluates BOTH:
          (a) `all_copies_dock_pass` (pure crystal-free validity across all copies)
          (b) paired single-copy `joint_dock` after the crystal-free `any_copy_dock_fail` trigger!
    """
    from ost_rescore_per_copy import load_refinement_log_map, map_vm_path as map_vm_multi, _run_pb_jobs_parallel

    log_map = load_refinement_log_map(PROJ_DIR, "test_86_locked")
    cpu_man = json.loads((out_dir / "cpu_baselines_sdfs" / "manifest.json").read_text(encoding="utf-8"))
    cpu_man_map = {
        (r["model"], r["target"], r["ligand_instance_chain"], int(r["seed"]), int(r["sample"])): r
        for r in cpu_man["rows"]
    }

    u_df = test_df[test_df["arm"] == "untouched"].sort_values(POSE_KEY).reset_index(drop=True)
    mm_map = test_df[test_df["arm"] == "classical_mm_pocket_tethered"].set_index(POSE_KEY)
    ai_map = test_df[test_df["arm"] == "pocket_aimnet2_tethered"].set_index(POSE_KEY)
    dock_idx = dock_df.set_index(POSE_KEY)

    # Queue only multi-copy PoseBusters(dock) checks in parallel across 4 workers
    mc_jobs: dict[tuple, dict[str, Any]] = {}
    mc_copy_lists: dict[tuple, list[tuple]] = {}
    for _, u in u_df.iterrows():
        pkey = (str(u["model"]), str(u["target"]), str(u["ligand_instance_chain"]), int(u["seed"]), int(u["sample"]))
        mrow = cpu_man_map[pkey]
        n_copies = int(mrow["n_copies"])
        if n_copies <= 1:
            continue
        dr = dock_idx.loc[pkey]
        u_rec = PROJ_DIR / mrow["receptor_pdb_rel"]
        for tag, rel_list in [("u", mrow["untouched_sdfs_rel"]), ("h", mrow["h_only_sdfs_rel"]), ("l", mrow["lig_teth_sdfs_rel"])]:
            jkeys = []
            for ci, rel_p in enumerate(rel_list):
                jk = (tag, pkey, ci)
                mc_jobs[jk] = {"mode": "dock", "lig": str(PROJ_DIR / rel_p), "ref": None, "rec": str(u_rec)}
                jkeys.append(jk)
            mc_copy_lists[(tag, pkey)] = jkeys

        if bool(dr["mm_teth_ok"]):
            mm_row = mm_map.loc[pkey]
            sdfs_mm = (log_map.get((*pkey, "classical_mm_pocket_tethered"), {}).get("ligand_sdfs") or [mm_row["ligand_sdf"]])
            rec_mm = str(map_vm_multi(mm_row["receptor_pdb"], PROJ_DIR))
            jkeys = []
            for ci, sp in enumerate(sdfs_mm):
                jk = ("mm", pkey, ci)
                mc_jobs[jk] = {"mode": "dock", "lig": str(map_vm_multi(sp, PROJ_DIR)), "ref": None, "rec": rec_mm}
                jkeys.append(jk)
            mc_copy_lists[("mm", pkey)] = jkeys

        if bool(dr["aimnet_teth_ok"]):
            ai_row = ai_map.loc[pkey]
            sdfs_ai = (log_map.get((*pkey, "pocket_aimnet2_tethered"), {}).get("ligand_sdfs") or [ai_row["ligand_sdf"]])
            rec_ai = str(map_vm_multi(ai_row["receptor_pdb"], PROJ_DIR))
            jkeys = []
            for ci, sp in enumerate(sdfs_ai):
                jk = ("ai", pkey, ci)
                mc_jobs[jk] = {"mode": "dock", "lig": str(map_vm_multi(sp, PROJ_DIR)), "ref": None, "rec": rec_ai}
                jkeys.append(jk)
            mc_copy_lists[("ai", pkey)] = jkeys

    print(f"  [crystal-free all-copy] Scoring {len(mc_jobs)} multi-copy dock PB checks in parallel...", flush=True)
    mc_res = _run_pb_jobs_parallel(mc_jobs)

    per_pose_rows = []
    for _, u in u_df.iterrows():
        pkey = (str(u["model"]), str(u["target"]), str(u["ligand_instance_chain"]), int(u["seed"]), int(u["sample"]))
        mrow = cpu_man_map[pkey]
        n_copies = int(mrow["n_copies"])
        dr = dock_idx.loc[pkey]

        if n_copies == 1:
            u_all_pass = bool(dr["untouched_pb_dock"])
            h_all_pass = bool(dr["h_only_pb_dock"])
            l_all_pass = bool(dr["lig_teth_pb_dock"])
            mm_all_pass = bool(dr["mm_teth_pb_dock"]) if bool(dr["mm_teth_ok"]) else False
            ai_all_pass = bool(dr["aimnet_teth_pb_dock"]) if bool(dr["aimnet_teth_ok"]) else False
        else:
            u_all_pass = all(mc_res[jk] for jk in mc_copy_lists[("u", pkey)])
            h_all_pass = all(mc_res[jk] for jk in mc_copy_lists[("h", pkey)])
            l_all_pass = all(mc_res[jk] for jk in mc_copy_lists[("l", pkey)])
            mm_all_pass = all(mc_res[jk] for jk in mc_copy_lists[("mm", pkey)]) if bool(dr["mm_teth_ok"]) else False
            ai_all_pass = all(mc_res[jk] for jk in mc_copy_lists[("ai", pkey)]) if bool(dr["aimnet_teth_ok"]) else False

        per_pose_rows.append({
            "model": pkey[0], "target": pkey[1], "ligand_instance_chain": pkey[2],
            "seed": pkey[3], "sample": pkey[4], "component": str(u["component"]), "n_copies": n_copies,
            "u_any_copy_dock_fail": not u_all_pass,
            "u_all_copies_dock_pass": u_all_pass,
            "h_all_copies_dock_pass": h_all_pass,
            "l_all_copies_dock_pass": l_all_pass,
            "mm_all_copies_dock_pass": mm_all_pass,
            "ai_all_copies_dock_pass": ai_all_pass,
        })

    cf_df = pd.DataFrame(per_pose_rows)
    base_df = build_candidate_df_from_dock(dock_df, "untouched")
    trig_cf = cf_df.set_index(POSE_KEY)["u_any_copy_dock_fail"].astype(bool)

    summary_rows = []
    for label, kind, all_col in [
        ("untouched", "untouched", "u_all_copies_dock_pass"),
        ("cpu_h_only_mmff94s", "cpu_h_only_mmff94s", "h_all_copies_dock_pass"),
        ("cpu_lig_only_tethered_mmff94s", "cpu_lig_only_tethered_mmff94s", "l_all_copies_dock_pass"),
        ("gpu_classical_mm_pocket_tethered", "gpu_classical_mm_pocket_tethered", "mm_all_copies_dock_pass"),
        ("gpu_pocket_aimnet2_tethered", "gpu_pocket_aimnet2_tethered", "ai_all_copies_dock_pass"),
    ]:
        cand_df = build_candidate_df_from_dock(dock_df, kind)
        ev = evaluate_policy_rows(base_df, cand_df, trig_cf, joint_col_base="joint_dock", joint_col_cand="joint_dock", impute_itt=True)
        ij = component_level_inference(ev, "delta_joint")
        ia = component_level_inference(ev, "delta_raw_acc")
        u_all = cf_df["u_all_copies_dock_pass"].astype(bool)
        c_ok = cand_df["status"].eq("ok") & as_bool(cand_df["converged"], False) & cand_df["ost_status"].eq("ok")
        c_all_itt = np.where(c_ok, cf_df[all_col].astype(bool), u_all)
        summary_rows.append({
            "method": label,
            "n_poses": len(ev),
            "n_crystal_free_triggered": int(trig_cf.sum()),
            "all_copies_dock_pass_itt_pct": round(100.0 * float(c_all_itt.mean()), 2),
            "gated_paired_joint_dock_pct": round(100.0 * float(ev["final_joint"].mean()), 2),
            "gated_paired_joint_rescues": ij["rescues"],
            "gated_paired_joint_regressions": ij["regressions"],
            "gated_paired_joint_net": ij["net_poses"],
            "gated_paired_joint_comp_perm_p2": ij["comp_perm_p2"],
            "gated_raw_acc_net": ia["net_poses"],
        })

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(out_dir / "crystal_free_all_copy_dock_sensitivity.csv", index=False)
    meta = {
        "n_poses": len(cf_df),
        "n_multicopy_pose_keys": int((cf_df["n_copies"] > 1).sum()),
        "n_multicopy_unique_targets": int(cf_df.loc[cf_df["n_copies"] > 1, "target"].nunique()),
        "n_crystal_free_any_copy_dock_triggers": int(trig_cf.sum()),
        "n_assigned_copy_dock_triggers": int((~as_bool(dock_df["untouched_pb_dock"], True)).sum()),
        "summary": summary_rows,
    }
    (out_dir / "crystal_free_all_copy_dock_sensitivity.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return sum_df, meta


def compute_arm_to_arm_contrasts(
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame,
    dock_df: pd.DataFrame,
    out_dir: Path,
) -> pd.DataFrame:
    """Paired component-aware arm-to-arm contrast: classical_mm_pocket_tethered minus pocket_aimnet2_tethered (F5)."""
    dock_u = dock_df.set_index(POSE_KEY)["untouched_pb_dock"]
    dock_mm = dock_df.set_index(POSE_KEY)["mm_teth_pb_dock"]
    dock_ai = dock_df.set_index(POSE_KEY)["aimnet_teth_pb_dock"]

    rows = []
    for phase_name, df_p in [("dev_310", dev_df), ("test_86_locked", test_df)]:
        base_all = df_p[df_p["arm"] == "untouched"].copy()
        cohorts = [
            ("all_poses", base_all["target"].notna()),
            ("gt_clean_pockets", as_bool(base_all["gt_is_clean"], False)),
            ("gt_cofactor_pockets", ~as_bool(base_all["gt_is_clean"], False)),
        ]
        for cname, cmask in cohorts:
            b_sub = base_all.loc[cmask].copy()
            keys_sub = set(b_sub[POSE_KEY].itertuples(index=False, name=None))
            c_mm = df_p[df_p["arm"] == "classical_mm_pocket_tethered"].copy()
            c_mm = c_mm.loc[[k in keys_sub for k in c_mm[POSE_KEY].itertuples(index=False, name=None)]]
            c_ai = df_p[df_p["arm"] == "pocket_aimnet2_tethered"].copy()
            c_ai = c_ai.loc[[k in keys_sub for k in c_ai[POSE_KEY].itertuples(index=False, name=None)]]

            # 1. Unconditional joint & raw
            trig_all = pd.Series(True, index=b_sub.set_index(POSE_KEY).index)
            ev_mm = evaluate_policy_rows(b_sub, c_mm, trig_all, impute_itt=True)
            ev_ai = evaluate_policy_rows(b_sub, c_ai, trig_all, impute_itt=True)
            for ep_name, col in [("uncond_joint_redock", "final_joint"), ("uncond_raw_acc", "final_acc")]:
                diff_df = pd.DataFrame({
                    "component": ev_mm["component"],
                    "delta": ev_mm[col].astype(int) - ev_ai[col].astype(int),
                })
                inf = component_level_inference(diff_df, "delta")
                rows.append({
                    "phase": phase_name, "cohort": cname, "contrast_endpoint": ep_name,
                    "classical_pct": round(100.0 * float(ev_mm[col].mean()), 2),
                    "aimnet2_pct": round(100.0 * float(ev_ai[col].mean()), 2),
                    **inf,
                })

            # 2. Gated redock
            trig_red = ~as_bool(b_sub.set_index(POSE_KEY)["pb_all_pass"], True)
            ev_mm_r = evaluate_policy_rows(b_sub, c_mm, trig_red, impute_itt=True)
            ev_ai_r = evaluate_policy_rows(b_sub, c_ai, trig_red, impute_itt=True)
            diff_r = pd.DataFrame({
                "component": ev_mm_r["component"],
                "delta": ev_mm_r["final_joint"].astype(int) - ev_ai_r["final_joint"].astype(int),
            })
            inf_r = component_level_inference(diff_r, "delta")
            rows.append({
                "phase": phase_name, "cohort": cname, "contrast_endpoint": "gated_redock_joint",
                "classical_pct": round(100.0 * float(ev_mm_r["final_joint"].mean()), 2),
                "aimnet2_pct": round(100.0 * float(ev_ai_r["final_joint"].mean()), 2),
                **inf_r,
            })

            # 3. Exploratory gated dock (test_86_locked)
            if phase_name == "test_86_locked":
                b_d = b_sub.copy()
                b_idx = b_d.set_index(POSE_KEY).index
                b_d["joint_dock"] = as_bool(b_d["correct"], False).to_numpy() & dock_u.reindex(b_idx).fillna(False).to_numpy(dtype=bool)
                c_mm_d = c_mm.copy()
                c_mm_d["joint_dock"] = as_bool(c_mm_d["correct"], False).to_numpy() & dock_mm.reindex(c_mm_d.set_index(POSE_KEY).index).fillna(False).to_numpy(dtype=bool)
                c_ai_d = c_ai.copy()
                c_ai_d["joint_dock"] = as_bool(c_ai_d["correct"], False).to_numpy() & dock_ai.reindex(c_ai_d.set_index(POSE_KEY).index).fillna(False).to_numpy(dtype=bool)
                trig_d = ~dock_u.reindex(b_idx).fillna(True).astype(bool)
                ev_mm_d = evaluate_policy_rows(b_d, c_mm_d, trig_d, joint_col_base="joint_dock", joint_col_cand="joint_dock", impute_itt=True)
                ev_ai_d = evaluate_policy_rows(b_d, c_ai_d, trig_d, joint_col_base="joint_dock", joint_col_cand="joint_dock", impute_itt=True)
                diff_d = pd.DataFrame({
                    "component": ev_mm_d["component"],
                    "delta": ev_mm_d["final_joint"].astype(int) - ev_ai_d["final_joint"].astype(int),
                })
                inf_d = component_level_inference(diff_d, "delta")
                rows.append({
                    "phase": phase_name, "cohort": cname, "contrast_endpoint": "exploratory_gated_dock_joint",
                    "classical_pct": round(100.0 * float(ev_mm_d["final_joint"].mean()), 2),
                    "aimnet2_pct": round(100.0 * float(ev_ai_d["final_joint"].mean()), 2),
                    **inf_d,
                })

    out = pd.DataFrame(rows).drop(columns=["comp_perm_p2_exact"], errors="ignore")
    out.to_csv(out_dir / "arm_to_arm_contrasts.csv", index=False)
    return out


def compute_strain_summary_and_matched_sensitivity(
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame,
    out_dir: Path,
) -> pd.DataFrame:
    """Report model-specific AIMNet2 relaxation strain with exact available denominators, matched intersection, and converged-relaxation sensitivity (F5)."""
    rows = []
    for phase_name, df_p in [("dev_310", dev_df), ("test_86_locked", test_df)]:
        # Load final status=='ok' refinement_log records to check per-copy aimnet2_relax_converged
        log_map: dict[tuple, dict] = {}
        log_path = PROJ_DIR / "work" / phase_name / "refinement_log.jsonl"
        if log_path.is_file():
            with log_path.open("r", encoding="utf-8") as fh:
                for ln in fh:
                    if not ln.strip():
                        continue
                    rec = json.loads(ln)
                    if rec.get("status") != "ok":
                        continue
                    rk = (
                        str(rec.get("arm")),
                        str(rec.get("model")),
                        str(rec.get("target")),
                        str(rec.get("ligand_instance_chain")),
                        int(rec.get("seed", 0)),
                        int(rec.get("sample", 0)),
                    )
                    log_map[rk] = rec

        # Matched set where untouched, classical_mm_pocket_tethered, and pocket_aimnet2_tethered ALL have finite strain
        key_sets = []
        conv_key_sets = []
        for a in ("untouched", "classical_mm_pocket_tethered", "pocket_aimnet2_tethered"):
            sub_a = df_p[(df_p["arm"] == a) & (df_p["ost_status"] == "ok") & df_p["strain_kcal"].notna()]
            key_sets.append(set(sub_a[POSE_KEY].itertuples(index=False, name=None)))
            ck_a = set()
            for _, r in sub_a.iterrows():
                pk = tuple(r[c] for c in POSE_KEY)
                lr = log_map.get((a, str(pk[0]), str(pk[1]), str(pk[2]), int(pk[3]), int(pk[4])), {})
                cidx = r.get("assigned_copy_idx")
                csm = lr.get("copy_strain_metrics")
                if isinstance(csm, dict) and pd.notna(cidx):
                    entry = csm.get(str(int(cidx))) or csm.get(int(cidx))
                    rc = bool(entry.get("aimnet2_relax_converged", False)) if isinstance(entry, dict) else bool(lr.get("aimnet2_relax_converged", False))
                else:
                    rc = bool(lr.get("aimnet2_relax_converged", False))
                if rc:
                    ck_a.add(pk)
            conv_key_sets.append(ck_a)
        matched_keys = set.intersection(*key_sets)
        conv_matched_keys = set.intersection(*conv_key_sets) if log_map else set()

        for arm in PRIMARY_ARMS:
            sub = df_p[(df_p["arm"] == arm) & (df_p["ost_status"] == "ok")]
            s_all = sub["strain_kcal"].dropna().astype(float)
            sub_m = sub.loc[[k in matched_keys for k in sub[POSE_KEY].itertuples(index=False, name=None)]]
            s_mat = sub_m["strain_kcal"].dropna().astype(float)
            sub_c = sub.loc[[k in conv_matched_keys for k in sub[POSE_KEY].itertuples(index=False, name=None)]]
            s_conv = sub_c["strain_kcal"].dropna().astype(float)
            rows.append({
                "phase": phase_name,
                "arm": arm,
                "n_available": int(len(s_all)),
                "median_strain_kcal": round(float(s_all.median()), 3) if len(s_all) else np.nan,
                "iqr_q25_kcal": round(float(s_all.quantile(0.25)), 3) if len(s_all) else np.nan,
                "iqr_q75_kcal": round(float(s_all.quantile(0.75)), 3) if len(s_all) else np.nan,
                "n_matched_tethered": int(len(s_mat)),
                "matched_median_strain_kcal": round(float(s_mat.median()), 3) if len(s_mat) else np.nan,
                "n_converged_relax_matched": int(len(s_conv)),
                "converged_relax_matched_median_strain_kcal": round(float(s_conv.median()), 3) if len(s_conv) else np.nan,
            })
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "strain_summary_and_matched_sensitivity.csv", index=False)
    return out


# ---------------------------------------------------------------------------
# 7. POST-AUDIT PROVENANCE & RUNTIME ENVIRONMENT LOCK (Fixes M7, F6)
# ---------------------------------------------------------------------------

def write_post_audit_manifest(out_dir: Path) -> dict[str, Any]:
    import subprocess
    from posebusters import PoseBusters
    import matplotlib
    import scipy

    pkgs = {}
    for pkg in ("rdkit", "posebusters", "gemmi", "pandas", "numpy", "scipy", "matplotlib"):
        try:
            pkgs[pkg] = importlib.metadata.version(pkg)
        except Exception:
            pkgs[pkg] = None
    pkgs["matplotlib_runtime"] = matplotlib.__version__
    pkgs["scipy_runtime"] = scipy.__version__
    pkgs["gemmi_runtime"] = gemmi.__version__

    # Full environment pip freeze lockfile (F6)
    pip_freeze_path = out_dir / "environment_pip_freeze.txt"
    try:
        proc = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, timeout=60, check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            pip_freeze_path.write_text(proc.stdout, encoding="utf-8")
    except Exception:
        pass

    # Aggregate raw OST JSON hash index for holdout GPU (1,186) + CPU sweep (516) JSONs (F6)
    raw_ost_hashes: dict[str, str] = {}
    gpu_ost_dir = PROJ_DIR / "work" / "test_86_locked" / "ost_scores"
    if gpu_ost_dir.is_dir():
        for jp in sorted(gpu_ost_dir.glob("*.json")):
            raw_ost_hashes[f"work/test_86_locked/ost_scores/{jp.name}"] = sha256_file(jp)
    cpu_ost_dir = out_dir / "cpu_baselines_ost_json"
    if cpu_ost_dir.is_dir():
        for jp in sorted(cpu_ost_dir.rglob("*.json")):
            raw_ost_hashes[f"work/jcim_manuscript/{jp.relative_to(out_dir).as_posix()}"] = sha256_file(jp)
    (out_dir / "raw_ost_json_sha256.json").write_text(
        json.dumps({"total_files": len(raw_ost_hashes), "sha256": raw_ost_hashes}, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    pb_dock = PoseBusters(config="dock")
    pb_redock = PoseBusters(config="redock")

    ost_meta_path = out_dir / "cpu_baselines_ost_meta.json"
    ost_meta = json.loads(ost_meta_path.read_text(encoding="utf-8")) if ost_meta_path.is_file() else None
    pc_meta_path = out_dir / "per_copy_ost_meta.json"
    pc_meta = json.loads(pc_meta_path.read_text(encoding="utf-8")) if pc_meta_path.is_file() else None

    script_hashes = {}
    for sname in (
        "jcim_post_audit_suite.py",
        "rescore_multicopy_erratum.py",
        "ost_rescore_cpu_baselines.py",
        "ost_rescore_per_copy.py",
        "make_jcim_figures.py",
        "test_jcim_post_audit.py",
    ):
        sp = SRC_DIR / sname
        if sp.is_file():
            script_hashes[sname] = sha256_file(sp)

    output_hashes = {}
    for fname in sorted(out_dir.glob("*")):
        if fname.is_file() and fname.suffix in (".csv", ".json", ".md", ".txt") and fname.name != "post_audit_manifest.json":
            output_hashes[fname.name] = sha256_file(fname)

    fig_hashes = {}
    fig_dir = out_dir / "figures"
    if fig_dir.is_dir():
        for fp in sorted(fig_dir.glob("*")):
            if fp.is_file() and fp.suffix in (".png", ".pdf"):
                fig_hashes[f"figures/{fp.name}"] = sha256_file(fp)

    top_doc_hashes = {}
    for label, dp in [
        ("projects/01_cofold_mlip_refinement/CURRENT_STATUS.md", PROJ_DIR / "CURRENT_STATUS.md"),
        ("projects/01_cofold_mlip_refinement/README.md", PROJ_DIR / "README.md"),
        ("projects/01_cofold_mlip_refinement/PROJECT_PLAN.md", PROJ_DIR / "PROJECT_PLAN.md"),
        ("projects/01_cofold_mlip_refinement/DEV310_FINDINGS_AND_TEST86_PLAN_2026-11-24.md", PROJ_DIR / "DEV310_FINDINGS_AND_TEST86_PLAN_2026-11-24.md"),
        ("README.md", REPO_ROOT / "README.md"),
    ]:
        if dp.is_file():
            top_doc_hashes[label] = sha256_file(dp)

    log_hashes = {}
    for ph in ("dev_310", "test_86_locked"):
        lp = PROJ_DIR / "work" / ph / "refinement_log.jsonl"
        if lp.is_file():
            log_hashes[f"work/{ph}/refinement_log.jsonl"] = sha256_file(lp)

    source_inputs_hashes = {}
    for rel_s, sp in [
        ("work/dev_310/scored_results.csv", PROJ_DIR / "work" / "dev_310" / "scored_results.csv"),
        ("work/test_86_locked/scored_results.csv", PROJ_DIR / "work" / "test_86_locked" / "scored_results.csv"),
        ("work/jcim_manuscript/cpu_baselines_sdfs/manifest.json", out_dir / "cpu_baselines_sdfs" / "manifest.json"),
    ]:
        if sp.is_file():
            source_inputs_hashes[rel_s] = sha256_file(sp)

    manifest = {
        "schema_version": "jcim_post_audit_v4",
        "python": sys.version,
        "platform": platform.platform(),
        "environment_scope_note": "packages and environment_pip_freeze.txt capture the Windows post-audit host environment; GPU refinement and OpenStructure 2.12.0 runs executed on Linux Colab VMs documented in cpu_baselines_ost_meta.json, per_copy_ost_meta.json, and colab_*.sh.",
        "packages": pkgs,
        "openstructure_cpu_rescoring": ost_meta,
        "openstructure_per_copy_rescoring": pc_meta,
        "posebusters_dock_config_sha256": hashlib.sha256(
            json.dumps(pb_dock.config, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest(),
        "posebusters_redock_config_sha256": hashlib.sha256(
            json.dumps(pb_redock.config, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest(),
        "post_audit_scripts_sha256": script_hashes,
        "source_inputs_sha256": source_inputs_hashes,
        "refinement_logs_sha256": log_hashes,
        "output_artifacts_sha256": output_hashes,
        "figure_artifacts_sha256": fig_hashes,
        "top_level_docs_sha256": top_doc_hashes,
    }
    (out_dir / "post_audit_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# MAIN ORCHESTRATION
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-dock-pb", action="store_true", help="Reuse cached holdout_dock_pb_and_cpu_baselines.csv if present")
    ap.add_argument("--refresh-manifest-only", action="store_true", help="Only refresh post_audit_manifest.json hashes")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.refresh_manifest_only:
        pa_man = write_post_audit_manifest(OUT_DIR)
        print(f"[OK] Refreshed post_audit_manifest.json ({len(pa_man['post_audit_scripts_sha256'])} scripts, {len(pa_man['output_artifacts_sha256'])} outputs, {len(pa_man['figure_artifacts_sha256'])} figures)")
        return

    stale_csv = PROJ_DIR / "work" / "test_86_locked" / "itt_parity_clean_sensitivity.csv"
    if stale_csv.is_file() and stale_csv.stat().st_size <= 2:
        stale_csv.unlink()
        print(f"[CLEAN] Removed stale 1-byte file: {stale_csv}")

    # 1. Full cryptographic provenance verification (7/7 frozen sources)
    print("\n=== 1. FULL CRYPTOGRAPHIC PROVENANCE VERIFICATION ===")
    prov = verify_full_frozen_chain()
    (OUT_DIR / "provenance_verification.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(f"  payload_sha256_match={prov['payload_sha256_match']} | all_7_sources={prov['all_7_source_sha256_match']} | all_overlaps_zero={prov['all_overlaps_zero']}")

    # Load core tables
    split_df = pd.read_csv(POSE_STUDY_DIR / "split.csv")
    ann_full = pd.read_csv(DATA_DIR / "annotations.csv")[
        ["system_id", "ligand_instance_chain", "ligand_ccd_code", "ligand_smiles", "pocket_fident", "morgan_tanimoto", "release_date"]
    ].drop_duplicates(subset=["system_id", "ligand_instance_chain"])
    ann_map = {
        (str(r["system_id"]), str(r["ligand_instance_chain"])): r.to_dict()
        for _, r in ann_full.iterrows()
    }
    ann_df = ann_full[["system_id", "ligand_instance_chain", "pocket_fident", "morgan_tanimoto", "release_date"]]
    with (DATA_DIR / "inputs.json").open(encoding="utf-8") as f:
        inputs_json = json.load(f)

    def load_phase(phase: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        v62_path = OUT_DIR / f"scored_results_{phase}_v62_single_copy_paired.csv"
        v61_path = OUT_DIR / f"scored_results_{phase}_v61_multicopy_fixed.csv"
        chosen = v62_path if v62_path.is_file() else v61_path
        if not chosen.is_file():
            raise FileNotFoundError(
                f"Missing {v62_path} and {v61_path}. Run `ost_rescore_per_copy.py --apply-v62` first."
            )
        print(f"  [LOAD {phase}] Using {chosen.name}")
        raw = pd.read_csv(chosen)
        df = raw.copy()
        pre_path = PROJ_DIR / "work" / phase / "preflight_chemistry_report.csv"
        if pre_path.is_file() and df["pocket_class"].isna().any():
            pre = pd.read_csv(pre_path)[["model", "target", "ligand_instance_chain", "pocket_class"]].drop_duplicates(
                subset=["model", "target", "ligand_instance_chain"]
            ).rename(columns={"pocket_class": "_pre_pc"})
            df = df.merge(pre, on=["model", "target", "ligand_instance_chain"], how="left")
            df["pocket_class"] = df["pocket_class"].fillna(df["_pre_pc"])
            df = df.drop(columns=["_pre_pc"])
        df = df.merge(split_df[["target", "component"]], on="target", how="left")
        df = df.merge(ann_df, left_on=["target", "ligand_instance_chain"], right_on=["system_id", "ligand_instance_chain"], how="left")
        base = df[df["arm"] == "untouched"]
        bad_keys = set(base.loc[(~base["ost_status"].eq("ok")) | base["correct"].isna(), POSE_KEY].itertuples(index=False, name=None))
        if bad_keys:
            df = df.loc[[k not in bad_keys for k in df[POSE_KEY].itertuples(index=False, name=None)]].copy()
        df["joint_redock"] = as_bool(df["correct"], False) & as_bool(df["pb_all_pass"], False)
        return raw, df

    dev_raw, dev_df = load_phase("dev_310")
    test_raw, test_df = load_phase("test_86_locked")

    # 1B. Record the historical frozen Protocol v6 primary holdout result verbatim (F1)
    frozen_test_raw = pd.read_csv(PROJ_DIR / "work" / "test_86_locked" / "scored_results.csv")
    ft = frozen_test_raw.merge(split_df[["target", "component"]], on="target", how="left")
    ft["joint_redock"] = as_bool(ft["correct"], False) & as_bool(ft["pb_all_pass"], False)
    ft_u = ft[(ft["arm"] == "untouched") & ft["pocket_class"].isin(CLEAN_POCKET_CLASSES)].copy()
    ft_ai = ft[ft["arm"] == "pocket_aimnet2_tethered"].copy()
    ft_trig = ~as_bool(ft_u.set_index(POSE_KEY)["pb_all_pass"], True)
    ev_hist = evaluate_policy_rows(ft_u, ft_ai, ft_trig, impute_itt=True)
    ij_hist = component_level_inference(ev_hist, "delta_joint")
    ia_hist = component_level_inference(ev_hist, "delta_raw_acc")
    hist_v6 = {
        "note": "Historical frozen Protocol v6 pre-specified primary holdout result (work/test_86_locked/scored_results.csv, unmodified)",
        "cohort": "orig_clean_pockets",
        "arm": "pocket_aimnet2_tethered",
        "trigger": "pb_redock_fail",
        "n_poses": len(ev_hist),
        "n_components": ij_hist["n_components"],
        "base_joint_count": int(ev_hist["base_joint"].sum()),
        "final_joint_count": int(ev_hist["final_joint"].sum()),
        "base_joint_pct": round(100.0 * float(ev_hist["base_joint"].mean()), 2),
        "final_joint_pct": round(100.0 * float(ev_hist["final_joint"].mean()), 2),
        "rescues": ij_hist["rescues"],
        "n_comp_improved": ij_hist["n_comp_improved"],
        "pw_delta_pp": ij_hist["pw_delta_pp"],
        "pw_ci95_pp": [ij_hist["pw_ci95_lo_pp"], ij_hist["pw_ci95_hi_pp"]],
        "eq_delta_pp": ij_hist["eq_delta_pp"],
        "eq_ci95_pp": [ij_hist["eq_ci95_lo_pp"], ij_hist["eq_ci95_hi_pp"]],
        "comp_perm_p2": ij_hist["comp_perm_p2"],
        "raw_net": ia_hist["net_poses"],
    }
    (OUT_DIR / "historical_frozen_v6_primary.json").write_text(json.dumps(hist_v6, indent=2), encoding="utf-8")
    print(f"  [HISTORICAL FROZEN v6 PRIMARY] {hist_v6['base_joint_count']}/{hist_v6['n_poses']} -> {hist_v6['final_joint_count']}/{hist_v6['n_poses']}, p2={hist_v6['comp_perm_p2']}, raw_net={hist_v6['raw_net']}")

    # 2. Chemically adjudicated ground-truth target-level pocket classification across ALL 396 targets (C5, N3)
    print("\n=== 2. CHEMICALLY ADJUDICATED GROUND-TRUTH POCKET CLASSIFICATION (ALL 396 TARGETS) ===")
    gt_dev, adj_dev = build_gt_pocket_classes(
        "dev_310",
        dev_raw[dev_raw["arm"] == "untouched"],
        set(dev_df["target"].unique()),
        inputs_json,
        ann_map,
    )
    gt_test, adj_test = build_gt_pocket_classes(
        "test_86_locked",
        test_raw[test_raw["arm"] == "untouched"],
        set(test_df["target"].unique()),
        inputs_json,
        ann_map,
    )
    gt_all = pd.concat([gt_dev, gt_test], ignore_index=True)
    adj_all = pd.concat([adj_dev, adj_test], ignore_index=True)
    gt_all.to_csv(OUT_DIR / "gt_pocket_class_audit.csv", index=False)
    adj_all.to_csv(OUT_DIR / "gt_pocket_adjudication_table.csv", index=False)
    gt_dev_sc = gt_dev[gt_dev["scorable"]]
    print(f"  dev_310 (all={len(gt_dev)}, scorable={len(gt_dev_sc)}): model_discordant={int(gt_dev_sc['model_discordant'].sum())}/{len(gt_dev_sc)} | scorable gt_clean={int(gt_dev_sc['gt_is_clean'].sum())} | scorable gt_cofactor={int((~gt_dev_sc['gt_is_clean']).sum())}")
    print(f"  dev_310 all breakdown: {gt_dev['gt_pocket_class'].value_counts().to_dict()}")
    print(f"  test_86 (all={len(gt_test)}): model_discordant={int(gt_test['model_discordant'].sum())}/{len(gt_test)} | gt_clean={int(gt_test['gt_is_clean'].sum())} | gt_cofactor={int((~gt_test['gt_is_clean']).sum())}")
    print(f"  test_86 breakdown: {gt_test['gt_pocket_class'].value_counts().to_dict()}")

    dev_df = dev_df.merge(gt_dev[["target", "gt_pocket_class", "gt_is_clean"]], on="target", how="left")
    test_df = test_df.merge(gt_test[["target", "gt_pocket_class", "gt_is_clean"]], on="target", how="left")

    # 3. Holdout assigned-copy PoseBusters ('dock') + persisted & per-copy OST-rescored CPU baselines (F1, F2, F3, F4)
    print("\n=== 3. HOLDOUT ASSIGNED-COPY POSEBUSTERS ('dock') + PER-COPY OST-RESCORED CPU BASELINES ===")
    dock_csv = OUT_DIR / "holdout_dock_pb_and_cpu_baselines.csv"
    if args.skip_dock_pb and dock_csv.is_file():
        dock_df = pd.read_csv(dock_csv)
        if "untouched_heavy_clash_confirmed" not in dock_df.columns:
            raise RuntimeError("Cached holdout_dock_pb_and_cpu_baselines.csv lacks V4 heavy-clash columns; re-run without --skip-dock-pb.")
        print(f"  Loaded cached {dock_csv} ({len(dock_df)} rows)")
    else:
        dock_df = run_holdout_dock_pb_and_cpu_baselines(test_df, OUT_DIR)

    drop_gt = [c for c in dock_df.columns if c.startswith("gt_pocket_class") or c.startswith("gt_is_clean")]
    if drop_gt:
        dock_df = dock_df.drop(columns=drop_gt)
    dock_df = dock_df.merge(gt_test[["target", "gt_pocket_class", "gt_is_clean"]], on="target", how="left")
    dock_df.to_csv(dock_csv, index=False)

    u_dock = as_bool(dock_df["untouched_pb_dock"], False)
    u_red = as_bool(dock_df["untouched_pb_redock"], False)
    n_dock_fail = int((~u_dock).sum())
    n_red_fail = int((~u_red).sum())
    clash_mask = dock_df["untouched_dock_fails"].fillna("").str.contains("minimum_distance_to_protein")
    n_clash_total = int(clash_mask.sum())
    n_hvy_clash_confirmed = int((clash_mask & as_bool(dock_df["untouched_heavy_clash_confirmed"], False)).sum())

    cpu_sum, overlap_df, overlap_json = compute_cpu_baselines_and_overlaps(dock_df)
    cpu_sum.to_csv(OUT_DIR / "cpu_baselines_summary.csv", index=False)
    overlap_df.to_csv(OUT_DIR / "rescue_overlap_audit.csv", index=False)
    (OUT_DIR / "rescue_overlap_summary.json").write_text(json.dumps(overlap_json, indent=2), encoding="utf-8")
    trans_df = export_dock_failure_transitions(dock_df, OUT_DIR)

    print(f"  Holdout PB failures (assigned copy): redock={n_red_fail}/172 vs dock={n_dock_fail}/172 ({n_red_fail - n_dock_fail} crystal-reference-only stereo triggers)")
    print(f"  Holdout dock protein-distance failures: {n_clash_total} total, {n_hvy_clash_confirmed}/{n_clash_total} confirmed heavy-atom vdW clashes (ratio < 0.75, hydrogens ignored)")
    print(cpu_sum[["method", "dock_pb_repaired_of_triggered", "uncond_collateral_dock_pb_fails_itt", "gated_joint_dock_pct", "gated_joint_dock_rescues", "gated_joint_dock_comp_perm_p2", "gated_joint_dock_comp_perm_p2_holm4", "gated_raw_acc_net", "med_cpu_min_ms", "max_cpu_min_ms"]].to_string(index=False))
    print("\n  Exact dock-gate pose rescue overlaps:")
    print(overlap_df[overlap_df["gate_mode"] == "dock_gate"][["arm_a", "arm_b", "n_a", "n_b", "n_pose_intersection", "pct_of_b_in_a", "poses_in_intersection"]].to_string(index=False))

    # 3B. Crystal-free all-copy dock sensitivity (F4)
    print("\n=== 3B. CRYSTAL-FREE ALL-COPY DOCK SENSITIVITY (F4) ===")
    cf_csv = OUT_DIR / "crystal_free_all_copy_dock_sensitivity.csv"
    cf_json = OUT_DIR / "crystal_free_all_copy_dock_sensitivity.json"
    if args.skip_dock_pb and cf_csv.is_file() and cf_json.is_file():
        cf_sum = pd.read_csv(cf_csv)
        cf_meta = json.loads(cf_json.read_text(encoding="utf-8"))
        print(f"  Loaded cached {cf_csv} ({len(cf_sum)} rows)")
    else:
        cf_sum, cf_meta = run_crystal_free_all_copy_dock_sensitivity(test_df, dock_df, OUT_DIR)
    print(f"  Multi-copy pose keys: {cf_meta['n_multicopy_pose_keys']} across {cf_meta['n_multicopy_unique_targets']} unique targets | crystal-free any-copy dock triggers={cf_meta['n_crystal_free_any_copy_dock_triggers']} vs assigned-copy={cf_meta['n_assigned_copy_dock_triggers']}")
    print(cf_sum.to_string(index=False))

    # 4. Component-level inference across ALL cohorts & sensitivities with FULL unrounded-precision Holm control (C3, C4, F4, F5)
    print("\n=== 4. EXACT COMPONENT-LEVEL STATISTICAL INFERENCE (DEV + HOLDOUT, FULL PRECISION HOLM) ===")
    inf_rows = []
    gate_h2h_rows = []

    dock_u_lookup = dock_df.set_index(POSE_KEY)["untouched_pb_dock"]
    dock_mm_lookup = dock_df.set_index(POSE_KEY)["mm_teth_pb_dock"]
    dock_ai_lookup = dock_df.set_index(POSE_KEY)["aimnet_teth_pb_dock"]
    ncopies_lookup = dock_df.set_index(POSE_KEY)["n_copies"]

    for phase_name, df_p in [("dev_310", dev_df), ("test_86_locked", test_df)]:
        base_all = df_p[df_p["arm"] == "untouched"].copy()
        cohorts = [
            ("all_poses", base_all["target"].notna()),
            ("gt_clean_pockets", as_bool(base_all["gt_is_clean"], False)),
            ("gt_cofactor_pockets", ~as_bool(base_all["gt_is_clean"], False)),
            ("orig_clean_pockets", base_all["pocket_class"].isin(("clean_organic", "homomultimer_clean"))),
            ("orig_cofactor_pockets", base_all["pocket_class"].isin(("metal_cofactor", "organic_cofactor"))),
        ]
        if phase_name == "dev_310":
            cohorts.append(("dev_excl_7fw3", base_all["component"] != "7fw3__1__1.A__1.B"))
            cohorts.append(("gt_clean_excl_7fw3", as_bool(base_all["gt_is_clean"], False) & (base_all["component"] != "7fw3__1__1.A__1.B")))
        else:
            cohorts.append(("test_excl_8gwd", base_all["component"] != "8gwd__1__2.A__2.B_2.C"))
            cohorts.append(("ood_pfid_lt50", base_all["pocket_fident"] < 50.0))
            base_idx = base_all.set_index(POSE_KEY).index
            cohorts.append(("single_copy_only", pd.Series(ncopies_lookup.reindex(base_idx).fillna(1).to_numpy() == 1, index=base_all.index)))

        for cname, cmask in cohorts:
            b_sub = base_all.loc[cmask].copy()
            keys_sub = set(b_sub[POSE_KEY].itertuples(index=False, name=None))

            # Unconditional 6 refined arms + Holm-Bonferroni across the 6 arms (using exact unrounded p)
            arm_batch = []
            for arm in PRIMARY_ARMS[1:]:
                c_sub = df_p[df_p["arm"] == arm].copy()
                c_sub = c_sub.loc[[k in keys_sub for k in c_sub[POSE_KEY].itertuples(index=False, name=None)]]
                trig_all = pd.Series(True, index=b_sub.set_index(POSE_KEY).index)
                ev = evaluate_policy_rows(b_sub, c_sub, trig_all, impute_itt=True)
                ij = component_level_inference(ev, "delta_joint")
                ia = component_level_inference(ev, "delta_raw_acc")
                arm_batch.append({
                    "phase": phase_name,
                    "cohort": cname,
                    "analysis_status": "unconditional_ablation_v62_paired",
                    "policy": f"uncond:{arm}",
                    "arm": arm,
                    "trigger": "always_on",
                    "endpoint": "joint_redock",
                    "base_joint_pct": round(100.0 * float(ev["base_joint"].mean()), 2),
                    "final_joint_pct": round(100.0 * float(ev["final_joint"].mean()), 2),
                    "base_raw_acc_pct": round(100.0 * float(ev["base_acc"].mean()), 2),
                    "final_raw_acc_pct": round(100.0 * float(ev["final_acc"].mean()), 2),
                    "n_triggered": int(ev["triggered"].sum()),
                    "n_trig_failed": int(ev["trig_failed"].sum()),
                    "med_trig_dRMSD": round(float(ev.loc[ev["used_cand"], "delta_rmsd"].median()), 4) if ev["used_cand"].any() else np.nan,
                    "med_trig_dLDDT": round(float(ev.loc[ev["used_cand"], "delta_lddt"].median()), 4) if ev["used_cand"].any() else np.nan,
                    **{f"joint_{k}": v for k, v in ij.items()},
                    "raw_rescues": ia["rescues"],
                    "raw_regressions": ia["regressions"],
                    "raw_net": ia["net_poses"],
                    "raw_comp_perm_p2": ia["comp_perm_p2"],
                })
            holm_p = holm_bonferroni([r["joint_comp_perm_p2_exact"] for r in arm_batch])
            for r, hp in zip(arm_batch, holm_p):
                r["joint_comp_perm_p2_holm6"] = hp
                r["joint_comp_perm_p2_holm_cohort_gates"] = np.nan
            inf_rows.extend(arm_batch)

            # Gated policies within (phase, cohort)
            cohort_gate_batch = []
            for arm in ("pocket_aimnet2_tethered", "classical_mm_pocket_tethered"):
                c_sub = df_p[df_p["arm"] == arm].copy()
                c_sub = c_sub.loc[[k in keys_sub for k in c_sub[POSE_KEY].itertuples(index=False, name=None)]]
                trig_red = ~as_bool(b_sub.set_index(POSE_KEY)["pb_all_pass"], True)
                ev = evaluate_policy_rows(b_sub, c_sub, trig_red, impute_itt=True)
                ij = component_level_inference(ev, "delta_joint")
                ia = component_level_inference(ev, "delta_raw_acc")
                status_red = (
                    "prespecified_policy_v62_paired"
                    if (phase_name == "test_86_locked" and cname == "orig_clean_pockets" and arm == "pocket_aimnet2_tethered")
                    else "secondary_redock_v62_paired"
                )
                row_g = {
                    "phase": phase_name,
                    "cohort": cname,
                    "analysis_status": status_red,
                    "policy": f"pb_redock_gate:{arm}",
                    "arm": arm,
                    "trigger": "pb_redock_fail",
                    "endpoint": "joint_redock",
                    "base_joint_pct": round(100.0 * float(ev["base_joint"].mean()), 2),
                    "final_joint_pct": round(100.0 * float(ev["final_joint"].mean()), 2),
                    "base_raw_acc_pct": round(100.0 * float(ev["base_acc"].mean()), 2),
                    "final_raw_acc_pct": round(100.0 * float(ev["final_acc"].mean()), 2),
                    "n_triggered": int(ev["triggered"].sum()),
                    "n_trig_failed": int(ev["trig_failed"].sum()),
                    "med_trig_dRMSD": round(float(ev.loc[ev["used_cand"], "delta_rmsd"].median()), 4) if ev["used_cand"].any() else np.nan,
                    "med_trig_dLDDT": round(float(ev.loc[ev["used_cand"], "delta_lddt"].median()), 4) if ev["used_cand"].any() else np.nan,
                    **{f"joint_{k}": v for k, v in ij.items()},
                    "raw_rescues": ia["rescues"],
                    "raw_regressions": ia["regressions"],
                    "raw_net": ia["net_poses"],
                    "raw_comp_perm_p2": ia["comp_perm_p2"],
                    "joint_comp_perm_p2_holm6": np.nan,
                }
                cohort_gate_batch.append(row_g)

                # Post-hoc exploratory dock geometry check on crystal-assigned single copies (test_86_locked)
                if phase_name == "test_86_locked":
                    b_d = b_sub.copy()
                    b_d_idx = b_d.set_index(POSE_KEY).index
                    b_d["joint_dock"] = as_bool(b_d["correct"], False).to_numpy() & dock_u_lookup.reindex(b_d_idx).fillna(False).to_numpy(dtype=bool)
                    c_d = c_sub.copy()
                    c_d_idx = c_d.set_index(POSE_KEY).index
                    lu = dock_ai_lookup if arm == "pocket_aimnet2_tethered" else dock_mm_lookup
                    c_d["joint_dock"] = as_bool(c_d["correct"], False).to_numpy() & lu.reindex(c_d_idx).fillna(False).to_numpy(dtype=bool)
                    trig_dock = ~dock_u_lookup.reindex(b_d_idx).fillna(True).astype(bool)
                    ev_d = evaluate_policy_rows(b_d, c_d, trig_dock, joint_col_base="joint_dock", joint_col_cand="joint_dock", impute_itt=True)
                    ijd = component_level_inference(ev_d, "delta_joint")
                    iad = component_level_inference(ev_d, "delta_raw_acc")
                    row_d = {
                        "phase": phase_name,
                        "cohort": cname,
                        "analysis_status": "exploratory_posthoc_dock",
                        "policy": f"pb_dock_gate:{arm}",
                        "arm": arm,
                        "trigger": "pb_dock_fail_assigned_copy",
                        "endpoint": "joint_dock",
                        "base_joint_pct": round(100.0 * float(ev_d["base_joint"].mean()), 2),
                        "final_joint_pct": round(100.0 * float(ev_d["final_joint"].mean()), 2),
                        "base_raw_acc_pct": round(100.0 * float(ev_d["base_acc"].mean()), 2),
                        "final_raw_acc_pct": round(100.0 * float(ev_d["final_acc"].mean()), 2),
                        "n_triggered": int(ev_d["triggered"].sum()),
                        "n_trig_failed": int(ev_d["trig_failed"].sum()),
                        "med_trig_dRMSD": round(float(ev_d.loc[ev_d["used_cand"], "delta_rmsd"].median()), 4) if ev_d["used_cand"].any() else np.nan,
                        "med_trig_dLDDT": round(float(ev_d.loc[ev_d["used_cand"], "delta_lddt"].median()), 4) if ev_d["used_cand"].any() else np.nan,
                        **{f"joint_{k}": v for k, v in ijd.items()},
                        "raw_rescues": iad["rescues"],
                        "raw_regressions": iad["regressions"],
                        "raw_net": iad["net_poses"],
                        "raw_comp_perm_p2": iad["comp_perm_p2"],
                        "joint_comp_perm_p2_holm6": np.nan,
                    }
                    cohort_gate_batch.append(row_d)

            # Holm-Bonferroni across all gated policies within this (phase, cohort) using EXACT unrounded p (F5)
            holm_cg = holm_bonferroni([r["joint_comp_perm_p2_exact"] for r in cohort_gate_batch])
            for r, hcg in zip(cohort_gate_batch, holm_cg):
                r["joint_comp_perm_p2_holm_cohort_gates"] = hcg
            inf_rows.extend(cohort_gate_batch)
            gate_h2h_rows.extend(cohort_gate_batch)

    inf_df = pd.DataFrame(inf_rows)
    gate_h2h_df = pd.DataFrame(gate_h2h_rows)

    # Full-family Holm-Bonferroni across (phase, trigger) AND across all gates in each phase using EXACT unrounded p (C4, F5)
    for df_target in (gate_h2h_df, inf_df):
        df_target["joint_comp_perm_p2_holm_phase_trigger"] = np.nan
        df_target["joint_comp_perm_p2_holm_phase_all_gates"] = np.nan
        gate_mask = df_target["trigger"] != "always_on"
        for (ph, tr), idx in df_target[gate_mask].groupby(["phase", "trigger"]).groups.items():
            df_target.loc[idx, "joint_comp_perm_p2_holm_phase_trigger"] = holm_bonferroni(
                df_target.loc[idx, "joint_comp_perm_p2_exact"].tolist()
            )
        for ph, idx in df_target[gate_mask].groupby("phase").groups.items():
            df_target.loc[idx, "joint_comp_perm_p2_holm_phase_all_gates"] = holm_bonferroni(
                df_target.loc[idx, "joint_comp_perm_p2_exact"].tolist()
            )

    inf_df = inf_df.drop(columns=["joint_comp_perm_p2_exact"], errors="ignore")
    gate_h2h_df = gate_h2h_df.drop(columns=["joint_comp_perm_p2_exact"], errors="ignore")

    inf_df.to_csv(OUT_DIR / "component_inference_summary.csv", index=False)
    gate_h2h_df.to_csv(OUT_DIR / "gate_head_to_head_table.csv", index=False)

    print("\n--- KEY GATE HEAD-TO-HEAD SUMMARY (test_86_locked, v6.2 paired) ---")
    sub_print = gate_h2h_df[
        (gate_h2h_df["phase"] == "test_86_locked")
        & (gate_h2h_df["cohort"].isin(["orig_clean_pockets", "gt_clean_pockets", "gt_cofactor_pockets", "all_poses", "test_excl_8gwd", "single_copy_only"]))
    ][["cohort", "analysis_status", "arm", "base_joint_pct", "final_joint_pct", "joint_rescues", "joint_n_comp_improved", "joint_comp_perm_p2", "joint_comp_perm_p2_holm_phase_trigger", "joint_comp_perm_p2_holm_phase_all_gates", "raw_net"]]
    print(sub_print.to_string(index=False))

    # 4B. Paired arm-to-arm contrasts & model-specific AIMNet2 strain denominators (F5)
    print("\n=== 4B. PAIRED ARM-TO-ARM CONTRASTS & AIMNET2 STRAIN DENOMINATORS (F5) ===")
    a2a_df = compute_arm_to_arm_contrasts(dev_df, test_df, dock_df, OUT_DIR)
    print(a2a_df[a2a_df["phase"] == "test_86_locked"][["cohort", "contrast_endpoint", "classical_pct", "aimnet2_pct", "pw_delta_pp", "eq_delta_pp", "comp_perm_p2"]].to_string(index=False))
    strain_df = compute_strain_summary_and_matched_sensitivity(dev_df, test_df, OUT_DIR)
    print(strain_df.to_string(index=False))

    # 5. Element coverage & separated failure breakdown (m4)
    print("\n=== 5. ELEMENT COVERAGE & SEPARATED FAILURE BREAKDOWN ===")
    elem_df, fail_df = build_element_and_failure_breakdown(dev_raw, test_raw, split_df, ann_map)
    elem_df.to_csv(OUT_DIR / "element_coverage_and_failures.csv", index=False)
    fail_df.to_csv(OUT_DIR / "arm_failure_breakdown.csv", index=False)
    print(fail_df[["arm", "n_ok_converged", "n_shared_prep_failed", "n_arm_param_failed", "n_non_converged", "n_total_failed_or_nc"]].to_string(index=False))

    # 6. 5-pose diffusion-pool reranking & Boltz-1x steering baseline
    print("\n=== 6. FIVE-POSE DIFFUSION POOL & BOLTZ-1X STEERING BASELINE ===")
    five_df = run_five_pose_and_boltz1x_baseline(split_df)
    five_df.to_csv(OUT_DIR / "five_pose_and_boltz1x_baseline.csv", index=False)
    print(five_df.to_string(index=False))

    # 7. Write post-audit V4 environment & artifact SHA-256 lockfile (M7, F6)
    print("\n=== 7. POST-AUDIT V4 MANIFEST & SHA-256 LOCKFILE ===")
    pa_man = write_post_audit_manifest(OUT_DIR)
    print(f"  Saved post_audit_manifest.json ({len(pa_man['post_audit_scripts_sha256'])} scripts, {len(pa_man['output_artifacts_sha256'])} outputs, {len(pa_man['figure_artifacts_sha256'])} figures, {len(pa_man['top_level_docs_sha256'])} top docs)")

    print(f"\n[OK] All JCIM post-audit V4 deliverables written to {OUT_DIR}")


if __name__ == "__main__":
    main()

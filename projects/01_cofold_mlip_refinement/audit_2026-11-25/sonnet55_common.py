"""Independent re-implementation (does NOT import project code) used by the sonnet55 audit.
Read-only on project files. Windows paths."""
import json
import numpy as np
import pandas as pd

ROOT = "E:/JCIM/projects/01_cofold_mlip_refinement"
SPLIT = "E:/JCIM/analysis/pose_study/split.csv"
KEY = ["model", "target", "ligand_instance_chain", "seed", "sample"]
ARMS = ["untouched", "classical_mm", "classical_mm_pocket", "classical_mm_pocket_tethered",
        "mlmm_aimnet2_pocket", "pocket_aimnet2", "pocket_aimnet2_tethered"]
CLEAN = ["clean_organic", "homomultimer_clean"]
SPECIAL = ["metal_cofactor", "organic_cofactor"]


def load(phase):
    d = pd.read_csv(f"{ROOT}/work/{phase}/scored_results.csv")
    sp = pd.read_csv(SPLIT)[["target", "component", "release_date", "entry_pdb_id", "ligand_smiles", "scaffold", "split"]]
    d = d.merge(sp, on="target", how="left")
    return d


def wide(d):
    """One row per pose with per-arm columns. ok=refinement usable (status ok & converged & ost ok)."""
    base = d[d.arm == "untouched"].set_index(KEY)
    pc = base["pocket_class"]
    rows = base[["component", "pocket_class", "release_date", "entry_pdb_id", "ligand_smiles", "scaffold"]].copy()
    for arm in ARMS:
        a = d[d.arm == arm].set_index(KEY)
        a = a.reindex(base.index)
        ok = (a["status"].eq("ok") & a["converged"].astype("boolean").fillna(False).astype(bool)
              & a["ost_status"].eq("ok") & a["correct"].notna())
        if arm == "untouched":
            ok = a["ost_status"].eq("ok") & a["correct"].notna()
        rows[f"{arm}__ok"] = ok.values
        rows[f"{arm}__correct"] = a["correct"].astype("boolean").fillna(False).astype(bool).values
        rows[f"{arm}__pb"] = a["pb_all_pass"].astype("boolean").fillna(False).astype(bool).values
        rows[f"{arm}__pb_na"] = a["pb_all_pass"].isna().values
        rows[f"{arm}__rmsd"] = a["rmsd"].values
        rows[f"{arm}__lddt"] = a["lddt_pli"].values
        rows[f"{arm}__status"] = a["status"].values
    return rows.reset_index()


def joint(w, arm, itt=True):
    """joint endpoint for arm. ITT: fallback to untouched when arm not ok."""
    j = w[f"{arm}__correct"] & w[f"{arm}__pb"]
    ju = w["untouched__correct"] & w["untouched__pb"]
    if itt:
        return j.where(w[f"{arm}__ok"], ju)
    return j.where(w[f"{arm}__ok"], np.nan)

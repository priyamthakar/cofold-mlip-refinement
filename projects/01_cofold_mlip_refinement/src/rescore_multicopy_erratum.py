r"""
Protocol v6.1 Post-Audit Multi-Copy Scoring Correction (Fixes Independent Neon V3 Critical Bug N1).

Root cause (verified on disk):
  - `src/refine_poses.py:814` persists multi-copy ligand SDFs as `..._ligand_copy{copy_idx}.sdf`
    (no underscore between `copy` and `{copy_idx}`).
  - `src/score_poses.py:65` extracts copy index via `re.search(r"copy_(\d+)", label)` (requiring an
    underscore), which silently fell back to `assigned_copy_idx = 0` on 100% (5,460/5,460) of frozen
    Protocol v6 rows (`277/4,274` mismatched in `dev_310`; `120/1,186` mismatched in `test_86_locked`).
  - As a result, PoseBusters (`redock` & `dock`) and `copy_strain_metrics` were evaluated on `copy0`
    even when OpenStructure assigned `copy1..copy4` for crystal RMSD/LDDT-PLI.

Design principle:
  - Keeps ALL 7 frozen Protocol v6 `src/*.py` files and original `work/{phase}/scored_results.csv`
    100% UNTOUCHED so `frozen_gate_config.json` SHA-256 verification remains 7/7 intact.
  - Deterministically re-evaluates PoseBusters (`config="redock"`, exact `score_poses.py` logic) and
    selects `copy_strain_metrics[true_copy_idx]` on the EXACT `ost_model_ligand` SDF across every
    mismatched row in `dev_310` and `test_86_locked`.
  - Outputs:
      * `work/jcim_manuscript/scored_results_dev_310_v61_multicopy_fixed.csv`
      * `work/jcim_manuscript/scored_results_test_86_locked_v61_multicopy_fixed.csv`
      * `work/jcim_manuscript/multicopy_erratum_audit.csv`
      * `work/jcim_manuscript/multicopy_erratum_summary.json`
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
import re
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SRC_DIR = Path(__file__).resolve().parent
PROJ_DIR = SRC_DIR.parent
OUT_DIR = PROJ_DIR / "work" / "jcim_manuscript"
POSE_KEY = ["model", "target", "ligand_instance_chain", "seed", "sample"]


def infer_true_copy_idx(ost_model_ligand: str | float | None, n_copies: int = 1) -> int:
    """Resolve the true 0-based copy index from `ost_model_ligand` (handles `copy{k}` and `copy_{k}`)."""
    if n_copies <= 1 and not isinstance(ost_model_ligand, str):
        return 0
    label = str(ost_model_ligand or "")
    m = re.search(r"copy_?(\d+)", label)
    if m:
        idx = int(m.group(1))
        if n_copies <= 1 or 0 <= idx < n_copies:
            return idx
    m2 = re.search(r"(\d+)$", label)
    if m2:
        idx = int(m2.group(1)) - 1
        if 0 <= idx < max(n_copies, 1):
            return idx
    return 0


def map_vm_path(p: str | float) -> Path | None:
    if not isinstance(p, str) or not p:
        return None
    prefix = "/content/jcim_repo/projects/01_cofold_mlip_refinement/"
    rel = p[len(prefix):] if p.startswith(prefix) else p
    for root in (
        PROJ_DIR,
        PROJ_DIR / "colab_runs" / "dev_310_v6" / "results",
        PROJ_DIR / "colab_runs" / "test_86_locked_v6" / "results",
    ):
        cand = root / rel
        if cand.is_file():
            return cand
    direct = Path(p)
    return direct if direct.is_file() else None


def find_ref_lig(phase: str, target: str, ligand_instance_chain: str) -> Path:
    gt_dir = PROJ_DIR / "work" / phase / "ground_truth" / target
    ref_lig = gt_dir / "ligand_files" / f"{ligand_instance_chain}.sdf"
    if not ref_lig.is_file():
        ref_lig = gt_dir / f"{ligand_instance_chain}.sdf"
    if not ref_lig.is_file():
        raise FileNotFoundError(f"Missing reference ligand SDF for {phase}/{target}/{ligand_instance_chain}")
    return ref_lig


_WORKER_PB_REDOCK = None


def _init_pb_redock():
    global _WORKER_PB_REDOCK
    import warnings as _w
    _w.filterwarnings("ignore")
    from posebusters import PoseBusters
    _WORKER_PB_REDOCK = PoseBusters(config="redock")


def _score_one_pb_redock(task: dict[str, Any]) -> dict[str, Any]:
    global _WORKER_PB_REDOCK
    if _WORKER_PB_REDOCK is None:
        _init_pb_redock()
    buster = _WORKER_PB_REDOCK
    df = buster.bust([task["lig_sdf"]], task["ref_lig"], task["rec_pdb"])
    row = df.iloc[0].to_dict()
    skip_keys = {"rmsd_≤_2å", "rmsd_<=_2a"}
    bool_cols = {
        k: bool(v) for k, v in row.items()
        if isinstance(v, (bool, np.bool_)) and k.lower() not in skip_keys and "rmsd" not in k.lower()
    }
    fails = sorted(k for k, v in bool_cols.items() if not v)
    return {
        "row_idx": task["row_idx"],
        "pb_status": "ok",
        "pb_config": "redock",
        "pb_all_pass": all(bool_cols.values()) if bool_cols else False,
        "pb_pass_count": sum(bool_cols.values()),
        "pb_total_checks": len(bool_cols),
        "pb_no_clashes": bool_cols.get("minimum_distance_to_protein"),
        "pb_bond_lengths": bool_cols.get("bond_lengths"),
        "pb_bond_angles": bool_cols.get("bond_angles"),
        "pb_internal_energy": bool_cols.get("internal_energy"),
        "pb_chirality": bool_cols.get("tetrahedral_chirality"),
        "pb_double_bond_stereo": bool_cols.get("double_bond_stereochemistry"),
        "pb_fails": ";".join(fails),
    }


def load_refinement_log_map(phase: str) -> dict[tuple, dict[str, Any]]:
    log_path = PROJ_DIR / "work" / phase / "refinement_log.jsonl"
    latest: dict[tuple, dict[str, Any]] = {}
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        key = (
            str(rec["model"]),
            str(rec["target"]),
            str(rec["ligand_instance_chain"]),
            int(rec["seed"]),
            int(rec["sample"]),
            str(rec["arm"]),
        )
        latest[key] = rec
    return latest


def rescore_phase_multicopy(phase: str) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    scored_path = PROJ_DIR / "work" / phase / "scored_results.csv"
    df = pd.read_csv(scored_path)
    log_map = load_refinement_log_map(phase)

    tasks: list[dict[str, Any]] = []
    meta_by_row: dict[int, dict[str, Any]] = {}
    missing_sdf_rows = 0

    for row_idx, r in df.iterrows():
        if str(r.get("ost_status")) != "ok":
            continue
        key = (
            str(r["model"]),
            str(r["target"]),
            str(r["ligand_instance_chain"]),
            int(r["seed"]),
            int(r["sample"]),
            str(r["arm"]),
        )
        rec = log_map.get(key, {})
        raw_sdfs = rec.get("ligand_sdfs") or [r["ligand_sdf"]]
        n_copies = len(raw_sdfs)
        true_idx = infer_true_copy_idx(r.get("ost_model_ligand"), n_copies=n_copies)
        old_idx = int(r["assigned_copy_idx"]) if pd.notna(r.get("assigned_copy_idx")) else 0

        # Resolve the true SDF path even for copy0 if ligand_sdf pointed to the multi-mol primary SDF
        true_sdf_vm = raw_sdfs[true_idx] if true_idx < n_copies else raw_sdfs[0]
        if true_idx == old_idx and str(r.get("ligand_sdf")) == str(true_sdf_vm):
            continue

        # Only rows where true_idx != old_idx had wrong PoseBusters / strain scoring
        # (Wait: for copy0 multi-copy rows, score_poses.py ALREADY scored model_lig_sdfs[0] == copy0,
        #  even though `rec["ligand_sdf"]` stored the multi-mol primary_sdf path! Fix `ligand_sdf`
        #  for ALL multi-copy rows so `jcim_post_audit_suite.py` dock PB scores the exact single-copy SDF!)
        true_sdf_local = map_vm_path(true_sdf_vm)
        if true_sdf_local is None:
            # Fallback: try ost_model_ligand directly
            true_sdf_local = map_vm_path(r.get("ost_model_ligand"))
        if true_sdf_local is None:
            missing_sdf_rows += 1
            raise FileNotFoundError(f"Missing true-copy SDF for {phase} {key}: {true_sdf_vm}")

        # Always update `ligand_sdf` to the exact single-copy assigned SDF path so dock PB uses it too
        df.at[row_idx, "ligand_sdf"] = true_sdf_vm

        if true_idx == old_idx:
            continue

        rec_pdb_local = map_vm_path(r["receptor_pdb"])
        if rec_pdb_local is None:
            raise FileNotFoundError(f"Missing receptor PDB for {phase} {key}: {r['receptor_pdb']}")
        ref_lig = find_ref_lig(phase, str(r["target"]), str(r["ligand_instance_chain"]))

        tasks.append({
            "row_idx": int(row_idx),
            "lig_sdf": str(true_sdf_local),
            "rec_pdb": str(rec_pdb_local),
            "ref_lig": str(ref_lig),
        })
        meta_by_row[int(row_idx)] = {
            "phase": phase,
            "model": str(r["model"]),
            "target": str(r["target"]),
            "ligand_instance_chain": str(r["ligand_instance_chain"]),
            "seed": int(r["seed"]),
            "sample": int(r["sample"]),
            "arm": str(r["arm"]),
            "n_copies": n_copies,
            "old_assigned_copy_idx": old_idx,
            "true_assigned_copy_idx": true_idx,
            "correct": bool(r["correct"]) if pd.notna(r["correct"]) else False,
            "old_pb_all_pass": bool(r["pb_all_pass"]) if pd.notna(r["pb_all_pass"]) else False,
            "old_strain_kcal": float(r["strain_kcal"]) if pd.notna(r.get("strain_kcal")) else np.nan,
            "copy_strain_metrics": rec.get("copy_strain_metrics"),
        }

    n_workers = max(1, min(8, (os.cpu_count() or 4) - 1))
    print(f"[{phase}] Rescoring {len(tasks)} mismatched multi-copy rows (missing_sdfs={missing_sdf_rows}) with {n_workers} workers...", flush=True)
    t0 = time.perf_counter()
    audit_rows: list[dict[str, Any]] = []
    pb_flips = 0
    joint_flips = 0
    max_strain_diff = 0.0

    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_pb_redock) as ex:
        futs = [ex.submit(_score_one_pb_redock, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            ridx = res["row_idx"]
            meta = meta_by_row[ridx]
            true_idx = meta["true_assigned_copy_idx"]

            df.at[ridx, "assigned_copy_idx"] = true_idx
            for k in (
                "pb_status", "pb_config", "pb_all_pass", "pb_pass_count", "pb_total_checks",
                "pb_no_clashes", "pb_bond_lengths", "pb_bond_angles",
                "pb_internal_energy", "pb_chirality", "pb_double_bond_stereo",
            ):
                df.at[ridx, k] = res[k]

            new_strain = meta["old_strain_kcal"]
            csm = meta["copy_strain_metrics"]
            if isinstance(csm, list) and true_idx < len(csm) and isinstance(csm[true_idx], dict):
                for sk, sv in csm[true_idx].items():
                    if sk in df.columns:
                        df.at[ridx, sk] = sv
                if "strain_kcal" in csm[true_idx] and csm[true_idx]["strain_kcal"] is not None:
                    new_strain = float(csm[true_idx]["strain_kcal"])

            old_pb = meta["old_pb_all_pass"]
            new_pb = bool(res["pb_all_pass"])
            pb_changed = old_pb != new_pb
            old_joint = meta["correct"] and old_pb
            new_joint = meta["correct"] and new_pb
            joint_changed = old_joint != new_joint
            if pb_changed:
                pb_flips += 1
            if joint_changed:
                joint_flips += 1

            sdiff = abs(new_strain - meta["old_strain_kcal"]) if (np.isfinite(new_strain) and np.isfinite(meta["old_strain_kcal"])) else np.nan
            if np.isfinite(sdiff) and sdiff > max_strain_diff:
                max_strain_diff = float(sdiff)

            audit_rows.append({
                "phase": phase,
                "arm": meta["arm"],
                "model": meta["model"],
                "target": meta["target"],
                "ligand_instance_chain": meta["ligand_instance_chain"],
                "seed": meta["seed"],
                "sample": meta["sample"],
                "n_copies": meta["n_copies"],
                "old_assigned_copy_idx": meta["old_assigned_copy_idx"],
                "true_assigned_copy_idx": true_idx,
                "correct": meta["correct"],
                "old_pb_all_pass": old_pb,
                "new_pb_all_pass": new_pb,
                "pb_flipped": pb_changed,
                "joint_flipped": joint_changed,
                "new_pb_fails": res["pb_fails"],
                "old_strain_kcal": round(meta["old_strain_kcal"], 4) if np.isfinite(meta["old_strain_kcal"]) else np.nan,
                "new_strain_kcal": round(new_strain, 4) if np.isfinite(new_strain) else np.nan,
                "abs_strain_diff_kcal": round(sdiff, 4) if np.isfinite(sdiff) else np.nan,
            })
            if i % 80 == 0 or i == len(tasks):
                print(f"  [{phase}] {i}/{len(tasks)} rescored ({time.perf_counter() - t0:.1f}s)", flush=True)

    out_csv = OUT_DIR / f"scored_results_{phase}_v61_multicopy_fixed.csv"
    df.to_csv(out_csv, index=False)
    summary = {
        "phase": phase,
        "total_rows": len(df),
        "mismatched_rows_rescored": len(tasks),
        "pb_all_pass_flips": pb_flips,
        "joint_redock_flips": joint_flips,
        "max_abs_strain_diff_kcal": round(max_strain_diff, 4),
        "output_csv": out_csv.name,
    }
    print(f"[OK] {phase}: rescored={len(tasks)}, pb_flips={pb_flips}, joint_flips={joint_flips}, max_strain_diff={max_strain_diff:.2f} kcal/mol -> {out_csv.name}")
    return df, audit_rows, summary


def check_dev_gate_selection_sensitivity(dev_v61: pd.DataFrame) -> dict[str, Any]:
    """Check whether `dev_310` clean-pocket PB-fail gate equal-component tiebreaker changes under v6.1 true-copy scores."""
    split_df = pd.read_csv(PROJ_DIR.parents[1] / "analysis" / "pose_study" / "split.csv")[["target", "component"]]
    df = dev_v61.merge(split_df, on="target", how="left")
    # Backfill pocket_class from preflight just as in gate_and_figures.py / jcim_post_audit_suite.py
    pre_path = PROJ_DIR / "work" / "dev_310" / "preflight_chemistry_report.csv"
    if pre_path.is_file() and df["pocket_class"].isna().any():
        pre = pd.read_csv(pre_path)[["model", "target", "ligand_instance_chain", "pocket_class"]].drop_duplicates(
            subset=["model", "target", "ligand_instance_chain"]
        ).rename(columns={"pocket_class": "_pre_pc"})
        df = df.merge(pre, on=["model", "target", "ligand_instance_chain"], how="left")
        df["pocket_class"] = df["pocket_class"].fillna(df["_pre_pc"]).drop(columns=[])
        df = df.drop(columns=["_pre_pc"])

    base = df[(df["arm"] == "untouched") & df["ost_status"].eq("ok") & df["correct"].notna()].copy()
    clean_base = base[base["pocket_class"].isin(("clean_organic", "homomultimer_clean"))].set_index(POSE_KEY)

    res = {}
    for arm in ("pocket_aimnet2_tethered", "classical_mm_pocket_tethered"):
        cand = df[df["arm"] == arm].set_index(POSE_KEY).reindex(clean_base.index)
        trig = ~clean_base["pb_all_pass"].astype("boolean").fillna(True).astype(bool)
        ok = cand["status"].eq("ok") & cand["converged"].astype("boolean").fillna(False).astype(bool) & cand["ost_status"].eq("ok") & cand["correct"].notna()
        use = trig & ok
        b_j = clean_base["correct"].astype(bool) & clean_base["pb_all_pass"].astype(bool)
        c_j = cand["correct"].astype("boolean").fillna(False).astype(bool) & cand["pb_all_pass"].astype("boolean").fillna(False).astype(bool)
        fin_j = np.where(use, c_j, b_j)
        delta = fin_j.astype(int) - b_j.astype(int)
        tmp = pd.DataFrame({"component": clean_base["component"].values, "delta": delta})
        eq_comp = float(tmp.groupby("component")["delta"].mean().mean())
        res[arm] = {
            "n_poses": len(tmp),
            "rescues": int((delta > 0).sum()),
            "regressions": int((delta < 0).sum()),
            "pw_delta": round(float(delta.mean()), 5),
            "eq_comp_delta": round(eq_comp, 5),
        }
    winner = max(res.items(), key=lambda kv: kv[1]["eq_comp_delta"])[0]
    return {"orig_clean_pb_gate_v61": res, "eq_comp_winner_v61": winner}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_audit: list[dict[str, Any]] = []
    summaries = {}
    dfs = {}
    for phase in ("dev_310", "test_86_locked"):
        df_fixed, arows, summ = rescore_phase_multicopy(phase)
        dfs[phase] = df_fixed
        all_audit.extend(arows)
        summaries[phase] = summ

    audit_df = pd.DataFrame(all_audit).sort_values(["phase", "arm", "model", "target"]).reset_index(drop=True)
    audit_df.to_csv(OUT_DIR / "multicopy_erratum_audit.csv", index=False)

    gate_sens = check_dev_gate_selection_sensitivity(dfs["dev_310"])
    out_summary = {
        "erratum_id": "Protocol_v6.1_MultiCopy_AssignedCopy_Correction",
        "root_cause": "src/refine_poses.py:814 writes _ligand_copy{k}.sdf (no underscore) while src/score_poses.py:65 matched r'copy_(\\d+)' (requiring underscore).",
        "phases": summaries,
        "dev_gate_selection_sensitivity": gate_sens,
        "flipped_rows_preview": audit_df[audit_df["pb_flipped"] | audit_df["joint_flipped"]].to_dict(orient="records"),
    }
    (OUT_DIR / "multicopy_erratum_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")

    print("\n=== ALL FLIPPED ROWS (PB OR JOINT) ACROSS DEV + TEST ===")
    flips = audit_df[audit_df["pb_flipped"] | audit_df["joint_flipped"]]
    if not flips.empty:
        print(flips[["phase", "arm", "model", "target", "true_assigned_copy_idx", "correct", "old_pb_all_pass", "new_pb_all_pass", "joint_flipped", "new_pb_fails"]].to_string(index=False))
    else:
        print("  (none)")
    print("\n=== DEV CLEAN-POCKET GATE SELECTION CHECK UNDER V6.1 ===")
    print(json.dumps(gate_sens, indent=2))


if __name__ == "__main__":
    main()

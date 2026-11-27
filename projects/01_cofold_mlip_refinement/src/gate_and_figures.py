"""
Reviewer-Hardened Gated Selective Refinement + Stratified Diagnostics + Figures (Protocol v6).

Key guarantees (D1 + D2 frozen policy):
  1. Primary gate objective (D1): Joint Accuracy & Physical Validity (`joint_acc_pb`:
     `RMSD < 2.0 A & LDDT-PLI > 0.8 & PoseBusters redock pass`), with raw crystal accuracy
     (`correct`) tracked alongside for full transparency.
  2. Pre-specified cohort filter (D2 — `run_all_620_primary_clean`):
       - Gate is fitted on clean-pocket rows (`pocket_class in ('clean_organic', 'homomultimer_clean')`)
         when `--cohort clean_pockets` (default).
       - `frozen_gate_config.json` cryptographically pins the endpoint, cohort filter,
         clean pocket classes, arm list, split SHA-256, dev score SHA-256s, and source-code
         SHA-256s, and `--apply-gate` enforces the exact same filter on `test_86_locked`.
  3. Adds explicit `never_trigger` (no-op) candidate so the gate is never forced on when
     net gain is <= 0.
  4. Triggers on NON-CIRCULAR `mmff_global_strain_kcal` (or PoseBusters physical failure).
  5. Evaluates gates WITHOUT fallback masking (`impute_fallback=False` default) via TRUE
     nested Leave-One-Component-Out (LOCO) CV.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from analyze_pilot import backfill_pocket_class, paired_arm, separate_unscored_base_poses
from extract_runs_n_poses import (
    CLEAN_POCKET_CLASSES,
    DEFAULT_POCKET_POLICY,
    POSE_KEY,
    PRIMARY_ARMS,
    SPECIAL_POCKET_CLASSES,
    locked_split,
    sha256_file,
)

PROJ_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJ_DIR.parents[1]
SRC_DIR = Path(__file__).resolve().parent


def payload_digest(payload: dict) -> str:
    clean = {k: v for k, v in payload.items() if k != "config_sha256"}
    raw = json.dumps(clean, indent=2, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def source_code_hashes() -> dict[str, str]:
    out = {}
    for name in (
        "extract_runs_n_poses.py",
        "refine_poses.py",
        "score_poses.py",
        "analyze_pilot.py",
        "gate_and_figures.py",
        "preflight_chemistry.py",
        "verify_dev310_readiness.py",
    ):
        p = SRC_DIR / name
        if p.is_file():
            out[name] = sha256_file(p)
    return out


def verify_frozen_gate(path: Path) -> dict:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if cfg.get("config_sha256") != payload_digest(cfg):
        raise ValueError("Gate checksum does not match its payload")
    _, lock = locked_split()
    dev_dir = PROJ_DIR / "work/dev_310"
    if (
        cfg.get("fitted_on_phase") != "dev_310"
        or cfg.get("split_sha256") != lock["split_sha256"]
        or cfg.get("dev_scored_sha256") != sha256_file(dev_dir / "scored_results.csv")
        or cfg.get("dev_parity_sha256") != sha256_file(dev_dir / "untouched_parity.csv")
    ):
        raise ValueError("Gate was frozen against a different split or development scores")
    return cfg


def load_enriched(phase: str) -> pd.DataFrame:
    work_dir = PROJ_DIR / "work" / phase
    df = pd.read_csv(work_dir / "scored_results.csv")
    df = backfill_pocket_class(df, work_dir)
    split = pd.read_csv(REPO_ROOT / "analysis" / "pose_study" / "split.csv")[["target", "component"]].drop_duplicates()
    ann = pd.read_csv(REPO_ROOT / "data" / "runs_n_poses_v6" / "annotations.csv")[
        ["system_id", "ligand_instance_chain", "pocket_fident", "morgan_tanimoto"]
    ].drop_duplicates()
    df = df.merge(split, on="target", how="left")
    df = df.merge(ann, left_on=["target", "ligand_instance_chain"], right_on=["system_id", "ligand_instance_chain"], how="left")
    return df


def filter_cohort(df: pd.DataFrame, cohort: str) -> tuple[pd.DataFrame, str]:
    """Apply pre-specified D2 cohort filter; returns (filtered_df, applied_cohort_label)."""
    if cohort == "all" or "pocket_class" not in df.columns:
        return df, "all"
    if cohort == "clean_pockets":
        sub = df.loc[df["pocket_class"].isin(CLEAN_POCKET_CLASSES)].copy()
        return sub, "clean_pockets"
    if cohort == "special_pockets":
        sub = df.loc[df["pocket_class"].isin(SPECIAL_POCKET_CLASSES)].copy()
        return sub, "special_pockets"
    raise ValueError(f"Unknown cohort filter: {cohort}")


def evaluate_gate(
    df: pd.DataFrame,
    arm: str,
    strain_thresh: float,
    trigger_on_pb_fail: bool,
    strain_col: str = "mmff_global_strain_kcal",
    impute_fallback: bool = False,
    endpoint: str = "joint_acc_pb",
    cohort: str = "all",
) -> dict:
    """
    Evaluate a zero-crystal-knowledge gate (including `arm='never_trigger'` no-op).
    `endpoint`:
      - `'joint_acc_pb'` (D1 primary): `correct & pb_all_pass`
      - `'correct'` (secondary): raw crystal accuracy `RMSD < 2 & lDDT-PLI > 0.8`
    When `impute_fallback=False` (default, strict per-protocol):
      - Triggered poses whose refinement failed or did not converge are NOT silently
        imputed from untouched; they are counted in `n_triggered_failed` and excluded
        from the per-protocol numerator/denominator.
    """
    if endpoint not in ("joint_acc_pb", "correct"):
        raise ValueError(f"Unsupported endpoint: {endpoint}")

    df_use, applied_cohort = filter_cohort(df, cohort)
    df_scorable, unscored_base = separate_unscored_base_poses(df_use)
    n_unscored_base = int(len(unscored_base))

    if arm == "never_trigger":
        base = df_scorable.loc[df_scorable["arm"].eq("untouched")]
        n = len(base)
        acc = float(base["correct"].astype(bool).mean()) if n else 0.0
        if "pb_all_pass" in base.columns and n:
            joint = float((base["correct"].astype(bool) & base["pb_all_pass"].astype("boolean").fillna(False).astype(bool)).mean())
        else:
            joint = 0.0
        ep_pct = joint if endpoint == "joint_acc_pb" else acc
        return {
            "arm": "never_trigger",
            "endpoint": endpoint,
            "cohort": applied_cohort,
            "strain_col": strain_col,
            "strain_thresh_kcal": None,
            "trigger_on_pb_fail": False,
            "impute_fallback": impute_fallback,
            "n_pairs": n,
            "n_eval": n,
            "n_unscored_base": n_unscored_base,
            "n_triggered": 0,
            "n_triggered_failed": 0,
            "n_triggered_fallback": 0,
            "trigger_pct": 0.0,
            "rescues": 0,
            "regressions": 0,
            "net_gain": 0,
            "eq_comp_net_gain": 0.0,
            "final_endpoint_pct": round(100.0 * ep_pct, 2),
            "final_joint_acc_pb_pct": round(100.0 * joint, 2),
            "final_acc_pct": round(100.0 * acc, 2),
            "raw_acc_rescues": 0,
            "raw_acc_regressions": 0,
            "raw_acc_net_gain": 0,
        }

    joined = paired_arm(df_scorable, arm, impute_fallback=impute_fallback)
    col_base = f"{strain_col}_base" if f"{strain_col}_base" in joined.columns else "strain_kcal_base"
    if col_base not in joined.columns or joined[col_base].isna().all():
        col_base = "strain_kcal_base"

    trig_strain = joined[col_base].fillna(-1.0) >= strain_thresh
    trig_pb = (~joined["pb_all_pass_base"].astype("boolean").fillna(True).astype(bool)) if trigger_on_pb_fail else pd.Series(False, index=joined.index)
    triggered = trig_strain | trig_pb

    n_pairs = int(len(joined))
    n_triggered = int(triggered.sum())
    ok_flag_col = "ref_joint_scored" if endpoint == "joint_acc_pb" else "ref_scored"
    failed_triggered = triggered & (~joined[ok_flag_col])
    n_triggered_failed = int(failed_triggered.sum())

    if impute_fallback:
        eval_df = joined.copy()
        eval_trig = triggered.to_numpy()
        base_correct = eval_df["correct_base"].astype(bool).to_numpy()
        ref_correct = eval_df["correct"].astype(bool).to_numpy()
        base_joint = eval_df["joint_acc_pb_base"].astype(bool).to_numpy()
        ref_joint = eval_df["joint_acc_pb"].astype(bool).to_numpy()
        final_correct = np.where(eval_trig, ref_correct, base_correct)
        final_joint = np.where(eval_trig, ref_joint, base_joint)
    else:
        keep = ~failed_triggered
        eval_df = joined.loc[keep].copy()
        eval_trig = triggered.loc[keep].to_numpy()
        base_correct = eval_df["correct_base"].astype(bool).to_numpy()
        ref_correct = np.where(
            eval_trig,
            eval_df["correct"].astype("boolean").fillna(False).to_numpy(dtype=bool),
            base_correct,
        )
        base_joint = eval_df["joint_acc_pb_base"].astype(bool).to_numpy()
        ref_joint = np.where(
            eval_trig,
            eval_df["joint_acc_pb"].astype("boolean").fillna(False).to_numpy(dtype=bool),
            base_joint,
        )
        final_correct = np.where(eval_trig, ref_correct, base_correct)
        final_joint = np.where(eval_trig, ref_joint, base_joint)

    raw_rescues = int(((~base_correct) & final_correct).sum())
    raw_regressions = int((base_correct & (~final_correct)).sum())
    joint_rescues = int(((~base_joint) & final_joint).sum())
    joint_regressions = int((base_joint & (~final_joint)).sum())

    if endpoint == "joint_acc_pb":
        base_ep, final_ep = base_joint, final_joint
        rescues, regressions = joint_rescues, joint_regressions
    else:
        base_ep, final_ep = base_correct, final_correct
        rescues, regressions = raw_rescues, raw_regressions

    eval_df["delta"] = final_ep.astype(int) - base_ep.astype(int)
    eq_comp_net = float(eval_df.groupby("component")["delta"].mean().mean()) if len(eval_df) else 0.0

    return {
        "arm": arm,
        "endpoint": endpoint,
        "cohort": applied_cohort,
        "strain_col": strain_col,
        "strain_thresh_kcal": strain_thresh,
        "trigger_on_pb_fail": trigger_on_pb_fail,
        "impute_fallback": impute_fallback,
        "n_pairs": n_pairs,
        "n_eval": int(len(eval_df)),
        "n_unscored_base": n_unscored_base,
        "n_triggered": n_triggered,
        "n_triggered_failed": n_triggered_failed,
        "n_triggered_fallback": n_triggered_failed if impute_fallback else 0,
        "trigger_pct": round(100.0 * float(triggered.mean()), 1) if n_pairs else 0.0,
        "rescues": rescues,
        "regressions": regressions,
        "net_gain": rescues - regressions,
        "eq_comp_net_gain": round(eq_comp_net, 5),
        "final_endpoint_pct": round(100.0 * float(final_ep.mean()), 2) if len(eval_df) else 0.0,
        "final_joint_acc_pb_pct": round(100.0 * float(final_joint.mean()), 2) if len(eval_df) else 0.0,
        "final_acc_pct": round(100.0 * float(final_correct.mean()), 2) if len(eval_df) else 0.0,
        "raw_acc_rescues": raw_rescues,
        "raw_acc_regressions": raw_regressions,
        "raw_acc_net_gain": raw_rescues - raw_regressions,
    }


def _candidate_grid(df: pd.DataFrame) -> list[tuple[str, float, bool]]:
    arms = [a for a in PRIMARY_ARMS if a != "untouched" and a in set(df["arm"])]
    arms += [a for a in sorted(df["arm"].unique()) if a != "untouched" and a not in arms]
    grid: list[tuple[str, float, bool]] = [("never_trigger", 999.0, False)]
    for arm in arms:
        for st in (3.0, 5.0, 8.0, 12.0, 999.0):
            for pb_flag in (True, False):
                if st == 999.0 and not pb_flag:
                    continue
                grid.append((arm, st, pb_flag))
    return grid


def _select_best_on_subset(
    df_sub: pd.DataFrame,
    grid: list[tuple[str, float, bool]],
    endpoint: str = "joint_acc_pb",
) -> tuple[dict, list[dict]]:
    candidates = []
    for arm, st, pb_flag in grid:
        ev = evaluate_gate(df_sub, arm, st, pb_flag, impute_fallback=False, endpoint=endpoint, cohort="all")
        candidates.append(ev)
    # Rank strictly without fallback masking; penalize triggered failures and regressions
    candidates.sort(
        key=lambda x: (
            x["eq_comp_net_gain"],
            x["net_gain"],
            -x["n_triggered_failed"],
            -x["regressions"],
            -x["trigger_pct"],
        ),
        reverse=True,
    )
    return dict(candidates[0]), candidates


def fit_best_gate(
    df: pd.DataFrame,
    endpoint: str = "joint_acc_pb",
    cohort: str = "clean_pockets",
) -> dict:
    """
    True nested Leave-One-Component-Out (LOCO) CV gate selection (zero fallback masking):
      1. Applies pre-specified cohort filter (`clean_pockets` per D2, or `all` when no
         `pocket_class` column exists).
      2. For each component `c`, fits on `component != c` and evaluates the winning
         candidate on held-out `component == c` using `endpoint` (`joint_acc_pb` per D1).
      3. Freezes a single final gate selected across all development components in that cohort.
    """
    df_fit, applied_cohort = filter_cohort(df, cohort)
    grid = _candidate_grid(df_fit)
    components = sorted(df_fit["component"].dropna().unique())

    nested_folds = []
    if len(components) >= 2:
        for held_out in components:
            train_df = df_fit.loc[df_fit["component"].ne(held_out)]
            test_df = df_fit.loc[df_fit["component"].eq(held_out)]
            if not train_df["arm"].eq("untouched").any() or not test_df["arm"].eq("untouched").any():
                continue
            train_best, _ = _select_best_on_subset(train_df, grid, endpoint=endpoint)
            held_ev = evaluate_gate(
                test_df,
                train_best["arm"],
                train_best["strain_thresh_kcal"] if train_best["strain_thresh_kcal"] is not None else 999.0,
                bool(train_best["trigger_on_pb_fail"]),
                impute_fallback=False,
                endpoint=endpoint,
                cohort="all",
            )
            nested_folds.append({
                "held_out_component": str(held_out),
                "selected_arm": train_best["arm"],
                "selected_thresh": train_best["strain_thresh_kcal"],
                "selected_pb": bool(train_best["trigger_on_pb_fail"]),
                "held_out_eq_comp_net_gain": held_ev["eq_comp_net_gain"],
                "held_out_net_gain": held_ev["net_gain"],
                "held_out_rescues": held_ev["rescues"],
                "held_out_regressions": held_ev["regressions"],
                "held_out_n_triggered_failed": held_ev["n_triggered_failed"],
            })

    best, ranked = _select_best_on_subset(df_fit, grid, endpoint=endpoint)
    best["cohort"] = applied_cohort
    best["endpoint"] = endpoint
    if nested_folds:
        best["nested_loco_eq_comp_net_gain"] = round(
            float(np.mean([f["held_out_eq_comp_net_gain"] for f in nested_folds])), 5
        )
        best["nested_loco_rescues"] = int(sum(f["held_out_rescues"] for f in nested_folds))
        best["nested_loco_regressions"] = int(sum(f["held_out_regressions"] for f in nested_folds))
        best["nested_loco_net_gain"] = best["nested_loco_rescues"] - best["nested_loco_regressions"]
        best["nested_loco_triggered_failed"] = int(sum(f["held_out_n_triggered_failed"] for f in nested_folds))
        best["nested_loco_n_folds"] = len(nested_folds)
        best["nested_loco_folds"] = nested_folds
    else:
        best["nested_loco_eq_comp_net_gain"] = best["eq_comp_net_gain"]
        best["nested_loco_rescues"] = best["rescues"]
        best["nested_loco_regressions"] = best["regressions"]
        best["nested_loco_net_gain"] = best["net_gain"]
        best["nested_loco_triggered_failed"] = best["n_triggered_failed"]
        best["nested_loco_n_folds"] = 0
        best["nested_loco_folds"] = []

    best["all_grid_results"] = ranked[:10]
    return best


def _strat_counts(ok: pd.DataFrame) -> dict[str, int]:
    if ok.empty:
        return {
            "Rescues": 0, "Regressions": 0, "Net_Gain": 0,
            "Joint_Rescues": 0, "Joint_Regressions": 0, "Joint_Net_Gain": 0,
        }
    c_base = ok["correct_base"].astype(bool)
    c_ref = ok["correct"].astype(bool)
    resc = int(((~c_base) & c_ref).sum())
    regr = int((c_base & (~c_ref)).sum())

    j_ok = ok.loc[ok["joint_acc_pb"].notna()]
    if len(j_ok):
        jb = j_ok["joint_acc_pb_base"].astype(bool)
        jr = j_ok["joint_acc_pb"].astype(bool)
        j_resc = int(((~jb) & jr).sum())
        j_regr = int((jb & (~jr)).sum())
    else:
        j_resc = j_regr = 0
    return {
        "Rescues": resc, "Regressions": regr, "Net_Gain": resc - regr,
        "Joint_Rescues": j_resc, "Joint_Regressions": j_regr, "Joint_Net_Gain": j_resc - j_regr,
    }


def stratified_reports(df: pd.DataFrame, out_dir: Path):
    df_scorable, unscored_base = separate_unscored_base_poses(df)
    if not unscored_base.empty:
        print(f"[WARN] Stratified reports excluding {len(unscored_base)} shared prep-failed base pose(s) (see unscored_base_poses.csv).")
    arms = [a for a in PRIMARY_ARMS if a != "untouched" and a in set(df_scorable["arm"])]
    arms += [a for a in sorted(df_scorable["arm"].unique()) if a != "untouched" and a not in arms]
    rows_bucket, rows_meta, rows_sim = [], [], []

    sim_cols = [c for c in ("pocket_fident", "morgan_tanimoto") if c in df_scorable.columns]
    sim_lookup = (
        df_scorable.loc[df_scorable["arm"].eq("untouched"), POSE_KEY + sim_cols].drop_duplicates(subset=POSE_KEY)
        if sim_cols else None
    )

    for arm in arms:
        j = paired_arm(df_scorable, arm, impute_fallback=False).reset_index()
        if sim_lookup is not None:
            j = j.merge(sim_lookup, on=POSE_KEY, how="left")

        def bucket(r):
            if bool(r["correct_base"]):
                return "1_Already_Correct"
            if r["rmsd_base"] < 2.0:
                return "2_RMSD<2_LDDT_Fail"
            if r["rmsd_base"] < 3.0:
                return "3_RMSD_2_to_3"
            return "4_RMSD>=3"

        j["start_bucket"] = j.apply(bucket, axis=1)
        for bname, grp in j.groupby("start_bucket"):
            ok = grp[grp["ref_scored"]]
            rows_bucket.append({
                "Arm": arm,
                "Start_Bucket": bname,
                "N_Total": len(grp),
                "N_Scored": len(ok),
                "N_Failed": int((~grp["ref_scored"]).sum()),
                "N_NonConverged": int(grp["ref_non_converged"].sum()),
                **_strat_counts(ok),
                "Med_dRMSD": round(float((ok["rmsd"] - ok["rmsd_base"]).median()), 3) if len(ok) else None,
                "Med_dLDDT": round(float((ok["lddt_pli"] - ok["lddt_pli_base"]).median()), 4) if len(ok) else None,
            })

        if "pocket_class" in j.columns:
            for pcls, grp in j.groupby("pocket_class", dropna=False):
                ok = grp[grp["ref_scored"]]
                rows_meta.append({
                    "Arm": arm, "Stratum_Type": "pocket_class", "Stratum": str(pcls),
                    "N_Total": len(grp), "N_Scored": len(ok),
                    "N_Failed": int((~grp["ref_scored"]).sum()),
                    "N_NonConverged": int(grp["ref_non_converged"].sum()),
                    **_strat_counts(ok),
                })

        if "pocket_fident" in j.columns:
            j["pocket_fident_bin"] = pd.cut(
                j["pocket_fident"], bins=[-1, 50, 80, 101], labels=["<50_OOD", "50_to_80_Mod", ">=80_HighSim"]
            ).astype(object).fillna("Missing")
            for sbin, grp in j.groupby("pocket_fident_bin"):
                ok = grp[grp["ref_scored"]]
                rows_sim.append({
                    "Arm": arm, "Metric": "pocket_fident", "Stratum": str(sbin),
                    "N_Total": len(grp), "N_Scored": len(ok),
                    "N_Failed": int((~grp["ref_scored"]).sum()),
                    **_strat_counts(ok),
                    "Med_dRMSD": round(float((ok["rmsd"] - ok["rmsd_base"]).median()), 3) if len(ok) else None,
                    "PB_Pass_Pct": round(100.0 * float(ok["pb_all_pass"].dropna().mean()), 1) if ok["pb_all_pass"].notna().any() else None,
                })

        if "morgan_tanimoto" in j.columns:
            j["morgan_bin"] = pd.cut(
                j["morgan_tanimoto"], bins=[-1, 30, 70, 101], labels=["<30_NovelLig", "30_to_70_Mod", ">=70_NearTrain"]
            ).astype(object).fillna("Missing")
            for sbin, grp in j.groupby("morgan_bin"):
                ok = grp[grp["ref_scored"]]
                rows_sim.append({
                    "Arm": arm, "Metric": "morgan_tanimoto", "Stratum": str(sbin),
                    "N_Total": len(grp), "N_Scored": len(ok),
                    "N_Failed": int((~grp["ref_scored"]).sum()),
                    **_strat_counts(ok),
                    "Med_dRMSD": round(float((ok["rmsd"] - ok["rmsd_base"]).median()), 3) if len(ok) else None,
                    "PB_Pass_Pct": round(100.0 * float(ok["pb_all_pass"].dropna().mean()), 1) if ok["pb_all_pass"].notna().any() else None,
                })

    pd.DataFrame(rows_bucket).to_csv(out_dir / "stratified_by_start_bucket.csv", index=False)
    if rows_meta:
        pd.DataFrame(rows_meta).to_csv(out_dir / "stratified_by_pocket_class.csv", index=False)
    if rows_sim:
        pd.DataFrame(rows_sim).to_csv(out_dir / "stratified_by_similarity.csv", index=False)
    print("\n=== STRATIFIED BY STARTING POSE REGIME (PER-PROTOCOL + EXPLICIT FAILURES) ===")
    print(pd.DataFrame(rows_bucket).to_string(index=False))


def make_figures(out_dir: Path):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    primary_path = out_dir / "primary_clean_pockets_itt.csv"
    itt_path = primary_path if primary_path.is_file() else (out_dir / "go_nogo_summary.csv")
    if not itt_path.is_file():
        return
    summary = pd.read_csv(itt_path)
    sub = summary[
        (summary["Arm"] != "untouched")
        & (summary["Comparator"] == "untouched")
        & (summary["Model"] != "pooled_both")
    ].copy()
    if sub.empty:
        return
    sub["Label"] = sub["Model"] + "\n" + sub["Arm"]
    x = np.arange(len(sub))
    w = 0.35
    r_col = "Joint_Rescues" if "Joint_Rescues" in sub.columns else "Rescues"
    g_col = "Joint_Regressions" if "Joint_Regressions" in sub.columns else "Regressions"
    fig, ax = plt.subplots(figsize=(max(9.5, len(sub) * 1.45), 5.0), dpi=300)
    ax.bar(x - w / 2, sub[r_col], width=w, label="Joint Acc&PB Rescues (Fail -> Pass)", color="#2a9d8f")
    ax.bar(x + w / 2, -sub[g_col], width=w, label="Joint Acc&PB Regressions (Pass -> Fail)", color="#e76f51")
    ax.axhline(0, color="#333333", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(sub["Label"], fontsize=8.0, rotation=15, ha="right")
    ax.set_ylabel("Complexes (ITT Primary Clean-Pocket Cohort)")
    ax.set_title("Co-Folded Pose Refinement (Protocol v6): Joint Acc & PB Rescues vs. Regressions")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_rescues_vs_regressions.png", dpi=300)
    plt.close(fig)
    print(f"[OK] Saved figure: {fig_dir / 'fig_rescues_vs_regressions.png'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["smoke_dev", "pilot_dev40", "dev_310", "test_86_locked"], default="dev_310")
    ap.add_argument("--endpoint", choices=["joint_acc_pb", "correct"], default="joint_acc_pb")
    ap.add_argument("--cohort", choices=["clean_pockets", "all"], default="clean_pockets")
    ap.add_argument("--fit-gate", action="store_true")
    ap.add_argument("--apply-gate", type=Path, default=None)
    args = ap.parse_args()

    out_dir = PROJ_DIR / "work" / args.phase
    df = load_enriched(args.phase)
    stratified_reports(df, out_dir)
    make_figures(out_dir)

    if args.fit_gate:
        if args.phase != "dev_310":
            raise PermissionError("Gate thresholds must be fitted on dev_310 only!")
        _, lock = locked_split()
        best = fit_best_gate(df, endpoint=args.endpoint, cohort=args.cohort)
        payload = {
            "protocol_version": 6,
            "fitted_on_phase": args.phase,
            "endpoint": args.endpoint,
            "cohort_filter": best["cohort"],
            "pocket_policy": DEFAULT_POCKET_POLICY,
            "clean_pocket_classes": list(CLEAN_POCKET_CLASSES),
            "secondary_pocket_classes": list(SPECIAL_POCKET_CLASSES),
            "split_sha256": lock["split_sha256"],
            "primary_arms": list(PRIMARY_ARMS),
            "dev_scored_sha256": sha256_file(out_dir / "scored_results.csv"),
            "dev_parity_sha256": sha256_file(out_dir / "untouched_parity.csv"),
            "source_sha256": source_code_hashes(),
            "best_gate": {k: v for k, v in best.items() if k not in ("all_grid_results", "nested_loco_folds")},
            "nested_loco_folds": best.get("nested_loco_folds", []),
            "top_grid": best.get("all_grid_results", []),
        }
        payload["config_sha256"] = payload_digest(payload)
        gate_path = out_dir / "frozen_gate_config.json"
        gate_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n[OK] Frozen gate config saved to {gate_path}")

    if args.apply_gate:
        cfg = verify_frozen_gate(args.apply_gate)
        bg = cfg["best_gate"]
        ep = cfg.get("endpoint", "joint_acc_pb")
        cohort = cfg.get("cohort_filter", "clean_pockets")
        thresh = bg.get("strain_thresh_kcal") if bg.get("strain_thresh_kcal") is not None else 999.0
        pb_flag = bool(bg.get("trigger_on_pb_fail"))

        res_pp = evaluate_gate(df, bg["arm"], thresh, pb_flag, impute_fallback=False, endpoint=ep, cohort=cohort)
        res_itt = evaluate_gate(df, bg["arm"], thresh, pb_flag, impute_fallback=True, endpoint=ep, cohort=cohort)
        out_eval = {
            "endpoint": ep,
            "primary_cohort": cohort,
            "per_protocol": res_pp,
            "itt_fallback": res_itt,
        }
        if cohort == "clean_pockets" and "pocket_class" in df.columns:
            out_eval["secondary_special_pockets_itt"] = evaluate_gate(
                df, bg["arm"], thresh, pb_flag, impute_fallback=True, endpoint=ep, cohort="special_pockets"
            )
            out_eval["all_poses_itt"] = evaluate_gate(
                df, bg["arm"], thresh, pb_flag, impute_fallback=True, endpoint=ep, cohort="all"
            )
        (out_dir / "frozen_gate_evaluation.json").write_text(json.dumps(out_eval, indent=2), encoding="utf-8")
        print("\n=== FROZEN GATE EVALUATION ===")
        print(json.dumps(out_eval, indent=2))


if __name__ == "__main__":
    main()

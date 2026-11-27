"""
Reviewer-Hardened Statistical Analysis Engine for Project 1 (Protocol v6 — Frozen D1+D2).

Key guarantees:
  1. Primary Endpoint (D1): Joint Accuracy & Physical Validity (`Acc & PB`:
     `RMSD < 2.0 A & LDDT-PLI > 0.8 & PoseBusters redock pass`), reported alongside
     co-primary Raw Accuracy (`RMSD < 2.0 A & LDDT-PLI > 0.8`) and PoseBusters validity.
  2. Pre-Specified Cohort Policy (D2 — `run_all_620_primary_clean`):
       - Primary cohort: `pocket_class in ('clean_organic', 'homomultimer_clean')`
         (`primary_clean_pockets_itt.csv`, `primary_clean_pockets_pp.csv`).
       - Pre-declared secondary stratum: `pocket_class in ('metal_cofactor', 'organic_cofactor')`
         (`secondary_special_pockets_itt.csv`, `secondary_special_pockets_pp.csv`).
       - Full-cohort sensitivity: all poses (`go_nogo_summary.csv`, `per_protocol_summary.csv`).
  3. Explicitly excludes non-converged refinements (`status != "ok"` or `converged == False`)
     from Per-Protocol and includes them in Intention-to-Treat failure counts
     (`N_Failed`, `N_NonConverged`).
  4. Reports BOTH Pose-Weighted AND Equal-Component Macro-Averaged estimators with
     component-clustered bootstrap 95% CIs (so the 202-complex `7fw3` cluster has weight
     1/K rather than 65%), plus exact two-sided McNemar p-values (`scipy.stats.binomtest`).
  5. Includes 7-arm symmetric contrasts, notably `pocket_aimnet2_tethered` vs.
     `classical_mm_pocket_tethered` (`k = 2.0 kcal/mol/A^2`).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from extract_runs_n_poses import (
    CLEAN_POCKET_CLASSES,
    POSE_KEY,
    PRIMARY_ARMS,
    SPECIAL_POCKET_CLASSES,
)

PROJ_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJ_DIR.parents[1]


def _as_bool_series(s: pd.Series, default: bool = False) -> pd.Series:
    return s.astype("boolean").fillna(default).astype(bool)


def backfill_pocket_class(df: pd.DataFrame, work_dir: Path) -> pd.DataFrame:
    """Backfill missing `pocket_class` (e.g. on shared `prep_failed` rows) from preflight report."""
    preflight_path = work_dir / "preflight_chemistry_report.csv"
    if not preflight_path.is_file():
        return df
    out = df.copy()
    if "pocket_class" not in out.columns:
        out["pocket_class"] = np.nan
    if not out["pocket_class"].isna().any():
        return out
    pre = pd.read_csv(preflight_path)
    join_cols = [c for c in ("model", "target", "ligand_instance_chain") if c in out.columns and c in pre.columns]
    if not join_cols or "pocket_class" not in pre.columns:
        return out
    lookup = pre[join_cols + ["pocket_class"]].drop_duplicates(subset=join_cols).rename(
        columns={"pocket_class": "_preflight_pocket_class"}
    )
    merged = out.merge(lookup, on=join_cols, how="left")
    merged["pocket_class"] = merged["pocket_class"].fillna(merged["_preflight_pocket_class"])
    return merged.drop(columns=["_preflight_pocket_class"])


def separate_unscored_base_poses(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Separate poses whose `untouched` baseline failed shared ligand preparation
    (`status` starting with `'prep_failed:'` and `ost_status == 'skipped_refine_failed'`),
    so they are logged transparently rather than aborting cohort summaries.

    Any `untouched` pose that is missing a valid crystal score WITHOUT an explicit
    shared `prep_failed` status still raises `ValueError` so silent scoring bugs
    are never masked.
    """
    if df.empty or "arm" not in df.columns:
        return df, pd.DataFrame()
    base = df.loc[df["arm"].eq("untouched")].copy()
    if base.empty:
        return df, pd.DataFrame()

    bad_mask = (~base["ost_status"].eq("ok")) | base["correct"].isna()
    if not bad_mask.any():
        return df, pd.DataFrame(columns=base.columns)

    bad_base = base.loc[bad_mask].copy()
    status_series = bad_base["status"].fillna("").astype(str) if "status" in bad_base.columns else pd.Series("", index=bad_base.index)
    is_shared_prep_fail = (
        status_series.str.startswith("prep_failed:")
        & bad_base["ost_status"].fillna("").astype(str).eq("skipped_refine_failed")
    )
    if not is_shared_prep_fail.all():
        raise ValueError("Every original pose without a shared prep failure must have a valid crystal score")

    bad_keys = set(bad_base[POSE_KEY].itertuples(index=False, name=None))
    keep_mask = [k not in bad_keys for k in df[POSE_KEY].itertuples(index=False, name=None)]
    return df.loc[keep_mask].copy(), bad_base


def paired_arm(df: pd.DataFrame, arm: str, impute_fallback: bool = True) -> pd.DataFrame:
    """
    Pair `arm` against `untouched`.
    - Requires BOTH `ost_status == "ok"` AND convergence (`status == "ok"` and `converged == True`
      when those columns are present) for `ref_scored` to be True.
    - When `impute_fallback=True` (ITT): failed or non-converged refinements retain untouched pose
      (tracked explicitly in `ref_scored` and `ref_non_converged`).
    - When `impute_fallback=False` (Per-Protocol): failed or non-converged rows keep NaN and are
      excluded from head-to-head comparisons.
    """
    fields = ["correct", "rmsd", "lddt_pli", "pb_all_pass", "strain_kcal", "mmff_global_strain_kcal"]
    for f in fields:
        if f not in df.columns:
            df = df.assign(**{f: np.nan})

    base = df.loc[df["arm"].eq("untouched")].set_index(POSE_KEY, verify_integrity=True)
    if base.empty or not base["ost_status"].eq("ok").all() or base["correct"].isna().any():
        raise ValueError("Every original pose must have a valid crystal score")

    cand = df.loc[df["arm"].eq(arm)].set_index(POSE_KEY, verify_integrity=True)
    cand_cols = fields + ["ost_status", "runtime_s"]
    for opt_col in ("status", "converged"):
        if opt_col in cand.columns:
            cand_cols.append(opt_col)

    extra_cols = [c for c in ("pocket_class", "formal_charge", "has_metal_ion") if c in base.columns]
    merged = base[fields + ["component"] + extra_cols].join(
        cand[cand_cols], how="left", lsuffix="_base", rsuffix="_ref"
    )

    status_ok = merged["status"].eq("ok") if "status" in merged.columns else pd.Series(True, index=merged.index)
    if "converged" in merged.columns:
        conv_ok = _as_bool_series(merged["converged"], default=False)
    else:
        conv_ok = pd.Series(True, index=merged.index)

    # Untouched baseline is always converged by definition
    if arm == "untouched":
        status_ok = pd.Series(True, index=merged.index)
        conv_ok = pd.Series(True, index=merged.index)

    is_non_conv = pd.Series(False, index=merged.index)
    if "status" in merged.columns:
        is_non_conv = is_non_conv | merged["status"].eq("non_converged")
    if "converged" in merged.columns and arm != "untouched":
        ran_mask = (
            merged["status"].isin(["ok", "non_converged"])
            if "status" in merged.columns
            else merged["ost_status"].eq("ok")
        )
        is_non_conv = is_non_conv | (ran_mask & (~conv_ok))

    merged["ref_non_converged"] = is_non_conv
    merged["ref_converged"] = status_ok & conv_ok
    merged["ref_scored"] = (
        merged["ref_converged"] & merged["ost_status"].eq("ok") & merged["correct_ref"].notna()
    )

    for field in fields:
        if impute_fallback:
            merged[field] = merged[f"{field}_ref"].where(merged["ref_scored"], merged[f"{field}_base"])
        else:
            merged[field] = merged[f"{field}_ref"].where(merged["ref_scored"], np.nan)

    # Joint Acc & PB (`correct & pb_all_pass`) — D1 Primary Endpoint
    base_joint = _as_bool_series(merged["correct_base"], default=False) & _as_bool_series(merged["pb_all_pass_base"], default=False)
    merged["joint_acc_pb_base"] = base_joint
    ref_joint_ok = merged["ref_scored"] & merged["pb_all_pass_ref"].notna()
    if arm == "untouched":
        ref_joint_ok = pd.Series(True, index=merged.index)
    ref_joint_val = _as_bool_series(merged["correct_ref"], default=False) & _as_bool_series(merged["pb_all_pass_ref"], default=False)
    merged["ref_joint_scored"] = ref_joint_ok
    if impute_fallback:
        merged["joint_acc_pb"] = ref_joint_val.where(ref_joint_ok, base_joint)
    else:
        merged["joint_acc_pb"] = ref_joint_val.where(ref_joint_ok, np.nan)
    return merged


def cluster_bootstrap_ci(
    df: pd.DataFrame,
    col: str,
    cluster_col: str = "component",
    equal_component: bool = False,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    sub = df[[col, cluster_col]].dropna()
    if sub.empty:
        return np.nan, np.nan, np.nan
    clusters = sub[cluster_col].unique()
    grouped = {c: sub.loc[sub[cluster_col] == c, col].to_numpy(dtype=float) for c in clusters}
    if equal_component:
        point = float(np.mean([v.mean() for v in grouped.values()]))
    else:
        point = float(sub[col].mean())
    if len(clusters) < 2:
        return point, point, point
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        picked = rng.choice(clusters, size=len(clusters), replace=True)
        if equal_component:
            boot.append(float(np.mean([grouped[c].mean() for c in picked])))
        else:
            vals = np.concatenate([grouped[c] for c in picked])
            boot.append(float(vals.mean()))
    return point, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def exact_mcnemar_p(rescues: int, regressions: int) -> float:
    n_disc = rescues + regressions
    if n_disc == 0:
        return 1.0
    return float(binomtest(rescues, n_disc, 0.5, alternative="two-sided").pvalue)


def _fmt_ci(m: float, lo: float, hi: float) -> str:
    if not np.isfinite([m, lo, hi]).all():
        return "n/a"
    return f"{100*m:+.2f}% [{100*lo:+.2f}%, {100*hi:+.2f}%]"


def summarize_comparisons(
    df: pd.DataFrame,
    per_protocol: bool,
    include_pooled: bool = True,
    cohort_label: str = "all_poses",
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    scorable_df, unscored_base = separate_unscored_base_poses(df)
    if scorable_df.empty:
        return pd.DataFrame()

    present_arms = [a for a in PRIMARY_ARMS if a in set(scorable_df["arm"])]
    extra_arms = [a for a in sorted(scorable_df["arm"].unique()) if a not in present_arms]
    all_present = present_arms + extra_arms

    model_groups: list[tuple[str, pd.DataFrame, int]] = [
        (
            model,
            scorable_df.loc[scorable_df["model"].eq(model)],
            int(unscored_base["model"].eq(model).sum()) if not unscored_base.empty else 0,
        )
        for model in sorted(scorable_df["model"].unique())
    ]
    if include_pooled and scorable_df["model"].nunique() > 1:
        model_groups.append(("pooled_both", scorable_df, int(len(unscored_base))))

    rows = []
    for model, m_rows, n_unscored_base in model_groups:
        paired = {arm: paired_arm(m_rows, arm, impute_fallback=not per_protocol) for arm in all_present}
        comparisons: list[tuple[str, str]] = [(arm, "untouched") for arm in all_present]

        # Pre-specified controlled pairwise contrasts (7-arm factorial design)
        ordered_pairs = [
            ("classical_mm_pocket", "classical_mm"),
            ("classical_mm_pocket_tethered", "classical_mm_pocket"),
            ("classical_mm_pocket_tethered", "classical_mm"),
            ("mlmm_aimnet2_pocket", "classical_mm_pocket"),
            ("pocket_aimnet2", "classical_mm_pocket"),
            ("pocket_aimnet2", "mlmm_aimnet2_pocket"),
            ("pocket_aimnet2_tethered", "classical_mm_pocket_tethered"),
            ("pocket_aimnet2_tethered", "classical_mm_pocket"),
            ("pocket_aimnet2_tethered", "pocket_aimnet2"),
            ("mlmm_aimnet2", "classical_mm"),
            ("pocket_aimnet2", "classical_mm"),
        ]
        for a, b in ordered_pairs:
            if a in all_present and b in all_present and (a, b) not in comparisons:
                comparisons.append((a, b))

        for arm, comp in comparisons:
            ok = paired[arm].copy()
            ctrl = paired[comp]
            both_mask = ok["ref_scored"] & ctrl["ref_scored"]
            if per_protocol:
                eval_ok = ok.loc[both_mask].copy()
                eval_ctrl = ctrl.loc[both_mask].copy()
            else:
                eval_ok = ok
                eval_ctrl = ctrl

            if eval_ok.empty:
                continue

            # Co-primary: Raw Crystal Accuracy (`RMSD < 2 & lDDT-PLI > 0.8`)
            c_ok = eval_ok["correct"].astype(bool)
            c_ctrl = eval_ctrl["correct"].astype(bool)
            rescues = int((~c_ctrl & c_ok).sum())
            regressions = int((c_ctrl & ~c_ok).sum())
            net_gain = rescues - regressions
            eval_ok["net_delta_correct"] = c_ok.astype(int) - c_ctrl.astype(int)
            eval_ok["delta_rmsd"] = eval_ok["rmsd"] - eval_ctrl["rmsd"]
            eval_ok["delta_lddt"] = eval_ok["lddt_pli"] - eval_ctrl["lddt_pli"]

            pw_m, pw_lo, pw_hi = cluster_bootstrap_ci(eval_ok, "net_delta_correct", equal_component=False)
            eq_m, eq_lo, eq_hi = cluster_bootstrap_ci(eval_ok, "net_delta_correct", equal_component=True)
            p_mcnemar = exact_mcnemar_p(rescues, regressions)

            # Primary (D1): Joint Accuracy & Physical Validity (`Acc & PB`)
            if per_protocol:
                j_mask = eval_ok["joint_acc_pb"].notna() & eval_ctrl["joint_acc_pb"].notna()
                j_ok_df = eval_ok.loc[j_mask].copy()
                j_ctrl_df = eval_ctrl.loc[j_mask]
            else:
                j_ok_df = eval_ok.copy()
                j_ctrl_df = eval_ctrl

            if not j_ok_df.empty:
                j_ok = j_ok_df["joint_acc_pb"].astype(bool)
                j_ctrl = j_ctrl_df["joint_acc_pb"].astype(bool)
                j_rescues = int((~j_ctrl & j_ok).sum())
                j_regressions = int((j_ctrl & ~j_ok).sum())
                j_net_gain = j_rescues - j_regressions
                j_ok_df["net_delta_joint"] = j_ok.astype(int) - j_ctrl.astype(int)
                j_pw = cluster_bootstrap_ci(j_ok_df, "net_delta_joint", equal_component=False)
                j_eq = cluster_bootstrap_ci(j_ok_df, "net_delta_joint", equal_component=True)
                j_p = exact_mcnemar_p(j_rescues, j_regressions)
                j_pct = round(100.0 * float(j_ok.mean()), 2)
                j_n_eval = int(len(j_ok_df))
            else:
                j_rescues = j_regressions = j_net_gain = j_n_eval = 0
                j_pw = j_eq = (np.nan, np.nan, np.nan)
                j_p = 1.0
                j_pct = None

            rt_scored = ok.loc[ok["ref_scored"], "runtime_s"].dropna()
            pb_series = eval_ok["pb_all_pass"].dropna()
            d_rmsd = eval_ok["delta_rmsd"].dropna()
            rows.append({
                "Cohort": cohort_label,
                "Regime": "PerProtocol" if per_protocol else "ITT_Headline",
                "Model": model,
                "Arm": arm,
                "Comparator": comp,
                "N_Eval": len(eval_ok),
                "N_Joint_Eval": j_n_eval,
                "N_Unscored_Base": n_unscored_base,
                "N_Components": int(eval_ok["component"].nunique()),
                "N_Failed": int((~ok["ref_scored"]).sum()),
                "N_NonConverged": int(ok["ref_non_converged"].sum()),
                "Joint_Acc_PB_Pct": j_pct,
                "Joint_Rescues": j_rescues,
                "Joint_Regressions": j_regressions,
                "Joint_Net_Gain": j_net_gain,
                "Joint_McNemar_p": round(j_p, 4),
                "Joint_PoseWtd_CI95": _fmt_ci(*j_pw),
                "Joint_EqComp_CI95": _fmt_ci(*j_eq),
                "Acc_Pct": round(100.0 * float(c_ok.mean()), 2),
                "Rescues": rescues,
                "Regressions": regressions,
                "Net_Gain": net_gain,
                "McNemar_p": round(p_mcnemar, 4),
                "PoseWtd_Net_CI95": _fmt_ci(pw_m, pw_lo, pw_hi),
                "EqComp_Net_CI95": _fmt_ci(eq_m, eq_lo, eq_hi),
                "PB_Pass_Pct": round(100.0 * float(pb_series.mean()), 1) if len(pb_series) else None,
                "Med_dRMSD_A": round(float(d_rmsd.median()), 3) if len(d_rmsd) else None,
                "q90_dRMSD_A": round(float(d_rmsd.quantile(0.90)), 3) if len(d_rmsd) else None,
                "Med_dLDDT": round(float(eval_ok["delta_lddt"].median()), 4),
                "Med_MMFF_Strain": round(float(eval_ok["mmff_global_strain_kcal"].dropna().median()), 2) if eval_ok["mmff_global_strain_kcal"].notna().any() else None,
                "Med_AIMNet_Relax": round(float(eval_ok["strain_kcal"].dropna().median()), 2) if eval_ok["strain_kcal"].notna().any() else None,
                "Med_Time_s": round(float(rt_scored.median()), 2) if len(rt_scored) else None,
            })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["smoke_dev", "pilot_dev40", "dev_310", "test_86_locked"], default="pilot_dev40")
    args = ap.parse_args()

    work_dir = PROJ_DIR / "work" / args.phase
    df = pd.read_csv(work_dir / "scored_results.csv")
    df = backfill_pocket_class(df, work_dir)
    split = pd.read_csv(REPO_ROOT / "analysis" / "pose_study" / "split.csv")[["target", "component"]].drop_duplicates()
    df = df.merge(split, on="target", how="left")

    _, unscored_base = separate_unscored_base_poses(df)
    unscored_path = work_dir / "unscored_base_poses.csv"
    if not unscored_base.empty:
        log_cols = [
            c for c in (
                *POSE_KEY, "component", "pocket_class", "ccd_code", "status", "ost_status", "pb_status"
            ) if c in unscored_base.columns
        ]
        unscored_base[log_cols].to_csv(unscored_path, index=False)
        print(
            f"[WARN] {len(unscored_base)} untouched pose(s) failed shared prep and have no crystal score "
            f"(logged transparently to {unscored_path}):"
        )
        print(unscored_base[log_cols].to_string(index=False))
    elif unscored_path.exists():
        unscored_path.unlink()

    # 1. Full-cohort ITT & Per-Protocol summaries
    itt = summarize_comparisons(df, per_protocol=False, cohort_label="all_poses")
    pp = summarize_comparisons(df, per_protocol=True, cohort_label="all_poses")
    itt.to_csv(work_dir / "go_nogo_summary.csv", index=False)
    pp.to_csv(work_dir / "per_protocol_summary.csv", index=False)

    # 2. Pre-specified D2 cohort summaries (Primary Clean Pockets vs. Secondary Special Pockets)
    if "pocket_class" in df.columns:
        df_clean = df.loc[df["pocket_class"].isin(CLEAN_POCKET_CLASSES)].copy()
        df_special = df.loc[df["pocket_class"].isin(SPECIAL_POCKET_CLASSES)].copy()
        if not df_clean.empty:
            clean_itt = summarize_comparisons(df_clean, per_protocol=False, cohort_label="primary_clean_pockets")
            clean_pp = summarize_comparisons(df_clean, per_protocol=True, cohort_label="primary_clean_pockets")
            clean_itt.to_csv(work_dir / "primary_clean_pockets_itt.csv", index=False)
            clean_pp.to_csv(work_dir / "primary_clean_pockets_pp.csv", index=False)
            print(f"\n=== PROJECT 1 ({args.phase}) PRIMARY COHORT (CLEAN POCKETS, D2): ITT HEADLINE ===")
            print(clean_itt.to_string(index=False))
        if not df_special.empty:
            spec_itt = summarize_comparisons(df_special, per_protocol=False, cohort_label="secondary_special_pockets")
            spec_pp = summarize_comparisons(df_special, per_protocol=True, cohort_label="secondary_special_pockets")
            spec_itt.to_csv(work_dir / "secondary_special_pockets_itt.csv", index=False)
            spec_pp.to_csv(work_dir / "secondary_special_pockets_pp.csv", index=False)
            print(f"\n=== PROJECT 1 ({args.phase}) SECONDARY STRATUM (METAL/ORGANIC COFACTORS, D2): ITT ===")
            print(spec_itt.to_string(index=False))

    print(f"\n=== PROJECT 1 ({args.phase}) ALL-POSES SENSITIVITY: ITT SUMMARY ===")
    print(itt.to_string(index=False))
    print(f"\n=== PROJECT 1 ({args.phase}) ALL-POSES SENSITIVITY: PER-PROTOCOL SUMMARY ===")
    print(pp.to_string(index=False))

    # 3. Parity-clean sensitivity: report headline excluding any pose where untouched_parity failed
    parity_path = work_dir / "untouched_parity.csv"
    if parity_path.is_file():
        par = pd.read_csv(parity_path)
        bad_par = par.loc[~par["parity_pass"].astype(bool), POSE_KEY]
        if len(bad_par):
            bad_keys = set(bad_par.itertuples(index=False, name=None))
            mask_clean = [k not in bad_keys for k in df[POSE_KEY].itertuples(index=False, name=None)]
            df_par_clean = df.loc[mask_clean].copy()
            itt_clean = summarize_comparisons(df_par_clean, per_protocol=False, cohort_label="all_poses_parity_clean")
            itt_clean.to_csv(work_dir / "itt_parity_clean_sensitivity.csv", index=False)
            if "pocket_class" in df_par_clean.columns:
                df_pc = df_par_clean.loc[df_par_clean["pocket_class"].isin(CLEAN_POCKET_CLASSES)].copy()
                if not df_pc.empty:
                    pc_itt = summarize_comparisons(df_pc, per_protocol=False, cohort_label="primary_clean_parity_clean")
                    pc_itt.to_csv(work_dir / "primary_clean_pockets_parity_clean_itt.csv", index=False)
            print(f"\n=== SENSITIVITY: ITT EXCLUDING {len(bad_keys)} PARITY-FLAGGED POSE(S) ===")
            print(itt_clean.to_string(index=False))


if __name__ == "__main__":
    main()

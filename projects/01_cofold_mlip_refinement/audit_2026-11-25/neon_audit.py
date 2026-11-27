"""Independent adversarial audit & recomputation script (NEON).
Read-only on all project files; writes only to audit_2026-11-25/neon_*.
"""
from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

PROJ = Path(r"E:\JCIM\projects\01_cofold_mlip_refinement")
REPO = Path(r"E:\JCIM")
OUT_DIR = PROJ / "audit_2026-11-25"
OUT_DIR.mkdir(parents=True, exist_ok=True)

POSE_KEY = ["model", "target", "ligand_instance_chain", "seed", "sample"]
CLEAN_CLASSES = {"clean_organic", "homomultimer_clean"}
SPECIAL_CLASSES = {"metal_cofactor", "organic_cofactor"}
PRIMARY_ARMS = [
    "untouched",
    "classical_mm",
    "classical_mm_pocket",
    "classical_mm_pocket_tethered",
    "mlmm_aimnet2_pocket",
    "pocket_aimnet2",
    "pocket_aimnet2_tethered",
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def as_bool(s: pd.Series, default: bool = False) -> pd.Series:
    return s.astype("boolean").fillna(default).astype(bool)


def load_phase(phase: str) -> pd.DataFrame:
    wdir = PROJ / "work" / phase
    df = pd.read_csv(wdir / "scored_results.csv")
    # Backfill pocket_class from preflight if present
    pf_path = wdir / "preflight_chemistry_report.csv"
    if pf_path.is_file() and ("pocket_class" not in df.columns or df["pocket_class"].isna().any()):
        pf = pd.read_csv(pf_path)
        jcols = ["model", "target", "ligand_instance_chain"]
        lk = pf[jcols + ["pocket_class"]].drop_duplicates(subset=jcols).rename(columns={"pocket_class": "_pf_pc"})
        df = df.merge(lk, on=jcols, how="left")
        df["pocket_class"] = df["pocket_class"].fillna(df["_pf_pc"])
        df = df.drop(columns=["_pf_pc"])
    split = pd.read_csv(REPO / "analysis" / "pose_study" / "split.csv")
    ann = pd.read_csv(REPO / "data" / "runs_n_poses_v6" / "annotations.csv", low_memory=False)
    df = df.merge(split[["target", "component", "entry_pdb_id", "group_key", "protein_group", "scaffold", "split"]], on="target", how="left")
    ann_cols = [c for c in ["system_id", "ligand_instance_chain", "release_date", "pocket_fident", "morgan_tanimoto", "sucos_shape_pocket_qcov", "ligand_ccd_code", "ligand_smiles", "ligand_num_heavy_atoms", "ligand_num_rot_bonds", "system_type", "entry_resolution"] if c in ann.columns]
    df = df.merge(ann[ann_cols].drop_duplicates(subset=["system_id", "ligand_instance_chain"]), left_on=["target", "ligand_instance_chain"], right_on=["system_id", "ligand_instance_chain"], how="left")
    return df


def cluster_boot_ci(df: pd.DataFrame, col: str, equal_component: bool = False, n_boot: int = 5000, seed: int = 42):
    sub = df[[col, "component"]].dropna()
    clusters = sub["component"].unique()
    grouped = {c: sub.loc[sub["component"] == c, col].to_numpy(dtype=float) for c in clusters}
    if equal_component:
        point = float(np.mean([v.mean() for v in grouped.values()]))
    else:
        point = float(sub[col].mean())
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        picked = rng.choice(clusters, size=len(clusters), replace=True)
        if equal_component:
            boots.append(float(np.mean([grouped[c].mean() for c in picked])))
        else:
            boots.append(float(np.concatenate([grouped[c] for c in picked]).mean()))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # Component-level Wilcoxon & sign test
    comp_means = np.array([v.mean() for v in grouped.values()])
    nz = comp_means[comp_means != 0]
    n_pos = int((nz > 0).sum())
    n_neg = int((nz < 0).sum())
    sign_p = float(binomtest(n_pos, len(nz), 0.5).pvalue) if len(nz) > 0 else 1.0
    try:
        wilc_p = float(wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0
    except Exception:
        wilc_p = np.nan
    return {
        "point": point,
        "lo": float(lo),
        "hi": float(hi),
        "n_comp": len(clusters),
        "comp_pos": n_pos,
        "comp_neg": n_neg,
        "comp_sign_p": sign_p,
        "comp_wilcoxon_p": wilc_p,
    }


def pair_arm_df(df: pd.DataFrame, arm: str, impute_fallback: bool = True) -> pd.DataFrame:
    # Filter out unscored base poses (shared prep fail)
    base_all = df.loc[df["arm"].eq("untouched")]
    bad_base = base_all.loc[(~base_all["ost_status"].eq("ok")) | base_all["correct"].isna()]
    bad_keys = set(bad_base[POSE_KEY].itertuples(index=False, name=None))
    if bad_keys:
        df = df.loc[[k not in bad_keys for k in df[POSE_KEY].itertuples(index=False, name=None)]].copy()

    base = df.loc[df["arm"].eq("untouched")].set_index(POSE_KEY, verify_integrity=True)
    cand = df.loc[df["arm"].eq(arm)].set_index(POSE_KEY, verify_integrity=True)

    pb_cols = [c for c in df.columns if c.startswith("pb_")]
    keep_base = ["correct", "rmsd", "lddt_pli", "strain_kcal", "mmff_global_strain_kcal", "component", "pocket_class", "entry_pdb_id", "release_date", "pocket_fident", "morgan_tanimoto", "ccd_code", "formal_charge", "has_metal_ion", "metal_elements", "selection_mode", "n_matching_copies", "status", "ost_status"] + pb_cols
    keep_base = [c for c in dict.fromkeys(keep_base) if c in base.columns]
    keep_cand = ["correct", "rmsd", "lddt_pli", "strain_kcal", "mmff_global_strain_kcal", "status", "converged", "ost_status", "runtime_s"] + pb_cols
    keep_cand = [c for c in dict.fromkeys(keep_cand) if c in cand.columns]

    m = base[keep_base].join(cand[keep_cand], how="left", lsuffix="_base", rsuffix="_ref")
    if arm == "untouched":
        m["ref_scored"] = True
        m["ref_non_converged"] = False
    else:
        status_ok = m["status_ref"].eq("ok")
        conv_ok = as_bool(m["converged"], False)
        ran = m["status_ref"].isin(["ok", "non_converged"])
        m["ref_non_converged"] = m["status_ref"].eq("non_converged") | (ran & (~conv_ok))
        m["ref_scored"] = status_ok & conv_ok & m["ost_status_ref"].eq("ok") & m["correct_ref"].notna()

    m["joint_base"] = as_bool(m["correct_base"], False) & as_bool(m["pb_all_pass_base"], False)
    ref_joint_ok = m["ref_scored"] & m["pb_all_pass_ref"].notna()
    if arm == "untouched":
        ref_joint_ok = pd.Series(True, index=m.index)
    ref_joint_raw = as_bool(m["correct_ref"], False) & as_bool(m["pb_all_pass_ref"], False)
    m["ref_joint_scored"] = ref_joint_ok

    if impute_fallback:
        m["correct_eff"] = m["correct_ref"].where(m["ref_scored"], m["correct_base"]).astype(bool)
        m["joint_eff"] = ref_joint_raw.where(ref_joint_ok, m["joint_base"]).astype(bool)
        m["rmsd_eff"] = m["rmsd_ref"].where(m["ref_scored"], m["rmsd_base"])
        m["lddt_eff"] = m["lddt_pli_ref"].where(m["ref_scored"], m["lddt_pli_base"])
        m["pb_eff"] = m["pb_all_pass_ref"].where(ref_joint_ok, m["pb_all_pass_base"]).astype(bool)
    else:
        m["correct_eff"] = m["correct_ref"].where(m["ref_scored"], np.nan)
        m["joint_eff"] = ref_joint_raw.where(ref_joint_ok, np.nan)
        m["rmsd_eff"] = m["rmsd_ref"].where(m["ref_scored"], np.nan)
        m["lddt_eff"] = m["lddt_pli_ref"].where(m["ref_scored"], np.nan)
        m["pb_eff"] = m["pb_all_pass_ref"].where(ref_joint_ok, np.nan)
    return m


def eval_pb_gate(df: pd.DataFrame, arm: str, cohort: str = "all", strain_thresh: float = 999.0, impute_fallback: bool = True):
    if cohort == "clean_pockets":
        sub = df.loc[df["pocket_class"].isin(CLEAN_CLASSES)].copy()
    elif cohort == "special_pockets":
        sub = df.loc[df["pocket_class"].isin(SPECIAL_CLASSES)].copy()
    else:
        sub = df.copy()
    m = pair_arm_df(sub, arm, impute_fallback=impute_fallback)
    trig_strain = m["mmff_global_strain_kcal_base"].fillna(-1.0) >= strain_thresh
    trig_pb = ~as_bool(m["pb_all_pass_base"], True)
    trig = trig_strain | trig_pb
    failed_trig = trig & (~m["ref_joint_scored"])

    if not impute_fallback:
        eval_m = m.loc[~failed_trig].copy()
        eval_trig = trig.loc[~failed_trig]
    else:
        eval_m = m.copy()
        eval_trig = trig

    base_j = eval_m["joint_base"].astype(bool)
    ref_j = eval_m["joint_eff"].astype("boolean").fillna(False).astype(bool)
    final_j = np.where(eval_trig, ref_j, base_j)

    base_c = eval_m["correct_base"].astype(bool)
    ref_c = eval_m["correct_eff"].astype("boolean").fillna(False).astype(bool)
    final_c = np.where(eval_trig, ref_c, base_c)

    eval_m["delta_joint"] = final_j.astype(int) - base_j.astype(int)
    eval_m["delta_acc"] = final_c.astype(int) - base_c.astype(int)
    eval_m["triggered"] = eval_trig.to_numpy()
    eval_m["final_joint"] = final_j
    eval_m["final_acc"] = final_c

    j_resc = int((~base_j & final_j).sum())
    j_regr = int((base_j & ~final_j).sum())
    c_resc = int((~base_c & final_c).sum())
    c_regr = int((base_c & ~final_c).sum())

    pw_j = cluster_boot_ci(eval_m, "delta_joint", equal_component=False)
    eq_j = cluster_boot_ci(eval_m, "delta_joint", equal_component=True)
    pw_c = cluster_boot_ci(eval_m, "delta_acc", equal_component=False)
    eq_c = cluster_boot_ci(eval_m, "delta_acc", equal_component=True)

    return {
        "arm": arm,
        "cohort": cohort,
        "impute_fallback": impute_fallback,
        "n_pairs": len(m),
        "n_eval": len(eval_m),
        "n_triggered": int(trig.sum()),
        "n_triggered_failed": int(failed_trig.sum()),
        "untouched_joint_pct": round(100 * float(base_j.mean()), 2),
        "final_joint_pct": round(100 * float(final_j.mean()), 2),
        "joint_rescues": j_resc,
        "joint_regressions": j_regr,
        "joint_net": j_resc - j_regr,
        "joint_mcnemar_p": round(float(binomtest(j_resc, j_resc + j_regr, 0.5).pvalue), 4) if (j_resc + j_regr) else 1.0,
        "joint_pw": pw_j,
        "joint_eq": eq_j,
        "untouched_acc_pct": round(100 * float(base_c.mean()), 2),
        "final_acc_pct": round(100 * float(final_c.mean()), 2),
        "acc_rescues": c_resc,
        "acc_regressions": c_regr,
        "acc_net": c_resc - c_regr,
        "acc_mcnemar_p": round(float(binomtest(c_resc, c_resc + c_regr, 0.5).pvalue), 4) if (c_resc + c_regr) else 1.0,
        "acc_pw": pw_c,
        "acc_eq": eq_c,
    }, eval_m


def main():
    report = {}

    # === 1. CHECK C: FREEZE & HASH INTEGRITY ===
    print("=== CHECK C: FREEZE & HASH INTEGRITY ===")
    fg = json.loads((PROJ / "work/dev_310/frozen_gate_config.json").read_text(encoding="utf-8"))
    # Recompute payload digest
    clean_fg = {k: v for k, v in fg.items() if k != "config_sha256"}
    recomp_cfg_sha = hashlib.sha256(json.dumps(clean_fg, indent=2, sort_keys=True).encode("utf-8")).hexdigest()
    print(f"config_sha256 stored:     {fg['config_sha256']}")
    print(f"config_sha256 recomputed: {recomp_cfg_sha} | MATCH={recomp_cfg_sha == fg['config_sha256']}")

    src_checks = {}
    for fname, expected_sha in fg["source_sha256"].items():
        p = PROJ / "src" / fname
        obs = sha256_file(p)
        src_checks[fname] = {"expected": expected_sha, "observed": obs, "match": obs == expected_sha}
        print(f"  src/{fname:28s}: match={obs == expected_sha} | exp={expected_sha[:12]} obs={obs[:12]}")

    for label, p, exp in [
        ("split.csv", REPO / "analysis/pose_study/split.csv", fg["split_sha256"]),
        ("dev_310/scored_results.csv", PROJ / "work/dev_310/scored_results.csv", fg["dev_scored_sha256"]),
        ("dev_310/untouched_parity.csv", PROJ / "work/dev_310/untouched_parity.csv", fg["dev_parity_sha256"]),
    ]:
        obs = sha256_file(p)
        print(f"  {label:32s}: match={obs == exp}")

    # Check code_sha256 in refinement_log.jsonl
    for ph in ("dev_310", "test_86_locked"):
        lp = PROJ / "work" / ph / "refinement_log.jsonl"
        lines = [json.loads(x) for x in lp.read_text(encoding="utf-8").splitlines() if x.strip()]
        code_shas = set(r.get("run_settings", {}).get("code_sha256") for r in lines)
        platforms = set(r.get("run_settings", {}).get("platform") for r in lines)
        keys = [(r["model"], r["target"], r["seed"], r["sample"], r["arm"]) for r in lines]
        print(f"  {ph} refinement_log.jsonl: total_lines={len(lines)}, unique_keys={len(set(keys))}, code_sha256={code_shas}, platforms={platforms}")

    # === 2. LOAD DATA ===
    df_test = load_phase("test_86_locked")
    df_dev = load_phase("dev_310")
    print(f"\nLoaded test_86_locked: {len(df_test)} rows, {df_test['target'].nunique()} targets, {df_test['component'].nunique()} components")
    print(f"Loaded dev_310:        {len(df_dev)} rows, {df_dev['target'].nunique()} targets, {df_dev['component'].nunique()} components")

    # === 3. CHECK A: HEADLINE RECOMPUTATION + ALL-ARM GATED COUNTERFACTUAL ===
    print("\n=== CHECK A: TEST_86_LOCKED HEADLINE & ALL-ARM PB-GATE COUNTERFACTUALS ===")
    for cohort in ("all", "clean_pockets", "special_pockets"):
        print(f"\n--- TEST_86_LOCKED | COHORT = {cohort} ---")
        for arm in PRIMARY_ARMS:
            sub = df_test if cohort == "all" else (df_test[df_test["pocket_class"].isin(CLEAN_CLASSES)] if cohort == "clean_pockets" else df_test[df_test["pocket_class"].isin(SPECIAL_CLASSES)])
            m = pair_arm_df(sub, arm, impute_fallback=True)
            j_pct = 100 * m["joint_eff"].mean()
            a_pct = 100 * m["correct_eff"].mean()
            pb_pct = 100 * m["pb_eff"].mean()
            jr = int((~m["joint_base"] & m["joint_eff"]).sum())
            jg = int((m["joint_base"] & ~m["joint_eff"]).sum())
            ar = int((~m["correct_base"].astype(bool) & m["correct_eff"]).sum())
            ag = int((m["correct_base"].astype(bool) & ~m["correct_eff"]).sum())
            n_fail = int((~m["ref_scored"]).sum())
            print(f"  UNCOND {arm:30s} | N={len(m):3d} fail={n_fail} | Joint={j_pct:5.2f}% (+{jr}/-{jg}, net={jr-jg:+d}) | Acc={a_pct:5.2f}% (+{ar}/-{ag}) | PB={pb_pct:5.1f}%")
        print("  --- PB-FAIL GATE (strain=999, trigger_on_pb_fail=True, ITT fallback=True) ---")
        for arm in PRIMARY_ARMS[1:]:
            res, _ = eval_pb_gate(df_test, arm, cohort=cohort, impute_fallback=True)
            print(
                f"  GATED  {arm:30s} | N={res['n_eval']:3d} trig={res['n_triggered']:2d} fail={res['n_triggered_failed']} | "
                f"Joint: {res['untouched_joint_pct']:5.2f}% -> {res['final_joint_pct']:5.2f}% (+{res['joint_rescues']}/-{res['joint_regressions']}, p={res['joint_mcnemar_p']:.4f}) | "
                f"PW={100*res['joint_pw']['point']:+.2f}% [{100*res['joint_pw']['lo']:+.2f}%, {100*res['joint_pw']['hi']:+.2f}%] | "
                f"EqC={100*res['joint_eq']['point']:+.2f}% [{100*res['joint_eq']['lo']:+.2f}%, {100*res['joint_eq']['hi']:+.2f}%] | "
                f"Comp(+/-)={res['joint_eq']['comp_pos']}/{res['joint_eq']['comp_neg']} sign_p={res['joint_eq']['comp_sign_p']:.4f} wilc_p={res['joint_eq']['comp_wilcoxon_p']:.4f} | "
                f"RawAcc: +{res['acc_rescues']}/-{res['acc_regressions']} ({res['untouched_acc_pct']:.2f}%->{res['final_acc_pct']:.2f}%)"
            )
        # Also print PP for frozen gate
        res_pp, _ = eval_pb_gate(df_test, "pocket_aimnet2_tethered", cohort=cohort, impute_fallback=False)
        print(f"  GATED-PP pocket_aimnet2_tethered       | N_eval={res_pp['n_eval']}/{res_pp['n_pairs']} fail={res_pp['n_triggered_failed']} | Joint={res_pp['final_joint_pct']:5.2f}% (+{res_pp['joint_rescues']}/-{res_pp['joint_regressions']}) EqC={res_pp['joint_eq']['point']:.5f}")

    # Also test_86_locked frozen gate broken down by model!
    print("\n--- TEST_86_LOCKED FROZEN GATE BY MODEL ---")
    for model_name in ("boltz2", "protenix"):
        sub_m = df_test[df_test["model"] == model_name]
        for arm in ("pocket_aimnet2_tethered", "classical_mm_pocket_tethered"):
            for cohort in ("all", "clean_pockets", "special_pockets"):
                res, _ = eval_pb_gate(sub_m, arm, cohort=cohort, impute_fallback=True)
                print(f"  {model_name:8s} {arm:28s} {cohort:15s}: {res['untouched_joint_pct']:5.2f}% -> {res['final_joint_pct']:5.2f}% (+{res['joint_rescues']}/-{res['joint_regressions']}, EqC={100*res['joint_eq']['point']:+.2f}%, RawAcc=+{res['acc_rescues']}/-{res['acc_regressions']})")

    # === 4. DEV_310 HEADLINE & GATE COMPARISON ===
    print("\n=== DEV_310 PB-GATE COMPARISON (ITT & PP) ===")
    for cohort in ("clean_pockets", "special_pockets", "all"):
        print(f"\n--- DEV_310 | COHORT = {cohort} ---")
        for imp in (False, True):
            tag = "ITT" if imp else "PP "
            for arm in ("pocket_aimnet2_tethered", "classical_mm_pocket_tethered", "classical_mm_pocket", "mlmm_aimnet2_pocket", "pocket_aimnet2"):
                res, _ = eval_pb_gate(df_dev, arm, cohort=cohort, impute_fallback=imp)
                print(
                    f"  {tag} {arm:28s} | N={res['n_eval']:3d}/{res['n_pairs']:3d} trig={res['n_triggered']:3d} fail={res['n_triggered_failed']} | "
                    f"Joint={res['untouched_joint_pct']:5.2f}%->{res['final_joint_pct']:5.2f}% (+{res['joint_rescues']}/-{res['joint_regressions']}) | "
                    f"EqC={res['joint_eq']['point']:.5f} [{res['joint_eq']['lo']:.4f},{res['joint_eq']['hi']:.4f}] | "
                    f"RawAcc=+{res['acc_rescues']}/-{res['acc_regressions']} ({res['untouched_acc_pct']:.2f}%->{res['final_acc_pct']:.2f}%)"
                )

    # === 5. DEEP DIVE ON EVERY SINGLE RESCUE & REGRESSION ON TEST_86_LOCKED ===
    print("\n=== EVERY RESCUE & REGRESSION ON TEST_86_LOCKED (GATED & UNCOND) ===")
    for arm in ("pocket_aimnet2_tethered", "classical_mm_pocket_tethered"):
        _, em = eval_pb_gate(df_test, arm, cohort="all", impute_fallback=True)
        resc = em[em["delta_joint"] == 1].reset_index()
        print(f"\n--- GATED {arm}: {len(resc)} Joint Rescues ---")
        cols = ["model", "target", "component", "pocket_class", "ccd_code", "formal_charge", "metal_elements", "rmsd_base", "rmsd_ref", "lddt_pli_base", "lddt_pli_ref", "correct_base", "correct_ref", "pb_no_clashes_base", "pb_bond_lengths_base", "pb_bond_angles_base", "pb_internal_energy_base", "pb_chirality_base", "pb_double_bond_stereo_base", "pb_pass_count_base", "pb_total_checks_base", "pb_pass_count_ref", "pocket_fident", "morgan_tanimoto", "release_date"]
        cols = [c for c in cols if c in resc.columns]
        print(resc[cols].to_string(index=False))

        # Raw Acc regressions under gate
        ar = em[em["delta_acc"] == -1].reset_index()
        print(f"\n--- GATED {arm}: {len(ar)} Raw Acc Regressions ---")
        print(ar[cols].to_string(index=False))

        # Unconditional regressions
        m_un = pair_arm_df(df_test, arm, impute_fallback=True).reset_index()
        j_reg = m_un[m_un["joint_base"] & (~m_un["joint_eff"])]
        print(f"\n--- UNCONDITIONAL {arm}: {len(j_reg)} Joint Regressions ---")
        print(j_reg[[c for c in cols if c in j_reg.columns]].to_string(index=False))

    # === 6. CHECK B: LEAKAGE, DATES, SIMILARITY, COMPONENTS, POCKET_CLASS DISCORDANCE ===
    print("\n=== CHECK B: LEAKAGE, RELEASE DATES, SIMILARITY, COMPONENTS, POCKET_CLASS ===")
    split = pd.read_csv(REPO / "analysis/pose_study/split.csv")
    dev_sp = split[split["split"] == "development"]
    tst_sp = split[split["split"] == "test"]
    for col in ("target", "component", "entry_pdb_id", "group_key", "protein_group", "scaffold", "ligand_smiles"):
        ov = set(dev_sp[col]) & set(tst_sp[col])
        print(f"  Overlap dev vs test on {col:15s}: {len(ov)} {list(ov)[:5] if ov else ''}")

    # Also check ligand_ccd_code overlap
    ann = pd.read_csv(REPO / "data/runs_n_poses_v6/annotations.csv", low_memory=False)
    sp_ann = split.merge(ann[["system_id", "ligand_instance_chain", "ligand_ccd_code", "release_date", "pocket_fident", "morgan_tanimoto", "sucos_shape_pocket_qcov"]].drop_duplicates(["system_id", "ligand_instance_chain"]), left_on=["target", "ligand_instance_chain"], right_on=["system_id", "ligand_instance_chain"], how="left")
    dev_ccd = set(sp_ann[sp_ann["split"] == "development"]["ligand_ccd_code"].dropna())
    tst_ccd = set(sp_ann[sp_ann["split"] == "test"]["ligand_ccd_code"].dropna())
    print(f"  Overlap dev vs test on ligand_ccd_code: {len(dev_ccd & tst_ccd)} -> {sorted(dev_ccd & tst_ccd)}")

    for sname in ("development", "test"):
        sub = sp_ann[sp_ann["split"] == sname]
        print(f"\n  Split={sname} (N_targets={len(sub)}, N_comp={sub['component'].nunique()}):")
        print(f"    release_date min={sub['release_date'].min()} max={sub['release_date'].max()}")
        print(f"    release_date <= 2023-06-01: {(sub['release_date'] <= '2023-06-01').sum()} | <= 2023-09-30: {(sub['release_date'] <= '2023-09-30').sum()} | <= 2024-05-01: {(sub['release_date'] <= '2024-05-01').sum()} | <= 2024-12-31: {(sub['release_date'] <= '2024-12-31').sum()}")
        pf = sub["pocket_fident"]
        mt = sub["morgan_tanimoto"]
        print(f"    pocket_fident:  non-null={pf.notna().sum()}, median={pf.median():.1f}, >=80: {(pf>=80).sum()} ({100*(pf>=80).mean():.1f}%), >=95: {(pf>=95).sum()} ({100*(pf>=95).mean():.1f}%), ==100: {(pf==100).sum()}, <50: {(pf<50).sum()}")
        print(f"    morgan_tanimoto: non-null={mt.notna().sum()}, median={mt.median():.1f}, >=70: {(mt>=70).sum()} ({100*(mt>=70).mean():.1f}%), >=85: {(mt>=85).sum()}, ==100: {(mt==100).sum()}, <30: {(mt<30).sum()}")
        csizes = sub.groupby("component").size().sort_values(ascending=False)
        print(f"    Top 5 component sizes: {csizes.head(5).to_dict()} | singletons={(csizes==1).sum()}/{len(csizes)}")

    # Check pocket_class discordance between Boltz-2 and Protenix on SAME target!
    print("\n--- POCKET_CLASS DISCORDANCE BETWEEN BOLTZ-2 AND PROTENIX ON SAME TARGET ---")
    for ph, dfp in (("dev_310", df_dev), ("test_86_locked", df_test)):
        u = dfp[dfp["arm"] == "untouched"]
        piv = u.pivot(index="target", columns="model", values="pocket_class")
        disc = piv[piv["boltz2"] != piv["protenix"]]
        print(f"  {ph}: {len(disc)} targets with DIFFERENT pocket_class between Boltz-2 and Protenix!")
        if len(disc):
            # Also check clean vs special flip
            disc_full = disc.copy()
            disc_full["boltz2_clean"] = disc_full["boltz2"].isin(CLEAN_CLASSES)
            disc_full["protenix_clean"] = disc_full["protenix"].isin(CLEAN_CLASSES)
            disc_full["cohort_flip"] = disc_full["boltz2_clean"] != disc_full["protenix_clean"]
            print(disc_full.to_string())

    # === 7. CHECK D: POSEBUSTERS BREAKDOWN, CRYSTAL LEAKAGE, ORIGINAL RUNS N' POSES PB COMPARISON ===
    print("\n=== CHECK D: POSEBUSTERS ANALYSIS & ORIGINAL RUNS N' POSES PB COMPARISON ===")
    for ph, dfp in (("dev_310", df_dev), ("test_86_locked", df_test)):
        u = dfp[dfp["arm"] == "untouched"].copy()
        u_ok = u[u["ost_status"] == "ok"]
        print(f"\n  {ph} untouched (N_ok={len(u_ok)}):")
        print(f"    pb_config values: {u_ok['pb_config'].value_counts(dropna=False).to_dict()}")
        print(f"    pb_total_checks values: {u_ok['pb_total_checks'].value_counts(dropna=False).to_dict()}")
        # Check if rmsd > 2.0 ever has pb_all_pass == True (proves rmsd<=2a was excluded from pb_all_pass)
        hi_rmsd_pb = u_ok[(u_ok["rmsd"] >= 2.0) & (as_bool(u_ok["pb_all_pass"], False))]
        print(f"    Untouched poses with RMSD >= 2.0 & pb_all_pass == True: {len(hi_rmsd_pb)} (confirms rmsd<=2a skipped)")

        pb_fail = u_ok[~as_bool(u_ok["pb_all_pass"], True)]
        print(f"    Untouched PB failures: {len(pb_fail)}/{len(u_ok)}")
        sub_cols = ["pb_no_clashes", "pb_bond_lengths", "pb_bond_angles", "pb_internal_energy", "pb_chirality", "pb_double_bond_stereo"]
        for c in sub_cols:
            if c in pb_fail.columns:
                n_f = int((~as_bool(pb_fail[c], True)).sum())
                print(f"      {c:26s} == False: {n_f}")
        # How many PB fails pass ALL 6 logged sub-checks (i.e. failed an unlogged PB check)?
        all6 = pd.Series(True, index=pb_fail.index)
        for c in sub_cols:
            all6 &= as_bool(pb_fail[c], True)
        print(f"      Failed ONLY unlogged PB check(s) (e.g. volume_overlap/flatness/formula/bonds): {int(all6.sum())}")
        # Specifically among the PB-failing poses that are ALREADY ACCURATE (correct==True)
        pb_fail_acc = pb_fail[as_bool(pb_fail["correct"], False)]
        print(f"    Untouched PB failures with correct==True (eligible for PB-only rescue): {len(pb_fail_acc)}")
        for c in sub_cols:
            n_f = int((~as_bool(pb_fail_acc[c], True)).sum())
            print(f"      (correct==True) {c:26s} == False: {n_f}")

    # Compare untouched PB in scored_results.csv against ORIGINAL Runs N' Poses posebusters_results.tar.gz!
    pb_tar = REPO / "data/runs_n_poses_v6/posebusters_results.tar.gz"
    if pb_tar.is_file():
        print("\n--- ORIGINAL RUNS N' POSES POSEBUSTERS vs STUDY UNTOUCHED POSEBUSTERS ---")
        with tarfile.open(pb_tar, "r:gz") as tf:
            names = tf.getnames()
            print(f"  posebusters_results.tar.gz members: {names[:15]}")
            orig_pb_dfs = []
            for m in ("boltz2", "protenix"):
                match_name = [n for n in names if m in n and n.endswith(".csv")]
                if match_name:
                    with tf.extractfile(match_name[0]) as f:
                        d = pd.read_csv(f, low_memory=False)
                    d["model"] = m
                    orig_pb_dfs.append(d)
            if orig_pb_dfs:
                orig_pb = pd.concat(orig_pb_dfs, ignore_index=True)
                print(f"  Original PB columns: {list(orig_pb.columns)}")
                for ph, dfp in (("test_86_locked", df_test), ("dev_310", df_dev)):
                    u = dfp[dfp["arm"] == "untouched"].copy()
                    # Match keys
                    jkeys = [k for k in POSE_KEY if k in orig_pb.columns]
                    if "target" not in orig_pb.columns and "system_id" in orig_pb.columns:
                        orig_pb = orig_pb.rename(columns={"system_id": "target"})
                        jkeys = [k for k in POSE_KEY if k in orig_pb.columns]
                    if len(jkeys) == 5:
                        mg = u.merge(orig_pb, on=jkeys, how="left", suffixes=("_study", "_orig"))
                        # Find original PB boolean check columns
                        skip = {"rmsd_within_threshold", "rmsd_≤_2å", "rmsd_<=_2a", "passed_checks"}
                        # Identify boolean columns in orig_pb
                        orig_bool_cols = [c for c in orig_pb.columns if c not in jkeys and c not in skip and orig_pb[c].dropna().isin([True, False, 0, 1]).all() and c not in ("seed", "sample")]
                        print(f"  {ph}: matched {mg[orig_bool_cols[0]].notna().sum() if orig_bool_cols else 0}/{len(u)} rows in original PB")
                        if orig_bool_cols:
                            print(f"    Orig bool cols ({len(orig_bool_cols)}): {orig_bool_cols}")
                            orig_all = pd.Series(True, index=mg.index)
                            for c in orig_bool_cols:
                                col_name = c + "_orig" if (c + "_orig") in mg.columns else c
                                orig_all &= as_bool(mg[col_name], True)
                            mg["orig_pb_all_pass"] = orig_all
                            # Check cofactor-specific checks in original PB!
                            cof_cols = [c for c in orig_bool_cols if "cofactor" in c or "inorganic" in c or "organic" in c or "water" in c]
                            if cof_cols:
                                print(f"    Cofactor/water PB cols in original: {cof_cols}")
                                for c in cof_cols:
                                    cn = c + "_orig" if (c + "_orig") in mg.columns else c
                                    nf = int((~as_bool(mg[cn], True)).sum())
                                    print(f"      Orig {c}: {nf} fails")
                            # Cross-tab study untouched pb_all_pass vs orig_pb_all_pass
                            st_pb = as_bool(mg["pb_all_pass"], False)
                            print(f"    Study untouched PB pass: {st_pb.sum()}/{len(mg)} ({100*st_pb.mean():.1f}%) | Orig PB pass: {orig_all.sum()}/{len(mg)} ({100*orig_all.mean():.1f}%)")
                            print(f"    Cross-tab (Study_PB vs Orig_PB): both_pass={(st_pb & orig_all).sum()}, study_fail_orig_pass={(~st_pb & orig_all).sum()}, study_pass_orig_fail={(st_pb & ~orig_all).sum()}, both_fail={(~st_pb & ~orig_all).sum()}")
                            # Specifically check our 9 holdout rescues!
                            if ph == "test_86_locked":
                                _, em_t = eval_pb_gate(df_test, "pocket_aimnet2_tethered", cohort="all", impute_fallback=True)
                                resc_keys = set(em_t[em_t["delta_joint"] == 1].index)
                                mg_idx = mg.set_index(POSE_KEY)
                                mg_resc = mg_idx.loc[mg_idx.index.intersection(resc_keys)]
                                print(f"    THE 9 HOLDOUT RESCUES in original Runs N' Poses PB:")
                                show_c = ["pocket_class", "pb_all_pass", "orig_pb_all_pass"] + [c + "_orig" if (c + "_orig") in mg_resc.columns else c for c in orig_bool_cols]
                                for idx_k, row_r in mg_resc.iterrows():
                                    orig_fails = [c for c in orig_bool_cols if not bool(row_r[c + "_orig" if (c + "_orig") in mg_resc.columns else c])]
                                    print(f"      {idx_k[0]:8s} {idx_k[1]:25s} ({row_r['pocket_class']:16s}) | study_PB={row_r['pb_all_pass']} | orig_PB={row_r['orig_pb_all_pass']} | orig_fails={orig_fails}")

    # === 8. CHECK G: ZERO-PHYSICS 5-SAMPLE RERANKING / PB-FILTERING BASELINE ON TEST_86_LOCKED & DEV_310 ===
    print("\n=== CHECK G: ZERO-PHYSICS 5-SAMPLE RERANKING / PB-GATED SAMPLE SELECTION BASELINE ===")
    pred_tar = REPO / "data/runs_n_poses_v6/predictions.tar.gz"
    if pred_tar.is_file() and pb_tar.is_file():
        with tarfile.open(pred_tar, "r:gz") as ptf, tarfile.open(pb_tar, "r:gz") as btf:
            bnames = btf.getnames()
            for ph, sname in (("test_86_locked", "test"), ("dev_310", "development")):
                sp_sub = split[split["split"] == sname]
                all_rows = []
                for m in ("boltz2", "protenix"):
                    with ptf.extractfile(f"predictions/{m}.csv") as f:
                        pr = pd.read_csv(f, usecols=["target", "ligand_instance_chain", "seed", "sample", "ranking_score", "rmsd", "lddt_pli"])
                    sel = sp_sub[["target", "ligand_instance_chain", f"{m}_seed", "component"]].rename(columns={f"{m}_seed": "seed"})
                    mg = pr.merge(sel, on=["target", "ligand_instance_chain", "seed"], how="inner").drop_duplicates()
                    mg["model"] = m
                    bmatch = [n for n in bnames if m in n and n.endswith(".csv")]
                    with btf.extractfile(bmatch[0]) as f:
                        pb_m = pd.read_csv(f, low_memory=False)
                    if "target" not in pb_m.columns and "system_id" in pb_m.columns:
                        pb_m = pb_m.rename(columns={"system_id": "target"})
                    skip = {"rmsd_within_threshold", "rmsd_≤_2å", "rmsd_<=_2a", "passed_checks", "seed", "sample"}
                    bcols = [c for c in pb_m.columns if c not in POSE_KEY and c not in skip and pb_m[c].dropna().isin([True, False, 0, 1]).all()]
                    pb_m["orig_pb_pass"] = pb_m[bcols].fillna(False).astype(bool).all(axis=1)
                    mg = mg.merge(pb_m[["target", "ligand_instance_chain", "seed", "sample", "orig_pb_pass"]], on=["target", "ligand_instance_chain", "seed", "sample"], how="left")
                    mg["correct"] = (mg["rmsd"] < 2.0) & (mg["lddt_pli"] > 0.8)
                    mg["joint"] = mg["correct"] & as_bool(mg["orig_pb_pass"], False)
                    all_rows.append(mg)
                full5 = pd.concat(all_rows, ignore_index=True)
                # Evaluate: (1) top-1 by ranking_score, (2) PB-gated pick best-ranked PB-passing sample in 5-pose pool (0 physics, 0 GPU!), (3) Oracle best-of-5
                top1_acc, top1_joint, pbg_acc, pbg_joint, ora_acc, ora_joint = [], [], [], [], [], []
                pbg_j_resc = pbg_j_regr = pbg_a_resc = pbg_a_regr = 0
                for (m, t), g in full5.groupby(["model", "target"]):
                    g = g.sort_values(["ranking_score", "sample"], ascending=[False, True]).reset_index(drop=True)
                    r0 = g.iloc[0]
                    top1_acc.append(bool(r0["correct"]))
                    top1_joint.append(bool(r0["joint"]))
                    ora_acc.append(bool(g["correct"].any()))
                    ora_joint.append(bool(g["joint"].any()))
                    if bool(r0["orig_pb_pass"]):
                        chosen = r0
                    else:
                        passing = g[as_bool(g["orig_pb_pass"], False)]
                        chosen = passing.iloc[0] if len(passing) else r0
                    pbg_acc.append(bool(chosen["correct"]))
                    pbg_joint.append(bool(chosen["joint"]))
                    if (not bool(r0["joint"])) and bool(chosen["joint"]):
                        pbg_j_resc += 1
                    if bool(r0["joint"]) and (not bool(chosen["joint"])):
                        pbg_j_regr += 1
                    if (not bool(r0["correct"])) and bool(chosen["correct"]):
                        pbg_a_resc += 1
                    if bool(r0["correct"]) and (not bool(chosen["correct"])):
                        pbg_a_regr += 1
                n = len(top1_joint)
                print(
                    f"  {ph:14s} (N={n}): Top-1 Acc={100*np.mean(top1_acc):.2f}% Joint={100*np.mean(top1_joint):.2f}% | "
                    f"PB-Gated-Best-of-5 (0-GPU!): Acc={100*np.mean(pbg_acc):.2f}% (+{pbg_a_resc}/-{pbg_a_regr}) Joint={100*np.mean(pbg_joint):.2f}% (+{pbg_j_resc}/-{pbg_j_regr}, net={pbg_j_resc-pbg_j_regr:+d}) | "
                    f"Oracle-5 Acc={100*np.mean(ora_acc):.2f}% Joint={100*np.mean(ora_joint):.2f}%"
                )

    # === 9. CHECK E: PARITY FAILURES, UNCONVERGED, FAILED ROWS ===
    print("\n=== CHECK E: UNTOUCHED PARITY & FAILED/NON-CONVERGED ROWS ===")
    for ph in ("dev_310", "test_86_locked"):
        par = pd.read_csv(PROJ / "work" / ph / "untouched_parity.csv")
        bad_par = par[~as_bool(par["parity_pass"], False)]
        print(f"  {ph} untouched_parity.csv: {par['parity_pass'].sum()}/{len(par)} pass ({len(bad_par)} fail)")
        if len(bad_par):
            print(bad_par[["model", "target", "released_rmsd", "rmsd", "released_lddt_pli", "lddt_pli", "ost_status"]].to_string(index=False))

    for ph, dfp in (("dev_310", df_dev), ("test_86_locked", df_test)):
        print(f"\n  {ph} status breakdown by arm:")
        print(pd.crosstab(dfp["arm"], dfp["status"]).to_string())
        fails = dfp[dfp["status"] != "ok"]
        if ph == "test_86_locked":
            print("\n  test_86_locked non-ok rows:")
            print(fails[["model", "target", "component", "pocket_class", "arm", "status", "converged", "max_force_kj_mol_nm"]].to_string(index=False))


if __name__ == "__main__":
    main()

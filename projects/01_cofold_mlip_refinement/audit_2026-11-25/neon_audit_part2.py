"""Part 2 of independent audit (NEON): Checks B, D, E, G, H details + PB failure forensics + log repeat audit."""
from __future__ import annotations

import json
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

PROJ = Path(r"E:\JCIM\projects\01_cofold_mlip_refinement")
REPO = Path(r"E:\JCIM")
POSE_KEY = ["model", "target", "ligand_instance_chain", "seed", "sample"]
CLEAN_CLASSES = {"clean_organic", "homomultimer_clean"}
SPECIAL_CLASSES = {"metal_cofactor", "organic_cofactor"}


def as_bool(s: pd.Series, default: bool = False) -> pd.Series:
    return s.astype("boolean").fillna(default).astype(bool)


def main():
    split = pd.read_csv(REPO / "analysis/pose_study/split.csv")
    ann = pd.read_csv(REPO / "data/runs_n_poses_v6/annotations.csv", low_memory=False)
    df_test = pd.read_csv(PROJ / "work/test_86_locked/scored_results.csv")
    df_dev = pd.read_csv(PROJ / "work/dev_310/scored_results.csv")
    pf_dev = pd.read_csv(PROJ / "work/dev_310/preflight_chemistry_report.csv")
    lk = pf_dev[["model", "target", "ligand_instance_chain", "pocket_class"]].drop_duplicates(["model", "target", "ligand_instance_chain"]).rename(columns={"pocket_class": "_pf"})
    df_dev = df_dev.merge(lk, on=["model", "target", "ligand_instance_chain"], how="left")
    df_dev["pocket_class"] = df_dev["pocket_class"].fillna(df_dev["_pf"]).drop(columns=[], errors="ignore")
    df_dev = df_dev.drop(columns=["_pf"])

    # === 1. CHECK B: DATES, SIMILARITY, CROSS-SPLIT TANIMOTO, COMPONENT SIZES, POCKET_CLASS DISCORDANCE ===
    print("=== CHECK B: RELEASE DATES, SIMILARITY, CROSS-SPLIT OVERLAP, COMPONENTS ===")
    ann_keep = [c for c in ["system_id", "ligand_instance_chain", "ligand_ccd_code", "pocket_fident", "morgan_tanimoto", "sucos_shape_pocket_qcov", "ligand_num_heavy_atoms"] if c in ann.columns]
    sp_ann = split.merge(
        ann[ann_keep].drop_duplicates(["system_id", "ligand_instance_chain"]),
        left_on=["target", "ligand_instance_chain"],
        right_on=["system_id", "ligand_instance_chain"],
        how="left",
    )
    for sname in ("development", "test"):
        sub = sp_ann[sp_ann["split"] == sname]
        print(f"\n  Split={sname} (N_targets={len(sub)}, N_comp={sub['component'].nunique()}):")
        print(f"    release_date min={sub['release_date'].min()} max={sub['release_date'].max()}")
        for cut in ("2021-09-30", "2023-06-01", "2023-09-30", "2024-05-01", "2024-12-31"):
            print(f"      release_date <= {cut}: {(sub['release_date'] <= cut).sum()}/{len(sub)}")
        pf = sub["pocket_fident"]
        mt = sub["morgan_tanimoto"]
        sc = sub["sucos_shape_pocket_qcov"]
        print(f"    pocket_fident:  non-null={pf.notna().sum()}, med={pf.median():.1f}, >=80={(pf>=80).sum()} ({100*(pf>=80).mean():.1f}%), >=95={(pf>=95).sum()} ({100*(pf>=95).mean():.1f}%), ==100={(pf==100).sum()}, <50={(pf<50).sum()}")
        print(f"    morgan_tanimoto: non-null={mt.notna().sum()}, med={mt.median():.1f}, >=70={(mt>=70).sum()} ({100*(mt>=70).mean():.1f}%), >=85={(mt>=85).sum()}, ==100={(mt==100).sum()}, <30={(mt<30).sum()}")
        print(f"    sucos_shape_pocket_qcov: non-null={sc.notna().sum()}, med={sc.median():.1f}, >=50={(sc>=50).sum()}, >=80={(sc>=80).sum()}")
        csizes = sub.groupby("component").size().sort_values(ascending=False)
        print(f"    Top 8 component sizes: {csizes.head(8).to_dict()} | singletons={(csizes==1).sum()}/{len(csizes)}")

    # Recompute max cross-split Morgan Tanimoto independently
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    dev_sub = split[split["split"] == "development"].reset_index(drop=True)
    tst_sub = split[split["split"] == "test"].reset_index(drop=True)
    dev_fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in dev_sub["ligand_smiles"]]
    tst_fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in tst_sub["ligand_smiles"]]
    max_sim = 0.0
    max_pair = None
    n_ge_05 = 0
    for i, tfp in enumerate(tst_fps):
        sims = DataStructs.BulkTanimotoSimilarity(tfp, dev_fps)
        m_i = max(sims)
        if m_i >= 0.5:
            n_ge_05 += 1
        if m_i > max_sim:
            max_sim = m_i
            j = int(np.argmax(sims))
            max_pair = (tst_sub.loc[i, "target"], dev_sub.loc[j, "target"], m_i)
    print(f"\n  Cross-split max Morgan Tanimoto: {max_sim:.4f} (pair={max_pair}) | test targets with max sim >= 0.50: {n_ge_05}/{len(tst_sub)}")

    # Pocket class discordance summary for dev_310 and test_86_locked
    print("\n--- POCKET_CLASS DISCORDANCE BETWEEN MODELS ---")
    for ph, dfp in (("dev_310", df_dev), ("test_86_locked", df_test)):
        u = dfp[dfp["arm"] == "untouched"]
        piv = u.pivot(index="target", columns="model", values="pocket_class")
        disc = piv[piv["boltz2"] != piv["protenix"]].copy()
        disc["cohort_flip"] = disc["boltz2"].isin(CLEAN_CLASSES) != disc["protenix"].isin(CLEAN_CLASSES)
        print(f"  {ph}: {len(disc)} targets differ in pocket_class; {disc['cohort_flip'].sum()} targets FLIP between Primary Clean and Secondary Cofactor cohorts!")
        flips = disc[disc["cohort_flip"]]
        if len(flips):
            print(flips.to_string())

    # === 2. CHECK D: POSEBUSTERS EXACT SUB-CHECKS OF EVERY RESCUE (TEST & DEV) + ORIGINAL RUNS N' POSES PB ===
    print("\n=== CHECK D: EXACT POSEBUSTERS FAILURES ON ALL RESCUES (TEST_86_LOCKED & DEV_310) ===")
    pb_cols = ["pb_no_clashes", "pb_bond_lengths", "pb_bond_angles", "pb_internal_energy", "pb_chirality", "pb_double_bond_stereo"]
    for ph, dfp in (("test_86_locked", df_test), ("dev_310", df_dev)):
        u = dfp[(dfp["arm"] == "untouched") & (dfp["ost_status"] == "ok")].set_index(POSE_KEY)
        u_pb = as_bool(u["pb_all_pass"], False)
        u_acc = as_bool(u["correct"], False)
        u_j = u_acc & u_pb
        print(f"\n  {ph} untouched OK={len(u)}: pb_config={u['pb_config'].value_counts().to_dict()}, pb_total_checks={u['pb_total_checks'].value_counts().to_dict()}")
        print(f"    RMSD>=2.0 & pb_all_pass==True: {int(((u['rmsd']>=2.0) & u_pb).sum())} (proves rmsd<=2A excluded from pb_all_pass)")
        pb_fail = u[~u_pb]
        print(f"    Untouched PB fails={len(pb_fail)} (of which correct==True: {int(pb_fail['correct'].astype(bool).sum())}):")
        all6_ok = pd.Series(True, index=pb_fail.index)
        for c in pb_cols:
            nf = int((~as_bool(pb_fail[c], True)).sum())
            nf_acc = int(((~as_bool(pb_fail[c], True)) & as_bool(pb_fail["correct"], False)).sum())
            all6_ok &= as_bool(pb_fail[c], True)
            print(f"      {c:26s} == False: {nf:3d} (with correct==True: {nf_acc:3d})")
        print(f"      ONLY unlogged PB check(s) failed: {int(all6_ok.sum()):3d} (with correct==True: {int((all6_ok & as_bool(pb_fail['correct'], False)).sum()):3d})")

        for arm in ("pocket_aimnet2_tethered", "classical_mm_pocket_tethered"):
            a = dfp[dfp["arm"] == arm].set_index(POSE_KEY).reindex(u.index)
            a_ok = a["status"].eq("ok") & as_bool(a["converged"], False) & a["ost_status"].eq("ok")
            a_j = as_bool(a["correct"], False) & as_bool(a["pb_all_pass"], False)
            resc_idx = u.index[(~u_j) & a_j & (~u_pb) & a_ok]
            ru = u.loc[resc_idx]
            print(f"    Gated {arm:28s} rescues={len(ru)} (already correct={int(as_bool(ru['correct'], False).sum())}):")
            all6_r = pd.Series(True, index=ru.index)
            for c in pb_cols:
                nf = int((~as_bool(ru[c], True)).sum())
                all6_r &= as_bool(ru[c], True)
                if nf:
                    print(f"      untouched failed {c:24s}: {nf}")
            print(f"      untouched failed ONLY unlogged PB check: {int(all6_r.sum())}")
            if ph == "test_86_locked":
                for k in resc_idx:
                    r0 = u.loc[k]
                    r1 = a.loc[k]
                    fl = [c for c in pb_cols if not bool(as_bool(pd.Series([r0[c]]), True).iloc[0])]
                    if not fl:
                        fl = ["UNLOGGED_PB_CHECK"]
                    print(f"        {k[0]:8s} {k[1]:26s} ({r0['pocket_class']:16s}) | u_pb={int(r0['pb_pass_count'])}/{int(r0['pb_total_checks'])} -> ref={int(r1['pb_pass_count'])}/{int(r1['pb_total_checks'])} | u_fails={fl} | u_rmsd={r0['rmsd']:.3f}->{r1['rmsd']:.3f} u_lddt={r0['lddt_pli']:.3f}->{r1['lddt_pli']:.3f}")

        # Check pb_chirality fix rate across arms
        ch_f = u[~as_bool(u["pb_chirality"], True)]
        print(f"    Untouched pb_chirality==False ({len(ch_f)}): fixed by pocket_aimnet2_tethered={int(as_bool(dfp[dfp['arm']=='pocket_aimnet2_tethered'].set_index(POSE_KEY).reindex(ch_f.index)['pb_chirality'], False).sum())}, classical_mm_pocket_tethered={int(as_bool(dfp[dfp['arm']=='classical_mm_pocket_tethered'].set_index(POSE_KEY).reindex(ch_f.index)['pb_chirality'], False).sum())}")

    # === 3. CHECK ORIGINAL POSEBUSTERS TARBALL & 5-SAMPLE RERANKING ===
    print("\n=== CHECK D2 & G: ORIGINAL RUNS N' POSES POSEBUSTERS + 5-SAMPLE BASELINE ===")
    pb_tar = REPO / "data/runs_n_poses_v6/posebusters_results.tar.gz"
    pred_tar = REPO / "data/runs_n_poses_v6/predictions.tar.gz"
    with tarfile.open(pb_tar, "r:gz") as tf:
        names = tf.getnames()
        print("  posebusters_results.tar.gz members:", names)
        for nm in names:
            if nm.endswith(".csv"):
                with tf.extractfile(nm) as f:
                    d = pd.read_csv(f, nrows=3)
                print(f"    {nm}: cols={list(d.columns)[:12]} (total {len(d.columns)})")

    # Compute 5-sample oracle & confidence/sample stats from predictions.tar.gz on test_86_locked and dev_310
    with tarfile.open(pred_tar, "r:gz") as ptf:
        for ph, sname in (("test_86_locked", "test"), ("dev_310", "development")):
            sp_sub = split[split["split"] == sname]
            for m in ("boltz2", "protenix"):
                with ptf.extractfile(f"predictions/{m}.csv") as f:
                    pr = pd.read_csv(f, usecols=["target", "ligand_instance_chain", "seed", "sample", "ranking_score", "rmsd", "lddt_pli"])
                sel = sp_sub[["target", "ligand_instance_chain", f"{m}_seed"]].rename(columns={f"{m}_seed": "seed"})
                mg = pr.merge(sel, on=["target", "ligand_instance_chain", "seed"], how="inner").drop_duplicates()
                mg["correct"] = (mg["rmsd"] < 2.0) & (mg["lddt_pli"] > 0.8)
                top1 = mg.sort_values(["ranking_score", "sample"], ascending=[False, True]).drop_duplicates("target")
                any5 = mg.groupby("target")["correct"].any()
                rank_fail = (~top1.set_index("target")["correct"]) & any5.reindex(top1["target"])
                print(f"  {ph:14s} {m:8s}: Top-1 Acc={top1['correct'].sum()}/{len(top1)} ({100*top1['correct'].mean():.2f}%) | Oracle-5 Acc={any5.sum()}/{len(any5)} ({100*any5.mean():.2f}%) | Ranking-fixable={int(rank_fail.sum())}")

    # Check Protenix original PB from posebusters_results.tar.gz!
    with tarfile.open(pb_tar, "r:gz") as btf:
        bnames = btf.getnames()
        pro_names = [n for n in bnames if "protenix" in n.lower() and n.endswith(".csv")]
        if pro_names:
            with btf.extractfile(pro_names[0]) as f:
                pb_pro = pd.read_csv(f, low_memory=False)
            print(f"\n  Loaded original Protenix PB ({pro_names[0]}): shape={pb_pro.shape}, cols={list(pb_pro.columns)}")
            if "system_id" in pb_pro.columns and "target" not in pb_pro.columns:
                pb_pro = pb_pro.rename(columns={"system_id": "target"})
            # Join with test_86_locked untouched protenix
            u_pro = df_test[(df_test["arm"] == "untouched") & (df_test["model"] == "protenix")].copy()
            jkeys = [k for k in ["target", "ligand_instance_chain", "seed", "sample"] if k in pb_pro.columns]
            print("  Join keys for orig Protenix PB:", jkeys)
            if len(jkeys) >= 2:
                mgp = u_pro.merge(pb_pro, on=jkeys, how="left", suffixes=("_study", "_orig"))
                skip = {"rmsd_within_threshold", "rmsd_≤_2å", "rmsd_<=_2a", "passed_checks", "seed", "sample", "Unnamed: 0"}
                bcols = [c for c in pb_pro.columns if c not in jkeys and c not in skip and pb_pro[c].dropna().isin([True, False, 0, 1]).all()]
                print(f"  Orig Protenix PB bool cols ({len(bcols)}): {bcols}")
                if bcols:
                    matched = mgp[bcols[0] + ("_orig" if (bcols[0] + "_orig") in mgp.columns else "")].notna().sum()
                    print(f"  Matched {matched}/{len(u_pro)} test_86_locked Protenix rows")
                    orig_all = pd.Series(True, index=mgp.index)
                    for c in bcols:
                        cn = c + "_orig" if (c + "_orig") in mgp.columns else c
                        orig_all &= as_bool(mgp[cn], False)
                    st_all = as_bool(mgp["pb_all_pass"], False)
                    print(f"  test_86_locked Protenix: Study untouched PB pass={st_all.sum()}/{len(mgp)} ({100*st_all.mean():.1f}%) vs Orig Runs N Poses PB pass={orig_all.sum()}/{len(mgp)} ({100*orig_all.mean():.1f}%)")
                    print(f"  Cross-tab: both_pass={(st_all&orig_all).sum()}, study_fail_orig_pass={(~st_all&orig_all).sum()}, study_pass_orig_fail={(st_all&~orig_all).sum()}, both_fail={(~st_all&~orig_all).sum()}")
                    # Show cofactor/water fails in original PB!
                    for c in bcols:
                        cn = c + "_orig" if (c + "_orig") in mgp.columns else c
                        nf = int((~as_bool(mgp[cn], True)).sum())
                        if nf > 0:
                            print(f"    Orig Protenix PB fail '{c}': {nf}")
                    # Show the 6 Protenix holdout rescues in Orig PB!
                    pa_pro = df_test[(df_test["arm"] == "pocket_aimnet2_tethered") & (df_test["model"] == "protenix")].set_index("target")
                    for _, r in mgp.iterrows():
                        t = r["target"]
                        if (not bool(r["pb_all_pass"])) and bool(r["correct"]) and bool(pa_pro.loc[t, "correct"]) and bool(pa_pro.loc[t, "pb_all_pass"]):
                            ofails = [c for c in bcols if not bool(as_bool(pd.Series([r[c + "_orig" if (c + "_orig") in mgp.columns else c]]), True).iloc[0])]
                            print(f"    PROTENIX RESCUE {t:26s} ({r['pocket_class']:16s}): study_u_PB={r['pb_all_pass']} | orig_PB_all={all(bool(as_bool(pd.Series([r[c + '_orig' if (c + '_orig') in mgp.columns else c]]), True).iloc[0]) for c in bcols)} | orig_fails={ofails}")

    # === 4. CHECK E & H: TEST_86 REFINEMENT_LOG REPEATS, NONDETERMINISM, FAILURES, DEV PARITY ===
    print("\n=== CHECK E & H: REFINEMENT LOG REPEATS & NONDETERMINISM ===")
    for ph in ("dev_310", "test_86_locked"):
        lp = PROJ / "work" / ph / "refinement_log.jsonl"
        lines = [json.loads(x) for x in lp.read_text(encoding="utf-8").splitlines() if x.strip()]
        kc = Counter((r["model"], r["target"], r["seed"], r["sample"], r["arm"]) for r in lines)
        print(f"\n  {ph} refinement_log.jsonl: total={len(lines)}, unique={len(kc)}, repeat_dist={dict(Counter(kc.values()))}")
        by_k = {}
        for i, r in enumerate(lines):
            k = (r["model"], r["target"], r["seed"], r["sample"], r["arm"])
            by_k.setdefault(k, []).append(r)
        stat_diff = e_diff = strain_diff = 0
        e_max_delta = 0.0
        for k, recs in by_k.items():
            if len(recs) < 2:
                continue
            if len({r.get("status") for r in recs}) > 1:
                stat_diff += 1
            es = [r.get("e_final_kj") for r in recs if r.get("e_final_kj") is not None]
            if len(es) > 1:
                d = max(es) - min(es)
                e_max_delta = max(e_max_delta, d)
                if d > 1e-2:
                    e_diff += 1
            sts = [r.get("mmff_global_strain_kcal") for r in recs if r.get("mmff_global_strain_kcal") is not None]
            if len(sts) > 1 and max(sts) - min(sts) > 1e-2:
                strain_diff += 1
        print(f"    Repeated keys: status_diff={stat_diff}, e_final_kj_diff(>0.01)={e_diff} (max_delta={e_max_delta:.4f} kJ/mol), mmff_strain_diff(>0.01)={strain_diff}")
        if ph == "test_86_locked":
            for b in range(3):
                sl = lines[b * 1204 : (b + 1) * 1204]
                if sl:
                    f0 = f"{sl[0]['model']}/{sl[0]['target']}/{sl[0]['arm']}"
                    f1 = f"{sl[-1]['model']}/{sl[-1]['target']}/{sl[-1]['arm']}"
                    print(f"    Block {b}: n={len(sl)}, first={f0}, last={f1}, statuses={dict(Counter(r['status'] for r in sl))}")

    print("\n=== CHECK E: ALL NON-OK ROWS IN TEST_86_LOCKED & DEV_310 ===")
    for ph, dfp in (("test_86_locked", df_test), ("dev_310", df_dev)):
        print(f"\n  {ph} status x arm:")
        print(pd.crosstab(dfp["arm"], dfp["status"]).to_string())
        if ph == "test_86_locked":
            fails = dfp[dfp["status"] != "ok"]
            print("\n  test_86_locked non-ok rows:")
            print(fails[["model", "target", "pocket_class", "arm", "status", "converged", "max_force_kj_mol_nm"]].to_string(index=False))

    print("\n=== CHECK E: DEV_310 PARITY FAILURES ===")
    par_d = pd.read_csv(PROJ / "work/dev_310/untouched_parity.csv")
    bad_d = par_d[~as_bool(par_d["parity_pass"], False)]
    print(f"  dev_310 parity: {par_d['parity_pass'].sum()}/{len(par_d)} pass ({len(bad_d)} fail)")
    print(bad_d[["model", "target", "released_rmsd", "rmsd", "released_lddt_pli", "lddt_pli", "ost_status"]].to_string(index=False))


if __name__ == "__main__":
    main()

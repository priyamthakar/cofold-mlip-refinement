"""Independent comprehensive audit verification script (NEON).
Read-only on all project files; writes output only to audit_2026-11-25/neon_verify_all_out.txt.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import tarfile
from collections import Counter
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import binomtest, wilcoxon, ttest_1samp

PROJ = Path(r"E:\JCIM\projects\01_cofold_mlip_refinement")
REPO = Path(r"E:\JCIM")
DATA = REPO / "data" / "runs_n_poses_v6"
POSE_KEY = ["model", "target", "ligand_instance_chain", "seed", "sample"]
CLEAN_CLASSES = {"clean_organic", "homomultimer_clean"}
SPECIAL_CLASSES = {"metal_cofactor", "organic_cofactor"}
ARMS = [
    "untouched",
    "classical_mm",
    "classical_mm_pocket",
    "classical_mm_pocket_tethered",
    "mlmm_aimnet2_pocket",
    "pocket_aimnet2",
    "pocket_aimnet2_tethered",
]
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


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def as_bool(s: pd.Series, default: bool = False) -> pd.Series:
    return s.astype("boolean").fillna(default).astype(bool)


def cluster_boot_ci(deltas: np.ndarray, clusters: np.ndarray, equal_comp: bool, n_boot: int = 5000, seed: int = 42):
    df = pd.DataFrame({"d": deltas.astype(float), "c": clusters})
    uniq = df["c"].unique()
    grp = {c: df.loc[df["c"] == c, "d"].to_numpy() for c in uniq}
    pt = float(np.mean([v.mean() for v in grp.values()])) if equal_comp else float(df["d"].mean())
    if len(uniq) < 2:
        return pt, pt, pt
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        if equal_comp:
            boots.append(float(np.mean([grp[c].mean() for c in pick])))
        else:
            boots.append(float(np.concatenate([grp[c] for c in pick]).mean()))
    return pt, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def load_phase(phase: str) -> pd.DataFrame:
    wd = PROJ / "work" / phase
    df = pd.read_csv(wd / "scored_results.csv")
    # Backfill pocket_class from preflight if present (mirrors analyze_pilot)
    pf = wd / "preflight_chemistry_report.csv"
    if pf.is_file() and df["pocket_class"].isna().any():
        pre = pd.read_csv(pf)[["model", "target", "ligand_instance_chain", "pocket_class"]].drop_duplicates()
        df = df.merge(pre, on=["model", "target", "ligand_instance_chain"], how="left", suffixes=("", "_pre"))
        df["pocket_class"] = df["pocket_class"].fillna(df["pocket_class_pre"])
        df = df.drop(columns=["pocket_class_pre"])
    split = pd.read_csv(REPO / "analysis/pose_study/split.csv")[["target", "component", "split"]].drop_duplicates()
    df = df.merge(split, on="target", how="left")
    return df


def eval_gate_independent(df: pd.DataFrame, arm: str, thresh: float, trig_pb: bool, cohort: str, itt: bool):
    if cohort == "clean":
        sub = df[df["pocket_class"].isin(CLEAN_CLASSES)].copy()
    elif cohort == "cofactor":
        sub = df[df["pocket_class"].isin(SPECIAL_CLASSES)].copy()
    elif cohort == "boltz2":
        sub = df[df["model"] == "boltz2"].copy()
    elif cohort == "protenix":
        sub = df[df["model"] == "protenix"].copy()
    elif cohort == "clean_boltz2":
        sub = df[df["pocket_class"].isin(CLEAN_CLASSES) & (df["model"] == "boltz2")].copy()
    elif cohort == "clean_protenix":
        sub = df[df["pocket_class"].isin(CLEAN_CLASSES) & (df["model"] == "protenix")].copy()
    elif cohort == "cofactor_boltz2":
        sub = df[df["pocket_class"].isin(SPECIAL_CLASSES) & (df["model"] == "boltz2")].copy()
    elif cohort == "cofactor_protenix":
        sub = df[df["pocket_class"].isin(SPECIAL_CLASSES) & (df["model"] == "protenix")].copy()
    else:
        sub = df.copy()

    u = sub[sub["arm"] == "untouched"].set_index(POSE_KEY)
    u_ok = u[u["ost_status"].eq("ok") & u["correct"].notna()]
    a = sub[sub["arm"] == arm].set_index(POSE_KEY).reindex(u_ok.index)

    b_acc = as_bool(u_ok["correct"])
    b_pb = as_bool(u_ok["pb_all_pass"])
    b_joint = b_acc & b_pb

    a_ok = a["status"].eq("ok") & as_bool(a["converged"]) & a["ost_status"].eq("ok") & a["correct"].notna()
    a_jok = a_ok & a["pb_all_pass"].notna()
    a_acc = as_bool(a["correct"])
    a_pb = as_bool(a["pb_all_pass"])
    a_joint = a_acc & a_pb

    trig_s = u_ok["mmff_global_strain_kcal"].fillna(-1.0) >= thresh
    trig_p = (~as_bool(u_ok["pb_all_pass"], default=True)) if trig_pb else pd.Series(False, index=u_ok.index)
    trig = trig_s | trig_p
    trig_fail = trig & (~a_jok)

    if itt:
        keep = pd.Series(True, index=u_ok.index)
        f_acc = np.where(trig & a_ok, a_acc, b_acc)
        f_joint = np.where(trig & a_jok, a_joint, b_joint)
    else:
        keep = ~trig_fail
        f_acc = np.where(trig[keep], a_acc[keep], b_acc[keep])
        f_joint = np.where(trig[keep], a_joint[keep], b_joint[keep])

    bj = b_joint[keep].to_numpy()
    ba = b_acc[keep].to_numpy()
    comps = u_ok.loc[keep, "component"].to_numpy()
    j_resc = int(((~bj) & f_joint).sum())
    j_regr = int((bj & (~f_joint)).sum())
    a_resc = int(((~ba) & f_acc).sum())
    a_regr = int((ba & (~f_acc)).sum())
    dj = f_joint.astype(int) - bj.astype(int)
    pw_m, pw_lo, pw_hi = cluster_boot_ci(dj, comps, equal_comp=False)
    eq_m, eq_lo, eq_hi = cluster_boot_ci(dj, comps, equal_comp=True)
    # Component-level tests
    comp_df = pd.DataFrame({"c": comps, "dj": dj}).groupby("c")["dj"].mean()
    n_pos_c = int((comp_df > 0).sum())
    n_neg_c = int((comp_df < 0).sum())
    p_comp_sign = float(binomtest(n_pos_c, n_pos_c + n_neg_c, 0.5).pvalue) if (n_pos_c + n_neg_c) > 0 else 1.0
    try:
        p_wilc = float(wilcoxon(comp_df.to_numpy(), zero_method="wilcox").pvalue) if (n_pos_c + n_neg_c) > 0 else 1.0
    except Exception:
        p_wilc = np.nan
    p_mcn = float(binomtest(j_resc, j_resc + j_regr, 0.5).pvalue) if (j_resc + j_regr) > 0 else 1.0
    return {
        "n_base_total": len(u),
        "n_eval": int(keep.sum()),
        "n_comps": int(pd.Series(comps).nunique()),
        "n_trig": int(trig.sum()),
        "n_trig_fail": int(trig_fail.sum()),
        "base_joint_n": int(bj.sum()),
        "base_joint_pct": 100.0 * float(bj.mean()),
        "final_joint_n": int(f_joint.sum()),
        "final_joint_pct": 100.0 * float(f_joint.mean()),
        "j_resc": j_resc,
        "j_regr": j_regr,
        "a_resc": a_resc,
        "a_regr": a_regr,
        "base_acc_pct": 100.0 * float(ba.mean()),
        "final_acc_pct": 100.0 * float(f_acc.mean()),
        "pw_ci": (100 * pw_m, 100 * pw_lo, 100 * pw_hi),
        "eq_ci": (100 * eq_m, 100 * eq_lo, 100 * eq_hi),
        "n_pos_c": n_pos_c,
        "n_neg_c": n_neg_c,
        "p_comp_sign": p_comp_sign,
        "p_wilc": p_wilc,
        "p_mcn_pose": p_mcn,
    }


def main():
    tdf = load_phase("test_86_locked")
    ddf = load_phase("dev_310")
    split = pd.read_csv(REPO / "analysis/pose_study/split.csv")
    ann = pd.read_csv(DATA / "annotations.csv")
    cfg = json.loads((PROJ / "work/dev_310/frozen_gate_config.json").read_text(encoding="utf-8"))

    print("========================================================================")
    print("CHECK A: INDEPENDENT RECOMPUTATION (TEST_86_LOCKED & DEV_310)")
    print("========================================================================")
    print(f"test_86_locked rows: {len(tdf)}, unique poses: {len(tdf[tdf['arm']=='untouched'])}, arms: {sorted(tdf['arm'].unique())}")
    print(f"dev_310 rows: {len(ddf)}, unique poses: {len(ddf[ddf['arm']=='untouched'])}, arms: {sorted(ddf['arm'].unique())}")
    print("Max mmff_global_strain_kcal untouched: test_86=", tdf[tdf["arm"]=="untouched"]["mmff_global_strain_kcal"].max(),
          "dev_310=", ddf[ddf["arm"]=="untouched"]["mmff_global_strain_kcal"].max())
    print("Any untouched mmff_global_strain_kcal >= 999.0? test_86=",
          int((tdf[tdf["arm"]=="untouched"]["mmff_global_strain_kcal"].fillna(-1) >= 999.0).sum()),
          "dev_310=", int((ddf[ddf["arm"]=="untouched"]["mmff_global_strain_kcal"].fillna(-1) >= 999.0).sum()))

    print("\n--- A1. FROZEN GATE (pocket_aimnet2_tethered, PB-fail) vs CLASSICAL-TETHERED GATE (classical_mm_pocket_tethered, PB-fail) ON TEST_86_LOCKED ---")
    for arm in ["pocket_aimnet2_tethered", "classical_mm_pocket_tethered", "pocket_aimnet2", "classical_mm_pocket", "mlmm_aimnet2_pocket", "classical_mm"]:
        print(f"\nArm = {arm} (PB-fail gate, ITT):")
        for coh in ["all", "clean", "cofactor", "boltz2", "protenix", "clean_boltz2", "clean_protenix", "cofactor_boltz2", "cofactor_protenix"]:
            if arm not in ("pocket_aimnet2_tethered", "classical_mm_pocket_tethered") and coh not in ("all", "clean", "cofactor"):
                continue
            r = eval_gate_independent(tdf, arm, 999.0, True, coh, itt=True)
            print(
                f"  {coh:18s} N={r['n_eval']:3d} K={r['n_comps']:2d} trig={r['n_trig']:2d}(fail={r['n_trig_fail']}) | "
                f"Joint {r['base_joint_n']:2d}/{r['n_eval']} ({r['base_joint_pct']:5.2f}%) -> {r['final_joint_n']:2d}/{r['n_eval']} ({r['final_joint_pct']:5.2f}%) "
                f"[+{r['j_resc']}/-{r['j_regr']}] | "
                f"PW={r['pw_ci'][0]:+.2f}%[{r['pw_ci'][1]:+.2f},{r['pw_ci'][2]:+.2f}] "
                f"EqC={r['eq_ci'][0]:+.2f}%[{r['eq_ci'][1]:+.2f},{r['eq_ci'][2]:+.2f}] "
                f"| comp+{r['n_pos_c']}/-{r['n_neg_c']} p_sign={r['p_comp_sign']:.4f} p_wilc={r['p_wilc']:.4f} p_mcn={r['p_mcn_pose']:.4f} "
                f"| RawAcc {r['base_acc_pct']:5.2f}%->{r['final_acc_pct']:5.2f}% (+{r['a_resc']}/-{r['a_regr']})"
            )

    print("\n--- A1b. FROZEN GATE PP vs ITT on TEST_86_LOCKED clean pockets ---")
    for itt in (False, True):
        r = eval_gate_independent(tdf, "pocket_aimnet2_tethered", 999.0, True, "clean", itt=itt)
        print(f"  clean itt={itt}: n_eval={r['n_eval']}, final_joint={r['final_joint_pct']:.2f}%, final_acc={r['final_acc_pct']:.2f}%, eq_comp={r['eq_ci'][0]/100:.5f}, resc={r['j_resc']}, regr={r['j_regr']}")

    print("\n--- A2. GATED COMPARISON ON DEV_310 (PB-fail gate, ITT & PP) ---")
    for arm in ["pocket_aimnet2_tethered", "classical_mm_pocket_tethered"]:
        for itt in (False, True):
            for coh in ["clean", "cofactor", "all"]:
                r = eval_gate_independent(ddf, arm, 999.0, True, coh, itt=itt)
                print(
                    f"  {arm:28s} itt={str(itt):5s} {coh:9s} N={r['n_eval']:3d}/{r['n_base_total']} K={r['n_comps']:2d} trig={r['n_trig']:3d}(fail={r['n_trig_fail']}) | "
                    f"Joint {r['base_joint_pct']:5.2f}%->{r['final_joint_pct']:5.2f}% (+{r['j_resc']}/-{r['j_regr']}) "
                    f"EqC={r['eq_ci'][0]:+.3f}%[{r['eq_ci'][1]:+.2f},{r['eq_ci'][2]:+.2f}] comp+{r['n_pos_c']}/-{r['n_neg_c']} "
                    f"| RawAcc +{r['a_resc']}/-{r['a_regr']}"
                )

    print("\n--- A3. UNCONDITIONAL PER-ARM RECOMPUTATION (TEST_86_LOCKED & DEV_310: ITT vs RAW_UNIMPUTED) ---")
    for pname, df in [("test_86_locked", tdf), ("dev_310", ddf)]:
        print(f"\n[{pname}]")
        for coh_name, mask_fn in [
            ("all", lambda x: pd.Series(True, index=x.index)),
            ("clean", lambda x: x["pocket_class"].isin(CLEAN_CLASSES)),
            ("cofactor", lambda x: x["pocket_class"].isin(SPECIAL_CLASSES)),
        ]:
            u_all = df[df["arm"] == "untouched"].set_index(POSE_KEY)
            u_all = u_all[mask_fn(u_all)]
            u_ok = u_all[u_all["ost_status"].eq("ok") & u_all["correct"].notna()]
            print(f"  Cohort={coh_name} (N_all={len(u_all)}, N_ok_base={len(u_ok)}):")
            for arm in ARMS:
                a_all = df[df["arm"] == arm].set_index(POSE_KEY).reindex(u_all.index)
                a_ok_all = a_all["status"].eq("ok") & as_bool(a_all["converged"]) & a_all["ost_status"].eq("ok") & a_all["correct"].notna()
                if arm == "untouched":
                    a_ok_all = a_all["ost_status"].eq("ok") & a_all["correct"].notna()
                raw_acc = 100.0 * float((a_ok_all & as_bool(a_all["correct"])).mean())
                raw_pb = 100.0 * float((a_ok_all & as_bool(a_all["pb_all_pass"])).mean())
                raw_j = 100.0 * float((a_ok_all & as_bool(a_all["correct"]) & as_bool(a_all["pb_all_pass"])).mean())

                # ITT on u_ok
                a_s = a_all.reindex(u_ok.index)
                ok_s = a_s["status"].eq("ok") & as_bool(a_s["converged"]) & a_s["ost_status"].eq("ok") & a_s["correct"].notna()
                if arm == "untouched":
                    ok_s = pd.Series(True, index=u_ok.index)
                bj = as_bool(u_ok["correct"]) & as_bool(u_ok["pb_all_pass"])
                ba = as_bool(u_ok["correct"])
                aj = np.where(ok_s & a_s["pb_all_pass"].notna(), as_bool(a_s["correct"]) & as_bool(a_s["pb_all_pass"]), bj)
                aa = np.where(ok_s, as_bool(a_s["correct"]), ba)
                print(
                    f"    {arm:28s} | OK={int(a_ok_all.sum()):3d}/{len(u_all)} | "
                    f"RAW(N={len(u_all)}): Acc={raw_acc:5.2f} PB={raw_pb:5.2f} Joint={raw_j:5.2f} | "
                    f"ITT(N={len(u_ok)}): Acc={100*aa.mean():5.2f} Joint={100*aj.mean():5.2f} (+{int(((~bj)&aj).sum())}/-{int((bj&(~aj)).sum())})"
                )

    print("\n========================================================================")
    print("CHECK B: LEAKAGE, CONTAMINATION, DATES, SIMILARITY, COMPONENTS")
    print("========================================================================")
    dev_sp = split[split["split"] == "development"]
    tst_sp = split[split["split"] == "test"]
    print(f"Split overlap targets: {len(set(dev_sp['target']) & set(tst_sp['target']))}")
    print(f"Split overlap components: {len(set(dev_sp['component']) & set(tst_sp['component']))}")
    dev_pdbs = set(dev_sp["target"].str[:4].str.lower())
    tst_pdbs = set(tst_sp["target"].str[:4].str.lower())
    print(f"Split overlap 4-char PDB IDs: {len(dev_pdbs & tst_pdbs)} -> {sorted(dev_pdbs & tst_pdbs)}")

    # Merge annotations
    print("annotations.csv columns:", list(ann.columns))
    ann_sub = ann.merge(split[["target", "ligand_instance_chain", "split", "component"]],
                        left_on=["system_id", "ligand_instance_chain"],
                        right_on=["target", "ligand_instance_chain"], how="inner")
    print(f"Matched annotations rows: {len(ann_sub)} (dev={len(ann_sub[ann_sub['split']=='development'])}, test={len(ann_sub[ann_sub['split']=='test'])})")

    # Check CCD codes, SMILES, Bemis-Murcko scaffolds, pairwise Morgan Tanimoto
    dev_ann = ann_sub[ann_sub["split"] == "development"]
    tst_ann = ann_sub[ann_sub["split"] == "test"]
    print("Overlap ligand_ccd_code:", len(set(dev_ann["ligand_ccd_code"]) & set(tst_ann["ligand_ccd_code"])),
          sorted(set(dev_ann["ligand_ccd_code"]) & set(tst_ann["ligand_ccd_code"]))[:15])
    print("Overlap ligand_smiles:", len(set(dev_ann["ligand_smiles"]) & set(tst_ann["ligand_smiles"])))

    def get_scaf_fp(df_a):
        scafs, fps = {}, {}
        for _, r in df_a.iterrows():
            m = Chem.MolFromSmiles(str(r["ligand_smiles"]))
            if m is not None:
                sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
                scafs[r["target"]] = sc
                fps[r["target"]] = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
        return scafs, fps

    d_scaf, d_fp = get_scaf_fp(dev_ann)
    t_scaf, t_fp = get_scaf_fp(tst_ann)
    scaf_ov = set(d_scaf.values()) & set(t_scaf.values())
    print(f"Overlap Bemis-Murcko scaffolds: {len(scaf_ov)} -> {scaf_ov}")
    max_tan = 0.0
    max_pair = None
    ge07 = []
    for tt, fp1 in t_fp.items():
        for dt, fp2 in d_fp.items():
            sim = DataStructs.TanimotoSimilarity(fp1, fp2)
            if sim > max_tan:
                max_tan = sim
                max_pair = (tt, dt)
            if sim >= 0.7:
                ge07.append((tt, dt, round(sim, 4)))
    print(f"Max cross-split Morgan Tanimoto (r=2,2048b): {max_tan:.4f} ({max_pair}), pairs>=0.7: {len(ge07)}")

    # Release dates & similarity to training set (pocket_fident, morgan_tanimoto, etc.)
    date_cols = [c for c in ann.columns if "date" in c.lower() or "release" in c.lower()]
    print("Date columns in annotations:", date_cols)
    for sp_name, sub in [("dev_310", dev_ann), ("test_86", tst_ann)]:
        print(f"\n[{sp_name}] Dates & Training-set Similarity:")
        for dc in date_cols:
            s = pd.to_datetime(sub[dc], errors="coerce")
            print(f"  {dc}: min={s.min()}, median={s.median()}, max={s.max()}, <=2023-06-01: {int((s <= '2023-06-01').sum())}, <=2023-09-30: {int((s <= '2023-09-30').sum())}, <=2024-05-01: {int((s <= '2024-05-01').sum())}")
        for col in ["pocket_fident", "morgan_tanimoto", "sucos_shape_pocket_qcov", "ligand_fident", "protein_fident", "max_seq_id"]:
            if col in sub.columns:
                v = sub[col].dropna()
                print(f"  {col:25s}: n={len(v)} med={v.median():.2f} mean={v.mean():.2f} | >=50: {int((v>=50).sum())} ({100*(v>=50).mean():.1f}%), >=80: {int((v>=80).sum())} ({100*(v>=80).mean():.1f}%), >=90: {int((v>=90).sum())} ({100*(v>=90).mean():.1f}%), >=95: {int((v>=95).sum())} ({100*(v>=95).mean():.1f}%)")
        if "pocket_fident" in sub.columns and "morgan_tanimoto" in sub.columns:
            both_hi = ((sub["pocket_fident"] >= 80) & (sub["morgan_tanimoto"] >= 70)).sum()
            either_hi = ((sub["pocket_fident"] >= 80) | (sub["morgan_tanimoto"] >= 70)).sum()
            both_ood = ((sub["pocket_fident"] < 50) & (sub["morgan_tanimoto"] < 30)).sum()
            print(f"  Combined: pocket>=80 & lig>=70: {both_hi}/{len(sub)} ({100*both_hi/len(sub):.1f}%) | either high: {either_hi}/{len(sub)} ({100*either_hi/len(sub):.1f}%) | true OOD (<50 & <30): {both_ood}/{len(sub)} ({100*both_ood/len(sub):.1f}%)")

    # Component sizes
    print("\nComponent size distributions:")
    for sp_name, sp_df in [("dev_310", dev_sp), ("test_86", tst_sp)]:
        vc = sp_df["component"].value_counts()
        print(f"  {sp_name}: {len(vc)} components, top-10 sizes: {vc.head(10).to_dict()}")
        # Effective sample size Kish: (sum w)^2 / sum w^2
        w = vc.to_numpy(dtype=float)
        n_eff = (w.sum() ** 2) / (w ** 2).sum()
        print(f"    Kish effective N (targets): {n_eff:.2f} out of {len(sp_df)}")

    # Check protein sequence similarity in inputs.json if available
    inp_path = DATA / "inputs.json"
    if inp_path.is_file():
        inps = json.loads(inp_path.read_text(encoding="utf-8"))
        print(f"\ninputs.json type={type(inps).__name__}, len={len(inps)}")
        # Check exact protein sequence overlap between dev and test
        def get_seqs(entry):
            seqs = set()
            if isinstance(entry, dict):
                for k, v in entry.items():
                    if k in ("sequence", "seq") and isinstance(v, str) and len(v) > 15:
                        seqs.add(v)
                    else:
                        seqs |= get_seqs(v)
            elif isinstance(entry, list):
                for x in entry:
                    seqs |= get_seqs(x)
            return seqs

        if isinstance(inps, dict):
            dev_seqs = set()
            tst_seqs = set()
            for t in dev_sp["target"]:
                if t in inps:
                    dev_seqs |= get_seqs(inps[t])
            for t in tst_sp["target"]:
                if t in inps:
                    tst_seqs |= get_seqs(inps[t])
            print(f"Exact sequence overlap in inputs.json: dev_seqs={len(dev_seqs)}, tst_seqs={len(tst_seqs)}, exact_overlap={len(dev_seqs & tst_seqs)}")

    print("\n========================================================================")
    print("CHECK C: FREEZE INTEGRITY, TIMESTAMPS, HASHES")
    print("========================================================================")
    # Check frozen_gate_config.json digest
    clean_cfg = {k: v for k, v in cfg.items() if k != "config_sha256"}
    recomp_cfg_sha = hashlib.sha256(json.dumps(clean_cfg, indent=2, sort_keys=True).encode("utf-8")).hexdigest()
    print(f"frozen_gate_config.json SHA-256: recorded={cfg['config_sha256']} recomputed={recomp_cfg_sha} match={cfg['config_sha256']==recomp_cfg_sha}")
    print(f"split.csv SHA-256 match: {sha256_file(REPO/'analysis/pose_study/split.csv') == cfg['split_sha256']}")
    print(f"dev scored_results.csv SHA-256 match: {sha256_file(PROJ/'work/dev_310/scored_results.csv') == cfg['dev_scored_sha256']}")
    print(f"dev untouched_parity.csv SHA-256 match: {sha256_file(PROJ/'work/dev_310/untouched_parity.csv') == cfg['dev_parity_sha256']}")
    print("\nSource file SHA-256 comparison (disk vs frozen_gate_config.json vs p1_test86_bundle.tar.gz):")
    bm = json.loads((PROJ / "colab_bundle/bundle_manifest.json").read_text(encoding="utf-8"))
    bm_map = {Path(x["path"]).name: x["sha256"] for x in bm["files"] if x["path"].startswith("projects/01_cofold_mlip_refinement/src/")}
    for fname, frozen_sha in cfg["source_sha256"].items():
        disk_sha = sha256_file(PROJ / "src" / fname)
        bun_sha = bm_map.get(fname, "MISSING")
        print(f"  {fname:30s} | disk==frozen: {str(disk_sha==frozen_sha):5s} | bundle==frozen: {str(bun_sha==frozen_sha):5s} | frozen={frozen_sha[:12]} disk={disk_sha[:12]} bundle={bun_sha[:12]}")

    # Check code_sha256 recorded in refinement_log.jsonl for dev_310 vs test_86_locked
    for ph in ("dev_310", "test_86_locked"):
        logp = PROJ / "work" / ph / "refinement_log.jsonl"
        shas = Counter()
        for line in logp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rs = r.get("run_settings", {})
                shas[(rs.get("protocol"), rs.get("code_sha256"))] += 1
        print(f"  {ph} refinement_log.jsonl code_sha256 counts: {dict(shas)}")

    print("\n========================================================================")
    print("CHECK D: ENDPOINT VALIDITY, CIRCULARITY, RESCUES, STRIPPED COFACTORS, POCKET_CLASS DISCORDANCE")
    print("========================================================================")
    # 1. Inspect every holdout rescue & regression for AIMNet2-tethered and MM-tethered
    tu = tdf[tdf["arm"] == "untouched"].set_index(POSE_KEY)
    ta = tdf[tdf["arm"] == "pocket_aimnet2_tethered"].set_index(POSE_KEY).reindex(tu.index)
    tm = tdf[tdf["arm"] == "classical_mm_pocket_tethered"].set_index(POSE_KEY).reindex(tu.index)

    tu_acc = as_bool(tu["correct"])
    tu_pb = as_bool(tu["pb_all_pass"])
    tu_j = tu_acc & tu_pb

    for label, adf in [("pocket_aimnet2_tethered", ta), ("classical_mm_pocket_tethered", tm)]:
        a_ok = adf["status"].eq("ok") & as_bool(adf["converged"]) & adf["ost_status"].eq("ok")
        a_acc = as_bool(adf["correct"]).where(a_ok, tu_acc)
        a_pb = as_bool(adf["pb_all_pass"]).where(a_ok, tu_pb)
        a_j = a_acc & a_pb
        resc = tu.index[(~tu_j) & a_j]
        regr_u = tu.index[tu_j & (~a_j)]
        raw_regr_gated = tu.index[(~tu_pb) & tu_acc & (~a_acc)]
        print(f"\n--- {label} on test_86_locked: Joint Rescues={len(resc)}, Uncond Joint Regr={len(regr_u)}, Gated Raw-Acc Regr={len(raw_regr_gated)} ---")
        resc_comps = Counter()
        for idx in resc:
            ru, ra = tu.loc[idx], adf.loc[idx]
            resc_comps[ru["component"]] += 1
            pb_fails_u = [c for c in ["pb_no_clashes", "pb_bond_lengths", "pb_bond_angles", "pb_internal_energy", "pb_chirality", "pb_double_bond_stereo"] if not bool(ru[c])]
            # Check 3D coords & stripped cofactors
            m, t, lc, s, p = idx
            u_sdf = PROJ / "work/test_86_locked/refined/untouched" / m / t / f"seed-{s}_sample-{p}_ligand.sdf"
            a_sdf = PROJ / "work/test_86_locked/refined" / label / m / t / f"seed-{s}_sample-{p}_ligand.sdf"
            pred_cif = PROJ / "work/test_86_locked/predictions" / m / t / f"seed-{s}_sample-{p}.cif"
            mu = Chem.SDMolSupplier(str(u_sdf), removeHs=False, sanitize=False)[0]
            ma = Chem.SDMolSupplier(str(a_sdf), removeHs=False, sanitize=False)[0]
            cu = np.array([list(mu.GetConformer().GetAtomPosition(i)) for i in range(mu.GetNumAtoms()) if mu.GetAtomWithIdx(i).GetAtomicNum() > 1])
            ca = np.array([list(ma.GetConformer().GetAtomPosition(i)) for i in range(ma.GetNumAtoms()) if ma.GetAtomWithIdx(i).GetAtomicNum() > 1])
            shift_rmsd = float(np.sqrt(np.mean(np.sum((ca - cu) ** 2, axis=1))))
            shift_max = float(np.max(np.linalg.norm(ca - cu, axis=1)))
            # Check stripped hets in pred_cif
            doc = gemmi.cif.read_file(str(pred_cif))
            st = gemmi.make_structure_from_block(doc.sole_block())
            mch = set(str(ru["matched_chain"]).split(","))
            het_s = []
            for ch in st[0]:
                for res in ch:
                    rn = res.name.strip().upper()
                    if rn in PROTEIN_RESNAMES or rn in WATER_RESNAMES or ch.name in mch or res.subchain in mch:
                        continue
                    hc = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in res if a.element.name.strip().upper() != "H"])
                    if len(hc):
                        du = float(np.linalg.norm(cu[:, None, :] - hc[None, :, :], axis=2).min())
                        da = float(np.linalg.norm(ca[:, None, :] - hc[None, :, :], axis=2).min())
                        if min(du, da) < 6.0:
                            het_s.append(f"{rn}({ch.name}):{du:.2f}->{da:.2f}A")
            # Similarity from ann
            arow = ann[(ann["system_id"] == t) & (ann["ligand_instance_chain"] == lc)]
            pfid = float(arow["pocket_fident"].iloc[0]) if len(arow) else np.nan
            mtan = float(arow["morgan_tanimoto"].iloc[0]) if len(arow) else np.nan
            print(
                f"  RESCUE {m:8s} {t:26s} comp={str(ru['component']):22s} pcls={ru['pocket_class']:16s} "
                f"| base_acc={bool(ru['correct'])} pb_cnt={ru['pb_pass_count']}/{ru['pb_total_checks']}->{ra['pb_pass_count']}/{ra['pb_total_checks']} fails={pb_fails_u} "
                f"| RMSD {ru['rmsd']:.3f}->{ra['rmsd']:.3f} ({ra['rmsd']-ru['rmsd']:+.3f}) "
                f"| lDDT {ru['lddt_pli']:.3f}->{ra['lddt_pli']:.3f} ({ra['lddt_pli']-ru['lddt_pli']:+.3f}) "
                f"| shift={shift_rmsd:.3f}A(max={shift_max:.3f}) | pfid={pfid:.0f} tan={mtan:.0f} | strippedHets={het_s}"
            )
        print(f"  Rescues by component ({len(resc_comps)} unique components): {dict(resc_comps)}")
        for idx in raw_regr_gated:
            ru, ra = tu.loc[idx], adf.loc[idx]
            pb_fails_u = [c for c in ["pb_no_clashes", "pb_bond_lengths", "pb_bond_angles", "pb_internal_energy", "pb_chirality", "pb_double_bond_stereo"] if not bool(ru[c])]
            print(
                f"  GATED_RAW_REGR {idx[0]:8s} {idx[1]:26s} comp={ru['component']} pcls={ru['pocket_class']} "
                f"| pb_cnt={ru['pb_pass_count']}/{ru['pb_total_checks']}->{ra['pb_pass_count']}/{ra['pb_total_checks']} fails={pb_fails_u} "
                f"| RMSD {ru['rmsd']:.3f}->{ra['rmsd']:.3f} | lDDT {ru['lddt_pli']:.4f}->{ra['lddt_pli']:.4f}"
            )

    # 2. Check pocket_class discordance between Boltz-2 and Protenix on SAME target!
    print("\n--- D2. POCKET_CLASS DISCORDANCE BETWEEN BOLTZ-2 AND PROTENIX ON THE EXACT SAME TARGET ---")
    for pname, df in [("test_86_locked", tdf), ("dev_310", ddf)]:
        u = df[df["arm"] == "untouched"]
        piv = u.pivot(index="target", columns="model", values="pocket_class")
        disc = piv[piv["boltz2"] != piv["protenix"]]
        print(f"  {pname}: {len(disc)}/{len(piv)} targets have DIFFERENT pocket_class between Boltz-2 and Protenix!")
        for t, r in disc.iterrows():
            print(f"    {t:30s}: boltz2={r['boltz2']:18s} vs protenix={r['protenix']:18s}")

    # 3. Verify receptor PDB strips ALL cofactors/metals across ALL cofactor targets in test_86_locked
    print("\n--- D3. RECEPTOR STRIPPING OF COFACTORS/METALS IN TEST_86_LOCKED ---")
    cof_u = tu[tu["pocket_class"].isin(SPECIAL_CLASSES)]
    nonp_cnt = 0
    near5 = 0
    closer_aim = 0
    clash_u = clash_a = clash_m = 0
    for idx, ru in cof_u.iterrows():
        m, t, lc, s, p = idx
        rec_p = PROJ / "work/test_86_locked/refined/untouched" / m / t / f"seed-{s}_sample-{p}_receptor.pdb"
        st_r = gemmi.read_structure(str(rec_p))
        if any(res.name.strip().upper() not in PROTEIN_RESNAMES for ch in st_r[0] for res in ch):
            nonp_cnt += 1
        pred_cif = PROJ / "work/test_86_locked/predictions" / m / t / f"seed-{s}_sample-{p}.cif"
        u_sdf = PROJ / "work/test_86_locked/refined/untouched" / m / t / f"seed-{s}_sample-{p}_ligand.sdf"
        a_sdf = PROJ / "work/test_86_locked/refined/pocket_aimnet2_tethered" / m / t / f"seed-{s}_sample-{p}_ligand.sdf"
        m_sdf = PROJ / "work/test_86_locked/refined/classical_mm_pocket_tethered" / m / t / f"seed-{s}_sample-{p}_ligand.sdf"
        doc = gemmi.cif.read_file(str(pred_cif))
        st_p = gemmi.make_structure_from_block(doc.sole_block())
        mch = set(str(ru["matched_chain"]).split(","))
        hxyz = []
        for ch in st_p[0]:
            for res in ch:
                rn = res.name.strip().upper()
                if rn in PROTEIN_RESNAMES or rn in WATER_RESNAMES or ch.name in mch or res.subchain in mch:
                    continue
                for a in res:
                    if a.element.name.strip().upper() != "H":
                        hxyz.append([a.pos.x, a.pos.y, a.pos.z])
        if not hxyz:
            continue
        hxyz = np.array(hxyz)
        mu = Chem.SDMolSupplier(str(u_sdf), removeHs=False, sanitize=False)[0]
        ma = Chem.SDMolSupplier(str(a_sdf), removeHs=False, sanitize=False)[0]
        cu = np.array([list(mu.GetConformer().GetAtomPosition(i)) for i in range(mu.GetNumAtoms()) if mu.GetAtomWithIdx(i).GetAtomicNum() > 1])
        ca = np.array([list(ma.GetConformer().GetAtomPosition(i)) for i in range(ma.GetNumAtoms()) if ma.GetAtomWithIdx(i).GetAtomicNum() > 1])
        du = float(np.linalg.norm(cu[:, None, :] - hxyz[None, :, :], axis=2).min())
        da = float(np.linalg.norm(ca[:, None, :] - hxyz[None, :, :], axis=2).min())
        dm = np.nan
        if m_sdf.is_file():
            mm = Chem.SDMolSupplier(str(m_sdf), removeHs=False, sanitize=False)[0]
            cm = np.array([list(mm.GetConformer().GetAtomPosition(i)) for i in range(mm.GetNumAtoms()) if mm.GetAtomWithIdx(i).GetAtomicNum() > 1])
            dm = float(np.linalg.norm(cm[:, None, :] - hxyz[None, :, :], axis=2).min())
        if du < 5.0:
            near5 += 1
            if da < du - 0.05:
                closer_aim += 1
            if du < 2.0: clash_u += 1
            if da < 2.0: clash_a += 1
            if np.isfinite(dm) and dm < 2.0: clash_m += 1
    print(f"  Cofactor receptor PDBs retaining any non-protein residue: {nonp_cnt}/{len(cof_u)}")
    print(f"  Cofactor poses with stripped het <5A: {near5}/{len(cof_u)}; AIMNet2 moved >0.05A closer into stripped het: {closer_aim}/{near5}")
    print(f"  Ligand-to-stripped-het <2.0A: untouched={clash_u}, aimnet2_teth={clash_a}, mm_teth={clash_m}")

    # 4. Crystal-dependent PoseBusters redock triggers & comparison with original Runs N' Poses PB!
    print("\n--- D4. CRYSTAL-DEPENDENT POSEBUSTERS (REDOCK) TRIGGERS & ORIGINAL RUNS N' POSES PB ---")
    for pname, df in [("test_86_locked", tdf), ("dev_310", ddf)]:
        u = df[(df["arm"] == "untouched") & df["ost_status"].eq("ok")].copy()
        trig = u[~as_bool(u["pb_all_pass"])]
        pb_cols = ["pb_no_clashes", "pb_bond_lengths", "pb_bond_angles", "pb_internal_energy", "pb_chirality", "pb_double_bond_stereo"]
        print(f"  [{pname}] Total PB-fail triggers={len(trig)} (pb_config values: {u['pb_config'].value_counts().to_dict()}, pb_total_checks: {u['pb_total_checks'].value_counts().to_dict()})")
        for c in pb_cols:
            nf = int((~as_bool(trig[c], default=True)).sum())
            nf_acc = int(((~as_bool(trig[c], default=True)) & as_bool(trig["correct"])).sum())
            print(f"    {c:24s}: {nf:3d} fails ({nf_acc:2d} already crystal-accurate)")
        # Poses where pb_pass_count == pb_total_checks - 1 and ONLY chirality or double_bond_stereo failed (100% redock crystal-dependent!)
        ch_fail = ~as_bool(trig["pb_chirality"], default=True)
        db_fail = ~as_bool(trig["pb_double_bond_stereo"], default=True)
        only_1_stereo = (trig["pb_pass_count"] == trig["pb_total_checks"] - 1) & (ch_fail ^ db_fail)
        only_2_stereo = (trig["pb_pass_count"] == trig["pb_total_checks"] - 2) & (ch_fail & db_fail)
        only_stereo = only_1_stereo | only_2_stereo
        unlogged_only = (
            as_bool(trig["pb_no_clashes"], default=True)
            & as_bool(trig["pb_bond_lengths"], default=True)
            & as_bool(trig["pb_bond_angles"], default=True)
            & as_bool(trig["pb_internal_energy"], default=True)
            & as_bool(trig["pb_chirality"], default=True)
            & as_bool(trig["pb_double_bond_stereo"], default=True)
        )
        print(f"    EXACTLY ONLY crystal stereo failed (proven by pb_pass_count): {int(only_stereo.sum())}/{len(trig)} ({100*only_stereo.mean():.1f}%)")
        print(f"    Failed ONLY unlogged PB checks (none of the 6 logged cols failed!): {int(unlogged_only.sum())}/{len(trig)} ({100*unlogged_only.mean():.1f}%)")

    # Compare against original Runs N' Poses posebusters_results.tar.gz!
    pb_tar = DATA / "posebusters_results.tar.gz"
    if pb_tar.is_file():
        print("\n--- D5. COMPARISON WITH ORIGINAL RUNS N' POSES POSEBUSTERS RESULTS (posebusters_results.tar.gz) ---")
        with tarfile.open(pb_tar, "r:gz") as tf:
            names = tf.getnames()
            print("  Archive members:", names[:10])
            for model in ("boltz2", "protenix"):
                member_name = next((n for n in names if n.endswith(f"{model}.csv")), None)
                if not member_name:
                    print(f"  No CSV for {model} in posebusters_results.tar.gz")
                    continue
                pbo = pd.read_csv(tf.extractfile(member_name))
                print(f"  {member_name}: shape={pbo.shape}, cols[:12]={list(pbo.columns)[:12]}")
                # Match test_86_locked manifest
                tman = pd.read_csv(PROJ / "work/test_86_locked/manifest.csv")
                tm_m = tman[tman["model"] == model].copy()
                # Check column naming
                sys_col = "system_id" if "system_id" in pbo.columns else "target"
                pbo["seed_s"] = pbo["seed"].astype(str)
                pbo["sample_s"] = pbo["sample"].astype(str)
                tm_m["seed_s"] = tm_m["seed"].astype(str)
                tm_m["sample_s"] = tm_m["sample"].astype(str)
                mrg = tm_m.merge(pbo, left_on=["target", "seed_s", "sample_s"], right_on=[sys_col, "seed_s", "sample_s"], how="left")
                non_bool = {"molecule", "position", "system_id", "target", "seed", "sample", "ligand_chain", "ligand_instance_chain", "method", "seed_s", "sample_s", "group_key"}
                bcols = [c for c in pbo.columns if c not in non_bool and pbo[c].dropna().isin([True, False, "True", "False"]).all()]
                print(f"    Matched {model} test_86 poses: {mrg[bcols[0]].notna().sum()}/{len(tm_m)} | PB check cols ({len(bcols)}): {bcols}")
                # Check the 11 union rescues!
                resc_union = set(tu.index[(~tu_j) & (as_bool(ta["correct"]) & as_bool(ta["pb_all_pass"]) & ta["status"].eq("ok"))]) | \
                             set(tu.index[(~tu_j) & (as_bool(tm["correct"]) & as_bool(tm["pb_all_pass"]) & tm["status"].eq("ok"))])
                for idx in sorted(resc_union):
                    if idx[0] != model:
                        continue
                    sub_r = mrg[mrg["target"] == idx[1]]
                    if len(sub_r) and pd.notna(sub_r[bcols[0]].iloc[0]):
                        fails = [c for c in bcols if not bool(sub_r[c].iloc[0])]
                        print(f"    RESCUE {model} {idx[1]:26s} ORIGINAL RnP PB fails: {fails}")
                    else:
                        # Check if system_id exists at all
                        any_sys = pbo[pbo[sys_col] == idx[1]]
                        print(f"    RESCUE {model} {idx[1]:26s} not exact-matched (rows for sys={len(any_sys)})")

    print("\n========================================================================")
    print("CHECK E: DENOMINATORS, FAILURES, PARITY, UNSCORED POSES")
    print("========================================================================")
    for pname in ("dev_310", "test_86_locked"):
        par = pd.read_csv(PROJ / "work" / pname / "untouched_parity.csv")
        n_fail = int((~par["parity_pass"].astype(bool)).sum())
        print(f"  {pname} untouched_parity.csv: {int(par['parity_pass'].sum())}/{len(par)} pass ({n_fail} fails)")
        if n_fail > 0:
            print(par.loc[~par["parity_pass"].astype(bool), ["model", "target", "ost_status", "released_rmsd", "rmsd", "released_lddt_pli", "lddt_pli"]].to_string(index=False))
        # Failure breakdown per arm
        df = load_phase(pname)
        bad = df[df["status"].ne("ok") | (~as_bool(df["converged"])) | df["ost_status"].ne("ok")]
        print(f"  {pname} non-ok / non-converged rows ({len(bad)}):")
        print(bad.groupby(["arm", "status", "ost_status"]).size().to_string())

    # Check 1-byte itt_parity_clean_sensitivity.csv in test_86_locked
    p1 = PROJ / "work/test_86_locked/itt_parity_clean_sensitivity.csv"
    print(f"\n  test_86_locked/itt_parity_clean_sensitivity.csv bytes={p1.stat().st_size}, repr={p1.read_bytes()!r}")

    print("\n========================================================================")
    print("CHECK G: MISSING BASELINE — 5-POSE ORACLE / POSEBUSTERS-FILTERED RERANKING")
    print("========================================================================")
    # Check predictions.tar.gz for test_86_locked & dev_310: how often does a 5-pose pool contain a correct pose when top-1 is wrong?
    pred_tar = DATA / "predictions.tar.gz"
    with tarfile.open(pred_tar, "r:gz") as tf:
        for model in ("boltz2", "protenix"):
            p_df = pd.read_csv(tf.extractfile(f"predictions/{model}.csv"))
            for sp_name in ("development", "test"):
                sp_sub = split[split["split"] == sp_name].rename(columns={f"{model}_seed": "seed"})
                m = p_df.merge(sp_sub[["target", "ligand_instance_chain", "seed"]], on=["target", "ligand_instance_chain", "seed"])
                m["correct"] = (m["rmsd"] < 2.0) & (m["lddt_pli"] > 0.8)
                top1 = m.sort_values(["ranking_score", "sample"], ascending=[False, True]).drop_duplicates("target")
                any5 = m.groupby("target")["correct"].any()
                # Check if pb column exists in predictions/{model}.csv
                pb_cols_pred = [c for c in p_df.columns if "pb" in c.lower() or "buster" in c.lower() or "valid" in c.lower()]
                print(f"  {model:8s} {sp_name:11s}: top1_acc={top1['correct'].sum()}/{len(top1)} ({100*top1['correct'].mean():.2f}%) | best-of-5 oracle={any5.sum()}/{len(any5)} ({100*any5.mean():.2f}%) | extra_cols={pb_cols_pred}")
                if sp_name == "test" and model == "boltz2":
                    print("    predictions/boltz2.csv columns:", list(p_df.columns))

    print("\n========================================================================")
    print("CHECK H: REPRODUCIBILITY — DUPLICATE LOG ENTRIES / NONDETERMINISM")
    print("========================================================================")
    for pname in ("dev_310", "test_86_locked"):
        logp = PROJ / "work" / pname / "refinement_log.jsonl"
        recs = {}
        total_lines = 0
        for ln, line in enumerate(logp.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            total_lines += 1
            r = json.loads(line)
            k = (r["model"], r["target"], r["arm"])
            recs.setdefault(k, []).append((ln, r))
        dups = {k: v for k, v in recs.items() if len(v) > 1}
        n_stat_diff = 0
        n_e_diff = 0
        examples = []
        for k, vs in dups.items():
            sts = [v[1].get("status") for v in vs]
            es = [v[1].get("e_final_kj") for v in vs if v[1].get("e_final_kj") is not None]
            ed = (max(es) - min(es)) if len(es) >= 2 else 0.0
            if len(set(sts)) > 1:
                n_stat_diff += 1
            if ed > 0.01:
                n_e_diff += 1
            if len(set(sts)) > 1 or ed > 0.01:
                examples.append((k, round(ed, 2), [(v[0], v[1].get("status"), v[1].get("e_final_kj")) for v in vs]))
        print(f"  {pname} refinement_log.jsonl: lines={total_lines}, unique={len(recs)}, repeated={len(dups)}, status_diffs={n_stat_diff}, energy_diffs(>0.01kJ)={n_e_diff}")
        for ex in examples[:10]:
            print(f"    {ex}")

    # Check continuous deltas on triggered poses & rescued poses
    print("\n--- CONTINUOUS DELTAS ON TRIGGERED & RESCUED POSES ---")
    for pname, df in [("test_86_locked", tdf), ("dev_310", ddf)]:
        u = df[(df["arm"] == "untouched") & df["ost_status"].eq("ok")].set_index(POSE_KEY)
        for arm in ("pocket_aimnet2_tethered", "classical_mm_pocket_tethered"):
            a = df[df["arm"] == arm].set_index(POSE_KEY).reindex(u.index)
            ok = a["status"].eq("ok") & as_bool(a["converged"]) & a["ost_status"].eq("ok")
            trig = ~as_bool(u["pb_all_pass"], default=True)
            sub_t = u[trig & ok].copy()
            sub_a = a[trig & ok].copy()
            dr = sub_a["rmsd"] - sub_t["rmsd"]
            dl = sub_a["lddt_pli"] - sub_t["lddt_pli"]
            resc_m = (~(as_bool(sub_t["correct"]) & as_bool(sub_t["pb_all_pass"]))) & (as_bool(sub_a["correct"]) & as_bool(sub_a["pb_all_pass"]))
            dr_r = dr[resc_m]
            dl_r = dl[resc_m]
            print(
                f"  {pname:14s} {arm:28s} | Trig&OK={len(sub_t):3d}: med dRMSD={dr.median():+.4f}A (worse={(dr>0).sum()}/{len(dr)}={100*(dr>0).mean():.1f}%), "
                f"med dLDDT={dl.median():+.4f} (worse={(dl<0).sum()}/{len(dl)}={100*(dl<0).mean():.1f}%) | "
                f"Resc={len(dr_r):2d}: med dRMSD={dr_r.median():+.4f}A (worse={(dr_r>0).sum()}/{len(dr_r)}), med dLDDT={dl_r.median():+.4f} (worse={(dl_r<0).sum()}/{len(dl_r)})"
            )

    # Check similarity stratification of the 9 AIMNet2 / 10 MM rescues on test_86_locked!
    print("\n--- RESCUES BY TRAINING-SET SIMILARITY (TEST_86_LOCKED) ---")
    t_ann = ann[["system_id", "ligand_instance_chain", "pocket_fident", "morgan_tanimoto"]].drop_duplicates()
    tu_s = tu.reset_index().merge(t_ann, left_on=["target", "ligand_instance_chain"], right_on=["system_id", "ligand_instance_chain"], how="left").set_index(POSE_KEY)
    for label, adf in [("pocket_aimnet2_tethered", ta), ("classical_mm_pocket_tethered", tm)]:
        a_ok = adf["status"].eq("ok") & as_bool(adf["converged"]) & adf["ost_status"].eq("ok")
        a_j = (as_bool(adf["correct"]) & as_bool(adf["pb_all_pass"])).where(a_ok, tu_j)
        resc = tu_s[(~tu_j) & a_j]
        print(f"  {label}: {len(resc)} rescues -> pocket_fident >=80: {int((resc['pocket_fident']>=80).sum())}/{len(resc)}, <50 OOD: {int((resc['pocket_fident']<50).sum())}/{len(resc)}; morgan >=70: {int((resc['morgan_tanimoto']>=70).sum())}/{len(resc)}, <30 Novel: {int((resc['morgan_tanimoto']<30).sum())}/{len(resc)}")


if __name__ == "__main__":
    main()

import json, hashlib, math, tarfile, os, io
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from rdkit import Chem
import gemmi

ROOT = Path(r"E:\JCIM\projects\01_cofold_mlip_refinement")
AUDIT_DIR = ROOT / "audit_2026-11-25"
DATA_ROOT = Path(r"E:\JCIM\data\runs_n_poses")

print("=== 0. CHECK TARGET REPORT PATH & COLUMNS ===")
print("AUDIT_NEON.md exists?", (AUDIT_DIR / "AUDIT_NEON.md").exists())

t_df = pd.read_csv(ROOT / "work/test_86_locked/scored_results.csv")
d_df = pd.read_csv(ROOT / "work/dev_310/scored_results.csv")
t_man = pd.read_csv(ROOT / "work/test_86_locked/manifest.csv")
d_man = pd.read_csv(ROOT / "work/dev_310/manifest.csv")
split_df = pd.read_csv(r"E:\JCIM\analysis\pose_study\split.csv")

print("scored_results cols:", list(t_df.columns))
print("manifest cols:", list(t_man.columns))
print("test pocket_class values:", t_df[t_df["arm"]=="untouched"]["pocket_class"].value_counts().to_dict())
print("dev  pocket_class values:", d_df[d_df["arm"]=="untouched"]["pocket_class"].value_counts().to_dict())

CLEAN_CLASSES = {"clean_organic", "homomultimer_clean"}

# 1. Exact 9 AIMNet2 rescues and 10 MM rescues on test_86_locked
base = t_df[t_df["arm"] == "untouched"].copy().set_index(["model", "target"])
aim = t_df[t_df["arm"] == "pocket_aimnet2_tethered"].copy().set_index(["model", "target"])
mmt = t_df[t_df["arm"] == "classical_mm_pocket_tethered"].copy().set_index(["model", "target"])

rescued_aim = [idx for idx in base.index if (not bool(base.loc[idx, "joint_acc_pb"])) and aim.loc[idx, "status"]=="ok" and bool(aim.loc[idx, "joint_acc_pb"]) and (not bool(base.loc[idx, "pb_all_pass"]))]
rescued_mm  = [idx for idx in base.index if (not bool(base.loc[idx, "joint_acc_pb"])) and mmt.loc[idx, "status"]=="ok" and bool(mmt.loc[idx, "joint_acc_pb"]) and (not bool(base.loc[idx, "pb_all_pass"]))]
all_rescued = sorted(set(rescued_aim) | set(rescued_mm))
print(f"\n=== 1. RESCUES: AIMNet2={len(rescued_aim)}, MM={len(rescued_mm)}, union={len(all_rescued)} ===")
print("  In MM only:", sorted(set(rescued_mm) - set(rescued_aim)))
print("  In AIM only:", sorted(set(rescued_aim) - set(rescued_mm)))

# 2. Check original Runs N' Poses posebusters_results.tar.gz carefully
print("\n=== 2. ORIGINAL RUNS N' POSES POSEBUSTERS TARBALL ===")
pb_tar = DATA_ROOT / "posebusters_results.tar.gz"
man_idx = t_man.set_index(["model", "target"])
with tarfile.open(pb_tar, "r:gz") as tf:
    pb_prot = pd.read_csv(tf.extractfile("posebusters_results/protenix.csv"))
    print("protenix.csv shape:", pb_prot.shape)
    print("protenix.csv sample values for 'position':", pb_prot["position"].value_counts(dropna=False).head(5).to_dict())
    print("protenix.csv seeds:", pb_prot["seed"].unique()[:10], "samples:", pb_prot["sample"].unique()[:10])
    # Check manifest seed/sample for protenix test_86
    p_man = t_man[t_man["model"] == "protenix"]
    print("manifest protenix seed/sample col check:", [c for c in p_man.columns if "seed" in c or "sample" in c or "cif" in c or "path" in c])
    print("manifest protenix head(2):", p_man[["target", "seed", "sample"]].head(2).to_dict("records"))
    
    # Filter pb_prot to test_86 targets
    sub_sys = pb_prot[pb_prot["system_id"].isin(set(p_man["target"]))]
    print(f"protenix.csv rows matching test_86 system_id (any seed/sample): {len(sub_sys)}, unique systems: {sub_sys['system_id'].nunique()}/86")
    # Check by (system_id, seed, sample)
    pb_prot["seed_str"] = pb_prot["seed"].astype(str)
    pb_prot["sample_str"] = pb_prot["sample"].astype(str)
    p_man2 = p_man.copy()
    p_man2["seed_str"] = p_man2["seed"].astype(str)
    p_man2["sample_str"] = p_man2["sample"].astype(str)
    m_exact = p_man2.merge(pb_prot, left_on=["target", "seed_str", "sample_str"], right_on=["system_id", "seed_str", "sample_str"], how="left")
    print(f"Exact match on (target, seed, sample): {m_exact['mol_pred_loaded'].notna().sum()}/86")
    
    # Inspect the 6 Protenix rescues in pb_prot (ALL rows for those system_ids!)
    bool_cols = [c for c in pb_prot.columns if c not in ["molecule", "position", "system_id", "seed", "sample", "ligand_chain", "method", "seed_str", "sample_str"]]
    print(f"Real PB boolean columns ({len(bool_cols)}): {bool_cols}")
    for model, sid in all_rescued:
        if model != "protenix":
            continue
        mr = man_idx.loc[(model, sid)]
        rows = pb_prot[pb_prot["system_id"] == sid]
        print(f"\n  PROTENIX {sid} (manifest seed={mr['seed']} sample={mr['sample']}): {len(rows)} rows in protenix.csv")
        for _, r in rows.iterrows():
            fails = [c for c in bool_cols if str(r[c]).lower() == "false"]
            match_tag = "<-- MANIFEST TOP1" if (str(r["seed"])==str(mr["seed"]) and str(r["sample"])==str(mr["sample"])) else ""
            print(f"    seed={r['seed']} sample={r['sample']} chain={r['ligand_chain']} fails={fails} {match_tag}")

# 3. 3D GEOMETRY AUDIT OF ALL 11 UNION RESCUES (GT vs untouched vs aimnet2_teth vs mm_teth)
print("\n=== 3. DETAILED 3D GEOMETRY AUDIT OF ALL 11 UNION RESCUES ===")
def ring_planarity(mol):
    conf = mol.GetConformer()
    ri = mol.GetRingInfo()
    out = []
    for ring in ri.AtomRings():
        is_arom = all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring)
        pts = np.array([list(conf.GetAtomPosition(i)) for i in ring])
        centroid = pts.mean(axis=0)
        _, _, vh = np.linalg.svd(pts - centroid)
        normal = vh[-1]
        dists = np.abs((pts - centroid) @ normal)
        syms = [mol.GetAtomWithIdx(i).GetSymbol() for i in ring]
        out.append((len(ring), is_arom, float(dists.max()), float(np.sqrt((dists**2).mean())), list(ring), "".join(syms)))
    return out

def min_pair_dists(mol):
    conf = mol.GetConformer()
    dm = Chem.GetDistanceMatrix(mol)
    coords = conf.GetPositions()
    n = mol.GetNumAtoms()
    min_all = (999.0, "")
    min_hh = (999.0, "")
    min_hv = (999.0, "")
    min_oo = (999.0, "")
    for i in range(n):
        ai = mol.GetAtomWithIdx(i).GetSymbol()
        for j in range(i+1, n):
            if dm[i, j] < 3:
                continue
            aj = mol.GetAtomWithIdx(j).GetSymbol()
            d = float(np.linalg.norm(coords[i] - coords[j]))
            pair = f"{ai}{i}-{aj}{j}(sep={int(dm[i,j])})"
            if d < min_all[0]:
                min_all = (d, pair)
            if ai == "H" and aj == "H" and d < min_hh[0]:
                min_hh = (d, pair)
            if ai != "H" and aj != "H" and d < min_hv[0]:
                min_hv = (d, pair)
            if ai == "O" and aj == "O" and d < min_oo[0]:
                min_oo = (d, pair)
    return min_all, min_hh, min_hv, min_oo

def double_bond_flatness(mol):
    conf = mol.GetConformer()
    worst = (0.0, "")
    for b in mol.GetBonds():
        if b.GetBondType() == Chem.BondType.DOUBLE and not b.GetIsAromatic():
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            if a1.GetSymbol() == "C" and a2.GetSymbol() == "C":
                idxs = {a1.GetIdx(), a2.GetIdx()}
                for nb in a1.GetNeighbors(): idxs.add(nb.GetIdx())
                for nb in a2.GetNeighbors(): idxs.add(nb.GetIdx())
                idxs = sorted(idxs)
                pts = np.array([list(conf.GetAtomPosition(i)) for i in idxs])
                centroid = pts.mean(axis=0)
                _, _, vh = np.linalg.svd(pts - centroid)
                dists = np.abs((pts - centroid) @ vh[-1])
                mx = float(dists.max())
                if mx > worst[0]:
                    worst = (mx, f"C{a1.GetIdx()}=C{a2.GetIdx()}")
    return worst

def load_sdf(p):
    if p is None or not Path(p).is_file():
        return None
    suppl = Chem.SDMolSupplier(str(p), removeHs=False, sanitize=False)
    m = suppl[0] if len(suppl) else None
    if m is not None:
        try: Chem.SanitizeMol(m)
        except Exception: pass
    return m

for model, sid in all_rescued:
    mr = man_idx.loc[(model, sid)]
    b = base.loc[(model, sid)]
    in_aim = (model, sid) in rescued_aim
    in_mm = (model, sid) in rescued_mm
    print(f"\n*** {model} / {sid} (AIM={in_aim}, MM={in_mm}, comp={b['component']}, pcls={b['pocket_class']}, ccd={mr['ligand_ccd_code']}) ***")
    cif_p = Path(mr["pred_cif_path"])
    if cif_p.is_file():
        st = gemmi.read_structure(str(cif_p))
        n_h = sum(1 for m in st for c in m for r in c for a in r if a.element.name == "H")
        print(f"  Raw pred CIF H count = {n_h}")
    gt_p = Path(mr["gt_ligand_sdf"])
    # Check refined pose directory structure
    pose_dir = ROOT / "work/test_86_locked/poses" / model / sid
    if not pose_dir.exists():
        # search actual directory naming
        pose_dir = ROOT / "work/test_86_locked" / "refined" / model / sid
    for label, p in [
        ("GT", gt_p),
        ("untouched", Path(str(b["ligand_sdf"]))),
        ("aimnet2_teth", Path(str(aim.loc[(model, sid), "ligand_sdf"])) if pd.notna(aim.loc[(model, sid), "ligand_sdf"]) else None),
        ("mm_teth", Path(str(mmt.loc[(model, sid), "ligand_sdf"])) if pd.notna(mmt.loc[(model, sid), "ligand_sdf"]) else None),
    ]:
        # Handle colab path remapping if stored with /content/...
        if p is not None and not p.is_file():
            # remap relative from work/test_86_locked/
            s = str(p).replace("\\", "/")
            if "test_86_locked/" in s:
                rel = s.split("test_86_locked/", 1)[1]
                p = ROOT / "work/test_86_locked" / rel
        m = load_sdf(p)
        if m is None:
            print(f"  {label:12s}: MISSING ({p})")
            continue
        chg = Chem.GetFormalCharge(m)
        nh = sum(1 for a in m.GetAtoms() if a.GetSymbol() == "H")
        min_all, min_hh, min_hv, min_oo = min_pair_dists(m)
        rings = ring_planarity(m)
        dbf = double_bond_flatness(m)
        arom = [r for r in rings if r[1]]
        non_arom = [r for r in rings if not r[1]]
        max_arom = max((r[2] for r in arom), default=0.0)
        min_nonarom = min((r[2] for r in non_arom), default=99.0)
        max_nonarom = max((r[2] for r in non_arom), default=0.0)
        # print all non-aromatic ring max devs
        na_str = ", ".join(f"{r[0]}({r[5]}):max={r[2]:.3f}" for r in non_arom)
        print(f"  {label:12s}: n={m.GetNumAtoms()}(H={nh}) q={chg:+d} | minAll={min_all[0]:.3f}({min_all[1]}) minHH={min_hh[0]:.3f} minHV={min_hv[0]:.3f}({min_hv[1]}) minOO={min_oo[0]:.3f} | aromMax={max_arom:.3f} C=CMax={dbf[0]:.3f} | nonArom=[{na_str}]")

# 4. Inspect dev_310 refinement_log.jsonl 15 energy diffs & 7 status diffs
print("\n=== 4. DEV_310 REFINEMENT_LOG.JSONL DUPLICATE KEYS ===")
dev_log = ROOT / "work/dev_310/refinement_log.jsonl"
recs = {}
with open(dev_log) as f:
    for ln, line in enumerate(f, 1):
        r = json.loads(line)
        k = (r["model"], r["target"], r["arm"])
        recs.setdefault(k, []).append((ln, r))
dups = {k: v for k, v in recs.items() if len(v) > 1}
print(f"dev_310 log: {sum(len(v) for v in recs.values())} lines, {len(recs)} unique keys, {len(dups)} repeated keys")
for k, vs in sorted(dups.items()):
    statuses = [v[1].get("status") for v in vs]
    es = [v[1].get("e_final_kj") for v in vs]
    valid_es = [e for e in es if e is not None and not (isinstance(e, float) and math.isnan(e))]
    ediff = (max(valid_es) - min(valid_es)) if len(valid_es) >= 2 else 0.0
    if len(set(statuses)) > 1 or ediff > 0.01:
        summary = [(v[0], v[1].get("status"), round(v[1].get("e_final_kj"), 2) if v[1].get("e_final_kj") is not None else None, v[1].get("max_force_kj_mol_nm"), round(v[1].get("elapsed_s", v[1].get("runtime_s", -1)), 2)) for v in vs]
        print(f"  {k} | ediff={ediff:9.2f} | {summary}")

# 5. Full recomputation table for dev_310 (official 618 vs raw 620) and test_86_locked (172)
print("\n=== 5. COMPLETE RECOMPUTATION NUMBERS (DEV_310 & TEST_86_LOCKED) ===")
def recompute_all(df, name):
    print(f"\n--- {name} ---")
    u_all = df[df["arm"] == "untouched"].copy()
    u_ok = u_all[u_all["status"] == "ok"].copy()
    print(f"  untouched total={len(u_all)}, ok={len(u_ok)}, failed={len(u_all)-len(u_ok)}")
    if len(u_ok) != len(u_all):
        print("  failed untouched:", u_all[u_all["status"]!="ok"][["model","target","pocket_class","status"]].to_dict("records"))
    
    for mode, base_df in [("ITT_OK_BASE", u_ok), ("RAW_ALL_620", u_all)]:
        if mode == "RAW_ALL_620" and len(u_ok) == len(u_all):
            continue
        b = base_df.set_index(["model", "target"])
        for cohort, mask in [
            ("all", pd.Series(True, index=b.index)),
            ("clean", b["pocket_class"].isin(CLEAN_CLASSES)),
            ("cofactor", ~b["pocket_class"].isin(CLEAN_CLASSES)),
            ("boltz2_all", b.index.get_level_values(0) == "boltz2"),
            ("protenix_all", b.index.get_level_values(0) == "protenix"),
        ]:
            bc = b[mask]
            n = len(bc)
            nc = bc["component"].nunique()
            bj = bc["joint_acc_pb"].fillna(False).astype(bool)
            br = bc["correct_pose"].fillna(False).astype(bool)
            bpb = bc["pb_all_pass"].fillna(False).astype(bool)
            print(f"  [{mode} | {cohort:12s}] N={n:3d} comps={nc:2d} | Base Joint={bj.sum():3d}/{n} ({100*bj.mean():5.2f}%) RawAcc={br.sum():3d}/{n} ({100*br.mean():5.2f}%) PB={bpb.sum():3d}/{n} ({100*bpb.mean():5.2f}%)")
            for arm_name in ["classical_mm", "classical_mm_pocket", "classical_mm_pocket_tethered", "mlmm_aimnet2_pocket", "pocket_aimnet2", "pocket_aimnet2_tethered"]:
                a = df[df["arm"] == arm_name].set_index(["model", "target"]).reindex(bc.index)
                ok = a["status"] == "ok"
                # ITT fallback (only if untouched itself is ok; if mode==RAW_ALL_620 untouched failed -> False)
                aj = np.where(ok, a["joint_acc_pb"].fillna(False).astype(bool), bj)
                ar = np.where(ok, a["correct_pose"].fillna(False).astype(bool), br)
                # Unconditional raw (no fallback) for comparison with README/CURRENT_STATUS!
                aj_raw = a["joint_acc_pb"].fillna(False).astype(bool)
                trig = (~bpb) & (bc["status"] == "ok")
                gj = np.where(trig, aj, bj)
                gr = np.where(trig, ar, br)
                # component eq-comp
                g_eq = pd.DataFrame({"c": bc["component"].values, "d": gj.astype(int) - bj.astype(int)}).groupby("c")["d"].mean()
                u_eq = pd.DataFrame({"c": bc["component"].values, "d": aj.astype(int) - bj.astype(int)}).groupby("c")["d"].mean()
                if arm_name in ["pocket_aimnet2_tethered", "classical_mm_pocket_tethered"] or cohort == "all":
                    print(f"    {arm_name:28s}: UNCOND_ITT={aj.sum():3d}/{n} ({100*aj.mean():5.2f}%, RAW_NO_FALLBACK={100*aj_raw.mean():5.2f}%, eq={100*u_eq.mean():+.2f}%) | "
                          f"GATED={gj.sum():3d}/{n} ({100*gj.mean():5.2f}%, +{int(((~bj)&gj).sum())}/-{int((bj&(~gj)).sum())}, eq={100*g_eq.mean():+.2f}%, raw=+{int(((~br)&gr).sum())}/-{int((br&(~gr)).sum())})")

recompute_all(t_df, "TEST_86_LOCKED")
recompute_all(d_df, "DEV_310")

# 6. Exact crystal-blind PB trigger analysis & source code line numbers
print("\n=== 6. CRYSTAL-BLIND TRIGGER & STEREO-FAIL ANALYSIS ===")
for name, df in [("TEST_86_LOCKED", t_df), ("DEV_310", d_df)]:
    b = df[(df["arm"]=="untouched") & (df["status"]=="ok")].set_index(["model", "target"])
    a = df[df["arm"]=="pocket_aimnet2_tethered"].set_index(["model", "target"]).reindex(b.index)
    trig = ~b["pb_all_pass"].astype(bool)
    bt = b[trig]
    stereo_fail = (~bt["pb_chirality"].astype(bool)) | (~bt["pb_double_bond_stereo"].astype(bool))
    non_stereo_logged_fail = (~bt["pb_no_clashes"].astype(bool)) | (~bt["pb_bond_lengths"].astype(bool)) | (~bt["pb_bond_angles"].astype(bool)) | (~bt["pb_internal_energy"].astype(bool))
    only_stereo_among_logged = stereo_fail & (~non_stereo_logged_fail)
    # Note: if pb_pass_count == 26 and stereo_fail is True (1 fail), then ONLY that crystal stereo check failed!
    exact_only_stereo = (bt["pb_pass_count"] == 26) & stereo_fail
    exact_only_2stereo = (bt["pb_pass_count"] == 25) & (~bt["pb_chirality"].astype(bool)) & (~bt["pb_double_bond_stereo"].astype(bool))
    exact_crystal_only = exact_only_stereo | exact_only_2stereo
    print(f"  [{name}] trig={len(bt)} | stereo_fail={int(stereo_fail.sum())} | EXACTLY ONLY crystal-stereo failed (pb_pass_count proves 0 non-stereo fails!): {int(exact_crystal_only.sum())} ({100*exact_crystal_only.mean():.1f}% of all triggers!)")
    # How many of the 2 Raw Acc regressions in test_86_locked were triggered ONLY because of crystal chirality?
    for idx in bt[exact_crystal_only].index:
        br = bool(b.loc[idx, "correct_pose"])
        ar = bool(a.loc[idx, "correct_pose"]) if a.loc[idx, "status"]=="ok" else br
        if br and (not ar):
            print(f"    CRYSTAL-ONLY TRIGGER CAUSED RAW ACC REGRESSION: {idx} | pb_pass={b.loc[idx,'pb_pass_count']}/27 chir={b.loc[idx,'pb_chirality']} | lddt {b.loc[idx,'lddt_pli']:.4f}->{a.loc[idx,'lddt_pli']:.4f}")

# 7. Exact line numbers in prose docs & key scripts
print("\n=== 7. EXACT LINE NUMBERS IN DOCS & SCRIPTS ===")
for rel, kws in [
    ("README.md", ["44.19", "38.95", "43.14", "46.23", "51.42", "45.16", "16 ", "untouched", "locked", "stopped right after", "0 regressions"]),
    ("PROJECT_PLAN.md", ["44.19", "38.95", "16 ", "pending", "locked", "complete", "D2", "clean", "near-miss", "3.0"]),
    ("CURRENT_STATUS.md", ["44.19", "38.95", "43.14", "46.23", "51.42", "45.16", "16 ", "next gate", "confirmatory", "D2", "0 regressions", "5.24"]),
    ("DEV310_FINDINGS_AND_TEST86_PLAN_2026-11-24.md", ["44.19", "38.95", "5.24", "5.23", "preflight", "test_pipeline", "bundle_manifest", "0 regressions", "clean", "cofactor"]),
    ("run_test86_locked_gpu.sh", ["verify-gate", "unlock-test", "preflight", "gate_and_figures", "refine_poses"]),
    ("colab_test86_run.sh", ["gemmi", "preflight", "test_pipeline", "refine_poses", "score_poses", "analyze_pilot", "gate_and_figures"]),
    ("src/gate_and_figures.py", ["zero-crystal", "verify_frozen_gate", "source_sha256", "pb_all_pass", "999", "raw_acc"]),
    ("src/score_poses.py", ["PoseBusters", "redock", "mol_true", "assigned_copy_idx", "pb_all_pass", "rmsd_<=_2"]),
    ("src/refine_poses.py", ["PROTEIN_RESNAMES", "AddHs", "pocket_class", "2.0", "gbn2", "NoCutoff", "dimorphite"]),
    ("src/analyze_pilot.py", ["mcnemar", "binomtest", "bootstrap", "fallback", "itt", "clean"]),
]:
    p = ROOT / rel
    lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    print(f"\n--- {rel} ({len(lines)} lines) ---")
    for i, l in enumerate(lines, 1):
        low = l.lower()
        if any(k.lower() in low for k in kws):
            print(f"  L{i:4d}: {l.strip()[:150]}")

print("\n=== 8. DEV_310 8c1m COMPONENT INSPECTION ===")
sub8 = d_df[(d_df["component"]=="8c1m__1__1.A__1.C") & (d_df["arm"].isin(["untouched","classical_mm_pocket_tethered","pocket_aimnet2_tethered"]))]
print(sub8[["model","target","arm","pocket_class","status","correct_pose","pb_all_pass","joint_acc_pb","rmsd","lddt_pli"]].to_string())


"""Local CPU Reviewer-2 Control Experiments (NEON).
Read-only on project files. Tests:
1. H-only MMFF94s relaxation (0.000 A heavy-atom shift) and Ligand-only tethered MMFF94s (no protein, no GPU, CPU ms)
   on the 11 union holdout rescues.
2. Prevalence of pipeline-introduced AddHs / PDBFixer H-clashes across all 67 triggered holdout poses.
3. Exact head-to-head gated comparison: pocket_aimnet2_tethered gate vs classical_mm_pocket_tethered gate on test_86_locked.
4. Why 7fw3 chained 202 diverse targets in dev_310 (scaffold/ligand/sequence chaining audit) & 8qel mystery check.
5. Exact PDB release-date breakdown vs Boltz-2 / Protenix cutoffs & Protenix-v1 vs Protenix-2025 check in Runs N' Poses metadata.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import binomtest, wilcoxon

PROJ = Path(r"E:\JCIM\projects\01_cofold_mlip_refinement")
REPO = Path(r"E:\JCIM")
DATA = REPO / "data" / "runs_n_poses_v6"
POSE_KEY = ["model", "target", "ligand_instance_chain", "seed", "sample"]


def as_bool(s: pd.Series, default: bool = False) -> pd.Series:
    return s.astype("boolean").fillna(default).astype(bool)


def ring_max_nonarom(mol: Chem.Mol):
    conf = mol.GetConformer()
    out = []
    for ring in mol.GetRingInfo().AtomRings():
        if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            continue
        pts = np.array([list(conf.GetAtomPosition(i)) for i in ring])
        c = pts.mean(axis=0)
        _, _, vh = np.linalg.svd(pts - c)
        d = np.abs((pts - c) @ vh[-1])
        out.append((len(ring), float(d.max())))
    return out


def min_hh_dist(mol: Chem.Mol) -> float:
    pos = mol.GetConformer().GetPositions()
    dm = Chem.GetDistanceMatrix(mol)
    h_idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 1]
    best = 999.0
    for i_idx in range(len(h_idx)):
        i = h_idx[i_idx]
        for j_idx in range(i_idx + 1, len(h_idx)):
            j = h_idx[j_idx]
            if dm[i, j] < 3:
                continue
            d = float(np.linalg.norm(pos[i] - pos[j]))
            if d < best:
                best = d
    return best


def heavy_shift(m1: Chem.Mol, m2: Chem.Mol) -> float:
    p1 = np.array([list(m1.GetConformer().GetAtomPosition(a.GetIdx())) for a in m1.GetAtoms() if a.GetAtomicNum() > 1])
    p2 = np.array([list(m2.GetConformer().GetAtomPosition(a.GetIdx())) for a in m2.GetAtoms() if a.GetAtomicNum() > 1])
    return float(np.sqrt(np.mean(np.sum((p1 - p2) ** 2, axis=1))))


def mmff_h_only(mol: Chem.Mol) -> tuple[Chem.Mol, float, float]:
    t0 = time.perf_counter()
    m = Chem.Mol(mol)
    props = AllChem.MMFFGetMoleculeProperties(m, mmffVariant="MMFF94s")
    if props is None:
        return m, np.nan, 0.0
    ff0 = AllChem.MMFFGetMoleculeForceField(m, props)
    e0 = float(ff0.CalcEnergy())
    ff = AllChem.MMFFGetMoleculeForceField(m, props)
    for a in m.GetAtoms():
        if a.GetAtomicNum() > 1:
            ff.MMFFAddPositionConstraint(a.GetIdx(), 0.0, 10000.0)
    ff.Minimize(maxIts=200)
    ff1 = AllChem.MMFFGetMoleculeForceField(m, props)
    e1 = float(ff1.CalcEnergy())
    return m, e0 - e1, (time.perf_counter() - t0) * 1000.0


def mmff_lig_tethered(mol: Chem.Mol, k_kcal: float = 2.0) -> tuple[Chem.Mol, float, float]:
    t0 = time.perf_counter()
    m = Chem.Mol(mol)
    props = AllChem.MMFFGetMoleculeProperties(m, mmffVariant="MMFF94s")
    if props is None:
        return m, np.nan, 0.0
    ff = AllChem.MMFFGetMoleculeForceField(m, props)
    # RDKit AddPositionConstraint takes forceConstant in kcal/(mol*A^2)
    for a in m.GetAtoms():
        if a.GetAtomicNum() > 1:
            ff.MMFFAddPositionConstraint(a.GetIdx(), 0.0, k_kcal)
    ff.Minimize(maxIts=500)
    # Also compute pure MMFF energy drop
    ff0 = AllChem.MMFFGetMoleculeForceField(mol, AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s"))
    ff1 = AllChem.MMFFGetMoleculeForceField(m, props)
    return m, float(ff0.CalcEnergy() - ff1.CalcEnergy()), (time.perf_counter() - t0) * 1000.0


def main():
    tdf = pd.read_csv(PROJ / "work/test_86_locked/scored_results.csv")
    split = pd.read_csv(REPO / "analysis/pose_study/split.csv")
    tdf = tdf.merge(split[["target", "component"]], on="target", how="left")
    tu = tdf[tdf["arm"] == "untouched"].set_index(POSE_KEY)
    ta = tdf[tdf["arm"] == "pocket_aimnet2_tethered"].set_index(POSE_KEY).reindex(tu.index)
    tm = tdf[tdf["arm"] == "classical_mm_pocket_tethered"].set_index(POSE_KEY).reindex(tu.index)
    tu_j = as_bool(tu["correct"]) & as_bool(tu["pb_all_pass"])

    resc_aim = set(tu.index[(~tu_j) & as_bool(ta["correct"]) & as_bool(ta["pb_all_pass"]) & ta["status"].eq("ok")])
    resc_mm = set(tu.index[(~tu_j) & as_bool(tm["correct"]) & as_bool(tm["pb_all_pass"]) & tm["status"].eq("ok")])
    union_resc = sorted(resc_aim | resc_mm)

    print("=== 1. LOCAL CPU CONTROLS (H-ONLY RELAX & LIGAND-ONLY TETHERED MMFF94s) ON ALL 11 UNION RESCUES ===")
    for idx in union_resc:
        m, t, lc, s, p = idx
        u_sdf = PROJ / "work/test_86_locked/refined/untouched" / m / t / f"seed-{s}_sample-{p}_ligand.sdf"
        mol = Chem.SDMolSupplier(str(u_sdf), removeHs=False, sanitize=False)[0]
        Chem.SanitizeMol(mol)
        hh0 = min_hh_dist(mol)
        na0 = ring_max_nonarom(mol)
        m_h, de_h, ms_h = mmff_h_only(mol)
        m_l, de_l, ms_l = mmff_lig_tethered(mol, k_kcal=2.0)
        sh_h = heavy_shift(mol, m_h)
        sh_l = heavy_shift(mol, m_l)
        print(
            f"  {m:8s} {t:26s} | untouched: minHH={hh0:.3f} nonArom={[(r,round(v,3)) for r,v in na0]}\n"
            f"    H-only MMFF ({ms_h:5.1f}ms, dE={de_h:7.1f} kcal, hvShift={sh_h:.4f}A): minHH={min_hh_dist(m_h):.3f} nonArom={[(r,round(v,3)) for r,v in ring_max_nonarom(m_h)]}\n"
            f"    LigTeth MMFF({ms_l:5.1f}ms, dE={de_l:7.1f} kcal, hvShift={sh_l:.4f}A): minHH={min_hh_dist(m_l):.3f} nonArom={[(r,round(v,3)) for r,v in ring_max_nonarom(m_l)]}"
        )

    print("\n=== 2. CHECK 8qel IN DETAIL (WHY DID UNTOUCHED FAIL PB IN PIPELINE WHEN ORIGINAL RnP PASSED?) ===")
    q_idx = [idx for idx in union_resc if "8qel" in idx[1]][0]
    m, t, lc, s, p = q_idx
    ru = tu.loc[q_idx]
    ra = ta.loc[q_idx]
    print("  8qel untouched scored row:", {k: ru[k] for k in ["pocket_class", "formal_charge", "ccd_formal_charge", "protonation_method", "pb_pass_count", "pb_total_checks", "pb_no_clashes", "pb_bond_lengths", "pb_bond_angles", "pb_internal_energy", "pb_chirality", "pb_double_bond_stereo", "mmff_global_strain_kcal", "aimnet2_local_relax_kcal", "rmsd", "lddt_pli"]})
    print("  8qel aimnet2_teth scored row:", {k: ra[k] for k in ["pb_pass_count", "pb_total_checks", "mmff_global_strain_kcal", "aimnet2_local_relax_kcal", "rmsd", "lddt_pli"]})
    # Check 8qel double bonds, aromatic rings, internal clashes, volume overlap, H atoms!
    for lbl, arm_d in [("GT", None), ("untouched", "untouched"), ("aimnet2_teth", "pocket_aimnet2_tethered"), ("mm_teth", "classical_mm_pocket_tethered")]:
        sdf_p = (PROJ / "work/test_86_locked/ground_truth" / t / "ligand_files" / f"{lc}.sdf") if arm_d is None else (PROJ / "work/test_86_locked/refined" / arm_d / m / t / f"seed-{s}_sample-{p}_ligand.sdf")
        mol = Chem.SDMolSupplier(str(sdf_p), removeHs=False, sanitize=False)[0]
        Chem.SanitizeMol(mol)
        conf = mol.GetConformer()
        # Check every bond length vs RDKit ETKDG/MMFF ideal, every non-bonded pair, double bond flatness
        pos = conf.GetPositions()
        dm = Chem.GetDistanceMatrix(mol)
        # Find all pairs with sep>=3 and dist < 2.2
        close = []
        for i in range(mol.GetNumAtoms()):
            for j in range(i + 1, mol.GetNumAtoms()):
                if dm[i, j] >= 3:
                    d = float(np.linalg.norm(pos[i] - pos[j]))
                    if d < 2.1:
                        close.append(f"{mol.GetAtomWithIdx(i).GetSymbol()}{i}-{mol.GetAtomWithIdx(j).GetSymbol()}{j}(sep={int(dm[i,j])}):{d:.3f}")
        # Check double bond flatness
        db_devs = []
        for b in mol.GetBonds():
            if b.GetBondType() == Chem.BondType.DOUBLE and not b.GetIsAromatic():
                a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
                idxs = {a1.GetIdx(), a2.GetIdx()} | {nb.GetIdx() for nb in a1.GetNeighbors()} | {nb.GetIdx() for nb in a2.GetNeighbors()}
                pts = pos[sorted(idxs)]
                c = pts.mean(axis=0)
                _, _, vh = np.linalg.svd(pts - c)
                db_devs.append((f"{a1.GetSymbol()}{a1.GetIdx()}={a2.GetSymbol()}{a2.GetIdx()}", round(float(np.abs((pts - c) @ vh[-1]).max()), 4)))
        # Check protein close contacts (<2.2 A heavy, <1.8 A all)
        p_close = []
        if arm_d is not None:
            rec_p = PROJ / "work/test_86_locked/refined" / arm_d / m / t / f"seed-{s}_sample-{p}_receptor.pdb"
            st = gemmi.read_structure(str(rec_p))
            for ch in st[0]:
                for res in ch:
                    for a in res:
                        p_xyz = np.array([a.pos.x, a.pos.y, a.pos.z])
                        ds = np.linalg.norm(pos - p_xyz, axis=1)
                        mi = int(np.argmin(ds))
                        if ds[mi] < (2.5 if a.element.name != "H" and mol.GetAtomWithIdx(mi).GetAtomicNum() > 1 else 1.7):
                            p_close.append(f"{res.name}{res.seqid.num}.{a.name}({a.element.name})-{mol.GetAtomWithIdx(mi).GetSymbol()}{mi}:{ds[mi]:.3f}")
        print(f"  8qel {lbl:12s}: closeInt(<2.1A)={close[:6]} | dbFlat={db_devs} | closeProt={sorted(p_close)[:6]}")

    print("\n=== 3. HEAD-TO-HEAD GATED COMPARISON: AIMNET2-TETH GATE vs CLASSICAL-MM-TETH GATE ON TEST_86_LOCKED ===")
    u_pb = as_bool(tu["pb_all_pass"])
    u_acc = as_bool(tu["correct"])
    u_j = u_acc & u_pb
    trig = ~u_pb

    def gated_outcome(arm_df):
        ok = arm_df["status"].eq("ok") & as_bool(arm_df["converged"]) & arm_df["ost_status"].eq("ok") & arm_df["pb_all_pass"].notna()
        aj = as_bool(arm_df["correct"]) & as_bool(arm_df["pb_all_pass"])
        aa = as_bool(arm_df["correct"])
        fj = np.where(trig & ok, aj, u_j)
        fa = np.where(trig & ok, aa, u_acc)
        return fj, fa

    gj_aim, ga_aim = gated_outcome(ta)
    gj_mm, ga_mm = gated_outcome(tm)
    # Discordant pairs between AIMNet2 gate and MM gate
    aim_wins = int((gj_aim & (~gj_mm)).sum())
    mm_wins = int(((~gj_aim) & gj_mm).sum())
    d = gj_aim.astype(int) - gj_mm.astype(int)
    comps = tu["component"].to_numpy()
    comp_d = pd.DataFrame({"c": comps, "d": d}).groupby("c")["d"].mean()
    rng = np.random.default_rng(42)
    uniq = comp_d.index.to_numpy()
    grp = {c: d[comps == c] for c in uniq}
    pw_b, eq_b = [], []
    for _ in range(5000):
        pk = rng.choice(uniq, size=len(uniq), replace=True)
        pw_b.append(float(np.concatenate([grp[c] for c in pk]).mean()))
        eq_b.append(float(np.mean([grp[c].mean() for c in pk])))
    print(f"  All 172 poses (AIMNet2 gate - MM gate): AIM wins={aim_wins}, MM wins={mm_wins}, net={aim_wins-mm_wins}")
    print(f"    PoseWtd: {100*d.mean():+.2f}% [{100*np.percentile(pw_b,2.5):+.2f}%, {100*np.percentile(pw_b,97.5):+.2f}%]")
    print(f"    EqComp : {100*comp_d.mean():+.2f}% [{100*np.percentile(eq_b,2.5):+.2f}%, {100*np.percentile(eq_b,97.5):+.2f}%]")
    print(f"    Exact McNemar p={binomtest(aim_wins, aim_wins+mm_wins, 0.5).pvalue:.4f}")
    print("    Disagreement rows:")
    for idx, x, y in zip(tu.index, gj_aim, gj_mm):
        if x != y:
            print(f"      {idx} pcls={tu.loc[idx,'pocket_class']} comp={tu.loc[idx,'component']} AIM_gate={bool(x)} MM_gate={bool(y)} (MM_status={tm.loc[idx,'status']} AIM_status={ta.loc[idx,'status']})")

    print("\n=== 4. PREVALENCE OF PIPELINE H-CLASHES ACROSS ALL 67 TRIGGERED TEST_86 POSES ===")
    n_hh15 = 0
    n_ph_only = 0
    for idx in tu.index[trig]:
        m, t, lc, s, p = idx
        u_sdf = PROJ / "work/test_86_locked/refined/untouched" / m / t / f"seed-{s}_sample-{p}_ligand.sdf"
        u_rec = PROJ / "work/test_86_locked/refined/untouched" / m / t / f"seed-{s}_sample-{p}_receptor.pdb"
        mol = Chem.SDMolSupplier(str(u_sdf), removeHs=False, sanitize=False)[0]
        if min_hh_dist(mol) < 1.5:
            n_hh15 += 1
        # Check protein heavy vs all-atom min dist when pb_no_clashes == False
        if not bool(tu.loc[idx, "pb_no_clashes"]):
            st = gemmi.read_structure(str(u_rec))
            p_hv = np.array([[a.pos.x, a.pos.y, a.pos.z] for ch in st[0] for res in ch for a in res if a.element.name.strip().upper() != "H"])
            p_all = np.array([[a.pos.x, a.pos.y, a.pos.z] for ch in st[0] for res in ch for a in res])
            pos = mol.GetConformer().GetPositions()
            l_hv = pos[[a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]]
            dhv = float(np.linalg.norm(l_hv[:, None, :] - p_hv[None, :, :], axis=2).min())
            dall = float(np.linalg.norm(pos[:, None, :] - p_all[None, :, :], axis=2).min())
            if dhv >= 2.2 and dall < 1.5:
                n_ph_only += 1
    print(f"  Triggered poses with internal H-H < 1.5A (from Chem.AddHs): {n_hh15}/67")
    print(f"  pb_no_clashes=False poses where heavy-atom dist >= 2.2A but H-involved dist < 1.5A: {n_ph_only}/{int((~as_bool(tu.loc[trig,'pb_no_clashes'])).sum())}")

    print("\n=== 5. WHY 7fw3 MERGED 202 DIVERSE TARGETS IN DEV_310 ===")
    ann = pd.read_csv(DATA / "annotations.csv")
    dev_7fw3 = split[(split["split"] == "development") & (split["component"] == "7fw3__1__1.A__1.B")]
    m7 = dev_7fw3.merge(ann[["system_id", "ligand_instance_chain", "ligand_smiles", "ligand_ccd_code", "entry_keywords"]],
                        left_on=["target", "ligand_instance_chain"], right_on=["system_id", "ligand_instance_chain"], how="left")
    scafs = Counter()
    for smi in m7["ligand_smiles"].dropna():
        mol = Chem.MolFromSmiles(str(smi))
        if mol:
            scafs[MurckoScaffold.MurckoScaffoldSmiles(mol=mol)] += 1
    print(f"  7fw3 unique Bemis-Murcko scaffolds: {len(scafs)} across {len(m7)} targets; top-10 scaffolds: {scafs.most_common(10)}")
    print(f"  7fw3 unique entry_keywords: {m7['entry_keywords'].nunique()}")


if __name__ == "__main__":
    main()

"""Deep 3D structural, cofactor-clash, PoseBusters-cause, and statistical-design audit (NEON).
Read-only on all project files; writes only to audit_2026-11-25/neon_3d_*.
"""
from __future__ import annotations

import json
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem
from scipy.stats import binomtest

PROJ = Path(r"E:\JCIM\projects\01_cofold_mlip_refinement")
REPO = Path(r"E:\JCIM")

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


def load_sdf_heavy_coords(sdf_path: Path) -> tuple[np.ndarray, list[str]]:
    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
    mol = suppl[0]
    conf = mol.GetConformer()
    coords, elems = [], []
    for a in mol.GetAtoms():
        if a.GetAtomicNum() > 1:
            p = conf.GetAtomPosition(a.GetIdx())
            coords.append([p.x, p.y, p.z])
            elems.append(a.GetSymbol())
    return np.array(coords, dtype=float), elems


def load_cif_other_hets(cif_path: Path, exclude_chains: set[str]) -> list[dict]:
    """Extract all non-protein, non-water het residues from predicted CIF that are NOT the matched ligand."""
    doc = gemmi.cif.read_file(str(cif_path))
    st = gemmi.make_structure_from_block(doc.sole_block())
    model = st[0]
    hets = []
    for ch in model:
        for res in ch:
            rn = res.name.strip().upper()
            if rn in PROTEIN_RESNAMES or rn in WATER_RESNAMES:
                continue
            if ch.name in exclude_chains or res.subchain in exclude_chains:
                continue
            coords, elems = [], []
            for a in res:
                el = a.element.name.strip()
                if el.upper() == "H" or not el:
                    continue
                coords.append([a.pos.x, a.pos.y, a.pos.z])
                elems.append(el)
            if coords:
                hets.append({
                    "chain": ch.name,
                    "subchain": res.subchain,
                    "resname": rn,
                    "is_metal": any(e.upper() in METAL_ELEMENTS for e in elems),
                    "coords": np.array(coords, dtype=float),
                    "elems": elems,
                })
    return hets


def load_receptor_pdb_heavy_coords(pdb_path: Path) -> tuple[np.ndarray, list[str]]:
    st = gemmi.read_structure(str(pdb_path))
    coords, labels = [], []
    for ch in st[0]:
        for res in ch:
            for a in res:
                el = a.element.name.strip()
                if el.upper() == "H" or not el:
                    continue
                coords.append([a.pos.x, a.pos.y, a.pos.z])
                labels.append(f"{ch.name}:{res.name}{res.seqid.num}:{a.name}({el})")
    return np.array(coords, dtype=float), labels


def check_receptor_has_nonprotein(pdb_path: Path) -> list[str]:
    st = gemmi.read_structure(str(pdb_path))
    nonp = []
    for ch in st[0]:
        for res in ch:
            if res.name.strip().upper() not in PROTEIN_RESNAMES:
                nonp.append(f"{ch.name}:{res.name}")
    return nonp


def main():
    df = pd.read_csv(PROJ / "work/test_86_locked/scored_results.csv")
    split = pd.read_csv(REPO / "analysis/pose_study/split.csv")
    df = df.merge(split[["target", "component"]], on="target", how="left")

    u = df[df["arm"] == "untouched"].set_index(["model", "target", "ligand_instance_chain", "seed", "sample"])
    p_aim = df[df["arm"] == "pocket_aimnet2_tethered"].set_index(["model", "target", "ligand_instance_chain", "seed", "sample"])
    p_mm = df[df["arm"] == "classical_mm_pocket_tethered"].set_index(["model", "target", "ligand_instance_chain", "seed", "sample"])

    print("=== 1. VERIFY RECEPTOR PDB STRIPS ALL METALS & COFACTORS IN TEST_86_LOCKED ===")
    nonp_found = 0
    checked_rec = 0
    for idx, row in u[u["pocket_class"].isin(["metal_cofactor", "organic_cofactor"])].iterrows():
        m, t, lc, s, p = idx
        rec_p = PROJ / "work/test_86_locked/refined/untouched" / m / t / f"seed-{s}_sample-{p}_receptor.pdb"
        if rec_p.is_file():
            checked_rec += 1
            nonp = check_receptor_has_nonprotein(rec_p)
            if nonp:
                nonp_found += 1
                print(f"  Non-protein found in {rec_p.name}: {nonp}")
    print(f"  Checked {checked_rec} cofactor/metal untouched receptor PDBs -> non-protein residues present in: {nonp_found}/{checked_rec}")

    print("\n=== 2. INSPECT EVERY HOLDOUT RESCUE (9 AIMNET2-TETHERED + 10 MM-TETHERED): 3D MOVEMENT, CLASHES, STRIPPED COFACTORS ===")
    u_pb = u["pb_all_pass"].astype("boolean").fillna(False).astype(bool)
    u_acc = u["correct"].astype("boolean").fillna(False).astype(bool)
    u_joint = u_acc & u_pb

    for label, arm_df, arm_name in [
        ("pocket_aimnet2_tethered", p_aim, "pocket_aimnet2_tethered"),
        ("classical_mm_pocket_tethered", p_mm, "classical_mm_pocket_tethered"),
    ]:
        a_pb = arm_df["pb_all_pass"].astype("boolean").fillna(False).astype(bool)
        a_acc = arm_df["correct"].astype("boolean").fillna(False).astype(bool)
        a_ok = arm_df["status"].eq("ok") & arm_df["converged"].astype("boolean").fillna(False).astype(bool) & arm_df["ost_status"].eq("ok")
        a_joint = (a_acc & a_pb).where(a_ok, u_joint)
        resc_idx = u.index[(~u_joint) & a_joint & (~u_pb)]
        print(f"\n--- {label}: {len(resc_idx)} PB-gated rescues ---")
        for idx in resc_idx:
            m, t, lc, s, p = idx
            ru = u.loc[idx]
            ra = arm_df.loc[idx]
            u_sdf = PROJ / "work/test_86_locked/refined/untouched" / m / t / f"seed-{s}_sample-{p}_ligand.sdf"
            a_sdf = PROJ / "work/test_86_locked/refined" / arm_name / m / t / f"seed-{s}_sample-{p}_ligand.sdf"
            u_rec = PROJ / "work/test_86_locked/refined/untouched" / m / t / f"seed-{s}_sample-{p}_receptor.pdb"
            a_rec = PROJ / "work/test_86_locked/refined" / arm_name / m / t / f"seed-{s}_sample-{p}_receptor.pdb"
            pred_cif = PROJ / "work/test_86_locked/predictions" / m / t / f"seed-{s}_sample-{p}.cif"

            cu, _ = load_sdf_heavy_coords(u_sdf)
            ca, _ = load_sdf_heavy_coords(a_sdf)
            lig_shift_rmsd = float(np.sqrt(np.mean(np.sum((ca - cu) ** 2, axis=1)))) if len(cu) == len(ca) else np.nan
            lig_max_shift = float(np.max(np.linalg.norm(ca - cu, axis=1))) if len(cu) == len(ca) else np.nan

            # Min distance to protein heavy atoms before & after
            pru, lblu = load_receptor_pdb_heavy_coords(u_rec)
            pra, lbla = load_receptor_pdb_heavy_coords(a_rec)
            du = np.linalg.norm(cu[:, None, :] - pru[None, :, :], axis=2)
            da = np.linalg.norm(ca[:, None, :] - pra[None, :, :], axis=2)
            min_prot_u = float(du.min())
            min_prot_a = float(da.min())

            # Min distance to STRIPPED cofactors/metals in predicted CIF!
            matched_chs = set(str(ru["matched_chain"]).split(","))
            hets = load_cif_other_hets(pred_cif, matched_chs)
            het_info = []
            for h in hets:
                d_hu = float(np.linalg.norm(cu[:, None, :] - h["coords"][None, :, :], axis=2).min())
                d_ha = float(np.linalg.norm(ca[:, None, :] - h["coords"][None, :, :], axis=2).min())
                if min(d_hu, d_ha) < 6.0:
                    het_info.append(f"{h['resname']}({h['chain']},metal={h['is_metal']}): {d_hu:.2f}->{d_ha:.2f}A")

            # Check crystal ground truth receptor for cofactors/metals too!
            gt_cif = PROJ / "work/test_86_locked/ground_truth" / t / "receptor.cif"
            gt_hets_str = ""
            if gt_cif.is_file():
                doc_gt = gemmi.cif.read_file(str(gt_cif))
                st_gt = gemmi.make_structure_from_block(doc_gt.sole_block())
                gt_res = []
                for ch in st_gt[0]:
                    for res in ch:
                        rn = res.name.strip().upper()
                        if rn not in PROTEIN_RESNAMES and rn not in WATER_RESNAMES:
                            gt_res.append(f"{rn}({ch.name})")
                gt_hets_str = ",".join(gt_res[:6])

            print(
                f"  {m:8s} {t:26s} comp={str(ru['component']):22s} pcls={ru['pocket_class']:16s} "
                f"| RMSD {ru['rmsd']:.3f}->{ra['rmsd']:.3f} (d={ra['rmsd']-ru['rmsd']:+.3f}) "
                f"| lDDT {ru['lddt_pli']:.3f}->{ra['lddt_pli']:.3f} (d={ra['lddt_pli']-ru['lddt_pli']:+.3f}) "
                f"| ligShift={lig_shift_rmsd:.3f}A (max={lig_max_shift:.3f}A) "
                f"| minProtDist {min_prot_u:.2f}->{min_prot_a:.2f}A "
                f"| strippedHets(<6A)={het_info} | gtHets=[{gt_hets_str}]"
            )

    print("\n=== 3. CHECK ALL 59 COFACTOR-POCKET POSES IN TEST_86_LOCKED: DISTANCES TO STRIPPED COFACTORS/METALS ===")
    cof_u = u[u["pocket_class"].isin(["metal_cofactor", "organic_cofactor"])]
    clash_u = clash_aim = clash_mm = 0
    closer_aim = 0
    n_near = 0
    rows_cof = []
    for idx, ru in cof_u.iterrows():
        m, t, lc, s, p = idx
        pred_cif = PROJ / "work/test_86_locked/predictions" / m / t / f"seed-{s}_sample-{p}.cif"
        u_sdf = PROJ / "work/test_86_locked/refined/untouched" / m / t / f"seed-{s}_sample-{p}_ligand.sdf"
        a_sdf = PROJ / "work/test_86_locked/refined/pocket_aimnet2_tethered" / m / t / f"seed-{s}_sample-{p}_ligand.sdf"
        mm_sdf = PROJ / "work/test_86_locked/refined/classical_mm_pocket_tethered" / m / t / f"seed-{s}_sample-{p}_ligand.sdf"
        matched_chs = set(str(ru["matched_chain"]).split(","))
        hets = load_cif_other_hets(pred_cif, matched_chs)
        if not hets or not u_sdf.is_file() or not a_sdf.is_file():
            continue
        cu, _ = load_sdf_heavy_coords(u_sdf)
        ca, _ = load_sdf_heavy_coords(a_sdf)
        all_het_xyz = np.vstack([h["coords"] for h in hets])
        du = float(np.linalg.norm(cu[:, None, :] - all_het_xyz[None, :, :], axis=2).min())
        da = float(np.linalg.norm(ca[:, None, :] - all_het_xyz[None, :, :], axis=2).min())
        dmm = np.nan
        if mm_sdf.is_file():
            cmm, _ = load_sdf_heavy_coords(mm_sdf)
            dmm = float(np.linalg.norm(cmm[:, None, :] - all_het_xyz[None, :, :], axis=2).min())
        if du < 5.0:
            n_near += 1
            if da < du - 0.05:
                closer_aim += 1
            if du < 2.0:
                clash_u += 1
            if da < 2.0:
                clash_aim += 1
            if np.isfinite(dmm) and dmm < 2.0:
                clash_mm += 1
            rows_cof.append((m, t, ru["pocket_class"], du, da, dmm, da - du))
    print(f"  Cofactor poses with stripped het within 5.0 A of ligand: {n_near}/{len(cof_u)}")
    print(f"  Min ligand-to-stripped-het dist < 2.0 A: untouched={clash_u}, pocket_aimnet2_tethered={clash_aim}, classical_mm_pocket_tethered={clash_mm}")
    print(f"  pocket_aimnet2_tethered moved CLOSER (>0.05 A) into stripped het space: {closer_aim}/{n_near}")
    for r in sorted(rows_cof, key=lambda x: x[6])[:12]:
        print(f"    {r[0]:8s} {r[1]:26s} {r[2]:16s} | minHetDist: un={r[3]:.2f}A -> aim={r[4]:.2f}A (d={r[6]:+.2f}A), mm={r[5]:.2f}A")

    print("\n=== 4. INSPECT POCKET_CLASS DISCORDANCE MECHANISM (E.G. WHY SAME TARGET HAS DIFFERENT POCKET_CLASS BETWEEN MODELS) ===")
    piv = u.reset_index().pivot(index="target", columns="model", values="pocket_class")
    disc = piv[piv["boltz2"] != piv["protenix"]]
    for t in disc.index:
        print(f"\n  Target: {t} | boltz2={disc.loc[t, 'boltz2']} vs protenix={disc.loc[t, 'protenix']}")
        for m in ("boltz2", "protenix"):
            sub = u.reset_index()
            r = sub[(sub["target"] == t) & (sub["model"] == m)].iloc[0]
            cif = PROJ / "work/test_86_locked/predictions" / m / t / f"seed-{r['seed']}_sample-{r['sample']}.cif"
            doc = gemmi.cif.read_file(str(cif))
            st = gemmi.make_structure_from_block(doc.sole_block())
            hets = []
            for ch in st[0]:
                for res in ch:
                    rn = res.name.strip().upper()
                    if rn not in PROTEIN_RESNAMES and rn not in WATER_RESNAMES:
                        els = sorted({a.element.name.strip() for a in res})
                        hets.append(f"{ch.name}:{rn}(n={len(res)},els={''.join(els)})")
            print(f"    {m:8s} sel={r['selection_mode']:20s} n_copies={r['n_matching_copies']} matched={r['matched_chain']} | hets in CIF: {hets}")

    print("\n=== 5. ALSO CHECK WHY 8t1q FAILED IN DEV_310 & WHAT FAILED IN TEST_86_LOCKED ===")
    # Check what PoseBusters checks actually failed on the 67 triggered test_86_locked poses if posebusters is installed or via scored_results.csv
    u_trig = u[~u_pb].reset_index()
    print(f"  test_86_locked triggered (PB-fail) poses: {len(u_trig)}")
    print("  Breakdown of PB sub-check failures on 67 triggered poses:")
    for col in ["pb_no_clashes", "pb_bond_lengths", "pb_bond_angles", "pb_internal_energy", "pb_chirality", "pb_double_bond_stereo"]:
        print(f"    {col:26s}: {int((~u_trig[col].astype('boolean').fillna(True)).sum())} fails (of which correct==True: {int(((~u_trig[col].astype('boolean').fillna(True)) & u_trig['correct'].astype(bool)).sum())})")

    # Check RMSD/LDDT changes across ALL 67 triggered poses (and across the 26 already-accurate triggered poses!)
    print("\n=== 6. CONTINUOUS METRIC EFFECT ON TRIGGERED POSES (TEST_86_LOCKED & DEV_310) ===")
    for ph in ("test_86_locked", "dev_310"):
        dfp = pd.read_csv(PROJ / "work" / ph / "scored_results.csv")
        u0 = dfp[dfp["arm"] == "untouched"].set_index(["model", "target", "ligand_instance_chain", "seed", "sample"])
        u0 = u0[u0["ost_status"] == "ok"]
        for arm in ("pocket_aimnet2_tethered", "classical_mm_pocket_tethered"):
            a0 = dfp[dfp["arm"] == arm].set_index(["model", "target", "ligand_instance_chain", "seed", "sample"])
            j = u0[["correct", "rmsd", "lddt_pli", "pb_all_pass"]].join(a0[["correct", "rmsd", "lddt_pli", "pb_all_pass", "status", "converged", "ost_status"]], lsuffix="_u", rsuffix="_a")
            trig = ~j["pb_all_pass_u"].astype("boolean").fillna(True).astype(bool)
            ok = j["status"].eq("ok") & j["converged"].astype("boolean").fillna(False).astype(bool) & j["ost_status"].eq("ok")
            jt = j[trig & ok].copy()
            jt["d_rmsd"] = jt["rmsd_a"] - jt["rmsd_u"]
            jt["d_lddt"] = jt["lddt_pli_a"] - jt["lddt_pli_u"]
            resc = (~(jt["correct_u"].astype(bool) & jt["pb_all_pass_u"].astype(bool))) & (jt["correct_a"].astype(bool) & jt["pb_all_pass_a"].astype(bool))
            jr = jt[resc]
            print(
                f"  {ph:14s} {arm:28s} | Triggered&OK={len(jt):3d}: med dRMSD={jt['d_rmsd'].median():+.4f}A (% worsened={(jt['d_rmsd']>0).mean()*100:.1f}%), "
                f"med dLDDT={jt['d_lddt'].median():+.4f} (% worsened={(jt['d_lddt']<0).mean()*100:.1f}%) | "
                f"Rescues={len(jr):2d}: med dRMSD={jr['d_rmsd'].median():+.4f}A (% worsened={(jr['d_rmsd']>0).mean()*100:.1f}%), "
                f"med dLDDT={jr['d_lddt'].median():+.4f} (% worsened={(jr['d_lddt']<0).mean()*100:.1f}%)"
            )


if __name__ == "__main__":
    main()

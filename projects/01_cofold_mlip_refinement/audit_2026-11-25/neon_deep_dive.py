"""Targeted deep dive (NEON):
1. 3D geometry of all 11 union rescues on test_86_locked (ring planarity, internal H-H / heavy-heavy clashes,
   double-bond flatness, protein-ligand min distance & volume overlap proxy, GT vs untouched vs AIMNet2 vs MM).
2. Protein family identity (entry_keywords / CCD / SMILES) of 8gwd (test) and 7fw3 (dev) mega-components.
3. Exact reason for pocket_class discordance between Boltz-2 and Protenix on 8fwz, 8hx2, 8fx1.
4. Exact protein sequence overlap between dev_310 and test_86_locked from inputs.json (fixing key parsing).
5. Exact check of `run_test86_locked_gpu.sh` broken flags and `dev_310` 8c1m component (why LOCO flipped arm once).
6. Check Boltz-2 & Protenix 5-pose PoseBusters-filtered reranking on protenix where original PB exists, + 10-target 8gwd inspection.
"""
from __future__ import annotations

import json
import tarfile
from collections import Counter
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
from rdkit import Chem

PROJ = Path(r"E:\JCIM\projects\01_cofold_mlip_refinement")
REPO = Path(r"E:\JCIM")
DATA = REPO / "data" / "runs_n_poses_v6"
POSE_KEY = ["model", "target", "ligand_instance_chain", "seed", "sample"]
PROTEIN_RESNAMES = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "HID", "HIE", "HIP", "CYX", "ASH", "GLH", "MSE",
}
WATER_RESNAMES = {"HOH", "WAT", "DOD"}


def as_bool(s: pd.Series, default: bool = False) -> pd.Series:
    return s.astype("boolean").fillna(default).astype(bool)


def ring_stats(mol: Chem.Mol):
    conf = mol.GetConformer()
    ri = mol.GetRingInfo()
    out = []
    for ring in ri.AtomRings():
        is_arom = all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring)
        pts = np.array([list(conf.GetAtomPosition(i)) for i in ring])
        c = pts.mean(axis=0)
        _, _, vh = np.linalg.svd(pts - c)
        d = np.abs((pts - c) @ vh[-1])
        syms = "".join(mol.GetAtomWithIdx(i).GetSymbol() for i in ring)
        out.append((len(ring), is_arom, float(d.max()), syms))
    return out


def min_internal_dists(mol: Chem.Mol):
    conf = mol.GetConformer()
    dm = Chem.GetDistanceMatrix(mol)
    pos = conf.GetPositions()
    n = mol.GetNumAtoms()
    best_all = (999.0, "")
    best_hv = (999.0, "")
    best_hh = (999.0, "")
    for i in range(n):
        si = mol.GetAtomWithIdx(i).GetSymbol()
        for j in range(i + 1, n):
            if dm[i, j] < 3:
                continue
            sj = mol.GetAtomWithIdx(j).GetSymbol()
            d = float(np.linalg.norm(pos[i] - pos[j]))
            lbl = f"{si}{i}-{sj}{j}(sep={int(dm[i,j])})"
            if d < best_all[0]:
                best_all = (d, lbl)
            if si != "H" and sj != "H" and d < best_hv[0]:
                best_hv = (d, lbl)
            if si == "H" and sj == "H" and d < best_hh[0]:
                best_hh = (d, lbl)
    return best_all, best_hv, best_hh


def min_prot_dist(mol: Chem.Mol, rec_pdb: Path):
    st = gemmi.read_structure(str(rec_pdb))
    p_hv, p_all = [], []
    for ch in st[0]:
        for res in ch:
            for a in res:
                el = a.element.name.strip().upper()
                xyz = [a.pos.x, a.pos.y, a.pos.z]
                p_all.append(xyz)
                if el != "H":
                    p_hv.append(xyz)
    p_hv = np.array(p_hv)
    p_all = np.array(p_all)
    pos = mol.GetConformer().GetPositions()
    hv_idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    l_hv = pos[hv_idx]
    d_hv = float(np.linalg.norm(l_hv[:, None, :] - p_hv[None, :, :], axis=2).min())
    d_all = float(np.linalg.norm(pos[:, None, :] - p_all[None, :, :], axis=2).min())
    return d_hv, d_all


def load_mol(p: Path):
    m = Chem.SDMolSupplier(str(p), removeHs=False, sanitize=False)[0]
    try:
        Chem.SanitizeMol(m)
    except Exception:
        pass
    return m


def main():
    tdf = pd.read_csv(PROJ / "work/test_86_locked/scored_results.csv")
    ddf = pd.read_csv(PROJ / "work/dev_310/scored_results.csv")
    split = pd.read_csv(REPO / "analysis/pose_study/split.csv")
    ann = pd.read_csv(DATA / "annotations.csv")
    tdf = tdf.merge(split[["target", "component"]], on="target", how="left")
    ddf = ddf.merge(split[["target", "component"]], on="target", how="left")

    print("=== 1. PROTEIN FAMILY IDENTITY OF MEGA-COMPONENTS (8gwd in test_86, 7fw3 in dev_310) ===")
    for sp_name, comp_id in [("test_86", "8gwd__1__2.A__2.B_2.C"), ("dev_310", "7fw3__1__1.A__1.B")]:
        targs = split[split["component"] == comp_id]["target"].tolist()
        sub = ann[ann["system_id"].isin(targs)][["system_id", "ligand_ccd_code", "entry_keywords", "pocket_fident", "morgan_tanimoto"]].drop_duplicates("system_id")
        print(f"\n[{sp_name}] Component {comp_id} ({len(targs)} targets):")
        print("  Top keywords:", sub["entry_keywords"].value_counts().head(5).to_dict())
        print("  Top CCDs:", sub["ligand_ccd_code"].value_counts().head(8).to_dict())
        if sp_name == "test_86":
            print(sub.to_string(index=False))

    print("\n=== 2. 3D GEOMETRY AUDIT OF ALL 11 UNION HOLDOUT RESCUES (GT vs UNTOUCHED vs AIMNET2_TETH vs MM_TETH) ===")
    tu = tdf[tdf["arm"] == "untouched"].set_index(POSE_KEY)
    ta = tdf[tdf["arm"] == "pocket_aimnet2_tethered"].set_index(POSE_KEY).reindex(tu.index)
    tm = tdf[tdf["arm"] == "classical_mm_pocket_tethered"].set_index(POSE_KEY).reindex(tu.index)
    tu_j = as_bool(tu["correct"]) & as_bool(tu["pb_all_pass"])
    resc_aim = set(tu.index[(~tu_j) & as_bool(ta["correct"]) & as_bool(ta["pb_all_pass"]) & ta["status"].eq("ok")])
    resc_mm = set(tu.index[(~tu_j) & as_bool(tm["correct"]) & as_bool(tm["pb_all_pass"]) & tm["status"].eq("ok")])
    union_resc = sorted(resc_aim | resc_mm)
    print(f"Union rescues: {len(union_resc)} (AIM={len(resc_aim)}, MM={len(resc_mm)}, AIM-MM={len(resc_aim-resc_mm)}, MM-AIM={len(resc_mm-resc_aim)})")
    for idx in union_resc:
        m, t, lc, s, p = idx
        ru = tu.loc[idx]
        ar = ann[(ann["system_id"] == t) & (ann["ligand_instance_chain"] == lc)].iloc[0]
        print(f"\n*** {m} {t} (AIM={idx in resc_aim}, MM={idx in resc_mm}, ccd={ar['ligand_ccd_code']}, kw={ar['entry_keywords']}, pcls={ru['pocket_class']}, q={ru['formal_charge']}) ***")
        # Check if raw pred CIF has H atoms
        pred_cif = PROJ / "work/test_86_locked/predictions" / m / t / f"seed-{s}_sample-{p}.cif"
        st_c = gemmi.read_structure(str(pred_cif))
        n_h_cif = sum(1 for md in st_c for c in md for r in c for a in r if a.element.name == "H")
        print(f"  Raw pred CIF H count: {n_h_cif}")
        gt_sdf = PROJ / "work/test_86_locked/ground_truth" / t / "ligand_files" / f"{lc}.sdf"
        for lbl, arm_dir in [("GT", None), ("untouched", "untouched"), ("aimnet2_teth", "pocket_aimnet2_tethered"), ("mm_teth", "classical_mm_pocket_tethered")]:
            if arm_dir is None:
                sdf_p = gt_sdf
                rec_p = None
            else:
                sdf_p = PROJ / "work/test_86_locked/refined" / arm_dir / m / t / f"seed-{s}_sample-{p}_ligand.sdf"
                rec_p = PROJ / "work/test_86_locked/refined" / arm_dir / m / t / f"seed-{s}_sample-{p}_receptor.pdb"
            if not sdf_p.is_file():
                print(f"  {lbl:12s}: MISSING ({sdf_p.name})")
                continue
            mol = load_mol(sdf_p)
            ma, mhv, mhh = min_internal_dists(mol)
            rings = ring_stats(mol)
            arom_max = max((r[2] for r in rings if r[1]), default=0.0)
            na_list = [f"{r[0]}({r[3]}):{r[2]:.3f}" for r in rings if not r[1]]
            p_str = ""
            if rec_p is not None and rec_p.is_file():
                dhv, dall = min_prot_dist(mol, rec_p)
                p_str = f" | protMinHV={dhv:.3f} protMinAll={dall:.3f}"
            print(f"  {lbl:12s}: nat={mol.GetNumAtoms()}(H={sum(1 for a in mol.GetAtoms() if a.GetAtomicNum()==1)}) | intAll={ma[0]:.3f}({ma[1]}) intHV={mhv[0]:.3f} intHH={mhh[0]:.3f} | aromMax={arom_max:.3f} nonArom={na_list}{p_str}")

    print("\n=== 3. WHY POCKET_CLASS DIFFERS BETWEEN BOLTZ-2 AND PROTENIX (SAMPLE CASES) ===")
    for t in ["8fwz__1__1.B__1.E", "8fx1__1__1.A__1.C", "8hx2__1__1.A__1.B_1.C", "8i2u__1__1.A__1.B_1.C"]:
        print(f"\nTarget {t}:")
        gt_cif = PROJ / "work/test_86_locked/ground_truth" / t / "receptor.cif"
        if gt_cif.is_file():
            st_gt = gemmi.read_structure(str(gt_cif))
            gt_hets = [f"{c.name}:{r.name}({len(r)})" for c in st_gt[0] for r in c if r.name.strip().upper() not in PROTEIN_RESNAMES and r.name.strip().upper() not in WATER_RESNAMES]
            print(f"  GT receptor.cif hets: {gt_hets}")
        for m in ("boltz2", "protenix"):
            r = tu.reset_index()
            r = r[(r["target"] == t) & (r["model"] == m)].iloc[0]
            cif = PROJ / "work/test_86_locked/predictions" / m / t / f"seed-{r['seed']}_sample-{r['sample']}.cif"
            st = gemmi.read_structure(str(cif))
            hets = []
            for c in st[0]:
                for res in c:
                    rn = res.name.strip().upper()
                    if rn not in PROTEIN_RESNAMES and rn not in WATER_RESNAMES:
                        els = Counter(a.element.name.strip() for a in res)
                        hets.append(f"{c.name}/{res.subchain}:{rn}({dict(els)})")
            print(f"  {m:8s} pcls={r['pocket_class']:18s} sel={r['selection_mode']:20s} n_copy={r['n_matching_copies']} matched={r['matched_chain']} | CIF hets={hets}")

    print("\n=== 4. INPUTS.JSON STRUCTURE & PROTEIN SEQUENCE OVERLAP CHECK ===")
    inps = json.loads((DATA / "inputs.json").read_text(encoding="utf-8"))
    k0 = next(iter(inps))
    print(f"inputs.json sample key={k0}, val type={type(inps[k0]).__name__}, preview={str(inps[k0])[:300]}")
    # Parse sequences from inputs.json
    def extract_protein_seqs(entry):
        seqs = set()
        if isinstance(entry, list):
            for x in entry:
                if isinstance(x, dict):
                    if x.get("type") == "protein" and "sequence" in x:
                        seqs.add(x["sequence"])
                    elif "protein" in x and isinstance(x["protein"], dict) and "sequence" in x["protein"]:
                        seqs.add(x["protein"]["sequence"])
                    else:
                        seqs |= extract_protein_seqs(x)
        elif isinstance(entry, dict):
            for k, v in entry.items():
                if k == "sequence" and isinstance(v, str) and len(v) > 20:
                    seqs.add(v)
                elif isinstance(v, (dict, list)):
                    seqs |= extract_protein_seqs(v)
        return seqs

    dev_t = set(split[split["split"] == "development"]["target"])
    tst_t = set(split[split["split"] == "test"]["target"])
    dev_seqs, tst_seqs = {}, {}
    for t in dev_t:
        if t in inps:
            for s in extract_protein_seqs(inps[t]):
                dev_seqs.setdefault(s, []).append(t)
    for t in tst_t:
        if t in inps:
            for s in extract_protein_seqs(inps[t]):
                tst_seqs.setdefault(s, []).append(t)
    ov_seq = set(dev_seqs) & set(tst_seqs)
    print(f"Extracted unique protein seqs: dev={len(dev_seqs)}, test={len(tst_seqs)}, EXACT overlap={len(ov_seq)}")

    print("\n=== 5. TEST_86_LOCKED ALL-SAMPLE (5-POSE) POSEBUSTERS RERANKING BASELINE ON PROTENIX ===")
    # Check protenix.csv in posebusters_results.tar.gz vs predictions/protenix.csv
    with tarfile.open(DATA / "posebusters_results.tar.gz", "r:gz") as tf:
        pbp = pd.read_csv(tf.extractfile("posebusters_results/protenix.csv"))
    print("protenix posebusters_results sample rows (first 3):")
    print(pbp[["system_id", "seed", "sample", "ligand_chain", "position"]].head(3).to_string())
    # Check how many unique system_ids of test_86 are in pbp (any seed)
    in_pbp = pbp[pbp["system_id"].isin(tst_t)]
    print(f"test_86 systems in protenix PB csv: {in_pbp['system_id'].nunique()}/86, rows={len(in_pbp)}")
    # Check all 5 samples of protenix in predictions.tar.gz vs 1-sample top-1
    with tarfile.open(DATA / "predictions.tar.gz", "r:gz") as tf:
        prp = pd.read_csv(tf.extractfile("predictions/protenix.csv"), low_memory=False)
    print("  Checking 6 protenix rescues in protenix PB csv (any seed/sample):")
    non_bool = {"molecule", "position", "system_id", "target", "seed", "sample", "ligand_chain", "method"}
    bcols = [c for c in pbp.columns if c not in non_bool]
    for idx in union_resc:
        if idx[0] != "protenix":
            continue
        rows = pbp[pbp["system_id"] == idx[1]]
        for _, rr in rows.iterrows():
            fs = [c for c in bcols if str(rr[c]).lower() == "false"]
            print(f"    {idx[1]:26s} seed={rr['seed']}(man={idx[3]}) sample={rr['sample']}(man={idx[4]}) fails={fs}")

    print("\n=== 6. DEV_310 8c1m COMPONENT & WHY LOCO FLIPPED ONCE ===")
    sub8 = ddf[(ddf["component"] == "8c1m__1__1.A__1.C") & (ddf["arm"].isin(["untouched", "classical_mm_pocket_tethered", "pocket_aimnet2_tethered"]))]
    print(sub8[["model", "target", "arm", "pocket_class", "status", "converged", "correct", "pb_all_pass", "rmsd", "lddt_pli"]].to_string(index=False))

    print("\n=== 7. TRIGGERED FAILURE IN TEST_86_LOCKED (AIMNET2 & MM) ===")
    for arm in ["pocket_aimnet2_tethered", "classical_mm_pocket_tethered"]:
        ad = tdf[tdf["arm"] == arm].set_index(POSE_KEY).reindex(tu.index)
        bad = ad[ad["status"].ne("ok") | (~as_bool(ad["converged"]))]
        print(f"  {arm} failed/non-converged rows ({len(bad)}):")
        for idx, r in bad.iterrows():
            ru = tu.loc[idx]
            print(f"    {idx} pcls={ru['pocket_class']} comp={ru['component']} base_pb={ru['pb_all_pass']} base_acc={ru['correct']} | arm_status={r['status']} max_f={r.get('max_force_kj_mol_nm')}")


if __name__ == "__main__":
    main()

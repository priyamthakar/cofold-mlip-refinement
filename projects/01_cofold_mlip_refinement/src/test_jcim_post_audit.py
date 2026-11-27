"""Unit tests for the JCIM post-audit V2 analysis, chemical adjudication, OST rescoring, and ITT consistency."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

import jcim_post_audit_suite as suite


def _write_sdf(path: Path, smiles: str) -> None:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    w = Chem.SDWriter(str(path))
    w.write(mol)
    w.close()


def _write_minimal_receptor_cif(path: Path, extra_residues: list[tuple[str, str, str]] | None = None) -> None:
    """Write a minimal mmCIF receptor via gemmi containing 1 ALA plus optional extra residues."""
    import gemmi

    st = gemmi.Structure()
    model = gemmi.Model("1")
    chain_a = gemmi.Chain("A")
    res_ala = gemmi.Residue()
    res_ala.name = "ALA"
    res_ala.seqid = gemmi.SeqId(1, " ")
    a1 = gemmi.Atom()
    a1.name = "CA"
    a1.element = gemmi.Element("C")
    a1.pos = gemmi.Position(0.0, 0.0, 0.0)
    res_ala.add_atom(a1)
    chain_a.add_residue(res_ala)
    model.add_chain(chain_a)

    if extra_residues:
        chain_b = gemmi.Chain("B")
        for idx, (resname, aname, elem) in enumerate(extra_residues, start=2):
            res = gemmi.Residue()
            res.name = resname
            res.seqid = gemmi.SeqId(idx, " ")
            res.het_flag = "H"
            at = gemmi.Atom()
            at.name = aname
            at.element = gemmi.Element(elem)
            at.pos = gemmi.Position(float(idx) * 2.0, 0.0, 0.0)
            res.add_atom(at)
            chain_b.add_residue(res)
        model.add_chain(chain_b)

    st.add_model(model)
    st.make_mmcif_document().write_file(str(path))


class JCIMPostAuditTests(unittest.TestCase):
    def test_full_frozen_chain_verifies_all_7_sources_and_zero_overlaps(self):
        prov = suite.verify_full_frozen_chain()
        self.assertTrue(prov["payload_sha256_match"])
        self.assertTrue(prov["split_sha256_match"])
        self.assertTrue(prov["dev_scored_sha256_match"])
        self.assertTrue(prov["dev_parity_sha256_match"])
        self.assertTrue(prov["all_7_source_sha256_match"])
        self.assertEqual(len(prov["source_checks"]), 7)
        self.assertTrue(prov["all_overlaps_zero"])

    def test_component_level_inference_exact_sign_flip_and_kish_neff(self):
        rows = [{"component": f"c{i:02d}", "delta": 1 if i < 4 else 0} for i in range(52)]
        res = suite.component_level_inference(pd.DataFrame(rows), "delta", n_boot=1000, seed=7)
        self.assertEqual(res["n_components"], 52)
        self.assertAlmostEqual(res["kish_neff_components"], 52.0, places=2)
        self.assertEqual(res["n_comp_improved"], 4)
        self.assertAlmostEqual(res["comp_perm_p2"], 0.125, places=4)
        self.assertAlmostEqual(res["comp_perm_p1"], 0.0625, places=4)
        self.assertAlmostEqual(res["min_attainable_comp_p2"], 0.125, places=4)

        clustered = [{"component": "mega", "delta": 1}] * 200 + [{"component": f"s{i}", "delta": 0} for i in range(10)]
        res_c = suite.component_level_inference(pd.DataFrame(clustered), "delta", n_boot=500, seed=7)
        self.assertLess(res_c["kish_neff_components"], 1.2)
        self.assertAlmostEqual(res_c["comp_perm_p2"], 1.0, places=4)

    def test_holm_bonferroni_monotonicity(self):
        adj = suite.holm_bonferroni([0.01, 0.04, 0.03, 0.5])
        self.assertEqual(adj, [0.04, 0.09, 0.09, 0.5])

    def test_cpu_h_only_relax_preserves_heavy_atoms_and_fixes_clashes(self):
        mol = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1CC(=O)O"))
        self.assertEqual(AllChem.EmbedMolecule(mol, randomSeed=42), 0)
        m_h, ff_name, de, ms = suite.mmff_h_only_relax(mol)
        self.assertEqual(ff_name, "mmff94s")
        self.assertLess(suite.heavy_atom_rmsd_in_place(mol, m_h), 0.005)
        self.assertGreaterEqual(ms, 0.0)

        m_t, ff_t, _, _ = suite.mmff_lig_only_tethered(mol, k_kcal=2.0)
        self.assertEqual(ff_t, "mmff94s")
        self.assertLess(suite.heavy_atom_rmsd_in_place(mol, m_t), 0.5)

    # ---- M6 / C5: Chemically adjudicated gt_pocket_class fixtures ----

    def test_gt_pocket_class_clean_organic_and_true_homomultimer(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            lig_dir = tdir / "ligand_files"
            lig_dir.mkdir()
            _write_sdf(lig_dir / "1.C.sdf", "c1ccccc1O")
            _write_minimal_receptor_cif(tdir / "receptor.cif")

            # Single query ligand -> clean_organic
            res_clean = suite.classify_gt_target(
                tdir, "1.C",
                {"ccd_codes": ["PHL"], "smiles": ["Oc1ccccc1"]},
                query_ccd="PHL", query_smiles_ann="Oc1ccccc1",
            )
            self.assertEqual(res_clean["gt_pocket_class"], "clean_organic")
            self.assertTrue(res_clean["gt_is_clean"])

            # True homomultimer (identical copies in inputs.json) -> homomultimer_clean
            res_homo = suite.classify_gt_target(
                tdir, "1.C",
                {"ccd_codes": ["PHL", "PHL"], "smiles": ["Oc1ccccc1", "Oc1ccccc1"]},
                query_ccd="PHL", query_smiles_ann="Oc1ccccc1",
            )
            self.assertEqual(res_homo["gt_pocket_class"], "homomultimer_clean")
            self.assertTrue(res_homo["gt_is_clean"])

            # Duplicate SDF copy of identical molecule -> homomultimer_clean
            _write_sdf(lig_dir / "1.D.sdf", "Oc1ccccc1")
            res_dup_sdf = suite.classify_gt_target(
                tdir, "1.C",
                {"ccd_codes": ["PHL", "PHL"], "smiles": ["Oc1ccccc1", "Oc1ccccc1"]},
                query_ccd="PHL", query_smiles_ann="Oc1ccccc1",
            )
            self.assertEqual(res_dup_sdf["gt_pocket_class"], "homomultimer_clean")
            self.assertEqual(res_dup_sdf["gt_n_same_copies_sdf"], 2)

    def test_gt_pocket_class_distinct_organic_and_inorganic_ion_never_homomultimer(self):
        """Regression test for Sol 6.2 C5: 8b5s (UDP+UPG), 8fwz (YCE+PO4+YCE), 9eun (SAM+EDO+MGP)."""
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            lig_dir = tdir / "ligand_files"
            lig_dir.mkdir()
            _write_sdf(lig_dir / "1.D.sdf", "c1ccccc1O")
            _write_minimal_receptor_cif(tdir / "receptor.cif")

            # Distinct second organic molecule in inputs.json -> organic_cofactor (NEVER homomultimer_clean!)
            res_org = suite.classify_gt_target(
                tdir, "1.D",
                {"ccd_codes": ["UDP", "PHL"], "smiles": ["CC(=O)O", "Oc1ccccc1"]},
                query_ccd="PHL", query_smiles_ann="Oc1ccccc1",
            )
            self.assertEqual(res_org["gt_pocket_class"], "organic_cofactor")
            self.assertFalse(res_org["gt_is_clean"])
            self.assertEqual(res_org["gt_distinct_organic_ccds"], "UDP")

            # Inorganic ion (PO4) alongside duplicate query copies (8fwz pattern) -> inorganic_ion_cofactor
            res_po4 = suite.classify_gt_target(
                tdir, "1.D",
                {"ccd_codes": ["PHL", "PO4", "PHL"], "smiles": ["Oc1ccccc1", "O=P([O-])([O-])[O-]", "Oc1ccccc1"]},
                query_ccd="PHL", query_smiles_ann="Oc1ccccc1",
            )
            self.assertEqual(res_po4["gt_pocket_class"], "inorganic_ion_cofactor")
            self.assertFalse(res_po4["gt_is_clean"])
            self.assertEqual(res_po4["gt_inorganic_ions"], "PO4")

            # Distinct organic molecule present as second SDF -> organic_cofactor
            _write_sdf(lig_dir / "1.E.sdf", "CCO")
            res_sdf_org = suite.classify_gt_target(
                tdir, "1.D",
                {"ccd_codes": ["PHL"], "smiles": ["Oc1ccccc1"]},
                query_ccd="PHL", query_smiles_ann="Oc1ccccc1",
            )
            self.assertEqual(res_sdf_org["gt_pocket_class"], "organic_cofactor")
            self.assertFalse(res_sdf_org["gt_is_clean"])

    def test_gt_pocket_class_receptor_modified_aa_vs_hetatm_metal_and_cofactor(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            lig_dir = tdir / "ligand_files"
            lig_dir.mkdir()
            _write_sdf(lig_dir / "1.C.sdf", "c1ccccc1O")

            # Covalent modified AA (TPO, SEP) in receptor.cif should be recorded, not trigger cofactor
            _write_minimal_receptor_cif(tdir / "receptor.cif", [("TPO", "P", "P"), ("SEP", "P", "P")])
            res_ptm = suite.classify_gt_target(
                tdir, "1.C",
                {"ccd_codes": ["PHL"], "smiles": ["Oc1ccccc1"]},
                query_ccd="PHL", query_smiles_ann="Oc1ccccc1",
            )
            self.assertEqual(res_ptm["gt_pocket_class"], "clean_organic")
            self.assertEqual(res_ptm["gt_receptor_modified_aas"], "SEP,TPO")

            # Receptor HETATM metal (ZN) MUST trigger metal_cofactor
            _write_minimal_receptor_cif(tdir / "receptor.cif", [("ZN", "ZN", "ZN")])
            res_zn = suite.classify_gt_target(
                tdir, "1.C",
                {"ccd_codes": ["PHL"], "smiles": ["Oc1ccccc1"]},
                query_ccd="PHL", query_smiles_ann="Oc1ccccc1",
            )
            self.assertEqual(res_zn["gt_pocket_class"], "metal_cofactor")
            self.assertFalse(res_zn["gt_is_clean"])
            self.assertIn("Zn", res_zn["gt_metals"])

            # Receptor HETATM non-AA organic cofactor (HEM/FAD-like) MUST trigger organic_cofactor
            _write_minimal_receptor_cif(tdir / "receptor.cif", [("FAD", "C1", "C")])
            res_fad = suite.classify_gt_target(
                tdir, "1.C",
                {"ccd_codes": ["PHL"], "smiles": ["Oc1ccccc1"]},
                query_ccd="PHL", query_smiles_ann="Oc1ccccc1",
            )
            self.assertEqual(res_fad["gt_pocket_class"], "organic_cofactor")
            self.assertFalse(res_fad["gt_is_clean"])

    # ---- M1, C1, C2, C4, C5: End-to-end invariants on generated post-audit outputs ----

    def test_itt_fallback_consistency_and_overlap_invariants_on_generated_tables(self):
        out_dir = suite.OUT_DIR
        cpu_csv = out_dir / "cpu_baselines_summary.csv"
        h2h_csv = out_dir / "gate_head_to_head_table.csv"
        gt_csv = out_dir / "gt_pocket_class_audit.csv"
        dock_csv = out_dir / "holdout_dock_pb_and_cpu_baselines.csv"
        ov_csv = out_dir / "rescue_overlap_audit.csv"
        if not all(p.is_file() for p in (cpu_csv, h2h_csv, gt_csv, dock_csv, ov_csv)):
            self.skipTest("Post-audit output tables not yet generated")

        cpu = pd.read_csv(cpu_csv).set_index("method")
        h2h = pd.read_csv(h2h_csv)
        gt = pd.read_csv(gt_csv)
        dock = pd.read_csv(dock_csv)
        ov = pd.read_csv(ov_csv)

        # M1: Exact ITT equality between cpu_baselines_summary.csv and gate_head_to_head_table.csv
        for cpu_m, h2h_arm in [
            ("gpu_classical_mm_pocket_tethered", "classical_mm_pocket_tethered"),
            ("gpu_pocket_aimnet2_tethered", "pocket_aimnet2_tethered"),
        ]:
            row_h = h2h[
                (h2h["phase"] == "test_86_locked")
                & (h2h["cohort"] == "all_poses")
                & (h2h["trigger"] == "pb_dock_fail_assigned_copy")
                & (h2h["arm"] == h2h_arm)
            ].iloc[0]
            self.assertEqual(int(cpu.loc[cpu_m, "gated_raw_acc_net"]), int(row_h["raw_net"]))
            self.assertEqual(int(cpu.loc[cpu_m, "gated_joint_dock_rescues"]), int(row_h["joint_rescues"]))
            self.assertAlmostEqual(float(cpu.loc[cpu_m, "gated_joint_dock_pct"]), float(row_h["final_joint_pct"]), places=2)
            self.assertAlmostEqual(float(cpu.loc[cpu_m, "gated_joint_dock_comp_perm_p2"]), float(row_h["joint_comp_perm_p2"]), places=6)

        # C1: Every CPU pose has official OST status 'ok' and finite RMSD/LDDT
        self.assertTrue(dock["h_only_ost_status"].eq("ok").all())
        self.assertTrue(dock["lig_teth_ost_status"].eq("ok").all())
        self.assertTrue(np.isfinite(dock["lig_teth_rmsd"]).all())
        self.assertTrue(np.isfinite(dock["lig_teth_lddt"]).all())

        # F2: 100% of dock protein-distance failures are confirmed heavy-atom vdW clashes (ratio < 0.75)
        clash_m = dock["untouched_dock_fails"].fillna("").str.contains("minimum_distance_to_protein")
        self.assertTrue(clash_m.any())
        self.assertTrue(dock.loc[clash_m, "untouched_heavy_clash_confirmed"].astype(bool).all())
        self.assertTrue((dock.loc[clash_m, "untouched_min_vdw_ratio"] < 0.75).all())

        # C3 & C4: Every dock row is marked exploratory_posthoc_dock and has non-NaN multiplicity-adjusted p-values
        dock_rows = h2h[h2h["trigger"] == "pb_dock_fail_assigned_copy"]
        self.assertTrue(dock_rows["analysis_status"].eq("exploratory_posthoc_dock").all())
        self.assertTrue(dock_rows["joint_comp_perm_p2_holm_cohort_gates"].notna().all())
        self.assertTrue(dock_rows["joint_comp_perm_p2_holm_phase_trigger"].notna().all())
        self.assertTrue(dock_rows["joint_comp_perm_p2_holm_phase_all_gates"].notna().all())

        # C5: Previously mislabeled distinct-ligand targets are NEVER homomultimer_clean
        gt_idx = gt.set_index("target")["gt_pocket_class"]
        for bad_t in (
            "8b5s__1__1.B__1.D",
            "8i1o__1__1.A__1.F",
            "8j5f__1__2.A__2.B",
            "8ooj__1__1.B__1.H",
            "8orc__1__1.B__1.J",
            "8r42__1__1.B__1.Q",
            "9eun__1__1.A__1.E",
            "8f8m__1__1.A__1.C",
            "8fwz__1__1.B__1.E",
        ):
            self.assertNotEqual(gt_idx.loc[bad_t], "homomultimer_clean")
            self.assertFalse(bool(gt.set_index("target").loc[bad_t, "gt_is_clean"]))

        # C2: Overlap table intersection is bounded by min(n_a, n_b)
        self.assertTrue((ov["n_pose_intersection"] <= ov[["n_a", "n_b"]].min(axis=1)).all())

        # N3: Element coverage includes H=396/396 (100%) and gt_pocket_class_audit covers all 396 targets (incl. 8t1q)
        elem_csv = out_dir / "element_coverage_and_failures.csv"
        if elem_csv.is_file():
            elem = pd.read_csv(elem_csv).set_index("element")
            self.assertEqual(int(elem.loc["H", "n_targets"]), 396)
            self.assertEqual(int(elem.loc["C", "n_targets"]), 396)
        self.assertEqual(len(gt), 396)
        gt_by_t = gt.set_index("target")
        self.assertIn("8t1q__1__1.A__1.B_1.F_1.G", gt_by_t.index)
        self.assertFalse(bool(gt_by_t.loc["8t1q__1__1.A__1.B_1.F_1.G", "scorable"]))
        self.assertEqual(gt_by_t.loc["8t1q__1__1.A__1.B_1.F_1.G", "gt_pocket_class"], "metal_cofactor")
        # V5 polish: bicarbonate (BCT) on 8sqg classifies as inorganic_ion_cofactor (holdout 11 organic / 2 inorganic)
        self.assertEqual(gt_by_t.loc["8sqg__1__1.A__1.C_1.D", "gt_pocket_class"], "inorganic_ion_cofactor")

        # Converged-relaxation strain sensitivity stored explicitly in strain_summary_and_matched_sensitivity.csv
        strain_csv = out_dir / "strain_summary_and_matched_sensitivity.csv"
        if strain_csv.is_file():
            st_df = pd.read_csv(strain_csv)
            self.assertIn("n_converged_relax_matched", st_df.columns)
            self.assertIn("converged_relax_matched_median_strain_kcal", st_df.columns)
            st_idx = st_df.set_index(["phase", "arm"])
            self.assertEqual(int(st_idx.loc[("dev_310", "pocket_aimnet2_tethered"), "n_converged_relax_matched"]), 500)
            self.assertEqual(int(st_idx.loc[("test_86_locked", "pocket_aimnet2_tethered"), "n_converged_relax_matched"]), 155)

    def test_n1_multicopy_copy_idx_regex_and_zero_mismatches_in_v61_tables(self):
        """Regression test for Neon V3 Critical Bug N1 (`_ligand_copy{k}.sdf` vs `_copy_{k}.sdf`)."""
        import rescore_multicopy_erratum as rme

        self.assertEqual(rme.infer_true_copy_idx("/tmp/seed-1_sample-0_ligand_copy1.sdf", n_copies=2), 1)
        self.assertEqual(rme.infer_true_copy_idx("/tmp/seed-1_sample-0_ligand_copy3.sdf", n_copies=4), 3)
        self.assertEqual(rme.infer_true_copy_idx("/tmp/seed-1_sample-0_copy_2.sdf", n_copies=3), 2)
        self.assertEqual(rme.infer_true_copy_idx("/tmp/seed-1_sample-0_ligand.sdf", n_copies=1), 0)

        out_dir = suite.OUT_DIR
        for phase in ("dev_310", "test_86_locked"):
            p = out_dir / f"scored_results_{phase}_v62_single_copy_paired.csv"
            if not p.is_file():
                p = out_dir / f"scored_results_{phase}_v61_multicopy_fixed.csv"
            if not p.is_file():
                self.skipTest(f"{p.name} not yet generated")
            df = pd.read_csv(p)
            ok = df[df["ost_status"].eq("ok")]
            mismatches = 0
            for _, r in ok.iterrows():
                true_idx = rme.infer_true_copy_idx(r.get("ost_model_ligand"), n_copies=10)
                if int(r["assigned_copy_idx"]) != true_idx:
                    mismatches += 1
            self.assertEqual(mismatches, 0, f"{phase} still has {mismatches} assigned_copy_idx mismatches!")

    def test_f1_chimeric_copy_rejection_and_paired_selection_tiebreak(self):
        """Regression test for Sol 6.2 V4 Critical F1: RMSD and LDDT-PLI selecting different ligand SDFs."""
        import ost_rescore_per_copy as opc

        # Chimeric JSON where RMSD picks copy1 and LDDT-PLI picks copy0 MUST be rejected
        chimeric_json = {
            "rmsd": {"assigned_scores": [{"score": 1.829, "model_ligand": "/tmp/pose_copy1.sdf", "reference_ligand": "/tmp/ref.sdf"}]},
            "lddt_pli": {"assigned_scores": [{"score": 0.856, "model_ligand": "/tmp/pose_copy0.sdf", "reference_ligand": "/tmp/ref.sdf"}]},
        }
        parsed_bad = opc.parse_single_copy_ost_json(chimeric_json)
        self.assertEqual(parsed_bad["ost_status"], "chimeric_copy_mismatch")
        self.assertFalse(parsed_bad["copy_concordant"])
        self.assertFalse(parsed_bad["correct"])

        # Concordant single-SDF JSON passes cleanly
        concordant_json = {
            "rmsd": {"assigned_scores": [{"score": 1.829, "model_ligand": "/tmp/pose_copy1.sdf", "reference_ligand": "/tmp/ref.sdf"}]},
            "lddt_pli": {"assigned_scores": [{"score": 0.780, "model_ligand": "/tmp/pose_copy1.sdf", "reference_ligand": "/tmp/ref.sdf"}]},
        }
        parsed_ok = opc.parse_single_copy_ost_json(concordant_json)
        self.assertEqual(parsed_ok["ost_status"], "ok")
        self.assertTrue(parsed_ok["copy_concordant"])
        self.assertFalse(parsed_ok["correct"])  # LDDT 0.78 <= 0.8

        # Paired selection tiebreak: identical RMSD within 1e-9 A breaks by higher LDDT-PLI, then lower copy_idx
        sel = opc.select_paired_single_copy([
            {"copy_idx": 0, "ost_status": "ok", "copy_concordant": True, "rmsd": 1.5000000000, "lddt_pli": 0.82},
            {"copy_idx": 1, "ost_status": "ok", "copy_concordant": True, "rmsd": 1.5000000002, "lddt_pli": 0.89},
        ], rule="rmsd_min_paired_copy")
        self.assertEqual(sel["selected_copy_idx"], 1)
        self.assertAlmostEqual(sel["lddt_pli"], 0.89, places=6)
        self.assertTrue(sel["correct"])

        # Chimeric copy record is ignored even if it has lower RMSD
        sel2 = opc.select_paired_single_copy([
            {"copy_idx": 0, "ost_status": "chimeric_copy_mismatch", "copy_concordant": False, "rmsd": 0.50, "lddt_pli": 0.95},
            {"copy_idx": 1, "ost_status": "ok", "copy_concordant": True, "rmsd": 1.80, "lddt_pli": 0.75},
        ], rule="rmsd_min_paired_copy")
        self.assertEqual(sel2["selected_copy_idx"], 1)
        self.assertFalse(sel2["correct"])

    def test_f2_posebusters_dock_distance_ignores_hydrogens(self):
        """Regression test for Sol 6.2 V4 Critical F2: PoseBusters 0.6.5 dock distance uses heavy-atom vdW 0.75."""
        from posebusters import PoseBusters
        pb = PoseBusters(config="dock")
        dist_mods = [m for m in pb.config["modules"] if m.get("name") == "Distance to protein"]
        self.assertEqual(len(dist_mods), 1)
        params = dist_mods[0]["parameters"]
        self.assertEqual(params["radius_type"], "vdw")
        self.assertAlmostEqual(float(params["clash_cutoff"]), 0.75, places=6)
        self.assertIn("hydrogens", params["ignore_types"])

    def test_f5_holm_bonferroni_exact_precision(self):
        """Regression test for Sol 6.2 V4 Major F5: no 4-decimal pre-rounding before Holm adjustment."""
        p_raw = [1.0 / 64.0, 1.0 / 32.0, 0.25, 1.0]
        adj = suite.holm_bonferroni(p_raw, ndigits=6)
        self.assertAlmostEqual(adj[0], 0.0625, places=6)
        self.assertAlmostEqual(adj[1], 0.09375, places=6)
        self.assertAlmostEqual(adj[2], 0.5, places=6)
        self.assertAlmostEqual(adj[3], 1.0, places=6)

        # 14-test dock family check (exact 14 * 1/64 = 0.21875, NOT 0.2184!)
        p14 = [1.0 / 64.0] + [1.0 / 32.0] + [0.125] * 12
        adj14 = suite.holm_bonferroni(p14, ndigits=6)
        self.assertAlmostEqual(adj14[0], 0.21875, places=6)
        self.assertAlmostEqual(adj14[1], 0.40625, places=6)

    def test_f6_cpu_parity_zero_stale_copy_indices(self):
        """Regression test for Sol 6.2 V4 Major F6: untouched_parity_check copy indices match ost_model_ligand."""
        import rescore_multicopy_erratum as rme
        p = suite.OUT_DIR / "cpu_baselines_ost_scores.csv"
        if not p.is_file():
            self.skipTest("cpu_baselines_ost_scores.csv not yet generated")
        df = pd.read_csv(p)
        mismatches = 0
        for _, r in df.iterrows():
            true_c = rme.infer_true_copy_idx(r.get("ost_model_ligand"), n_copies=10)
            if int(r["assigned_copy_idx"]) != true_c:
                mismatches += 1
        self.assertEqual(mismatches, 0, f"Found {mismatches} stale copy indices in cpu_baselines_ost_scores.csv")


if __name__ == "__main__":
    unittest.main()

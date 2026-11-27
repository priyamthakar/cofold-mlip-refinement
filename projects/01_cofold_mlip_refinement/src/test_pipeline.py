import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gemmi
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

import extract_runs_n_poses as extract
import gate_and_figures as gate
import refine_poses as rp
from analyze_pilot import paired_arm, separate_unscored_base_poses, summarize_comparisons
from score_poses import untouched_parity


def _build_synthetic_cif(path: Path, lig_mol_3d: Chem.Mol, lig_chains: list[tuple[str, str, int]]) -> None:
    """
    Write a minimal valid mmCIF containing one protein residue (ALA on chain A) and
    one or more heavy-atom copies of `lig_mol_3d` at `(chain_name, res_name, seq_num)`.
    """
    st = gemmi.Structure()
    st.name = "synthetic_test"
    model = gemmi.Model("1")

    prot_ch = gemmi.Chain("A")
    ala = gemmi.Residue()
    ala.name = "ALA"
    ala.seqid = gemmi.SeqId("1")
    for name, el, xyz in [
        ("N", "N", (10.0, 0.0, 0.0)),
        ("CA", "C", (11.4, 0.0, 0.0)),
        ("C", "C", (12.0, 1.4, 0.0)),
        ("O", "O", (11.3, 2.4, 0.0)),
        ("CB", "C", (12.0, -0.8, 1.1)),
    ]:
        a = gemmi.Atom()
        a.name = name
        a.element = gemmi.Element(el)
        a.pos = gemmi.Position(*xyz)
        ala.add_atom(a)
    prot_ch.add_residue(ala)
    model.add_chain(prot_ch)

    conf = lig_mol_3d.GetConformer()
    chains_by_name: dict[str, gemmi.Chain] = {}
    for shift_i, (ch_name, res_name, seq_num) in enumerate(lig_chains):
        ch = chains_by_name.setdefault(ch_name, gemmi.Chain(ch_name))
        res = gemmi.Residue()
        res.name = res_name
        res.seqid = gemmi.SeqId(str(seq_num))
        res.subchain = ch_name
        for atom in lig_mol_3d.GetAtoms():
            if atom.GetAtomicNum() == 1:
                continue
            p = conf.GetAtomPosition(atom.GetIdx())
            a = gemmi.Atom()
            a.name = f"{atom.GetSymbol()}{atom.GetIdx()}"
            a.element = gemmi.Element(atom.GetSymbol())
            a.pos = gemmi.Position(p.x + shift_i * 25.0, p.y, p.z)
            res.add_atom(a)
        ch.add_residue(res)
    for ch in chains_by_name.values():
        model.add_chain(ch)

    st.add_model(model)
    st.make_mmcif_document().write_file(str(path))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.pose = {"model": "boltz2", "target": "dev_a", "ligand_instance_chain": "1.C", "seed": 1, "sample": 0}
        self.original = dict(
            **self.pose, arm="untouched", status="ok", converged=True,
            correct=False, rmsd=3.0, lddt_pli=0.7,
            pb_all_pass=False, strain_kcal=10.0, mmff_global_strain_kcal=10.0,
            component="g", ost_status="ok", runtime_s=1.0,
        )

    def test_prediction_join_uses_chain_and_seed(self):
        keys = ["target", "ligand_instance_chain", "seed"]
        selection = pd.DataFrame([self.pose])[keys]
        rows = pd.DataFrame([{**self.pose, "sample": i} for i in range(5)])
        distractors = rows.assign(ligand_instance_chain="1.D", seed=2)
        joined = extract.join_predictions(pd.concat([rows, distractors]), selection)
        self.assertEqual(joined["sample"].tolist(), list(range(5)))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            extract.join_predictions(rows.head(4), selection)

    def test_partial_extraction_errors_and_can_resume(self):
        other = {**self.pose, "sample": 1}
        manifest = pd.DataFrame([self.pose, other])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive_path = root / "poses.tar.gz"
            for sample in (0, 1):
                with tarfile.open(archive_path, "w:gz") as archive:
                    member = tarfile.TarInfo(f"prediction_files/boltz2/dev_a/seed-1_sample-{sample}.cif")
                    member.size = 3
                    archive.addfile(member, io.BytesIO(b"cif"))
                if sample == 0:
                    with self.assertRaisesRegex(FileNotFoundError, "Missing 1"):
                        extract.extract_predictions(manifest, root, archive_path)
                else:
                    self.assertEqual(extract.extract_predictions(manifest, root, archive_path), 1)

    def test_protenix_native_layout_ignores_receptor_only_cif(self):
        manifest = pd.DataFrame([{**self.pose, "model": "protenix"}])
        entries = {
            "protenix/dev_a/seed_1/predictions/0/receptor.cif": b"receptor only",
            "protenix/dev_a/seed_1/predictions/dev_a_seed_1_sample_0.cif": b"full complex",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive_path = root / "poses.tar.gz"
            with tarfile.open(archive_path, "w:gz") as archive:
                for name, content in entries.items():
                    member = tarfile.TarInfo(name)
                    member.size = len(content)
                    archive.addfile(member, io.BytesIO(content))
            extract.extract_predictions(manifest, root, archive_path)
            self.assertEqual((root / "predictions/protenix/dev_a/seed-1_sample-0.cif").read_bytes(), b"full complex")

    def test_failed_refinement_retains_original_and_gate_serializes(self):
        failed = {**self.original, "arm": "mlmm_aimnet2", "status": "arm_failed", "converged": False, "correct": None, "ost_status": "failed"}
        data = pd.DataFrame([self.original, failed])
        paired = paired_arm(data, "mlmm_aimnet2", impute_fallback=True)
        self.assertFalse(paired["correct"].iloc[0])
        result_itt = gate.evaluate_gate(data, "mlmm_aimnet2", 5, True, impute_fallback=True)
        self.assertEqual((result_itt["n_pairs"], result_itt["n_triggered_fallback"], result_itt["net_gain"]), (1, 1, 0))
        result_pp = gate.evaluate_gate(data, "mlmm_aimnet2", 5, True, impute_fallback=False)
        self.assertEqual((result_pp["n_pairs"], result_pp["n_eval"], result_pp["n_triggered_failed"]), (1, 0, 1))
        self.assertTrue(json.dumps(gate.fit_best_gate(data)))
        data.loc[0, "correct"] = None
        with self.assertRaisesRegex(ValueError, "valid crystal score"):
            paired_arm(data, "mlmm_aimnet2")

    def test_parity_checks_metric_drift_and_endpoint(self):
        observed = pd.DataFrame([{**self.original, "rmsd": 1.98, "lddt_pli": 0.91}])
        expected = pd.DataFrame([{
            **self.pose, "released_rmsd": 1.99, "released_lddt_pli": 0.91,
        }]).set_index(extract.POSE_KEY)
        self.assertTrue(untouched_parity(observed, expected)["parity_pass"].iloc[0])
        observed.loc[0, "rmsd"] = 2.01
        self.assertFalse(untouched_parity(observed, expected)["parity_pass"].iloc[0])

    def test_frozen_gate_rejects_modified_payload_or_development_scores(self):
        cfg = {
            "fitted_on_phase": "dev_310", "split_sha256": "split", "primary_arms": list(extract.PRIMARY_ARMS),
            "best_gate": {"arm": "mlmm_aimnet2"}, "dev_scored_sha256": "dev", "dev_parity_sha256": "dev",
        }
        cfg["config_sha256"] = gate.payload_digest(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gate.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            with patch.object(gate, "locked_split", return_value=(None, {"split_sha256": "split"})), patch.object(
                gate, "sha256_file", return_value="dev"
            ) as scores:
                self.assertEqual(gate.verify_frozen_gate(path)["best_gate"]["arm"], "mlmm_aimnet2")
                scores.return_value = "changed"
                with self.assertRaisesRegex(ValueError, "different split or development scores"):
                    gate.verify_frozen_gate(path)
            cfg["best_gate"]["arm"] = "classical_mm"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Gate checksum"):
                gate.verify_frozen_gate(path)

    def test_per_protocol_does_not_mask_failures_and_never_trigger_wins_when_regressing(self):
        failed = {**self.original, "arm": "mlmm_aimnet2", "status": "arm_failed", "converged": False, "correct": None, "ost_status": "failed"}
        data_fail = pd.DataFrame([self.original, failed])
        pp = paired_arm(data_fail, "mlmm_aimnet2", impute_fallback=False)
        self.assertFalse(bool(pp["ref_scored"].iloc[0]))
        self.assertTrue(pd.isna(pp["correct"].iloc[0]))

        orig_ok = {**self.original, "correct": True, "pb_all_pass": False, "mmff_global_strain_kcal": 15.0}
        regressed = {**orig_ok, "arm": "mlmm_aimnet2", "correct": False}
        data_reg = pd.DataFrame([orig_ok, regressed])
        best = gate.fit_best_gate(data_reg)
        self.assertEqual(best["arm"], "never_trigger")
        self.assertEqual(best["net_gain"], 0)

    def test_real_7fti_ymi_chemistry_zero_radicals_and_openff_compat(self):
        """Regression test for the Stage-1 7fti YMI RadicalsNotSupportedError failure."""
        ymi_smiles = "Cn1nc(-c2ccc(F)cc2)cc1C(=O)O"
        ph74_smi, ccd_q, ph74_q, method = rp.ionize_smiles_ph74(ymi_smiles)
        self.assertEqual(ccd_q, 0)
        # When dimorphite_dl is installed (both locally & on Colab), carboxylic acid ionizes to -1
        try:
            import dimorphite_dl  # noqa: F401
            self.assertEqual(method, "dimorphite_dl_ph74")
            self.assertEqual(ph74_q, -1)
        except ImportError:
            self.assertEqual(method, "ccd_fallback")

        # Build a realistic 3D heavy-atom mmCIF for 7fti YMI
        mol_3d = Chem.AddHs(Chem.MolFromSmiles(ymi_smiles))
        self.assertEqual(AllChem.EmbedMolecule(mol_3d, randomSeed=42), 0)
        with tempfile.TemporaryDirectory() as tmp:
            cif_path = Path(tmp) / "7fti_smoke.cif"
            _build_synthetic_cif(cif_path, mol_3d, [("B", "LIG1", 1)])
            prep = rp.extract_protein_and_ligand_from_cif(cif_path, "1.C", ymi_smiles, "YMI")

        mol_h = prep["mol_h"]
        self.assertEqual(prep["n_ligand_radicals"], 0)
        self.assertEqual(sum(a.GetNumRadicalElectrons() for a in mol_h.GetAtoms()), 0)
        # YMI carboxylate C11H8FN2O2- has 16 heavy + 8 H = 24 atoms; neutral has 16 heavy + 9 H = 25 atoms
        expected_hs = 8 if ph74_q == -1 else 9
        self.assertEqual(prep["n_ligand_hs"], expected_hs)
        self.assertEqual(mol_h.GetNumAtoms(), 16 + expected_hs)
        self.assertEqual(prep["selection_mode"], "unique_isomorph")
        self.assertNotIn("CRYST1", prep["prot_pdb"])
        self.assertIsNotNone(AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s"))

        # Exercise OpenFF Molecule.from_rdkit whenever openff.toolkit is installed (Colab Stage 0)
        try:
            from openff.toolkit import Molecule
            off_mol = Molecule.from_rdkit(mol_h, allow_undefined_stereo=True)
            self.assertEqual(off_mol.n_atoms, mol_h.GetNumAtoms())
            self.assertEqual(int(off_mol.total_charge.m), ph74_q)
        except ImportError:
            pass

    def test_ionize_smiles_rejects_radical_or_corrupted_dimorphite_state(self):
        ymi_smiles = "Cn1nc(-c2ccc(F)cc2)cc1C(=O)O"
        bad_states = ["[C]N1N=C(c2[c][c]c(F)[c][c]2)[C]=C1C(=O)[O-]", "CCO"]
        with patch("dimorphite_dl.protonate_smiles", return_value=bad_states):
            ph74_smi, ccd_q, ph74_q, method = rp.ionize_smiles_ph74(ymi_smiles)
        self.assertEqual(method, "ccd_fallback")
        self.assertEqual(ph74_q, ccd_q)
        m = Chem.MolFromSmiles(ph74_smi)
        self.assertEqual(sum(a.GetNumRadicalElectrons() for a in m.GetAtoms()), 0)

    def test_exact_chain_selection_ambiguity_failure_and_crystal_blind_multimer(self):
        ymi_smiles = "Cn1nc(-c2ccc(F)cc2)cc1C(=O)O"
        mol_3d = Chem.AddHs(Chem.MolFromSmiles(ymi_smiles))
        self.assertEqual(AllChem.EmbedMolecule(mol_3d, randomSeed=7), 0)

        with tempfile.TemporaryDirectory() as tmp:
            # 1) Exact registered chain match selects 1.C directly without crystal coords
            cif_exact = Path(tmp) / "exact.cif"
            _build_synthetic_cif(cif_exact, mol_3d, [("1.C", "YMI", 1), ("1.D", "YMI", 1)])
            prep = rp.extract_protein_and_ligand_from_cif(cif_exact, "1.C", ymi_smiles, "YMI")
            self.assertEqual(prep["selection_mode"], "exact_chain")
            self.assertEqual(prep["matched_chain"], "1.C")
            self.assertEqual(prep["n_matching_copies"], 1)

            # 2) Two identical ligands on the SAME registered chain -> fails on ambiguity
            cif_ambig = Path(tmp) / "ambig_same_chain.cif"
            _build_synthetic_cif(cif_ambig, mol_3d, [("1.C", "YMI", 1), ("1.C", "YMI", 2)])
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                rp.extract_protein_and_ligand_from_cif(cif_ambig, "1.C", ymi_smiles, "YMI")

            # 3) Boltz-2/Protenix renamed homodimer chains (D, G while registered is 1.F) -> retains all symmetric copies
            cif_multi = Path(tmp) / "homodimer.cif"
            _build_synthetic_cif(cif_multi, mol_3d, [("D", "LIG1", 1), ("G", "LIG1", 1)])
            prep_m = rp.extract_protein_and_ligand_from_cif(cif_multi, "1.F", ymi_smiles, "YMI")
            self.assertEqual(prep_m["selection_mode"], "all_symmetric_copies")
            self.assertEqual(prep_m["n_matching_copies"], 2)
            self.assertEqual(prep_m["matched_chains"], ["D", "G"])
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                rp.extract_protein_and_ligand_from_cif(
                    cif_multi, "1.F", ymi_smiles, "YMI", allow_symmetric_multimer=False
                )

    def test_non_converged_excluded_from_per_protocol_and_counted_in_itt(self):
        p1 = {**self.original, "target": "t1", "component": "c1", "correct": False}
        p2 = {**self.original, "target": "t2", "component": "c2", "correct": False}
        # p1 converged & rescued; p2 did NOT converge (even if a stale ost_status='ok' were present)
        r1 = {**p1, "arm": "classical_mm", "status": "ok", "converged": True, "correct": True}
        r2 = {**p2, "arm": "classical_mm", "status": "non_converged", "converged": False, "correct": True, "ost_status": "ok"}
        df = pd.DataFrame([p1, p2, r1, r2])

        pp_paired = paired_arm(df, "classical_mm", impute_fallback=False)
        self.assertEqual(int(pp_paired["ref_scored"].sum()), 1)
        self.assertEqual(int(pp_paired["ref_non_converged"].sum()), 1)
        self.assertTrue(pd.isna(pp_paired.loc[("boltz2", "t2", "1.C", 1, 0), "correct"]))

        pp_sum = summarize_comparisons(df, per_protocol=True)
        itt_sum = summarize_comparisons(df, per_protocol=False)
        pp_row = pp_sum[pp_sum["Arm"] == "classical_mm"].iloc[0]
        itt_row = itt_sum[itt_sum["Arm"] == "classical_mm"].iloc[0]
        self.assertEqual((int(pp_row["N_Eval"]), int(pp_row["N_Failed"]), int(pp_row["N_NonConverged"])), (1, 1, 1))
        self.assertEqual((int(itt_row["N_Eval"]), int(itt_row["N_Failed"]), int(itt_row["N_NonConverged"]), int(itt_row["Rescues"])), (2, 1, 1, 1))

    def test_nested_loco_cv_holds_out_components_without_fallback(self):
        # Component c1: classical_mm rescues when mmff_strain >= 12
        # Component c2: classical_mm rescues when mmff_strain >= 12
        # Component c3: classical_mm fails to converge when triggered (must not be masked!)
        rows = []
        for idx, (t, comp, base_ok, strain, ref_status, ref_conv, ref_ok) in enumerate([
            ("t1", "c1", False, 15.0, "ok", True, True),
            ("t2", "c2", False, 14.0, "ok", True, True),
            ("t3", "c3", False, 13.0, "non_converged", False, None),
        ]):
            base = {**self.original, "target": t, "component": comp, "correct": base_ok, "mmff_global_strain_kcal": strain, "pb_all_pass": True}
            ref = {**base, "arm": "classical_mm", "status": ref_status, "converged": ref_conv, "correct": ref_ok, "ost_status": "ok" if ref_conv else "skipped_non_converged"}
            rows.extend([base, ref])
        df = pd.DataFrame(rows)
        best = gate.fit_best_gate(df)
        self.assertEqual(best["nested_loco_n_folds"], 3)
        self.assertGreaterEqual(best["nested_loco_triggered_failed"], 1)

    def test_matched_comparisons_and_similarity_stratification(self):
        rows = []
        for idx, (t, comp, pf, mt) in enumerate([
            ("t1", "c1", 40.0, 20.0),
            ("t2", "c2", 95.0, 85.0),
        ]):
            base = {
                **self.original, "target": t, "component": comp, "correct": False,
                "pocket_fident": pf, "morgan_tanimoto": mt, "pocket_class": "clean_organic",
            }
            mm_p = {**base, "arm": "classical_mm_pocket", "correct": False}
            pk = {**base, "arm": "pocket_aimnet2", "correct": True}
            teth = {**base, "arm": "pocket_aimnet2_tethered", "correct": True}
            rows.extend([base, mm_p, pk, teth])
        df = pd.DataFrame(rows)
        itt = summarize_comparisons(df, per_protocol=False)
        self.assertTrue((itt["Regime"] == "ITT_Headline").all())
        pairs = set(zip(itt["Arm"], itt["Comparator"]))
        self.assertIn(("pocket_aimnet2", "classical_mm_pocket"), pairs)
        self.assertIn(("pocket_aimnet2_tethered", "pocket_aimnet2"), pairs)
        self.assertIn("Joint_Acc_PB_Pct", itt.columns)
        self.assertIn("Joint_Net_Gain", itt.columns)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            gate.stratified_reports(df, out_dir)
            sim_csv = out_dir / "stratified_by_similarity.csv"
            self.assertTrue(sim_csv.is_file())
            sim_df = pd.read_csv(sim_csv)
            self.assertIn("pocket_fident", set(sim_df["Metric"]))
            self.assertIn("morgan_tanimoto", set(sim_df["Metric"]))
            self.assertIn("<50_OOD", set(sim_df["Stratum"]))
            self.assertIn(">=70_NearTrain", set(sim_df["Stratum"]))

    def test_protocol_v6_seven_arms_joint_endpoint_and_clean_cohort_gate(self):
        self.assertEqual(len(extract.PRIMARY_ARMS), 7)
        self.assertIn("classical_mm_pocket_tethered", extract.PRIMARY_ARMS)
        self.assertIn("classical_mm_pocket_tethered", rp.ALL_ARMS)
        self.assertEqual(rp.PROTOCOL_VERSION, 6)

        # Build synthetic dataset with clean_organic (rescues on Joint Acc & PB) + metal_cofactor (regresses)
        rows = []
        for t, comp, pcls, pb_ref in [
            ("t1", "c1", "clean_organic", True),
            ("t2", "c2", "clean_organic", True),
            ("t3", "c3", "metal_cofactor", False),
        ]:
            # Base pose is accurate (correct=True) but fails PB (clash -> joint=False) on clean pockets;
            # on metal_cofactor it starts joint=True and regresses to joint=False.
            base_pb = False if pcls == "clean_organic" else True
            base = {
                **self.original, "target": t, "component": comp, "pocket_class": pcls,
                "correct": True, "pb_all_pass": base_pb, "mmff_global_strain_kcal": 15.0,
            }
            mm_t = {**base, "arm": "classical_mm_pocket_tethered", "correct": True, "pb_all_pass": False}
            pk_t = {**base, "arm": "pocket_aimnet2_tethered", "correct": True, "pb_all_pass": pb_ref}
            rows.extend([base, mm_t, pk_t])
        df = pd.DataFrame(rows)

        itt = summarize_comparisons(df, per_protocol=False)
        contrast = itt[(itt["Arm"] == "pocket_aimnet2_tethered") & (itt["Comparator"] == "classical_mm_pocket_tethered")]
        self.assertEqual(len(contrast), 1)
        self.assertEqual(int(contrast.iloc[0]["Joint_Rescues"]), 2)
        self.assertEqual(int(contrast.iloc[0]["Joint_Net_Gain"]), 2)

        # Gate fitted on clean_pockets optimizes joint_acc_pb and picks pocket_aimnet2_tethered (+2/0)
        best = gate.fit_best_gate(df, endpoint="joint_acc_pb", cohort="clean_pockets")
        self.assertEqual(best["cohort"], "clean_pockets")
        self.assertEqual(best["endpoint"], "joint_acc_pb")
        self.assertEqual(best["arm"], "pocket_aimnet2_tethered")
        self.assertEqual(best["net_gain"], 2)
        # Under raw accuracy (correct), no arm improves over untouched -> never_trigger
        best_raw = gate.fit_best_gate(df, endpoint="correct", cohort="clean_pockets")
        self.assertEqual(best_raw["arm"], "never_trigger")

    def test_verify_dev310_readiness_pass_and_fail_paths(self):
        import verify_dev310_readiness as vdr

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "projects" / "01_cofold_mlip_refinement"
            work_dev = proj / "work" / "dev_310"
            gt_dir = work_dev / "ground_truth"
            bundle_dir = proj / "colab_bundle"
            work_dev.mkdir(parents=True)
            bundle_dir.mkdir(parents=True)

            # Build minimal 310-target / 620-pose manifest & preflight fixture
            man_rows = []
            rep_rows = []
            split_rows = []
            for i in range(310):
                t = f"dev_{i:03d}"
                split_rows.append({"target": t, "split": "development"})
                tdir = gt_dir / t
                (tdir / "ligand_files").mkdir(parents=True)
                (tdir / "receptor.cif").write_text("cif", encoding="utf-8")
                (tdir / "ligand_files" / "1.C.sdf").write_text("sdf", encoding="utf-8")
                pcls = "metal_cofactor" if i < 64 else ("organic_cofactor" if i < 106 else "clean_organic")
                for m in ("boltz2", "protenix"):
                    man_rows.append({"model": m, "target": t, "ligand_instance_chain": "1.C", "seed": 1, "sample": 0})
                    rep_rows.append({
                        "model": m, "target": t, "ligand_instance_chain": "1.C",
                        "status": "ok", "failure_reason": "none", "pocket_class": pcls,
                        "n_ligand_radicals": 0,
                    })
            manifest_df = pd.DataFrame(man_rows)
            split_df = pd.DataFrame(split_rows)
            pd.DataFrame(rep_rows).to_csv(work_dev / "preflight_chemistry_report.csv", index=False)
            summary = {"phase": "dev_310", "n_total": 620, "n_ok": 620, "n_fail": 0, "openff_checked": True, "total_radicals_detected": 0}
            (work_dev / "preflight_chemistry_summary.json").write_text(json.dumps(summary), encoding="utf-8")

            # Local bundle + poses tarballs with valid SHA-256 sidecars
            b_tar = bundle_dir / "p1_dev310_bundle.tar.gz"
            p_tar = bundle_dir / "dev310_poses.tar.gz"
            b_tar.write_bytes(b"bundle-bytes")
            p_tar.write_bytes(b"poses-bytes")
            (bundle_dir / "p1_dev310_bundle.tar.gz.sha256").write_text(f"{vdr.sha256_file(b_tar)}  p1_dev310_bundle.tar.gz\n", encoding="utf-8")
            (bundle_dir / "dev310_poses.tar.gz.sha256").write_text(f"{vdr.sha256_file(p_tar)}  dev310_poses.tar.gz\n", encoding="utf-8")

            # VM-mode bundle_manifest.json pointing to a real file
            sample_src = proj / "src_stub.py"
            sample_src.write_text("print('ok')\n", encoding="utf-8")
            bm = {
                "protocol_version": 6,
                "files": [{
                    "path": "projects/01_cofold_mlip_refinement/src_stub.py",
                    "bytes": sample_src.stat().st_size,
                    "sha256": vdr.sha256_file(sample_src),
                }],
            }
            (bundle_dir / "bundle_manifest.json").write_text(json.dumps(bm), encoding="utf-8")

            with patch.object(vdr, "PROJ_DIR", proj), patch.object(vdr, "REPO_ROOT", root), \
                 patch.object(vdr, "locked_split", return_value=(split_df, {"split_sha256": "abc"})), \
                 patch.object(vdr, "load_manifest", return_value=manifest_df):
                # 1) Local tarball PASS path
                res_local = vdr.verify(pocket_policy="run_all_620_primary_clean", require_openff=True, vm_mode=False)
                self.assertEqual(res_local["manifest_rows"], 620)
                self.assertEqual(res_local["artifact_check"]["mode"], "local_tarballs")

                # 2) VM-mode PASS path (even after outer tarballs are removed, matching Colab VM layout!)
                b_tar.unlink()
                p_tar.unlink()
                res_vm = vdr.verify(pocket_policy="run_all_620_primary_clean", require_openff=True, vm_mode=True)
                self.assertEqual(res_vm["artifact_check"]["mode"], "vm_bundle_manifest")
                self.assertEqual(res_vm["artifact_check"]["manifest_files_verified"], 1)

                # 3) Fail on invalid policy
                with self.assertRaisesRegex(RuntimeError, "Invalid --pocket-policy"):
                    vdr.verify(pocket_policy="bogus_policy", vm_mode=True)

                # 4) Fail on tampered VM file
                sample_src.write_text("print('tampered')\n", encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "integrity mismatches"):
                    vdr.verify(pocket_policy="run_all_620_primary_clean", vm_mode=True)

    def test_harmonic_tether_calculator_matches_finite_difference(self):
        try:
            import numpy as np
            from ase import Atoms
            from ase.calculators.calculator import Calculator, all_changes
        except ImportError:
            return

        class ZeroCalc(Calculator):
            implemented_properties = ["energy", "forces"]
            def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                self.results["energy"] = 0.0
                self.results["forces"] = np.zeros((len(atoms), 3), dtype=float)

        ref = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
        atoms = Atoms("CC", positions=np.array([[0.3, -0.2, 0.1], [1.5, 0.4, 0.0]]))
        calc = rp.make_harmonic_tether_ase_calculator(ZeroCalc(), [0], ref, k_kcal_a2=2.0)
        atoms.calc = calc
        e0 = atoms.get_potential_energy()
        f0 = atoms.get_forces()
        # Untethered atom 1 has zero force
        self.assertAlmostEqual(float(np.linalg.norm(f0[1])), 0.0, places=10)
        # Finite-difference check on tethered atom 0
        eps = 1e-5
        for dim in range(3):
            p = atoms.get_positions().copy()
            p[0, dim] += eps
            atoms.set_positions(p)
            ep = atoms.get_potential_energy()
            p[0, dim] -= 2 * eps
            atoms.set_positions(p)
            em = atoms.get_potential_energy()
            fd_f = -(ep - em) / (2 * eps)
            self.assertAlmostEqual(float(f0[0, dim]), float(fd_f), places=6)

    def test_unscored_prep_failed_base_poses_logged_and_non_prep_failures_still_raise(self):
        # 1) Valid pose + shared charge-prep-failed pose (mirroring dev_310 8t1q)
        ok_base = {**self.original, "target": "t_ok", "component": "c1", "pocket_class": "clean_organic", "correct": False, "pb_all_pass": False}
        ok_ref = {**ok_base, "arm": "pocket_aimnet2_tethered", "correct": True, "pb_all_pass": True}

        prep_err = "prep_failed:RuntimeError:Both OpenFF NAGL and AmberTools AM1-BCC charge assignment failed"
        pf_base = {
            **self.original, "target": "8t1q_test", "component": "c2", "pocket_class": "metal_cofactor",
            "arm": "untouched", "status": prep_err, "converged": False,
            "ost_status": "skipped_refine_failed", "pb_status": "skipped_refine_failed",
            "correct": None, "rmsd": None, "lddt_pli": None, "pb_all_pass": None,
        }
        pf_ref = {**pf_base, "arm": "pocket_aimnet2_tethered"}
        df = pd.DataFrame([ok_base, ok_ref, pf_base, pf_ref])

        scorable, unscored = separate_unscored_base_poses(df)
        self.assertEqual(len(unscored), 1)
        self.assertEqual(unscored.iloc[0]["target"], "8t1q_test")
        self.assertEqual(len(scorable), 2)

        itt = summarize_comparisons(df, per_protocol=False)
        row = itt[(itt["Arm"] == "pocket_aimnet2_tethered") & (itt["Comparator"] == "untouched")].iloc[0]
        self.assertEqual(int(row["N_Eval"]), 1)
        self.assertEqual(int(row["N_Unscored_Base"]), 1)
        self.assertEqual(int(row["Joint_Rescues"]), 1)

        ev = gate.evaluate_gate(df, "pocket_aimnet2_tethered", 5.0, True, impute_fallback=False, cohort="all")
        self.assertEqual(ev["n_pairs"], 1)
        self.assertEqual(ev["n_unscored_base"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            gate.stratified_reports(df, Path(tmp))
            self.assertTrue((Path(tmp) / "stratified_by_start_bucket.csv").is_file())

        # 2) Non-prep-failed missing score on untouched MUST still raise ValueError
        corrupted = {**ok_base, "target": "t_bad", "ost_status": "failed", "correct": None}
        df_bad = pd.DataFrame([ok_base, ok_ref, corrupted])
        with self.assertRaisesRegex(ValueError, "valid crystal score"):
            separate_unscored_base_poses(df_bad)


if __name__ == "__main__":
    unittest.main()

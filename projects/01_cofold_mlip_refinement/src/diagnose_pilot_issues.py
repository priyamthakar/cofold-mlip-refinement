"""
Controlled empirical diagnostics for Pilot Route Review Steps 1 & 3:
  1. Pinpoints the exact cause of the Boltz-2 8ppf lDDT-PLI discrepancy
     (released 0.7694 vs untouched 0.8909) by running `ost compare-ligand-structures`
     across raw CIF, flag variants, receptor-only PDB vs CIF, and neutral vs pH 7.4 SDF.
  2. Pinpoints the exact cause of `mlmm_aimnet2` covalent bond dissociation on
     8jwy (q=0), 8u7w (q=0), 7fwi (q=-1), and 8ppf (q=-6) by inspecting every OpenMM
     Force left in `createMixedSystem` and ablating:
       (A) current GBn2 + OpenMM L-BFGS
       (B) vacuum (no GBn2) + OpenMM L-BFGS
       (C) GBn2 + OpenMM L-BFGS after 20-step classical clash pre-relax (for diagnosis only)
       (D) GBn2 + ASE L-BFGS (maxstep=0.2 A)
       (E) vacuum + ASE L-BFGS (maxstep=0.2 A)
       (F) matched `classical_mm_pocket` prototype (vacuum, same free atoms as pocket_aimnet2,
           ASE L-BFGS maxstep=0.2 A)
"""

from __future__ import annotations

import json
import os
os.environ["MPLBACKEND"] = "Agg"
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from rdkit import Chem

import refine_poses as rp
import score_poses as sp


def max_bond_len(mol: Chem.Mol) -> tuple[float, str]:
    conf = mol.GetConformer()
    best_d, best_lbl = 0.0, ""
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        d = float(np.linalg.norm(np.array(conf.GetAtomPosition(i)) - np.array(conf.GetAtomPosition(j))))
        if d > best_d:
            best_d = d
            best_lbl = f"{mol.GetAtomWithIdx(i).GetSymbol()}{i}-{mol.GetAtomWithIdx(j).GetSymbol()}{j}"
    return round(best_d, 3), best_lbl


def run_ost_raw(args_list: list[str], out_json: Path) -> dict:
    cmd = ["ost", "compare-ligand-structures", *args_list, "--lddt-pli", "--rmsd", "-o", str(out_json)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    if proc.returncode != 0 or not out_json.exists():
        return {"rc": proc.returncode, "err": proc.stderr[-300:].strip()}
    data = json.loads(out_json.read_text(encoding="utf-8"))
    rmsd_list = data.get("rmsd", {}).get("assigned_scores") or []
    lddt_list = data.get("lddt_pli", {}).get("assigned_scores") or []
    return {
        "rc": 0,
        "rmsd": round(float(rmsd_list[0]["score"]), 6) if rmsd_list else None,
        "lddt_pli": round(float(lddt_list[0]["score"]), 6) if lddt_list else None,
        "n_lddt_contacts_ref": lddt_list[0].get("total_contacts") if lddt_list else None,
        "model_ligand": rmsd_list[0].get("model_ligand") if rmsd_list else None,
        "extra_lddt": {k: v for k, v in (lddt_list[0].items() if lddt_list else []) if k not in ("score",)},
    }


def diagnose_8ppf(work_dir: Path) -> dict:
    print("\n================ STEP 1: DIAGNOSE 8ppf lDDT-PLI ================", flush=True)
    help_proc = subprocess.run(
        ["ost", "compare-ligand-structures", "--help"], capture_output=True, text=True, check=False
    )
    lddt_help = [l.strip() for l in (help_proc.stdout + "\n" + help_proc.stderr).splitlines() if "lddt" in l.lower() or "contact" in l.lower()]
    print("OST lDDT-PLI help flags:", flush=True)
    for l in lddt_help:
        print("  ", l, flush=True)

    target = "8ppf__1__1.A__1.D"
    lc = "1.D"
    raw_cif = work_dir / "predictions" / "boltz2" / target / "seed-214384804_sample-0.cif"
    ref_rec = work_dir / "ground_truth" / target / "receptor.cif"
    ref_lig = work_dir / "ground_truth" / target / "ligand_files" / f"{lc}.sdf"
    ann_map = rp.load_annotations_map()
    meta = ann_map[(target, lc)]

    results = {"ost_lddt_help": lddt_help, "variants": {}}
    with tempfile.TemporaryDirectory() as td:
        tpath = Path(td)
        ph74_dir = tpath / "ph74"
        ph74_dir.mkdir(parents=True, exist_ok=True)
        # Prepare untouched pH7.4 AND neutral CCD SDFs + receptor PDB
        prep_ph74 = rp.extract_protein_and_ligand_from_cif(raw_cif, lc, meta["smiles"], meta["ccd_code"])
        modeller, off_mols, lig_idx_list, _ = rp.prepare_openmm_complex(prep_ph74["prot_pdb"], prep_ph74["mol_hs"], ph74_dir)
        _, rec_pdb, lig_sdf_ph74, _, _ = rp.write_refined_outputs(
            modeller.topology, modeller.positions, prep_ph74["mol_hs"], lig_idx_list, tpath / "out_ph74"
        )

        # Also build neutral CCD SDF directly (no dimorphite deprotonation)
        import gemmi
        doc = gemmi.cif.read_file(str(raw_cif))
        st = gemmi.make_structure_from_block(doc.sole_block())
        tmpl_ccd = rp.strip_explicit_hs_keep_stereo(Chem.MolFromSmiles(meta["smiles"]))
        raw_heavy = rp.gemmi_residue_to_rdkit_heavy(st[0]["B"][0])
        mol_ccd = Chem.AddHs(rp.match_and_transfer_coords(raw_heavy, tmpl_ccd), addCoords=True)
        lig_sdf_ccd = tpath / "lig_ccd.sdf"
        w = Chem.SDWriter(str(lig_sdf_ccd))
        w.write(mol_ccd)
        w.close()

        # Also build raw protein-only PDB (no PDBFixer, no OXT, no H)
        raw_prot_pdb = tpath / "raw_prot_only.pdb"
        raw_prot_pdb.write_text(prep_ph74["prot_pdb"], encoding="utf-8")

        variants = [
            ("1_raw_cif_default", ["-m", str(raw_cif), "-r", str(ref_rec), "-rl", str(ref_lig)]),
            ("2_raw_cif_add_mdl_contacts", ["-m", str(raw_cif), "-r", str(ref_rec), "-rl", str(ref_lig), "--lddt-pli-add-mdl-contacts"]),
            ("3_untouched_pdb_ph74_default", ["-m", str(rec_pdb), "-ml", str(lig_sdf_ph74), "-r", str(ref_rec), "-rl", str(ref_lig)]),
            ("4_untouched_pdb_ph74_add_mdl", ["-m", str(rec_pdb), "-ml", str(lig_sdf_ph74), "-r", str(ref_rec), "-rl", str(ref_lig), "--lddt-pli-add-mdl-contacts"]),
            ("5_untouched_pdb_ccd0_add_mdl", ["-m", str(rec_pdb), "-ml", str(lig_sdf_ccd), "-r", str(ref_rec), "-rl", str(ref_lig), "--lddt-pli-add-mdl-contacts"]),
            ("6_raw_prot_pdb_ccd0_add_mdl", ["-m", str(raw_prot_pdb), "-ml", str(lig_sdf_ccd), "-r", str(ref_rec), "-rl", str(ref_lig), "--lddt-pli-add-mdl-contacts"]),
            ("7_raw_cif_plus_ml_ph74_add_mdl", ["-m", str(raw_cif), "-ml", str(lig_sdf_ph74), "-r", str(ref_rec), "-rl", str(ref_lig), "--lddt-pli-add-mdl-contacts"]),
            ("8_raw_cif_no_amc", ["-m", str(raw_cif), "-r", str(ref_rec), "-rl", str(ref_lig), "--no-lddt-pli-add-mdl-contacts"]),
        ]
        for name, vargs in variants:
            res = run_ost_raw(vargs, tpath / f"{name}.json")
            results["variants"][name] = res
            print(f"  {name:34s} -> rmsd={res.get('rmsd')} lddt_pli={res.get('lddt_pli')} rc={res.get('rc')} err={res.get('err','')[:80]}", flush=True)
    return results


def diagnose_mlmm(work_dir: Path) -> dict:
    import openmm
    from openmm import app, unit
    from openmmforcefields.generators import SystemGenerator
    from openmmml import MLPotential
    from ase import Atoms
    from ase.calculators.calculator import Calculator, all_changes
    from ase.constraints import FixAtoms
    from ase.optimize import LBFGS

    print("\n================ STEP 3: DIAGNOSE mlmm_aimnet2 BOND BREAKAGE ================", flush=True)
    ann_map = rp.load_annotations_map()
    cases = [
        ("boltz2", "8jwy__1__1.A__1.B", "1.B", 1794903197, 0),
        ("boltz2", "8u7w__1__1.A__1.C", "1.C", 520136441, 0),
        ("boltz2", "7fwi__1__1.A__1.D", "1.D", 2673744740, 0),
        ("boltz2", "8ppf__1__1.A__1.D", "1.D", 214384804, 0),
    ]

    class OpenMMASECalc(Calculator):
        implemented_properties = ["energy", "forces"]
        def __init__(self, context):
            super().__init__()
            self.ctx = context
        def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            pos_nm = atoms.get_positions() * 0.1
            self.ctx.setPositions([openmm.Vec3(float(x), float(y), float(z)) for x, y, z in pos_nm] * unit.nanometer)
            st = self.ctx.getState(getEnergy=True, getForces=True)
            e_kj = st.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
            f_kj_nm = st.getForces(asNumpy=True).value_in_unit(unit.kilojoules_per_mole / unit.nanometer)
            self.results["energy"] = float(e_kj) / 96.48533212
            self.results["forces"] = np.asarray(f_kj_nm, dtype=float) / 964.8533212

    out_all = {}
    for model, target, lc, seed, sample in cases:
        print(f"\n--- Case: {model} {target} ---", flush=True)
        cif_path = work_dir / "predictions" / model / target / f"seed-{seed}_sample-{sample}.cif"
        meta = ann_map[(target, lc)]
        with tempfile.TemporaryDirectory() as td:
            tpath = Path(td)
            prep = rp.extract_protein_and_ligand_from_cif(cif_path, lc, meta["smiles"], meta["ccd_code"])
            modeller, off_mols, lig_idx_list, qm = rp.prepare_openmm_complex(prep["prot_pdb"], prep["mol_hs"], tpath)
            lig_idxs = lig_idx_list[0]
            lig_set = set(lig_idxs)
            charge = int(Chem.GetFormalCharge(prep["mol_hs"][0]))
            pos_a0 = np.array([list(p.value_in_unit(unit.angstrom)) for p in modeller.positions], dtype=float)
            ref_lig_xyz = pos_a0[lig_idxs].copy()

            def eval_mol_from_pos_a(pos_a: np.ndarray) -> tuple[float, str, float]:
                m = Chem.Mol(prep["mol_hs"][0])
                conf = m.GetConformer()
                for li, gi in enumerate(lig_idxs):
                    conf.SetAtomPosition(li, (float(pos_a[gi, 0]), float(pos_a[gi, 1]), float(pos_a[gi, 2])))
                mb, lbl = max_bond_len(m)
                heavy_local = [i for i in range(m.GetNumAtoms()) if m.GetAtomWithIdx(i).GetAtomicNum() > 1]
                heavy_global = [lig_idxs[i] for i in heavy_local]
                rmsd_self = float(np.sqrt(np.mean(np.sum((pos_a[heavy_global] - pos_a0[heavy_global]) ** 2, axis=1))))
                return mb, lbl, round(rmsd_self, 3)

            # Inspect forces in GBn2 mixed system on first case
            sg_gb = SystemGenerator(
                forcefields=["amber/ff14SB.xml", "implicit/gbn2.xml"],
                small_molecule_forcefield="openff-2.2.0",
                molecules=[off_mols[0]],
                forcefield_kwargs={"constraints": None},
                nonperiodic_forcefield_kwargs={"nonbondedMethod": app.NoCutoff},
            )
            sg_vac = SystemGenerator(
                forcefields=["amber/ff14SB.xml"],
                small_molecule_forcefield="openff-2.2.0",
                molecules=[off_mols[0]],
                forcefield_kwargs={"constraints": None},
                nonperiodic_forcefield_kwargs={"nonbondedMethod": app.NoCutoff},
            )
            pot = MLPotential("aimnet2")

            if target == "8jwy__1__1.A__1.B":
                mm_gb0 = sg_gb.create_system(modeller.topology)
                mix_gb0 = pot.createMixedSystem(modeller.topology, mm_gb0, lig_idxs, interpolate=False, charge=charge)
                print("  Forces in GBn2 mix_sys:", [(i, type(f).__name__, f.getName()) for i, f in enumerate(mix_gb0.getForces())], flush=True)
                for f in mix_gb0.getForces():
                    if isinstance(f, openmm.CustomGBForce):
                        p0 = f.getParticleParameters(lig_idxs[0])
                        print(f"  CustomGBForce particle params on lig atom 0 (idx {lig_idxs[0]}): {p0}", flush=True)

            case_res = {}
            plat = openmm.Platform.getPlatformByName("CUDA")

            def run_omm(label, sys_obj):
                try:
                    rp.add_restraints(sys_obj, modeller.topology, modeller.positions, lig_set, k_kcal=5.0)
                    integ = openmm.LangevinMiddleIntegrator(300 * unit.kelvin, 1.0 / unit.picosecond, 0.001 * unit.picosecond)
                    sim = app.Simulation(modeller.topology, sys_obj, integ, plat)
                    sim.context.setPositions(modeller.positions)
                    e0 = float(sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole))
                    sim.minimizeEnergy(tolerance=1.0 * unit.kilojoules_per_mole / unit.nanometer, maxIterations=3000)
                    st = sim.context.getState(getPositions=True, getEnergy=True, getForces=True)
                    pos_a = np.array([list(p.value_in_unit(unit.angstrom)) for p in st.getPositions()], dtype=float)
                    mb, lbl, dr = eval_mol_from_pos_a(pos_a)
                    case_res[label] = {"max_bond_a": mb, "bond": lbl, "lig_shift_a": dr, "e0": round(e0, 1)}
                    print(f"  {label:30s} -> max_bond={mb:.2f} A ({lbl}), lig_shift={dr:.3f} A, e0={e0:.1f}", flush=True)
                except Exception as exc:
                    case_res[label] = {"error": f"{type(exc).__name__}:{exc}"}
                    print(f"  {label:30s} -> ERROR: {type(exc).__name__}:{exc}", flush=True)

            # A: Baseline GBn2 + OpenMM L-BFGS
            mm_gb = sg_gb.create_system(modeller.topology)
            mix_gb = pot.createMixedSystem(modeller.topology, mm_gb, lig_idxs, interpolate=False, charge=charge)
            run_omm("A_mlmm_gbn2_ommLBFGS", mix_gb)

            # B: Vacuum (no GBn2) + OpenMM L-BFGS
            mm_vac = sg_vac.create_system(modeller.topology)
            mix_vac = pot.createMixedSystem(modeller.topology, mm_vac, lig_idxs, interpolate=False, charge=charge)
            run_omm("B_mlmm_vac_ommLBFGS", mix_vac)

            # C: GBn2 with CustomGBForce ligand charges zeroed + OpenMM L-BFGS
            mm_gb_zero = sg_gb.create_system(modeller.topology)
            mix_gb_zero = pot.createMixedSystem(modeller.topology, mm_gb_zero, lig_idxs, interpolate=False, charge=charge)
            for f in mix_gb_zero.getForces():
                if isinstance(f, openmm.CustomGBForce):
                    for li in lig_idxs:
                        params = list(f.getParticleParameters(li))
                        params[0] = 0.0  # zero GB charge on ML atoms
                        f.setParticleParameters(li, params)
            run_omm("C_mlmm_gbn2_noGBq_ommLBFGS", mix_gb_zero)

            # D: GBn2 + ASE L-BFGS (maxstep=0.2 A) on pocket+lig free (same free atoms as pocket_aimnet2!)
            atoms_all = list(modeller.topology.atoms())
            pocket_res_ids = {
                a.residue.index for a in atoms_all
                if a.index not in lig_set and a.element is not None and a.element.symbol != "H"
                and float(np.linalg.norm(ref_lig_xyz - pos_a0[a.index], axis=1).min()) <= 5.0
            }
            bb_names = {"N", "CA", "C", "O"}
            fix_indices = [
                a.index for a in atoms_all
                if a.index not in lig_set and (a.residue.index not in pocket_res_ids or a.name in bb_names)
            ]

            def run_ase_omm(label, sys_obj):
                try:
                    integ = openmm.VerletIntegrator(0.001 * unit.picosecond)
                    ctx = openmm.Context(sys_obj, integ, plat)
                    syms = [a.element.symbol if a.element is not None else "C" for a in atoms_all]
                    ase_at = Atoms(symbols=syms, positions=pos_a0.copy())
                    ase_at.set_constraint(FixAtoms(indices=fix_indices))
                    ase_at.calc = OpenMMASECalc(ctx)
                    opt = LBFGS(ase_at, maxstep=0.2, logfile=None)
                    conv = bool(opt.run(fmax=0.05, steps=300))
                    pos_a = ase_at.get_positions()
                    mb, lbl, dr = eval_mol_from_pos_a(pos_a)
                    case_res[label] = {"max_bond_a": mb, "bond": lbl, "lig_shift_a": dr, "conv": conv}
                    print(f"  {label:30s} -> max_bond={mb:.2f} A ({lbl}), lig_shift={dr:.3f} A, conv={conv}", flush=True)
                    del ctx, integ
                except Exception as exc:
                    case_res[label] = {"error": f"{type(exc).__name__}:{exc}"}
                    print(f"  {label:30s} -> ERROR: {type(exc).__name__}:{exc}", flush=True)

            mm_gb2 = sg_gb.create_system(modeller.topology)
            mix_gb2 = pot.createMixedSystem(modeller.topology, mm_gb2, lig_idxs, interpolate=False, charge=charge)
            run_ase_omm("D_mlmm_gbn2_pocketASE", mix_gb2)

            mm_vac2 = sg_vac.create_system(modeller.topology)
            mix_vac2 = pot.createMixedSystem(modeller.topology, mm_vac2, lig_idxs, interpolate=False, charge=charge)
            run_ase_omm("E_mlmm_vac_pocketASE", mix_vac2)

            # F: Matched classical_mm_pocket prototype (vacuum, exact same free atoms & ASE LBFGS maxstep=0.2)
            mm_vac3 = sg_vac.create_system(modeller.topology)
            run_ase_omm("F_classical_mm_pocket_vacASE", mm_vac3)

            # G: Matched classical_mm_pocket with GBn2 (same free atoms & ASE LBFGS maxstep=0.2)
            mm_gb3 = sg_gb.create_system(modeller.topology)
            run_ase_omm("G_classical_mm_pocket_gbASE", mm_gb3)

            out_all[f"{model}_{target}"] = case_res
    return out_all


def main():
    work_dir = rp.PROJ_DIR / "work" / "pilot_dev40"
    r1 = diagnose_8ppf(work_dir)
    r2 = diagnose_mlmm(work_dir)
    out = {"diagnose_8ppf": r1, "diagnose_mlmm": r2}
    out_p = work_dir / "diagnostic_8ppf_mlmm.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\n[OK] Saved diagnostic report to {out_p}", flush=True)


if __name__ == "__main__":
    main()

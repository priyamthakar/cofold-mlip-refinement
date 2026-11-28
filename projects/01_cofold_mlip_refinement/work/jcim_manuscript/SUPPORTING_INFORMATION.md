# Supporting Information

**Why Local Physics Refinement Rarely Rescues Co-Folded Protein–Ligand Poses: A 7-Arm Comparative Ablation of Classical MM, ML/MM, and Universal MLIPs Across Boltz-2 and Protenix**

**Public Code & Reproducibility Release:** `https://github.com/priyamthakar/cofold-mlip-refinement` (release tag `v1.0.1`, MIT License)  
**Upstream Benchmark Dataset:** Runs N' Poses v6 (`doi:10.5281/zenodo.18366081`, Jan 25, 2026, CC BY 4.0; AlphaFold 3 excluded)

---

## Section S1. Standalone Reproducibility & Verification Guide

All statistical tables, provenance locks, raw OpenStructure JSONs (`3,538` files), persisted CPU baseline SDFs (`428` files), refinement logs (`refinement_log.jsonl`), unit tests (`30/30`), and 300-DPI figures are archived directly in the GitHub release (`v1.0.1`).

### S1.1 Verification from GitHub Tag `v1.0.1`

The checksum check requires Python. The unit tests also require the analysis dependencies documented in `environment_pip_freeze.txt`. Once those dependencies are installed, both checks use the tagged repository files without a benchmark download.
```bash
git clone --branch v1.0.1 --single-branch https://github.com/priyamthakar/cofold-mlip-refinement.git
cd cofold-mlip-refinement

# 1. Verify all 4,000+ SHA-256 digests (frozen Protocol v6 + V4 manifest + 3,538 OST JSONs + 428 CPU SDFs)
python verify_release_hashes.py

# 2. Run all 30 unit tests (17 frozen Protocol v6 pipeline tests + 13 post-audit tests)
python -m unittest discover -s projects/01_cofold_mlip_refinement/src -p "test_*.py" -v
```

The standalone provenance test checks target, PDB ID, component, and CCD overlap from the released files. It reads the SMILES, scaffold, and release-date results from `provenance_verification.json` when upstream annotations are absent.

### S1.2 Full Upstream Regeneration Scope & Omitted Multi-GB Coordinate Trees
- **Protocol v6.2 regeneration.** The archived per-copy OST scores and JSONs, v6.2 tables, and same-copy sensitivity outputs are available at the tag. `ost_rescore_per_copy.py --apply-v62` rewrites derived files, rebuilds `per_copy_ost_json_sha256.json`, and runs same-copy PoseBusters checks. Run it in a separate working copy after restoring the required prepared receptor and ligand coordinates and ground-truth structures.
- **Upstream external inputs:** Full re-execution of `src/jcim_post_audit_suite.py` (live `annotations.csv` / `inputs.json` / `ground_truth/` inspection) requires downloading Runs N' Poses v6 (`doi:10.5281/zenodo.18366081`) into `data/runs_n_poses_v6/`.
- **Omitted multi-GB full-protein PDB trees:** Refined full-protein complex PDB directories (`work/test_86_locked/refined/` and `colab_runs/dev_310_v6/results/work/dev_310/refined/`, `4,274/4,274` development structures) exceed GitHub repository size limits and are omitted from Git. Every quantitative endpoint, crystal score, PoseBusters verdict, strain value, and CPU baseline coordinate (`428` SDFs) needed to independently audit every table and figure is included directly in the repository.
- **Runtime environment split:** `work/jcim_manuscript/environment_pip_freeze.txt` locks the Windows post-audit analysis environment; Linux Colab GPU refinement and `OpenStructure 2.12.0` (`--lddt-pli-add-mdl-contacts`) environments are documented in `colab_test86_run.sh`, `colab_ost_per_copy.sh`, `cpu_baselines_ost_meta.json`, and `per_copy_ost_meta.json`.

---

## Section S2. Complete Mapping of Supporting Tables & Data Artifacts

Every table and sensitivity analysis cited in the Main Text maps 1-to-1 to a SHA-256-locked file in `projects/01_cofold_mlip_refinement/work/jcim_manuscript/` (verified by `post_audit_manifest.json` and `verify_release_hashes.py`):

| SI Table / Artifact | Repository File (`work/jcim_manuscript/...`) | Scope & Key Verified Quantities |
|---|---|---|
| **Table S1** | `provenance_verification.json` & `historical_frozen_v6_primary.json` | Frozen Protocol v6 payload SHA-256 `21db0cf5...`, `7/7` frozen `src/*.py` SHA-256 intact, `0` dev/holdout overlap across all 6 audited split keys (target, PDB ID, component, CCD, canonical SMILES, Bemis–Murcko scaffold), and the historical Protocol v6 primary result (`50/113 → 53/113`, `44.25% → 46.90%`, `p₂ = 0.2500`, `raw_net = 0`). |
| **Table S2** | `gt_pocket_class_audit.csv` & `gt_pocket_adjudication_table.csv` | Model-independent chemically adjudicated target inventory across all `396/396` targets (`1,390` provenance entities: `583` GT SDF, `767` `inputs.json`, `40` receptor PTM/HETATM records). Dev (`310` total / `309` scorable): `178` clean organic, `23` homomultimer clean (`201` GT-clean), `66` metal cofactor (incl. prep-failed `8t1q`), `38` organic cofactor, `5` inorganic ion cofactor. Holdout (`86`): `51` clean organic, `5` homomultimer clean (`56` GT-clean), `17` metal cofactor, `11` organic cofactor, `2` inorganic ion cofactor (`8fwz` `PO4`, `8sqg` `BCT`). |
| **Table S3** | `multicopy_erratum_audit.csv`, `single_copy_chimera_audit.csv`, `per_copy_ost_scores.csv` | Protocol v6.1 multi-copy filename correction (`397` rows: `277` dev, `120` holdout) and Protocol v6.2 per-copy single-SDF `OpenStructure 2.12.0` rescoring (`1,836` total calls: `1,122` dev GPU + `534` holdout GPU + `160` CPU + `20` parity checks at `max |ΔRMSD| = 0.00000000 Å`). Resolves `120` dev (`3` flips; gate winner unchanged `0.07079` vs `0.06923`), `47` holdout GPU (`1` raw flip on `mlmm_aimnet2_pocket protenix:8hyp`, `0` Joint flips), and `18` CPU chimeras (`0` flips); smallest multi-copy RMSD gap `0.00010586 Å` (`0` ties `<10⁻⁹ Å`). |
| **Table S4** | `same_copy_trajectory_audit.csv` | Matched same-physical-copy trajectory audit (`285` rows) holding copy index fixed to `untouched`'s `c_base*` (`11/36` MM, `17/37` AIMNet2, `3/38` CPU lig-only, `0/38` CPU H-only copy switches across `38` multi-copy holdout pose keys / `24` targets). Reproduces identical counts (`0` raw rescues; `1/2/0/1` `dock` raw regressions; `12/10/1/8` `dock` rescues; `10/8/1/7` `redock` rescues). |
| **Table S5** | `component_inference_summary.csv` | Unconditional (six refinement arms vs. `untouched`, `90` rows) and gated (`46` rows) Intention-to-Treat (ITT) results across all reported development and holdout cohorts, with exact component-level permutation *p*-values, 10,000-replicate component-clustered bootstrap 95% CIs (pose-weighted & equal-component), and full-precision Holm–Bonferroni adjustments (`p_holm6` for unconditional arms; `p_holm_cohort`, `p_holm_trig16`, `p_holm_all32` for gated rows). |
| **Table S6** | `gate_head_to_head_table.csv` & `arm_to_arm_contrasts.csv` | Complete gated head-to-head table (`redock` & post-hoc exploratory `pb_dock_fail_assigned_copy`) with exact full-precision Holm adjustments (`p_holm_cohort`, `p_holm_trig16`, `p_holm_all32`) and direct paired component-level contrasts (`classical_mm_pocket_tethered` minus `pocket_aimnet2_tethered`; unconditional holdout all-pose Joint `+1.74 pp`, `p₂ = 0.500`). |
| **Table S7** | `holdout_dock_pb_and_cpu_baselines.csv` & `cpu_baselines_summary.csv` | Pose-by-pose (`N = 172`) assigned-copy `PoseBusters(config="dock")`, heavy-atom vdW clash ratios (`20/20` confirmed `< 0.75`, range `0.4658–0.7496`, `0/20` cleared by H-only relaxation), persisted CPU baseline metrics (`428` SDFs), per-copy OST crystal scores, and parallel 4-method `p_holm4` comparisons. `cpu_baselines_summary.csv` also provides the per-protocol gated `dock` raw-accuracy net count (`gated_raw_acc_net_pp`). |
| **Table S8** | `dock_failure_code_transitions.csv` & `rescue_overlap_audit.csv` | Exact before/after failure-code transition ledger across all `39` holdout `dock` failures (`20` protein-distance clashes, `24` ligand-geometry flags, `5` overlap) and pose/component intersection matrices (`6/12` = `50.0%` CPU lig-only vs GPU MM; `6/10` = `60.0%` vs GPU AIMNet2; `9/13` GPU–GPU union). |
| **Table S9** | `crystal_free_all_copy_dock_sensitivity.csv` | Crystal-free all-copy `dock` sensitivity (`any_copy_dock_fail` trigger & `all_copies_dock_pass` PB validity using zero crystal input). Exact same `39/172` poses trigger; identical gated paired Joint rescues (`+1/+8/+12/+10`), `p₂`, and `raw_net`; crystal-free `all_copies_dock_pass` (ITT) shifts from `77.33%` to `79.07%` (H-only), `74.42%` (lig-only), `98.84%` (GPU MM), and `96.51%` (GPU AIMNet2). |
| **Table S10** | `strain_summary_and_matched_sensitivity.csv` | Model-specific AIMNet2 relaxation strain across all 7 arms (`dev_310` & `test_86_locked`) with available denominators (`n=613/617` dev, `n=170/170` holdout), matched intersection (`n=612` dev: `30.24` vs `11.65` [`2.60×`]; `n=168` holdout: `26.02` vs `7.53` [`3.46×`]), and per-copy converged-relaxation sensitivity (`n=500` dev: `25.94` vs `8.85` kcal/mol; `n=155` holdout: `25.31` vs `7.34` kcal/mol). |
| **Table S11** | `element_coverage_and_failures.csv` & `arm_failure_breakdown.csv` | Complete element counts across all `396` target ligands (`792` planned runs/arm; `C=396, H=396, O=376, N=369, P=104, S=88, F=78, Cl=68, Br=15, B=1, I=1, Si=1`) and strictly separated failure counts: shared charge-prep (`2/792`: `8t1q`), OpenFF valence parameterization (`6/790`: `8am2`, `8i2u`, `8jg8` vs `0/790` full-pocket AIMNet2), and non-convergence (`1` tethered MM vs `3` tethered AIMNet2). |
| **Table S12** | `five_pose_and_boltz1x_baseline.csv` | Multi-sample Best-of-5 oracle upper bounds on `dev_310` and `test_86_locked` for Boltz-2 (`+9.30 pp` holdout, `86/86` 5-pose), Protenix (`+6.98 pp`, `86/86`), and Boltz-1x (`+9.52 pp`, `84` targets / `75` complete 5-pose pools; separate published per-target archive PB `84.52%` `redock` / `85.71%` `dock`). |

---

## Section S3. Model-Specific AIMNet2 Relaxation Strain & Converged Sensitivity (Full Table S10)

| Phase | Arm | Available `n` | Median Strain (IQR, kcal/mol) | Matched `n` | Matched Median (kcal/mol) | Converged-Relax `n` | Converged-Relax Median (kcal/mol) |
|---|---|---:|---|---:|---:|---:|---:|
| `dev_310` | `untouched` | 618 | 29.11 (16.16–60.67) | 612 | 29.11 | 500 | 22.37 |
| `dev_310` | `classical_mm` | 607 | 30.00 (19.56–110.15) | 605 | 30.00 | 497 | 26.61 |
| `dev_310` | `classical_mm_pocket` | 605 | 31.40 (20.44–95.41) | 603 | 31.40 | 492 | 26.57 |
| `dev_310` | `classical_mm_pocket_tethered` | 613 | 30.32 (19.74–89.77) | 612 | 30.24 | 500 | 25.94 |
| `dev_310` | `mlmm_aimnet2_pocket` | 597 | 7.40 (3.14–19.23) | 595 | 7.40 | 486 | 5.62 |
| `dev_310` | `pocket_aimnet2` | 617 | 11.86 (5.69–34.76) | 612 | 11.77 | 500 | 9.23 |
| `dev_310` | `pocket_aimnet2_tethered` | 617 | 11.66 (5.40–34.83) | 612 | 11.65 | 500 | 8.85 |
| `test_86_locked` | `untouched` | 172 | 25.18 (16.04–47.54) | 168 | 24.97 | 155 | 23.51 |
| `test_86_locked` | `classical_mm` | 167 | 24.28 (19.18–31.98) | 165 | 24.28 | 153 | 23.66 |
| `test_86_locked` | `classical_mm_pocket` | 169 | 27.26 (20.26–35.25) | 167 | 27.26 | 154 | 26.02 |
| `test_86_locked` | `classical_mm_pocket_tethered` | 170 | 26.02 (19.01–34.71) | 168 | 26.02 | 155 | 25.31 |
| `test_86_locked` | `mlmm_aimnet2_pocket` | 169 | 5.50 (3.40–9.36) | 167 | 5.55 | 154 | 5.41 |
| `test_86_locked` | `pocket_aimnet2` | 169 | 8.03 (5.26–13.09) | 167 | 8.03 | 154 | 7.66 |
| `test_86_locked` | `pocket_aimnet2_tethered` | 170 | 7.53 (4.99–13.38) | 168 | 7.53 | 155 | 7.34 |

*Note: All strain energies are evaluated with AIMNet2's own internal relaxation diagnostic (`aimnet2_wb97m_d3_0.pt`) and represent a model-specific internal relaxation diagnostic rather than an independent quantum-mechanical validation. Converged-relaxation filtering requires `aimnet2_relax_converged == True` for the selected copy across `untouched`, `classical_mm_pocket_tethered`, and `pocket_aimnet2_tethered`.*

---

## Section S4. Independent Adversarial Audit Trail (Rounds 1–5)

All five rounds of independent adversarial audits and the point-by-point resolution ledger are preserved verbatim in the repository:
- Round 1 (`projects/01_cofold_mlip_refinement/audit_2026-11-25/`): `AUDIT_BRIEF.md`, `AUDIT_SONNET55.md`, `AUDIT_NEON.md`, `AUDIT_SOL62.md` (`35` items addressed).
- Rounds 2–5 (`projects/01_cofold_mlip_refinement/audit_2026-11-26/`): `PEER_REVIEW_SOL62_JCIM_V2.md`, `PEER_REVIEW_NEON_JCIM_V3.md`, `PEER_REVIEW_SOL62_JCIM_V4_FINAL.md`, `PEER_REVIEW_SOL62_JCIM_V5_SIGNOFF.md`.
- Resolution Ledger: `projects/01_cofold_mlip_refinement/work/jcim_manuscript/AUDIT_RESOLUTION_MATRIX.md`.

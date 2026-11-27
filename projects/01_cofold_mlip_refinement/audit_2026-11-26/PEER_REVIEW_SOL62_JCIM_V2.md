# Independent Adversarial Peer Review — JCIM V2

**Review date:** 2026-11-26  
**Scope:** Complete read-only audit of the post-audit manuscript, code, frozen provenance, raw CSVs, split/annotation data, prior audits, and five generated PNG figures in `E:\JCIM\projects\01_cofold_mlip_refinement`.  
**Reviewer:** Hostile Reviewer #2 / Associate Editor review.

## 1. JCIM Editorial Decision & Publishability Verdict

**Decision: Reject in the present form.** The project is unusually transparent and contains a potentially publishable negative/diagnostic result, but the claimed post-audit prospective evidence is not yet reliable enough for Q1 JCIM. The manuscript currently combines a post-hoc gate, an unverified CPU crystal-accuracy claim, an incorrect CPU/GPU rescue-overlap statement, a raw-accuracy bookkeeping error, and ground-truth cohort classification that can mislabel distinct ligands as homomultimers. These are validity defects, not presentation issues.

For Q1 JCIM, the present chance is effectively reject. A substantially corrected, preregistered, independently rescored negative/diagnostic paper could become viable after reanalysis and external validation. A Q2 venue might consider a major-revision version after the numerical and prospective-validity defects are repaired, but the current package still requires major revision and new verification.

The frozen seven-file SHA-256 chain, split checks, headline untouched/refined tables, and 21 tests do pass. Those checks establish provenance and software consistency. They do not establish that the CPU baseline preserved crystal RMSD/LDDT, that the new `dock` gate was prospective, or that every cohort label is chemically correct.

## 2. Ranked Findings

### Critical findings

#### C1. The CPU ligand-only baseline reuses untouched crystal accuracy after moving heavy atoms

**Evidence:** `src/jcim_post_audit_suite.py:907-923`, especially `acc_col="untouched_correct"` for the CPU arms and `final_acc = np.where(trig, acc_c, u_acc)`. The code never recomputes crystal RMSD or LDDT-PLI for the ligand-only MMFF94s product. The eight claimed CPU joint rescues in `work/jcim_manuscript/holdout_dock_pb_and_cpu_baselines.csv` are therefore counted as accurate solely because `untouched_correct` is copied.

**Independent recomputation:** The eight rows are `8br5`, `8hx4`, `8hxh`, `8hym`, `8hyp`, `8i2u`, `8j3c`, and `8qel`. Their heavy-atom RMSD shifts are 0.2816, 0.4159, 0.4531, 0.2588, 0.4418, 0.3406, 0.3135, and 0.2726 Å. Median shift is **0.3271 Å**, mean **0.3472 Å**, range **0.2588–0.4531 Å**. This is far above the claimed “identity-preserving” logic used for the CPU rescue count.

I regenerated the ligand-only tethered MMFF94s coordinates locally and aligned them to each ground-truth ligand using an element-constrained heavy-atom MCS. This independent coordinate check gives approximate refined ligand RMSDs of **0.760, 1.685, 0.443, 1.762, 1.234, 1.173, 1.729, and 1.153 Å**, versus the official untouched RMSDs **0.335, 1.377, 0.408, 0.515, 1.847, 1.069, 0.559, and 1.328 Å**. Six of eight increase, with median approximate change **+0.206 Å**. This is an MCS/Kabsch diagnostic, not a substitute for OpenStructure, and it demonstrates why the official crystal scorer must be rerun. The candidate CPU SDFs are temporary and are deleted by the worker, so exact post-CPU OST RMSD/LDDT cannot be independently reproduced from the released CSV.

**Why a JCIM referee will reject it:** A gated “rescue” endpoint is invalid when the candidate is not rescored against the crystal. The baseline may repair a geometry flag while moving a previously correct ligand across the RMSD or LDDT threshold. The manuscript's `16/39`, `50.58%`, and `8/12` CPU conclusions are therefore unverified.

**Required fix:** Persist every CPU output SDF, rerun the same OpenStructure RMSD/LDDT-PLI scorer and exact assigned-copy logic used by `score_poses.py`, recompute `correct`, raw accuracy, and all gated statistics, and release the per-pose artifacts and hashes. Do not reuse `untouched_correct` for any coordinate-changing arm.

#### C2. “Captures 8/12 GPU rescues” is an unsupported and numerically false overlap claim

**Evidence:** `JCIM_MANUSCRIPT_DRAFT.md:17,123,131` and `AUDIT_RESOLUTION_MATRIX.md:14` state that ligand-only CPU captures `8/12` GPU Joint rescues. `jcim_post_audit_suite.py:925-943` computes each arm's rescue count independently. It never computes a set intersection.

**Independent recomputation:** Using the exact pose keys in `holdout_dock_pb_and_cpu_baselines.csv`, CPU ligand-only rescues are 8 and GPU classical tethered rescues are 12, but their intersection is **6/12**, not 8/12. The overlap with GPU AIMNet2 rescues is 7/11. The statement confuses the CPU rescue count with the intersection.

**Why it matters:** The paper's mechanistic conclusion that two-thirds of GPU rescues are purely intra-ligand repairs is not supported by the released implementation. It also overstates the justification for a CPU replacement.

**Required fix:** Compute and publish the exact pose-key intersection, union, and per-component overlap. Rewrite the claim using the corrected overlap and only after C1's crystal rescoring is complete.

#### C3. The new crystal-blind `dock` gate is post-hoc holdout analysis, not a pre-specified confirmatory gate

**Evidence:** `work/dev_310/frozen_gate_config.json` freezes a `redock`-based gate with `cohort_filter: clean_pockets`, `endpoint: joint_acc_pb`, and `trigger_on_pb_fail: true`. It contains no `dock` gate configuration or `dock` threshold. The post-audit code adds the `dock` gate only in `jcim_post_audit_suite.py:1051-1087`, after the prior audits had already inspected the locked holdout's redock failures and identified crystal leakage. `AUDIT_RESOLUTION_MATRIX.md:12` explicitly describes installing PoseBusters 0.6.5 and running the new 860 evaluations as the remediation.

**Why a JCIM referee will reject it:** The manuscript labels the `dock` results “confirmatory” and elevates `p=0.0156`/`0.0312` despite the gate definition and holdout trigger set being chosen after seeing the locked holdout. The fact that `dock` is crystal-blind at scoring time does not make its selection prospective. This is post-hoc holdout reuse.

**Required fix:** Reclassify every `dock` result as exploratory, remove “confirmatory” and deployment-default language, and report it with selection-adjusted interpretation. A genuinely confirmatory result requires a new untouched validation set whose gate, PoseBusters version/configuration, outcome, and multiplicity family are frozen before access.

#### C4. The “significant” dock p-values are not multiplicity-controlled across the reported gate family

**Evidence:** `jcim_post_audit_suite.py:1012-1015` applies Holm–Bonferroni only to the six unconditional arms. Gate rows at `:1018-1087`, including redock and dock policies across five cohorts and two arms, receive `joint_comp_perm_p2_holm6 = NaN`. The manuscript still presents the dock all-pose p-values as significant (`JCIM_MANUSCRIPT_DRAFT.md:16,110,113,145`).

**Independent table count:** `gate_head_to_head_table.csv` contains 42 rows, and `component_inference_summary.csv` contains 126 rows. The reported dock and redock gated hypotheses are outside the only family that is Holm-corrected.

**Required fix:** Declare the confirmatory family before analysis, include all gate/arm/cohort endpoints selected for inference, apply a prespecified correction, and report both raw and adjusted p-values. Until then, call the values nominal/exploratory.

#### C5. `gt_pocket_class` can label distinct ligands or buffer/cofactor mixtures as `homomultimer_clean`

**Evidence:** `jcim_post_audit_suite.py:229-251` sets `n_input_ligs = len(inputs_entry["smiles"])` and assigns `homomultimer_clean` whenever `n_input_ligs > 1`, without checking whether those inputs are identical copies of the query ligand. The SDF scan only counts additional files and identical query-SMILES copies (`:206-227`). It does not classify distinct input organics as `organic_cofactor`, and it does not inspect hetero residues in the ground-truth receptor structure.

**Independent examples:** `gt_pocket_class_audit.csv` labels `8b5s` (`inputs.json` CCDs `UDP, UPG`), `8i1o` (`ADP, ADX, ADX`), `8r42` (`HSR-HSR, HSR-HSR, XUC`), and `9eun` (`SAM, EDO, MGP`) as `homomultimer_clean`, while each ground-truth `ligand_files` directory contains only one SDF. These are not demonstrated homomultimer copies. The audit contains 37 such `homomultimer_clean` targets.

**Why it matters:** The claimed 58/28 holdout clean/cofactor denominators can be chemically wrong. This directly affects the primary cohort, subgroup p-values, and the claim that model-dependent cohort discordance was resolved.

**Required fix:** Define the query ligand by exact CCD/instance and canonical graph identity. Classify every additional input by identity and chemistry, distinguish identical copies from distinct organic cofactors, and inspect ground-truth receptor HETATM records for metals, modified residues, ions, and cofactors. Provide a per-target adjudication table with source path, CCD, element set, identity match, and final class.

### Major findings

#### M1. CPU summary and gate head-to-head table disagree on raw accuracy for classical tethered MM

**Evidence:** `cpu_baselines_summary.csv` reports `gated_raw_acc_net = -2` for `gpu_classical_mm_pocket_tethered`. `gate_head_to_head_table.csv` reports `raw_net = -1` for the all-pose `pb_dock_gate:classical_mm_pocket_tethered` row. The discrepancy is caused by `jcim_post_audit_suite.py:917-923`: failed classical refinements are encoded as `mm_teth_correct=False` in the CPU table, whereas `evaluate_policy_rows()` at `:433-450` performs ITT fallback to the untouched pose.

**Independent rows:** The two affected raw-correct dock-triggered poses are Protenix `8hx4` and `8i2u`. `8i2u` is a classical parameterization failure. Under ITT it must retain untouched accuracy, so the head-to-head `-1` is the consistent value. The CPU summary's `-2` is not.

**Required fix:** Use one shared policy evaluator for CPU and GPU arms. Encode failure as ITT fallback, report PP separately, and add a test asserting equality of raw-net values across summary and head-to-head tables.

#### M2. The new dock result is not independent of the structural “zero joint regressions” tautology

**Evidence:** `jcim_post_audit_suite.py:919-924` triggers only where untouched dock PB fails and defines the joint endpoint as dock PB pass plus raw accuracy. Any pose already passing the endpoint is never refined. Therefore `joint_regressions == 0` remains structural under dock exactly as under redock. The manuscript correctly notes this for redock, but `JCIM_MANUSCRIPT_DRAFT.md:113,145` still frames the dock p-values and “minimal drift” as prospective success without making the same tautology central to the dock result.

**Required fix:** Treat dock joint gain as a PB-repair estimand only. Make raw crystal accuracy and continuous RMSD/LDDT changes co-primary, and do not use “zero regressions” as safety evidence.

#### M3. All dock-gate effect sizes are vulnerable to the stripped-receptor flaw

**Evidence:** `refine_poses.py` is frozen and strips non-protein residues before receptor writing. The manuscript acknowledges `0/59` cofactor receptors retained (`JCIM_MANUSCRIPT_DRAFT.md:47,155`), but the new dock PB run still scores the stripped receptor. The dock check therefore cannot assess metal/cofactor proximity when those atoms are absent.

**Required fix:** Exclude cofactor/metal targets from physical-validity claims until retained, parameterized receptor/cofactor structures are scored, or provide a separate explicitly apo-only analysis with no cofactor generalization.

#### M4. The primary pre-specified holdout result remains null, while the post-hoc pooled dock result is headline evidence

**Evidence:** Frozen config sets clean pockets as primary. The pre-specified clean redock cohort is 44.25%→46.90%, +3 poses, `p2=0.2500`, with CI including zero (`gate_head_to_head_table.csv`, all-poses/clean rows). The manuscript nevertheless calls the post-hoc all-pose dock analysis “confirmatory” and uses `p=0.0156` in the abstract-level framing.

**Required fix:** Lead with the frozen primary null result. Label pooled/cofactor/dock analyses exploratory and state that a new external holdout is required for confirmation.

#### M5. The benchmark's effective independence is too low for the strength of the claims

**Evidence:** `CURRENT_STATUS.md`, `JCIM_MANUSCRIPT_DRAFT.md:65,154`, and `component_inference_summary.csv` show `7fw3` contains 202/310 development targets with Kish effective size 2.33. Holdout median pocket identity is 100%, with only 6/86 targets simultaneously below 50% pocket identity and 30% Morgan similarity. This is disclosed but not reflected in the decision language.

**Required fix:** Treat development tuning as one highly clustered series plus a small number of components, avoid general deployment recommendations, and validate on a genuinely low-homology post-2025 external set.

#### M6. The code's ground-truth classification is not tested against the failure modes it claims to solve

**Evidence:** `test_jcim_post_audit.py:16-63` tests hashes, a synthetic sign-flip case, Holm monotonicity, and generic MMFF behavior. It has no fixture for a distinct second organic ligand, ion/buffer input, modified residue, receptor HETATM cofactor, duplicated ligand copies, or a homomultimer with multiple chains.

**Required fix:** Add chemically adjudicated fixtures for every classification branch and assert exact classes before regenerating cohorts.

#### M7. Provenance is strong for frozen sources but incomplete for post-audit runtime semantics

**Evidence:** `provenance_verification.json` verifies seven source hashes, split and scored-results hashes, but not the post-audit script hash, PoseBusters package source/version hash, RDKit/OpenMM/OpenFF/gemmi versions, worker outputs, or the exact temporary CPU SDFs. The manuscript itself acknowledges missing test preflight and unpinned `gemmi` (`JCIM_MANUSCRIPT_DRAFT.md:156`).

**Required fix:** Freeze and hash all post-audit code, environment lockfile, PoseBusters configuration, output SDF/PDB artifacts, and package metadata. Re-run the complete suite from that manifest.

### Minor findings

#### m1. The manuscript overstates “zero crystal-knowledge” as a property of the full evaluation

`dock` scoring is crystal-blind, but the arm was chosen and the gate was introduced after crystal-referenced redock results were inspected. Use “crystal-blind scoring” and “post-hoc exploratory gate,” not a blanket prospective claim.

#### m2. Figure 3B shows unconditional PB pass for ligand-only MMFF94s falling from 77.33% to 75.58%, while the prose foregrounds only 16/39 repairs

This is visible in `fig3_confounders_and_cpu_baselines.png` and `cpu_baselines_summary.csv`. Report both repairs and collateral failures in the main table, with candidate crystal rescoring.

#### m3. Figure 2's headline is method-specific but visually pairs classical and AIMNet2 rescue bars

The title says `0/79` wrong poses, while the bars show 10 classical and 9 AIMNet2 joint rescues among already-correct poses. State explicitly that `0/79` is the inaccurate-pose result for each tethered arm and that the 10/9 bars are all-pose redock repairs.

#### m4. “AIMNet2 covers non-standard elements” needs a precise chemistry denominator

The manuscript uses `5/792` versus `9/792` failures and mentions silicon/exotic torsions. Provide element-by-element coverage and distinguish parameterization failures from convergence failures. The current figure combines them.

## 3. Independent Recomputation & Consistency Table

| Claim or artifact | Independent result | Status |
|---|---:|---|
| Test untouched rows | 172 poses, 52 components | Matches |
| Test base raw accuracy | 93/172 = 54.07% | Matches frozen tables |
| Test base redock joint | 67/172 = 38.95% | Matches |
| Test base dock joint | 79/172 = 45.93% | Matches post-audit CSV |
| Redock AIMNet2 gated | 76/172 = 44.19%, +9 joint rescues, 0 joint regressions, raw net -2 | Matches |
| Redock classical tethered gated | 77/172 = 44.77%, +10, 0 joint regressions, raw net -1 | Matches head-to-head table |
| Dock classical tethered gated | 91/172 = 52.91%, +12, 7 components, nominal p2 .0156 | Arithmetic matches, prospective/multiplicity status fails |
| Dock AIMNet2 gated | 90/172 = 52.33%, +11, 6 components, nominal p2 .0312 | Arithmetic matches, prospective/multiplicity status fails |
| CPU H-only | 4/39 dock failures repaired, median 0.0032 Å heavy shift | Matches |
| CPU ligand-only | 16/39 dock PB flags pass, 8 gated joint rescues, median 0.2644 Å heavy shift | PB count matches, crystal endpoint unverified |
| CPU ligand-only vs GPU rescue overlap | 6/12 classical GPU rescues | Manuscript's 8/12 is false |
| CPU summary classical raw net | -2 | Inconsistent with gate table's ITT-consistent -1 |
| GT cohort counts | 58 clean / 28 cofactor holdout in generated audit | Numerically reproducible, chemically under-adjudicated |
| Dock trigger count | 39/172 | Matches |
| Redock-only stereo difference | 67 redock failures minus 39 dock failures = 28 | Matches |
| Best-of-five Boltz-2 | 56.98%→66.28%, +9.30 pp | Matches source CSV |
| Tests | 21/21 pass locally | Matches, but tests omit new failure modes |

### CPU rescues and independently observed coordinate drift

| Pose | Official untouched RMSD | Heavy shift after regenerated CPU ligand-only MMFF94s | MCS-aligned diagnostic RMSD |
|---|---:|---:|---:|
| 8br5 | 0.335 Å | 0.2816 Å | 0.760 Å |
| 8hx4 | 1.377 Å | 0.4159 Å | 1.685 Å |
| 8hxh | 0.408 Å | 0.4531 Å | 0.443 Å |
| 8hym | 0.515 Å | 0.2588 Å | 1.762 Å |
| 8hyp | 1.847 Å | 0.4418 Å | 1.234 Å |
| 8i2u | 1.069 Å | 0.3406 Å | 1.173 Å |
| 8j3c | 0.559 Å | 0.3135 Å | 1.729 Å |
| 8qel | 1.328 Å | 0.2726 Å | 1.153 Å |

The diagnostic RMSDs use RDKit heavy-atom MCS/Kabsch alignment because OpenStructure is not installed in the review environment. Exact candidate OST RMSD/LDDT remains a required rerun, which is itself a reproducibility defect because the temporary CPU outputs are not released.

## 4. What Is Genuinely Strong and Publishable in JCIM

- The seven-arm frozen protocol is unusually well documented, with a locked split, frozen source SHA-256 checks, explicit ITT/PP handling, and readable raw tables.
- The central negative result is plausible and important. Across the locked holdout, local minimization does not rescue inaccurate binding modes, and tethered classical MM matches or outperforms tethered AIMNet2 on the reported unconditional metrics.
- The manuscript openly identifies the redock tautology, raw crystal-accuracy regressions, cofactor stripping, high homology, and development mega-component. That level of disclosure is stronger than most benchmark papers.
- The H-only and ligand-only controls are conceptually appropriate. The CPU implementation is fast and the dock PB repair counts are reproducible as geometry-only counts.
- The best-of-five oracle analysis correctly shows that sampling headroom can exceed top-1 local refinement gains, provided it is presented as an oracle upper bound rather than a deployable reranker.
- The figures are legible and the plotted headline values match their generating code. The main visual problem is interpretive labeling, not rendering quality.

These strengths support a revised negative/diagnostic manuscript. They do not support the current claim that a post-hoc dock gate has established a statistically confirmed, deployment-ready improvement.

## 5. Exact Minimal Checklist to Reach JCIM “Minor Revision / Accept” Readiness

1. **Re-run CPU crystal scoring.** Persist CPU ligand SDFs, run the exact OST RMSD/LDDT-PLI scorer, and replace every reused `untouched_correct` value.
2. **Correct rescue overlap.** Publish exact pose/component intersections. Replace `8/12` with the independently verified overlap after rescoring.
3. **Fix ITT consistency.** Make CPU summary and head-to-head table use the same failure fallback. Resolve the classical `-2` versus `-1` raw-net discrepancy and add a regression test.
4. **Reclassify dock analyses.** Mark all dock-gate results exploratory and post-hoc. Remove “confirmatory,” “statistically significant,” and default-production language unless supported by a new untouched validation set.
5. **Run a new locked validation set.** Freeze gate, PoseBusters version/configuration, endpoint, cohorts, and multiplicity before opening the data. Use low-homology, post-2025 structures and report component-aware uncertainty.
6. **Repair `gt_pocket_class`.** Use exact query identity, distinct-ligand detection, receptor HETATM inspection, and adjudicated handling of ions, modified residues, and cofactors. Recompute all cohorts and tables.
7. **Control multiplicity across the actual reported family.** Include all gated arms/cohorts and both relevant endpoint families in the prespecified correction.
8. **Retain or explicitly exclude cofactors.** Do not generalize physical-validity or cofactor results from stripped receptors. Release retained-cofactor preparation and scoring evidence if included.
9. **Freeze the post-audit environment.** Hash post-audit source, package versions, PoseBusters semantics, generated structures, and manifests. Record exact commands and runtime metadata.
10. **Synchronize prose and figures after recomputation.** Rebuild all five figures and the manuscript from corrected tables, then rerun arithmetic, phrase, and render checks.
11. **Add targeted tests.** Cover distinct organic inputs, buffer ions, modified residues, duplicate copies, receptor heteroatoms, CPU candidate crystal scoring, ITT fallback, rescue overlap, and summary/table equality.
12. **Temper the conclusion.** The defensible conclusion is that tethering and pocket restriction preserve accuracy better than untethered minimization, while the current evidence does not show an AIMNet2 binding-mode advantage.

## Review limitations

I did not edit any existing project file. Local Python verification used the released CSVs and structures. OpenStructure was unavailable, so exact post-CPU LDDT-PLI and OST RMSD could not be rerun. The report therefore treats the released CPU claims as unverified and supplies an independent coordinate-drift diagnostic rather than presenting the MCS RMSDs as official OST scores.

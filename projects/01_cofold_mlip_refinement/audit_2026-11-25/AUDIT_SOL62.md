# AUDIT_SOL62 — code and data integrity review

## 1. Verdict
The headline arithmetic is reproducible, but the headline scientific claim is **not supported as stated**. The gate uses the same crystal-referenced PoseBusters result that defines the endpoint, making the reported zero joint regressions structurally guaranteed while the raw crystal-accuracy endpoint falls. The locked artifacts are internally pairable and the holdout result can be recomputed, but gate circularity, model-dependent cohort labels, incomplete preflight coverage, and a non-enforcing freeze verifier materially limit the claim.

## 2. Findings, ranked

### SOL62-0002 — Critical — crystal-referenced endpoint is used as the gate trigger
- Claim affected: “selective gated refinement improves the joint endpoint” and “0 regressions.”
- Exact evidence: `src/score_poses.py:156-162` selects `PoseBusters(config="redock")` and passes `ref_lig_sdf` as `mol_true`; `src/gate_and_figures.py:122-129` defines the endpoint as `correct & pb_all_pass`; `src/gate_and_figures.py:179-181` triggers on `~pb_all_pass_base`; `work/test_86_locked/frozen_gate_evaluation.json:88-106` records `trigger_on_pb_fail=true`, `rescues=9`, `regressions=0`.
- Why it matters: At the frozen `strain_thresh_kcal=999.0`, no holdout or development base row reaches the strain trigger, so the observed gate acts only on PB failures. A base joint-pass pose therefore cannot trigger in these locked data, and every observed triggered pose starts joint-negative by construction. The zero joint-regression result is therefore a tautology of the rule, not evidence of safety. In the locked CSV, all 9 gated joint rescues had `untouched.correct=True` and only changed `pb_all_pass` from false to true.
- What would resolve it: use a trigger independent of the crystal-referenced endpoint, or present the result explicitly as PB-repair conditional on an independently defined trigger and report raw accuracy as the safety endpoint.
- Confidence: High.

### SOL62-0003 — Critical — gating improves the conjunction while damaging crystal accuracy
- Claim affected: refinement improves pose accuracy and the implied “rescue” interpretation.
- Exact evidence: independent pairwise recomputation from `work/test_86_locked/scored_results.csv` gives untouched joint `67/172 = 38.95%` and gated joint `76/172 = 44.19%`, with `9` joint rescues and `0` joint regressions. The same rows give raw accuracy `93/172 = 54.07%` before and `91/172 = 52.91%` after, with `0` raw-accuracy rescues and `2` raw-accuracy regressions. The two raw regressions are keys `boltz2/8ix9__1__2.A__2.D_2.E_2.F/2.D` (`LDDT 0.813425 -> 0.794821`) and `protenix/8hx4__1__2.A__2.B_2.C_2.D/2.C` (`0.837626 -> 0.781851`). These values are also recorded at `work/test_86_locked/frozen_gate_evaluation.json:101-106`.
- Why it matters: the endpoint increase is entirely a physical-validity repair among already crystal-accurate poses. It does not show better RMSD/LDDT recovery and can make an accurate pose fail the crystal endpoint.
- What would resolve it: make raw crystal accuracy and its regressions co-primary for the gated claim, with the two regression rows retained in the headline interpretation.
- Confidence: High.

### SOL62-0004 — Major — frozen gate verifier does not verify the recorded source hashes
- Claim affected: code and analysis freeze before holdout scoring.
- Exact evidence: the config records seven `source_sha256` entries at `work/dev_310/frozen_gate_config.json:27-34`, but `src/gate_and_figures.py:69-82` checks only the payload digest, split hash, development score hash, and parity hash. It never compares `cfg["source_sha256"]` with current source files. I independently recomputed all seven source hashes and they currently match the JSON, but the verifier would accept a changed source file if the other hashes remained unchanged.
- Why it matters: a holdout run can be presented as protected by a cryptographic source lock while the actual enforcement omits the source lock.
- What would resolve it: verify every recorded source hash and the frozen arm, endpoint, cohort, and protocol fields before scoring or applying the gate.
- Confidence: High.

### SOL62-0005 — Major — development parity failures are frozen and used for gate fitting
- Claim affected: parity-clean development gate selection and reproducibility.
- Exact evidence: `work/dev_310/untouched_parity.csv` has 7 false rows out of 620. Five are clean-pocket rows (`8pp8` Boltz-2 and Protenix, `8ppf` Boltz-2, `8u7x` Boltz-2 and Protenix) with LDDT deltas `0.0506–0.1215`, above the `0.01` tolerance. Two `8t1q` rows have `ost_status=skipped_refine_failed` and no score. The gate config records only the parity file hash at `work/dev_310/frozen_gate_config.json:25-26`; fitting uses `src/gate_and_figures.py:309-343` and does not reject or exclude parity failures.
- Why it matters: development gate selection sees scorer outputs known not to reproduce the released baseline. A parity failure can change whether the base PB trigger fires and can change which arm wins the development grid.
- What would resolve it: freeze a predeclared parity policy and repeat gate fitting with failed parity rows handled under that policy.
- Confidence: High.

### SOL62-0006 — Major — primary/secondary cohort labels are model-dependent
- Claim affected: clean-pocket versus cofactor-pocket subgroup claims.
- Exact evidence: `src/refine_poses.py:481-490` assigns `pocket_class` from each model’s predicted CIF, including predicted metal elements and extra hetero residues. In the holdout untouched rows, the same target is labeled differently for Boltz-2 and Protenix in 18/86 targets, including clean/special flips for `8fwz` (`clean_organic` vs `organic_cofactor`) and `8gwd` (`organic_cofactor` vs `metal_cofactor`). `src/gate_and_figures.py:98-107` filters directly on these row-level labels.
- Why it matters: the “clean” and “cofactor” denominators are not fixed target cohorts. Model-specific missing or invented metal/hetero atoms can move a target between strata, so subgroup comparisons can reflect predicted-structure chemistry differences rather than the declared study cohort.
- What would resolve it: define cohort membership from a frozen target-level annotation and show model-stratum sensitivity separately.
- Confidence: High.

### SOL62-0007 — Major — preflight does not exercise the failing charge-assignment path
- Claim affected: “620/620 OpenFF-enforced chemistry preflight, 0 fails” and readiness assurance.
- Exact evidence: `src/preflight_chemistry.py:32-43` only checks that `openff.toolkit` imports; `src/preflight_chemistry.py:77-100` calls extraction and OpenFF parseability, but never calls `prepare_openmm_complex` or `assign_sage_am1bcc_charges`. Nevertheless `work/dev_310/preflight_chemistry_report.csv` marks both `8t1q` model rows `status=ok`, while `work/dev_310/scored_results.csv` contains 14 shared `prep_failed:RuntimeError:Both OpenFF NAGL and AmberTools AM1-BCC charge assignment failed` rows. The actual refinement path catches this at `src/refine_poses.py:1575-1597`.
- Why it matters: the preflight can pass a chemistry state that the real pipeline cannot charge or refine, so “0 fails” is not an end-to-end readiness result and the later ITT denominator handling depends on an untested path.
- What would resolve it: preflight the exact charge-assignment and complex-building path, or label the existing preflight as extraction-only.
- Confidence: High.

### SOL62-0008 — Major — ITT headline retains one triggered failed refinement
- Claim affected: all-pose `9 rescues, 0 regressions` and the denominator.
- Exact evidence: `work/test_86_locked/frozen_gate_evaluation.json:90-106` reports `n_pairs=172`, `n_eval=172`, `n_triggered=67`, `n_triggered_failed=1`, `n_triggered_fallback=1`, `rescues=9`, `regressions=0`. Independent row inspection identifies the failed triggered gate row as Protenix `7g90__1__1.A__1.C`, `status=non_converged`. The strict per-protocol result is 171 evaluated pairs and 44.44%, while ITT fallback is 44.19%.
- Why it matters: one triggered pose received no refinement score and was counted through untouched fallback. The headline is therefore an ITT estimand with a failed triggered intervention, not a complete 172-pose refinement result.
- What would resolve it: put the ITT fallback rule and the triggered-failure count beside the headline, and keep PP and ITT estimands visibly distinct.
- Confidence: High.

### SOL62-0009 — Minor — runtime provenance is thinner than the freeze claim
- Claim affected: reproducibility and nondeterminism.
- Exact evidence: `work/test_86_locked/scored_results.csv` stores only `platform`, restraint, protocol, and a truncated `refine_poses.py` hash in `run_settings`. The gate source hash list omits package versions, OpenStructure version, PoseBusters version, CUDA/OpenMM versions, and model-weight hashes.
- Why it matters: the exact RMSD/LDDT/PoseBusters outputs cannot be independently reproduced from the recorded run metadata alone.
- What would resolve it: record environment lockfiles, executable versions, model-weight checksums, and scorer CLI versions.
- Confidence: High.

### SOL62-0010 — Major — out-of-training status is unverified
- Claim affected: “leak-free” or out-of-training holdout interpretation.
- Exact evidence: `E:\JCIM\analysis\pose_study\split.csv` has release dates and component labels, and the split has no exact target, scaffold, or protein-group overlap between development and test. The project files do not document authoritative Boltz-2 or Protenix training cut-off dates or provide model-training membership. The analysis README explicitly says release-date filtering leaves training-data similarity as a separate question (`E:\JCIM\analysis\pose_study\README.md:7-11`).
- Why it matters: a temporal/component split does not establish that the co-folders never trained on the holdout structures or close homologs.
- What would resolve it: obtain model-specific training cut-offs and membership or state the holdout as split-held-out rather than out-of-training.
- Confidence: Medium. **UNVERIFIED.**

### SOL62-0011 — Minor — project prose foregrounds the joint gain without the raw-accuracy loss
- Claim affected: README, PROJECT_PLAN, and CURRENT_STATUS headline interpretation.
- Exact evidence: `PROJECT_PLAN.md:78` says the holdout gate “improved” Joint `Acc & PB` with `9 rescues and 0 regressions`; `CURRENT_STATUS.md:122` repeats the three cohort gains and mentions only one ITT fallback. The same status block does not foreground the all-pose raw result recorded at `work/test_86_locked/frozen_gate_evaluation.json:103-106` (`54.07% -> 52.91%`, `0` raw rescues, `2` raw regressions). `PROJECT_PLAN.md:58` and `CURRENT_STATUS.md:12` also describe the cohort filter as cryptographically enforced, although the verifier finding above shows that source hashes are not enforced.
- Why it matters: readers can reasonably interpret “rescues and 0 regressions” as a non-destructive accuracy result even though the raw endpoint declines and one triggered intervention failed.
- What would resolve it: state the PB-repair interpretation, raw-accuracy loss, triggered failure, and model-dependent cohort labels beside the headline.
- Confidence: High.

## 3. Recomputation table

| Headline number | Sol value | Project value | Match |
|---|---:|---:|---|
| Holdout untouched joint | 38.95% (67/172) | 38.95% | Yes |
| Holdout gated joint, ITT | 44.19% (76/172) | 44.19% | Yes |
| Joint rescues / regressions | 9 / 0 | 9 / 0 | Yes |
| Clean pockets, untouched → gated ITT | 44.25% (50/113) → 46.90% (53/113) | 44.25% → 46.90% | Yes |
| Special/cofactor, untouched → gated ITT | 28.81% (17/59) → 38.98% (23/59) | 28.81% → 38.98% | Yes |
| Raw accuracy, untouched → gated ITT | 54.07% (93/172) → 52.91% (91/172) | not foregrounded | — |
| Triggered failed refinement | 1, with ITT fallback | `n_triggered_failed=1`, `n_triggered_fallback=1` | Yes |

## 4. Checked and found sound

- The frozen gate payload SHA-256 recomputes to `21db0cf5ed172e207aeb07ff454dbef2b099f81d8f8e7d3ca879a617655d392b`.
- All seven `source_sha256` entries in `work/dev_310/frozen_gate_config.json` currently match the corresponding files on disk.
- The development and holdout gate-bound score/parity hashes match the values recorded in the config.
- Manifest pairing is exact. `dev_310/manifest.csv` has 620 unique pose keys and `test_86_locked/manifest.csv` has 172, with registered model seeds and target split membership matching `analysis/pose_study/split.csv`.
- No exact target, component, protein-group, scaffold, or ligand-SMILES overlap was found between development and holdout. The holdout contains 52 components.
- Holdout untouched parity is 172/172 true. The 7/620 development parity failures are reported above.
- No direct ground-truth file is read by the refinement extraction path. `src/refine_poses.py:1575-1579` passes only the predicted CIF and annotation SMILES/CCD into ligand preparation.
- Pose-key joins in `src/analyze_pilot.py:118-130` use `verify_integrity=True` for the untouched and candidate indices, and the stored score files have no duplicate arm pose keys.

## 5. Things I could not check, and why

- The authoritative Boltz-2 and Protenix training-set membership and exact training cut-offs are not present in the project, so out-of-training status is UNVERIFIED.
- The installed OpenStructure/PoseBusters package versions and their full redock boolean-column semantics are not recorded in the score files. The code clearly passes the crystal ligand into redock, but I could not independently inspect the runtime package source from this environment.
- `score_with_ost` records the assigned copy from the RMSD result but does not retain the LDDT assigned-copy label (`src/score_poses.py:142-152`). I could not verify whether RMSD and LDDT ever choose different symmetric copies from the saved CSV alone.
- I did not start or query any GPU, Colab, RunPod, or paid service.

# AUDIT_SONNET55 — statistics and claims lens (checks F, A, E, I deepest; B, C, D, G, H lighter)

Auditor: Sonnet 5.5. Read-only on the project. All numbers below were recomputed by me from `work/*/scored_results.csv`, `frozen_gate_config.json` and `frozen_gate_evaluation.json` using `sonnet55_common.py` (an independent re-implementation, no project code imported) and `sonnet55_v2_stats.py` (my own script; output in `sonnet55_v2_stats_output.txt`). Scratch scripts from the earlier stopped instance (`sonnet55_A_*`, `sonnet55_F_*`, `sonnet55_D_*`, `sonnet55_misc*`) were re-read; `common.py` logic was checked, A and F outputs were reproduced by v2 (CI endpoints differ by <0.15 pp from the earlier run: bootstrap seed/reps only). Items that rest only on the earlier instance's output and that I did not re-execute are marked [EARLIER-OUTPUT].

**Earlier-instance flags: confirmed vs rejected.** Of the 9 results I carried forward from the earlier scratch outputs, I re-verified 6 by independent recomputation and confirmed all 6 (headline arithmetic; component bootstrap/permutation; rescue pool/eligibility; gate vs always-classical-tethered; chirality count 40/172; per-arm ITT table spot-checked on 3 arms). Three were not re-executed and are marked [EARLIER-OUTPUT]: the PoseBusters re-run on the 9 rescued poses (I checked the CSV: project and re-run `pb_all_pass` agree on all 18 rows), the dock-vs-redock comparison (27 of 40 chirality failures pass in `dock`), and the per-arm raw-accuracy table. 0 rejected.

## 1. Verdict (3 sentences)
PARTLY SUPPORTED, in a much narrower form than the headline wording. "0 regressions" is a mathematical identity (joint endpoint contains PoseBusters pass; the gate fires only when untouched fails PoseBusters), so it carries no information, and the gate in fact lowers plain accuracy (holdout 0 rescues / 2 regressions; dev 1 / 8). The +9-pose holdout gain comes from 4 of 52 components (6 of 9 from one component, and all 6 "cofactor" rescues from that same component), the pre-specified primary cohort (113 clean poses) shows only +3 poses with p = 0.25, and no component-level test can reach p < 0.05 (minimum attainable 0.0625 one-sided with 4 informative components); so "selective gated refinement improves the joint endpoint" is a consistent, mechanistically plausible, directionally positive observation (it repairs PoseBusters geometry flags on already-correct poses), not a statistically established effect, and nothing in the data links it to the ML potential.

## 2. Findings, ranked

### S1 — CRITICAL — "0 regressions" is true by construction, and hides a real accuracy cost
- Claim: "9 rescues, 0 regressions" (CURRENT_STATUS.md line 122 "Confirmatory holdout result"; DEV310_FINDINGS table; PROJECT_PLAN §4 Phase 3 line 78), also dev nested LOCO "28 rescues, 0 regressions" and in-sample "29 / 0".
- Evidence: joint = RMSD<2 & LDDT-PLI>0.8 & PB pass. `work/test_86_locked/frozen_gate_evaluation.json`: `trigger_on_pb_fail: true`, `strain_thresh_kcal: 999.0` (inactive). From `scored_results.csv`: 67 triggered poses (untouched PB-fail); untouched joint among those 67 = 0 (all 67), untouched poses that pass PB are never touched. So regressions = 0 for any refiner whatsoever. Same in dev (184 triggered, gate regressions 0, as it must be).
- Hidden harm, same JSON: `all_poses_itt.raw_acc_rescues: 0, raw_acc_regressions: 2, raw_acc_net_gain: -2`; special cohort raw acc regressions 2. Dev `best_gate`: `raw_acc_rescues: 1, raw_acc_regressions: 8, raw_acc_net_gain: -7`. My recompute on all dev poses: gate raw-accuracy rescues 3 / regressions 10. Holdout regressions named: boltz2 `8ix9__1__2.A__2.D_2.E_2.F` (LDDT 0.813 -> 0.795, PB flips to pass) and protenix `8hx4__1__2.A__2.B_2.C_2.D` (LDDT 0.838 -> 0.782, PB still fail).
- Why it matters: a reader takes "0 regressions" as evidence the refiner does not damage good poses; the test cannot show that, and the data show the gate trades accuracy for PB-validity on 2 of 26 eligible holdout poses.
- Resolve: drop "0 regressions" or label it "structural"; report raw-accuracy rescues/regressions beside it; judge harm on an endpoint that does not contain the trigger variable.
- Confidence: High (recomputed).

### S2 — CRITICAL — The gain is carried by very few independent components; the cofactor result is one component
- Claim: "38.95% -> 44.19%", "cofactor pockets 28.81% -> 38.98%", "52 independent components".
- Evidence (holdout, ITT, frozen gate, recomputed): 9 rescues = 9 targets = 4 components: `8gwd__1__2.A__2.B_2.C` 6 (5 targets: boltz2 8hx2; protenix 8i2u, 8j3c, 8hym, 8hxh, 8hyp), `8atb__1__1.A__1.C` 1, `8qel__1__1.B__1.C` 1, `8wjy__1__1.A__1.B` 1. Cofactor cohort (59 poses, 19 components): all 6 rescues in 8gwd; component sign-flip p2 = 1.0; eq-component net +1.58 pp CI [0.00, 4.74]. Dropping 8gwd: 152 poses, 38.16% -> 40.13% (3 rescues), eq-comp CI [0.00, 5.15], exact component p2 = 0.25. Primary clean cohort: 3 rescues in 3 components, each 1.
- Dev (the evidence the gate was frozen on): 7fw3 component = 404 of 620 poses (65.2%), 202 of 310 targets, 256 of the 408 clean poses; 43 gate rescues overall, 31 (72%) from 7fw3; clean cohort 29 in-sample rescues, 21 (72%) from 7fw3 and 8 from 7 other components. Frozen-config nested LOCO: `nested_loco_folds`: 21 of 28 rescues (75%) come from the 7fw3 fold, only 7 of 27 folds have any rescue; mean fold equal-component gain 6.17 pp has bootstrap 95% CI [2.15, 11.11] over 27 held-out components (my run), but every non-7fw3 positive fold is 1-2 poses (e.g. `8gkf` 0.50, `8q2u` 0.25 = 1-2 rescues on 2-4 poses).
- Why it matters: effective n for "cofactor improves" is 1; for "all poses improves" is 4. A different PB outcome in one 10-target series (triketone-type ligands with a metal cofactor; enzyme family is my inference from the SMILES, UNVERIFIED) flips the cofactor headline to zero and cuts the all-pose headline to 40.7% (+1.7 pp).
- Resolve: lead with the component table; state in the abstract that 6 of 9 rescues come from one ligand series; treat cofactor result as hypothesis-generating; add more independent holdout components.
- Confidence: High.

### S3 — CRITICAL — The headline uses the all-poses cohort, which D2 declared only a sensitivity analysis; on the pre-specified primary cohort the holdout result is not significant
- Claim: "improves the joint endpoint from 38.95% to 44.19%".
- Evidence: PROJECT_PLAN §4 lines 66-67: primary cohort = clean pockets; cofactor = pre-declared secondary; "all-poses sensitivity". `frozen_gate_config.json`: `cohort_filter: "clean_pockets"`; `frozen_gate_evaluation.json`: `primary_cohort: "clean_pockets"`. Holdout primary cohort (113 poses, 36 components): 44.25% -> 46.90%, 3 rescues, 0 regressions, exact McNemar p = 0.25; per-protocol 47.32% (n_eval 112); eq-comp CI [0.00, 7.29]; pose-weighted CI [0.00, 5.88]. CURRENT_STATUS §5 and DEV310 doc lead with the all-poses number; the "primary" 3-rescue result is listed second.
- Why it matters: the confirmatory claim for the pre-specified primary estimand is null at its own alpha; the claim was re-anchored to the pooled sensitivity set, which includes the single-component cofactor result (S2).
- Resolve: headline = clean cohort (+2.65 pp, 3/0, p = 0.25, CI includes 0); report all-poses and cofactor as exploratory.
- Confidence: High.

### S4 — MAJOR — The gate's holdout result has no CI or test in any project output; pose-level McNemar overstates evidence and component-level evidence is weak
- Evidence: `frozen_gate_evaluation.json` gives rescues/regressions/eq_comp_net_gain only (no CI, no p). The component-clustered CIs and McNemar in `go_nogo_summary.csv` and `primary_clean_pockets_itt.csv` are for unconditional arms (e.g. all_poses pooled `pocket_aimnet2_tethered` vs untouched: 9 / 3, p = 0.146, EqComp CI includes 0 per recompute: +1.20 pp [-2.17, 4.81]). The only inference available for the headline gate is my recompute:
  - all 172 poses: exact pose-level McNemar 9 vs 0, p2 = 0.0039 (treats 9 poses as independent; they sit in 4 components); component sign-flip permutation (exact enumeration of 2^4) p2 = 0.125, p1 = 0.0625, the smallest values attainable with 4 informative components; component bootstrap (100k, pooled both models) pose-weighted +5.23 pp [0.61, 11.11], equal-component +2.74 pp [0.24, 5.96]; note P(bootstrap resample contains none of the 4 informative components) = (48/52)^52 = 1.6%, which is below 2.5%, so the percentile CI excludes 0 only because of that discrete tail; a Bayesian-minded reader would call this borderline.
  - clean 113: p2 = 0.25 (pose and component), CI lower bound 0.00.
  - cofactor 59: pose McNemar p = 0.031, component sign-flip p2 = 1.0 (one informative component).
- Also: `analyze_pilot.py:213-217` `exact_mcnemar_p` is a pose-level binomial on discordants; Boltz-2 and Protenix poses of the same target are not independent, and targets within a component are not independent. `analyze_pilot.py:182-210` bootstrap is 2000 reps percentile, fixed seed 42 (adequate, but see discrete-tail issue above).
- Why it matters: README line 18 and PROJECT_PLAN §4 describe "component-clustered CIs and exact paired McNemar" as if they support the headline; the headline gate itself has neither reported.
- Resolve: report the gate's component-clustered CI and an exact component-level test; state the minimum attainable p.
- Confidence: High on numbers; Medium on how a reviewer weighs permutation vs bootstrap.

### S5 — MAJOR — Arm choice (AIMNet2 vs classical MM) was a near-tie and the holdout does not separate them; ML-specific and "MLIP clearest advantage in cofactor pockets" claims are not supported
- Evidence: dev clean gate, all 6 arms, my recompute: `pocket_aimnet2_tethered` 29 rescues, eq-comp 0.07094 (selected); `classical_mm_pocket_tethered` 31 rescues, eq-comp 0.06923. Ranking key in `gate_and_figures.py:283-291` is eq-comp first, so a 0.17 pp difference in an equal-component statistic (driven by 1-2 poses in tiny components) decided the arm; classical tethered has more rescues. In nested LOCO the selected arm was `classical_mm_pocket_tethered` in 1 of 27 folds. Holdout: gated classical tethered = 44.77% (10 rescues / 0 regr) vs gated AIMNet2 44.19% (9 / 0); always-on classical tethered (no gate) = 43.60% vs gated AIMNet2 44.19%: discordant 3 vs 2 (not distinguishable). Holdout cofactor unconditional: classical tethered 23/59, AIMNet2 tethered 22/59 (discordant 2 vs 1).
- DEV310 doc line 23: "tethered AIMNet2 has its clearest advantage in cofactor-containing pockets" rests on dev: 51.90% vs 47.14% (regressions 5 vs 14), but the same contrast reverses (or is flat) on the holdout.
- Why it matters: a JCIM reader will take "AIMNet2 refinement" as the contribution; the evidence supports "any soft-tethered local minimisation applied only to PB-failing poses".
- Resolve: frame as protocol (tether + pocket + selective trigger), not as an MLIP result; report the gated classical arm alongside.
- Confidence: High.

### S6 — MAJOR — Endpoint circularity: the rescues are PoseBusters geometry repair on poses that were already accurate
- Evidence: 9 of 9 holdout rescues have untouched `correct` = True (RMSD 0.33-1.85 A, LDDT 0.87-0.97); gate raw-accuracy rescues = 0. Of 41 triggered poses that were inaccurate, 0 become accurate after refinement. [EARLIER-OUTPUT, PoseBusters re-run, project vs re-run PB flag agrees on all 18 rows]: untouched failures of the 9 rescued poses are `non-aromatic_ring_non-flatness` (6), `internal_energy` (1), `minimum_distance_to_protein` (1), `double_bond_flatness` (1); all pass after refinement. These are exactly the properties a force field or MLIP minimisation optimises. Untouched PB-fail composition (67 poses, my recompute): `pb_chirality` fails 40 (23.3% of all 172 poses), `pb_no_clashes` 20, bond length 0, bond angle 0, internal energy 1, double-bond stereo 3. Refinement never repairs chirality (0 of 40 pass in any arm, [EARLIER-OUTPUT]); of 26 raw-correct PB-fail poses, 15 are chirality-failures and cannot be rescued by construction, so 9 of at most ~11 rescuable. [EARLIER-OUTPUT] 27 of the 40 chirality failures pass PoseBusters `dock` (no crystal ligand), i.e. they are failures of the redock comparison to the crystal ligand, not of the pose geometry. README §4 (pilot, `7fwe`, `7fw3`) already notes chirality flags that persist "despite preserving (R) stereochemistry".
- Why it matters: (a) the joint endpoint improvement is a PB-checklist repair, not evidence of better binding poses; (b) redock-mode PB flags 23% of holdout untouched poses on chirality for reasons that may be mapping artefacts, so the absolute levels (38.95%, 61.05% PB pass) are not comparable to literature PB-valid rates and the denominator of "rescuable" poses is shrunk by an unvalidated check.
- Resolve: report PB sub-check repair rates; report the endpoint also with chirality excluded or with `dock` PB; add a PB-repair-only baseline (S9).
- Confidence: High for the 9-rescue composition and 40/172 (recomputed); Medium on the chirality-artefact interpretation.

### S7 — MAJOR — Development set is one ligand series; no temporal separation between dev and holdout
- Evidence: `analysis/pose_study/split.csv`: dev release dates 2023-06-07 to 2024-05-29, holdout 2023-06-07 to 2024-05-29 (identical window); 7fw3 component: 202 targets, 159 distinct SMILES, 65% of poses. Target/component/entry/scaffold/SMILES overlap dev vs holdout = 0 (checked). Holdout all released after Boltz-2 (2023-06-01) and Protenix (2021-09-30) cut-offs per my recollection of the model reports [UNVERIFIED: cut-off dates not read from a primary source in this audit].
- Why it matters: no leakage found, but the dev-frozen gate and equal-component statistic were fitted mainly to a single fragment-style series (S2); the "independent component" split is purely a clustering split, with no temporal holdout and with similar proteins possibly in Boltz-2's training PDB snapshot (protein-level similarity to training not examined: UNVERIFIED).
- Resolve: report per-component dev result excluding 7fw3 (clean: 8 rescues in 152 poses, +5.26 pp pose-weighted CI [1.91, 10.00]; that remains positive).
- Confidence: High on split facts; Medium on consequence.

### S8 — MAJOR — Multiplicity and selection are not controlled or reported
- Evidence: gate search = 55 candidates (`_candidate_grid`: 6 arms x [4 strain thresholds x 2 PB flags + 1 PB-only 999] + never_trigger), fitted and also nested on the same 408 clean dev rows with ties broken by an equal-component statistic. Outcome space reported: 7 arms x 3 cohorts x 3 model groupings x ITT/PP x 2 endpoints x ~11 contrasts in `go_nogo_summary.csv` with nominal 95% CIs and unadjusted p-values. Every PB-trigger gate (any arm) gives 0 regressions by S1, so "selected_pb true in 27/27 folds, threshold 999" is largely forced by the endpoint definition rather than discovered.
- Why it matters: the dev result "29 / 0" is the best of 55 on the same data; nested LOCO partly corrects arm choice but not the 65% single-component dependency.
- Resolve: pre-declare one primary contrast with alpha; label all others exploratory; report the dev result excluding 7fw3.
- Confidence: High.

### S9 — MAJOR — Missing baselines (G)
- Absent from the 7 arms and from `work/`: (i) ligand-only minimisation (MMFF/RDKit or classical) in a fixed pocket, (ii) PB-repair-only baseline (clash/planarity fixes without a physics potential), (iii) confidence-based reranking or best-of-N: the manifest has exactly one sample per model and target (`sample` = 0 for all 172 rows; one seed each), so reranking and best-of-5 cannot even be computed, (iv) native steering potentials in Boltz-2 / Protenix, (v) random-perturbation and tether-only (tether without potential) controls, (vi) always-on tethered refinement is present (arm 6/3) and it matches the gate on holdout (S5).
- Why it matters: the paper question "does refinement help" is conditional on cheaper alternatives; PROJECT_PLAN line 24 itself notes 5-pose reranking reaches at most 7-8% of targets, yet the study cannot compare.
- Confidence: High (absence verified in file listing and manifest columns).

### S10 — MAJOR — Freeze integrity cannot be proven from the artefacts
- Evidence: the project folder is not a git repository; `frozen_gate_config.json` is a self-describing JSON (`config_sha256` embedded in the file; I verified it equals `sha256(json.dumps(payload_without_digest, indent=2, sort_keys=True))`, i.e. it is a payload digest, not the SHA-256 of the file bytes, which is `7e3504d5…`; the docs call it "SHA-256 of the configuration" without saying so). Source hashes in the config match current `src/*.py` (all 7 MATCH), which is good; but `test_pipeline.py`, `colab_test86_*.sh`, `run_test86_locked_gpu.sh` (mtime 2026-11-24 22:36 and later, after the 20:59:49 config) and the holdout-staging code are not hashed; `preflight_chemistry.py` mtime 22:40:04 is after the freeze time although its hash is unchanged; `DEV310_FINDINGS_AND_TEST86_PLAN_2026-11-24.md` was last written 2026-11-25 14:24 (after the holdout results) while its header says "Updated 2026-11-24 21:05" and its text now reads as a retrospective ("steps below are the plan as executed"). No external timestamped pre-registration is visible. Protocol history: v4 -> v5 (tether arm added after seeing v4 on the same 40 pilot targets, acknowledged in PROJECT_PLAN §5) -> v6 (D1: 7th arm; D2: cohort policy) before the dev run; all prior to holdout, which is acceptable if true, but unprovable.
- Why it matters: "frozen before the holdout" is the load-bearing claim of the confirmatory design.
- Resolve: put the repo under git, create a signed/tagged commit at the freeze, publish the config digest and the pre-holdout plan with an external timestamp (OSF).
- Confidence: Medium (ordering plausible from mtimes; not provable). UNVERIFIED for post-freeze code edits to the GPU runner scripts.

### S11 — MINOR — Denominator and number inconsistencies in the prose
- README (2A/2B tables, `CURRENT_STATUS.md` §2): clean `classical_mm_pocket_tethered` joint 43.14%, DEV310 doc 43.38% (ITT, recomputed 43.38% = 177/408); all-poses untouched 40.16% (denominator 620, 2 unscored counted as failures) vs 40.29% (618 scoreable) in DEV310 doc; cofactor untouched 46.23% (n=212) vs 46.67% (n=210). README line 27 still says official CIs "will be generated" although line 18 says they exist. README line 3 says `test_86_locked` "strictly untouched" while the same file (line 18) says the holdout is complete. CURRENT_STATUS header still reads "GPU run COMPLETE (dev_310)" and §5 "Current next gate: Stage the 172 registered holdout poses" is stale. PROJECT_PLAN §6 Phase 3 says "Strictly locked" / ~15-20 CUs est. though the holdout ran.
- Coincidence to flag: the holdout gated figure (44.19%) equals the dev all-pose `classical_mm_pocket_tethered` figure (44.19%) quoted in README line 26; they are different quantities (verified different data).
- Confidence: High.

### S12 — MINOR — Claim-vs-evidence list
- CURRENT_STATUS §3 "Three Scientific Conclusions" #3 (pilot text): "Tethered pocket MLIP solves the accuracy–validity trade-off" (pilot, +5/-0, p = 0.0625, N=40, stratum-sampled): not supported (no accuracy gain; accuracy -2 at holdout).
- CURRENT_STATUS §3: "All 5 refined arms eliminate 100% of untouched steric clashes (15 -> 0)" is a pilot statement; holdout shows 20 untouched poses with `pb_no_clashes` failing and PB pass only 72.67% after raw `pocket_aimnet2_tethered`.
- PROJECT_PLAN §1: "Core insight ... nearly half of top-pose failures are local near-misses" is dev-only, accuracy not PB.
- PROJECT_PLAN header: "Target Timeline: 4 weeks", "JMGM median ~69 days to accept" and "Both positive AND nuanced outcomes are publishable in JCIM": venue-acceptance statements not evidenced in the repository (UNVERIFIED, no source cited); "Zhang et al., npj Drug Discovery (Aug 2026, 10.1038/s44386-026-00066-1)" and "AIMNet2 Ligand Strain (JCIM, Nov 2026)" are cited without verification in this audit (UNVERIFIED).
- DEV310 doc line 23: "The data support a selective, tethered refinement strategy" is fair for dev; "supports the selective gate more strongly than MLIP superiority" is fair but understated relative to S5.
- Confidence: Medium.

### S13 — MINOR — ITT/missing-data handling (E)
- Holdout: all 172 untouched scored; refined failures: 10 `non_converged` + 8 `arm_failed:UnassignedBondError` (Si ligand, classical arms) + gate arm 2 (`pocket_aimnet2_tethered`: 1 triggered failure, protenix `7g90__1__1.A__1.C`, `non_converged`, untouched not accurate so it could not have been a rescue). ITT falls back to the untouched pose, which for a triggered pose is joint = 0: conservative, no exclusion favours the claim. Non-converged refinements are never scored (`ost_status: skipped_non_converged`), so ITT counts them as zero-gain. Dev: the 2 `8t1q` unscored base poses are dropped from paired denominators (618/620); they are metal-cofactor, do not enter the primary cohort. No favouring exclusion found.
- Confidence: High.

## 3. Recomputation table
| Quantity | My value | Project value | Match |
|---|---:|---:|:--:|
| Holdout untouched joint, all 172 | 38.95% (67/172) | 38.95% | yes |
| Holdout gated joint, all, ITT | 44.19% (76/172) | 44.19% | yes |
| Rescues / regressions, all | 9 / 0 | 9 / 0 | yes |
| Clean 113: untouched -> gated (ITT) | 44.25% -> 46.90%, 3/0 | same | yes |
| Clean 113 per-protocol (n_eval 112) | 44.64% -> 47.32% | `frozen_gate_evaluation.json` 47.32% | yes |
| Cofactor 59: untouched -> gated | 28.81% -> 38.98%, 6/0 | same | yes |
| Triggered / triggered-failed (all) | 67 / 1 | 67 / 1 | yes |
| Raw unconditional `pocket_aimnet2_tethered`, all | 42.44%, 9 resc / 3 regr | 42.44%, 9 / 3 | yes |
| Raw accuracy under gate (all) | 54.07% -> 52.91%, 0 / 2 | `raw_acc_rescues` 0, `raw_acc_regressions` 2, `final_acc_pct` 52.91 | yes |
| Dev clean gated, in-sample | 37.01% -> 44.12%, 29/0 | 44.12%, 29/0 | yes |
| Dev nested LOCO rescues / regr / eq-comp | 28 / 0 / 6.168 pp | 28 / 0 / 0.06168 | yes |
| Dev clean `classical_mm_pocket_tethered` ITT | 43.38% (177/408) | README 43.14%; DEV310 doc 43.38% | doc inconsistent |
| Dev all untouched | 40.16% (n=620) / 40.29% (n=618) | README 40.16%; DEV310 doc 40.29% | both reproduce; denominators differ |
| Frozen config digest | recompute equals `config_sha256` (payload digest) | `21db0cf5…` | yes (but not a file hash) |
| Source hashes in config vs current `src/` | 7/7 match | — | yes |
| Dev / holdout target, component, scaffold, SMILES, entry overlap | 0 / 0 / 0 / 0 / 0 | "no overlap" | yes |
| Holdout CI / p (all, gated): not reported by project | pose McNemar p2 0.0039; component sign-flip p2 0.125; eq-comp CI [0.24, 5.96] | none given | n/a (project gap) |

## 4. Checked and found sound
- Headline arithmetic for every cohort reproduces exactly from raw CSV, including ITT fallback and the frozen gate rule.
- No target/component/ligand/scaffold overlap dev vs holdout; both sets released after the models' cut-offs (cut-off dates UNVERIFIED externally).
- ITT fallback direction is conservative for the gate; no exclusion favours the claim.
- Frozen-config payload digest verifies and recorded source hashes match current `src/` files.
- Untouched PB flags for the 9 rescues are reproduced by an independent PoseBusters run [EARLIER-OUTPUT].
- Component-clustered bootstrap code (`analyze_pilot.py:182-210`) is a correct percentile cluster bootstrap with an equal-component option.

## 5. Could not check
- Whether Boltz-2 / Protenix training sets contain proteins homologous to holdout targets (needs PDB snapshot + clustering; not done).
- Primary-source training cut-off dates for the two models (no web lookup performed).
- Post-freeze edits to GPU runner scripts and bundle contents (no git, no hashes; only mtimes).
- Determinism of refinement (re-running GPU forbidden); seed handling in L-BFGS/ASE and AIMNet2 CUDA non-determinism; software-version pinning (`work/env_lock`, `setup_gpu_env.sh`) and what the 16 unit tests in `src/test_pipeline.py` cover were not examined in depth (H largely UNVERIFIED).
- Re-execution of the PoseBusters reruns this session (relied on earlier instance's CSV/log, agreement of project and rerun flags verified in the CSV).
- External literature claims in PROJECT_PLAN §2.

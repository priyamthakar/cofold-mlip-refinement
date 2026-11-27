# Independent Adversarial Peer Review — JCIM V3 (Post-V2 Remediation Audit)

**Review Date:** 2026-11-26  
**Reviewer:** Senior Associate Editor & Hostile Reviewer #1 (Gemini 4 Neon), *Journal of Chemical Information and Modeling (JCIM)* (Q1, ACS)  
**Target Package:** `E:\JCIM\projects\01_cofold_mlip_refinement` (V2 post-audit manuscript, code, frozen provenance chain, `428` persisted CPU SDFs, `516` OpenStructure JSONs, raw CSVs, ground-truth structures, `25` unit tests, and `5` regenerated 300-DPI PNG figures)  
**Audit Mode:** Strictly read-only verification from disk (`0` project files modified; all hashes, OST JSONs, PoseBusters multi-copy checks, Holm–Bonferroni families, Tables 1–3, ground-truth CIFs/SDFs, and unit tests independently executed and verified).

---

## 1. JCIM Editorial Decision & Publishability Verdict

**Decision: Major Revision** *(Targeted Major Revision — Strong Q1 JCIM viability as an honest negative/diagnostic methodological & benchmarking Research Article once the newly discovered Critical multi-copy scoring bug `N1` and Major discrepancies `N2–N3` are fixed; **zero additional GPU compute is required**).*

### Editorial Assessment
The V2 remediation is an unusually disciplined and substantive turnaround from Round 2 (`PEER_REVIEW_SOL62_JCIM_V2.md`). The authors legitimately closed the core statistical, framing, and provenance objections that warranted rejection in Round 2:
- All `428` CPU baseline SDFs are persisted and SHA-256 verified (`0` mismatches); all `516` official `OpenStructure 2.12.0` JSONs match `cpu_baselines_ost_scores.csv` bit-for-bit (`0` mismatches); and untouched parity matches `test_86_locked/scored_results.csv` to `0.000000000000 Å` RMSD and `0.000000000000` LDDT-PLI across all `172/172` poses.
- All `PoseBusters(config="dock")` analyses are cleanly demoted to post-hoc exploratory status; the manuscript leads honestly with the null pre-specified confirmatory holdout gate (`p2 = 0.2500`); all five Holm–Bonferroni multiplicity families recompute with `0` mismatches; physical-validity claims are properly restricted to apo/GT-clean pockets; ITT policy evaluation is unified across summary and head-to-head tables; and `25/25` unit tests pass locally.

As a **negative/diagnostic benchmark and methodological standards study** (not a claim of a deployment-ready refiner), this work addresses a high-interest, timely question in *JCIM* with exceptional methodological transparency. **No external post-2025 validation set is strictly required to publish the negative/diagnostic thesis in Q1 JCIM**, provided the paper never overclaims prospective deployment efficacy.

**Why this cannot be Minor Revision / Accept today:** Independent adversarial execution uncovered **one brand-new Critical data-corrupting pipeline bug (`N1`) missed by all four prior audits**, plus **two Major factual/data defects (`N2`, `N3`)** and **five Minor defects (`m5–m9`)**:
1. **`N1` (Critical — Systemic Multi-Copy `assigned_copy_idx` Regex Failure):** A one-character underscore mismatch between `src/refine_poses.py:814` (`_ligand_copy{copy_idx}.sdf`) and `src/score_poses.py:65` (`re.search(r"copy_(\d+)", label)`) silently forced `assigned_copy_idx = 0` on **100% (`5,460/5,460`)** of frozen pipeline rows (`277/4,274` mismatched rows in `dev_310`; `120/1,186` in `test_86_locked`), scoring PoseBusters and selecting ligand strain on **`copy0`** even when OpenStructure assigned **`copy1`–`copy4`**. Meanwhile, the new V2 CPU script (`src/ost_rescore_cpu_baselines.py:128,151`) wrote `_copy_{copy_idx}.sdf` *with* an underscore—so the regex worked **only** on the CPU baselines while remaining broken on `untouched` and all `6` GPU arms. Independently running PoseBusters on the true OST-assigned copy proves **`protenix:8hyp` (`copy1`) FAILS `double_bond_flatness`** under `pocket_aimnet2_tethered` in both `redock` and `dock`—meaning `protenix:8hyp` is a **chimeric false-positive Joint rescue** (`copy1` crystal accuracy paired with `copy0` PoseBusters pass) that inflates `pocket_aimnet2_tethered` rescues (`+9 → +8` `redock`, `+11 → +10` `dock`), unconditional holdout Joint (`42.44% → 41.86%`), and CPU/AIMNet2 overlap (`7/11 → 6/10`).
2. **`N2` (Major — Factually False `"0/79"` Overgeneralization in Abstract, `README.md`, and `PROJECT_PLAN.md`):** The Abstract (`JCIM_MANUSCRIPT_DRAFT.md:14`), `README.md:18`, and `PROJECT_PLAN.md:32` claim `0/79` wrong holdout poses are rescued **"by any physics arm"** / **"across all arms"**. In reality (`work/test_86_locked/stratified_by_start_bucket.csv` and `scored_results.csv`), all four untethered arms rescue `1–2/79` inaccurate poses (`classical_mm`: `1/79` raw & `1/79` Joint `redock` on `protenix:8i2n`; `classical_mm_pocket`: `2/79` raw; `mlmm_aimnet2_pocket`: `2/79` raw; `pocket_aimnet2`: `1/79` raw) while destroying `14–28` already-correct poses. Only the **two tethered arms** have `0/79`.
3. **`N3` (Major — Chemically Nonsensical `H = 3/396 (0.76%)` in `element_coverage_and_failures.csv` + `gt_pocket_class_audit.csv` Omissions):** `element_coverage_and_failures.csv` reports hydrogen in only `3/396` (`0.76%`) ligands (counting explicit `[H]` in imine SMILES without `AddHs`), silently dropped from manuscript prose; `gt_pocket_class_audit.csv` omits prep-failed `8t1q` (`395` rows vs `396` targets); and manuscript line 46 reports `26` modified-AA targets omitting `MSE` (`4` dev targets; `30` total in CSV) without noting that all `12` holdout modified-AA targets had standard residues in prepared receptors.

Because all multi-copy refined SDFs and `copy_strain_metrics` are already persisted on disk, fixing `N1` requires **CPU-only PoseBusters + strain rescoring** (zero GPU reruns), plus clean documentation of the `score_poses.py` erratum. Once `N1–N3` and `m5–m9` are resolved, the paper will be ready for **Accept / Minor Revision at Q1 JCIM**.

---

## 2. Round 2 Resolution Verification Table (`C1–C5`, `M1–M7`, `m1–m4`)

| ID | Round 2 Finding | Verdict | Independent Recomputation & Verification Evidence |
|---|---|---|---|
| **C1** | CPU ligand-only reused `untouched_correct` without OST scoring or persisted SDFs | **PARTIAL** | **PASS on CPU persistence & OST scoring:** `428/428` SDFs exist and match `cpu_baseline_artifacts_sha256.json` (`0` mismatches); `516/516` raw OST JSONs match `cpu_baselines_ost_scores.csv` (`0` mismatches); untouched parity is exact (`172/172`, `max \|ΔRMSD\| = 0.000000000000 Å`, `max \|ΔLDDT\| = 0.000000000000`); zero `untouched_correct` reuse (`lig_teth_correct != untouched_correct` on `boltz2:8ix9`, `boltz2:8tce`, `protenix:8c6l`); `cpu_lig_only_tethered_mmff94s` verified at `8` `dock` rescues (`8/8` worse LDDT-PLI, median `-0.0138`; `7/8` worse RMSD) and `-1` raw regression (`boltz2:8ix9`, `LDDT 0.8134 → 0.7946`); `cpu_h_only_mmff94s` `max \|ΔRMSD\| = 0.001256 Å`, `max \|ΔLDDT\| = 0.001395`. **FAIL on copy-index symmetry (`N1`):** CPU SDF naming (`_copy_1.sdf`) activates `_infer_assigned_copy_idx()` ONLY for CPU baselines (`17–18` non-zero copies) while `untouched` and GPU arms (`_ligand_copy1.sdf`) silently fall back to `copy0`, corrupting `pocket_aimnet2_tethered` (`protenix:8hyp`). |
| **C2** | False `"8/12"` GPU rescue overlap claim | **PARTIAL** | **PASS on code & current CSV arithmetic:** Exact pose-key and component intersections independently verified on `holdout_dock_pb_and_cpu_baselines.csv` (`6/12 = 50.0%` vs GPU MM; `7/11 = 63.64%` vs GPU AIMNet2; `10` GPU MM ∩ AIMNet2; exact match to `rescue_overlap_audit.csv` and `rescue_overlap_summary.json`). **Affected by `N1`:** After correcting `protenix:8hyp` (`copy1` PB fail under AIMNet2), CPU lig-only ∩ GPU AIMNet2 changes from `7/11 (63.6%)` to **`6/10 (60.0%)`** (`redock`: `7/9 → 6/8`). |
| **C3** | `dock` gate misclassified as confirmatory | **PASS** | All `14/14` holdout `dock` rows in `gate_head_to_head_table.csv` tagged `exploratory_posthoc_dock`; only pre-specified `orig_clean_pockets` `redock` `pocket_aimnet2_tethered` tagged `confirmatory_prespecified`. All 7 Markdown docs (`JCIM_MANUSCRIPT_DRAFT.md`, `AUDIT_RESOLUTION_MATRIX.md`, `CURRENT_STATUS.md`, `README.md`, `PROJECT_PLAN.md`, `DEV310_FINDINGS_AND_TEST86_PLAN_2026-11-24.md`, `E:\JCIM\README.md`) consistently remove confirmatory/production-default claims for `dock`. |
| **C4** | Gate *p*-values lacked multiplicity control | **PASS** | Independent recomputation of all 5 Holm–Bonferroni families (`holm6`, `holm4`, `holm_cohort_gates`, `holm_phase_trigger`, `holm_phase_all_gates`) yields **`0` mismatches** across `component_inference_summary.csv`, `gate_head_to_head_table.csv`, and `cpu_baselines_summary.csv`. Both nominal and adjusted *p*-values reported transparently (`p_holm_dock14 >= 0.2184`, `p_holm_all28 >= 0.4368`). *(Minor Table 2 header wording defect `m5` noted below.)* |
| **C5** | `gt_pocket_class` mislabeled distinct ligands/ions as `homomultimer_clean` | **PARTIAL** | **Major upgrade verified:** All `28/28` `homomultimer_clean` (`23` dev, `5` test) and `229/229` `clean_organic` (`178` dev, `51` test) targets independently verified against `inputs.json`, `annotations.csv`, `ligand_files/*.sdf`, and `receptor.cif` (`0` extra CCDs, `0` metals, `0` inorganic ions, `0` nucleic acids, `0` non-standard covalent links). All 9 previously mislabeled targets (`8b5s..8fwz`) properly reclassified. **Remaining gaps (`N3`):** `8t1q` missing from `gt_pocket_class_audit.csv` (`395` vs `396` targets); `MSE` (`4` dev targets) omitted from prose count (`26` vs `30` modified-AA targets in CSV); PTM omission in prepared protein-only receptors (`0/12` retained on holdout) not explicitly noted; crystallization additives grouped with biological cofactors in `organic_cofactor` without footnote (`m9`). |
| **M1** | CPU summary (`-2`) vs head-to-head (`-1`) ITT discrepancy | **PASS** | Both `cpu_baselines_summary.csv` and `gate_head_to_head_table.csv` use shared `evaluate_policy_rows()`, reporting `raw_net = -1` (ITT) for `classical_mm_pocket_tethered` (`protenix:8i2u` fallback) and `-2` for `pocket_aimnet2_tethered` (`protenix:7g90` fallback). Every cell in Tables 1–3 matches current CSVs and `go_nogo_summary.csv` (`pooled_both`) identically. *(Must regenerate for `pocket_aimnet2_tethered` after fixing `N1`.)* |
| **M2** | Structural `"0 joint regressions"` tautology under `dock` | **PASS** | Explicitly documented as a mathematical tautology under both `redock` and `dock` (`JCIM_MANUSCRIPT_DRAFT.md:16,104,164`); joint gain reframed strictly as a PB-repair estimand with Raw Crystal Accuracy and continuous `ΔRMSD`/`ΔLDDT-PLI` co-primary. |
| **M3** | Stripped cofactors (`0/59`) invalidate cofactor `dock` PB claims | **PASS** | Verified `0/172` HETATMs retained in `test_86_locked` prepared receptors. Physical-validity interpretation explicitly restricted to apo/GT-clean (`N=112, K=36`, `+4` repairs, nominal `p2 = 0.125`, `0` raw regressions, tied across arms). *(Minor stale `0/59` vs `60` GT-cofactor denominator in prose noted in `m6`.)* |
| **M4** | Primary pre-specified null buried beneath post-hoc `dock` | **PASS** | Abstract, §3.3, Table 2, Discussion, and all status/README docs lead with the null confirmatory primary result (`44.25% → 46.90%`, `+3`, `p2 = 0.2500`). |
| **M5** | Low effective independence (`Kish N_eff = 2.33`, high homology) | **PASS** | Prominently disclosed across Abstract, Methods, Discussion, and Limitations; deployment guarantees removed. *(Minor `55/83 = 66.3%` denominator and `0.30` vs `30` scale notation noted in `m8`.)* |
| **M6** | Missing unit test fixtures for `classify_gt_target` & invariants | **PASS** | `python -m unittest discover -s src -p "test_*.py" -v` runs and passes **`25/25`** tests in `6.3s`, covering all `classify_gt_target` branches, real mislabeled targets, OST finiteness, ITT equality, Holm invariants, and overlap bounds. *(Still needs a regression test for `_infer_assigned_copy_idx("..._ligand_copy1.sdf", 2) == 1` to lock `N1`.)* |
| **M7** | Incomplete post-audit cryptographic manifest | **PASS** | `7/7` frozen Protocol v6 sources, `payload_sha256`, `4/4` post-audit scripts, `15/15` output CSVs/JSONs, and `428/428` CPU SDFs all independently verified with **`0` hash mismatches**; PoseBusters config hashes, package versions, and OST metadata locked in `post_audit_manifest.json`. *(Figures and manuscript draft not hashed in manifest: `m9`.)* |
| **m1** | Overstated `"zero crystal-knowledge"` phrasing | **PASS** | Replaced throughout with `"crystal-blind scoring"` and `"post-hoc exploratory gate"`. |
| **m2** | Omitted unconditional collateral PB fails on CPU lig-only | **PASS** | `20` unconditional collateral `dock` PB fails (`77.33% → 75.00%`) prominently reported in Abstract, Table 3, §3.4, and Fig 3B (`collat:20`). |
| **m3** | Fig 2A title/legend ambiguity | **PASS** | Fig 2A title and legend clearly distinguish `0/79` inaccurate poses for both tethered arms from `10`/`9` all-pose `redock` PB repairs. *(However, Abstract/README/PROJECT_PLAN erroneously generalize `0/79` to all arms — see `N2`.)* |
| **m4** | Combined failure counts & missing element denominators | **PARTIAL** | Separated failure breakdown (`2p`, `6v vs 0v`, `nc`) in `arm_failure_breakdown.csv` and Fig 5B verified exact against `scored_results.csv`. **Fails** on `H = 3/396 (0.76%)` bug in `element_coverage_and_failures.csv` (`N3`) and minor `>500 steps` legend inaccuracy for OpenMM `classical_mm` (`m7`). |

---

## 3. Newly Discovered & Remaining Findings (Ranked)

### Critical Findings

#### N1. Systemic Multi-Copy `assigned_copy_idx` Regex Bug Forces `copy0` Scoring Across 100% of Frozen Pipeline Rows (`397` Mismatched Rows) and Creates a Chimeric False-Positive Holdout Rescue (`protenix:8hyp`)

- **Exact Locations:**
  - `src/refine_poses.py:475` (`mol_h.SetProp("_Name", f"copy_{copy_idx}_{cand['ch_name']}")`) vs `src/refine_poses.py:814` (`sdf_path = out_prefix.with_name(out_prefix.name + f"_ligand_copy{copy_idx}.sdf")` — **no underscore** between `copy` and `{copy_idx}`).
  - `src/score_poses.py:60-76` (`_infer_assigned_copy_idx()`): uses `re.search(r"copy_(\d+)", label)` (**requires underscore**) and `re.search(r"(\d+)$", label)` (fails because `ost_model_ligand` ends in `.sdf`).
  - `src/ost_rescore_cpu_baselines.py:128,151,207`: names CPU SDFs `..._copy_{copy_idx}.sdf` (**with underscore**), so the identical regex `r"copy_(\d+)"` works for `cpu_h_only_mmff94s` and `cpu_lig_only_tethered_mmff94s`, while failing on `untouched_parity_check`.
  - `src/jcim_post_audit_suite.py:752,768,776`: runs `PoseBusters(config="dock")` on `r["ligand_sdf"]`, `rm["ligand_sdf"]`, and `ra["ligand_sdf"]` (always `copy0`), while running CPU baselines on `assigned_copy_idx` (`copy_1`/`copy_2`).
- **Root Cause:** OpenStructure 2.12.0 populates `assigned_scores[0]["model_ligand"]` with the **input SDF file path** (e.g., `..._ligand_copy1.sdf`), not the SDF `_Name` molecule header (`copy_1_...`). Because `refine_poses.py:814` omits the underscore, `re.search(r"copy_(\d+)", label)` failed on **every single multi-copy pose in Protocol v6**, silently returning `assigned_copy_idx = 0` on **`4,274/4,274`** `dev_310` rows and **`1,186/1,186`** `test_86_locked` rows!
- **Independent Quantification Across Disk Files:**
  - **`dev_310`:** **`277 / 4,274` (`6.5%`)** OST-scored rows actually had `true_copy_idx ∈ {1, 2, 3, 4}` (`42/620` untouched poses; `41` `classical_mm_pocket_tethered`; `39` `pocket_aimnet2_tethered`), including **`108` rows across `20` `homomultimer_clean` targets inside `orig_clean_pockets`** (`17` untouched, `18` classical MM tethered, `14` AIMNet2 tethered) where `frozen_gate_config.json` was fit with a razor-thin equal-component margin (`0.07094` vs `0.06924`).
  - **`test_86_locked`:** **`120 / 1,186` (`10.1%`)** OST-scored rows actually had `true_copy_idx ∈ {1, 2, 3}` (`18/172` untouched; `16/172` `classical_mm_pocket_tethered`; `17/172` `pocket_aimnet2_tethered`; `69` across the 4 untethered arms).
  - **Independent PoseBusters Rescoring on True OST-Assigned Copies (`test_86_locked`):**
    - `untouched` (`18` mismatched poses): `0` `redock` flips, `0` `dock` flips.
    - `classical_mm_pocket_tethered` (`16` mismatched poses): `0` `redock` flips, `0` `dock` flips; `copy0` vs `true_copy` `strain_kcal` differs by median `1.09`, max **`34.85 kcal/mol`** (`protenix:8fx1`: `128.78` vs `93.93 kcal/mol`).
    - **`pocket_aimnet2_tethered` (`17` mismatched poses): `2` PB flips in BOTH `redock` and `dock`**, plus `strain_kcal` diffs up to **`20.64 kcal/mol`** (`protenix:8ix9`: `48.01` vs `68.65 kcal/mol`):
      1. **`protenix:8hyp` (`true_idx=1`, `correct=True`, component `8gwd`, triggered in both `redock` & `dock`):** `copy0` passed PoseBusters (`True`), whereas the actual OST-assigned **`copy1` FAILS `double_bond_flatness`** (`False`) in both `redock` and `dock`! Counting `protenix:8hyp` as a Joint rescue combined **`copy1`'s crystal accuracy with `copy0`'s geometry pass**.
      2. **`boltz2:8im2` (`true_idx=1`, `correct=False`, triggered in both `redock` & `dock`):** `copy0` failed `double_bond_flatness` (`False`), whereas **`copy1` PASSES** (`True`) in both `redock` and `dock`!
  - **Exact Cascading Impact on Reported Numbers (`test_86_locked`):**
    - `pocket_aimnet2_tethered` `redock` rescues: **`+9 → +8`** (`44.19% → 43.60%`); `8gwd` rescues **`6/9 → 5/8`** (Tables 2, Fig 2A, Fig 2B, Fig 4A).
    - `pocket_aimnet2_tethered` `dock` rescues: **`+11 → +10`** (`52.33% → 51.74%`) (Tables 2–3, Fig 3B). *(PB repair count stays `35/39` because `-1` on `8hyp` offsets `+1` on `8im2`.)*
    - `pocket_aimnet2_tethered` unconditional holdout Joint `Acc & PB`: **`42.44% (73/172) → 41.86% (72/172)`**; GT-cofactor **`36.67% (22/60) → 35.00% (21/60)`** (Table 1).
    - Rescue overlap `cpu_lig_only_tethered_mmff94s ∩ gpu_pocket_aimnet2_tethered`: `dock` **`7/11 (63.6%) → 6/10 (60.0%)`**; `redock` **`7/9 (77.8%) → 6/8 (75.0%)`** (`protenix:8hyp` moves to CPU-only) (Table 3, `rescue_overlap_audit.csv`, Abstract).
    - `dev_310` (`277` mismatched rows) and the `4` untethered holdout arms (`69` mismatched rows) have not yet been rescored on true OST-assigned copies and may harbor additional PB/strain shifts.
- **Why This Matters & Required Fix:** Scoring crystal RMSD/LDDT-PLI on `copy1` while scoring PoseBusters and strain on `copy0` violates single-pose physical integrity and breaks symmetry between the CPU baselines (`_copy_1`) and GPU/untouched arms (`_ligand_copy1`). Because every multi-copy SDF and `copy_strain_metrics` array is already persisted in `work/{dev_310,test_86_locked}/refined/` and `refinement_log.jsonl`, **no GPU reruns are needed**: fix the regex (`r"copy_?(\d+)"`), run a deterministic CPU-only post-audit rescore of PoseBusters (`redock` + `dock`) and `copy_strain_metrics` on the exact `ost_model_ligand` copy across all `277` dev and `120` test mismatched rows (keeping the frozen v6 files intact with an explicit v6.1 scoring erratum, or updating `score_poses.py` + documenting the hash update transparently), verify whether `dev_310` gate selection is affected, regenerate all downstream CSVs/Tables/Figures, and add a unit test asserting `_infer_assigned_copy_idx(".../seed-1_sample-0_ligand_copy1.sdf", 2) == 1`.

---

### Major Findings

#### N2. Factually False `"0/79 by any physics arm"` Overgeneralization in Abstract, `README.md`, and `PROJECT_PLAN.md`

- **Exact Locations:**
  - `work/jcim_manuscript/JCIM_MANUSCRIPT_DRAFT.md:14` (Abstract): *"Across all `79` inaccurate holdout poses (`34` local `<3.0 Å` near-misses), **zero (`0/79`)** are rescued into crystal accuracy (`RMSD < 2.0 Å & LDDT-PLI > 0.8`) **by any physics arm**."*
  - `PROJECT_PLAN.md:32`: *"`0/79` wrong holdout poses rescued **across all arms**"*
  - `README.md:18`: *"Across all `79` inaccurate holdout poses (`34` local `<3.0 Å` near-misses), **neither classical MM nor AIMNet2 rescues a single pose into crystal accuracy**"*
- **Independent Verification (`work/test_86_locked/stratified_by_start_bucket.csv` & `scored_results.csv`):**
  - `classical_mm`: **`1/79` raw rescue AND `1/79` Joint `redock` rescue** (`protenix:8i2n`: `RMSD 1.011 → 0.848 Å`, `LDDT-PLI 0.785 → 0.809`, `pb_redock=True`; offset by `28` raw regressions on already-correct poses).
  - `classical_mm_pocket`: **`2/79` raw rescues** (`boltz2:8k2m` `1.573→1.321 Å`, `LDDT 0.784→0.832`; `boltz2:8qtt` `2.075→1.465 Å`, `LDDT 0.902→0.860`; both `pb_redock=False`; offset by `19` raw regressions).
  - `mlmm_aimnet2_pocket`: **`2/79` raw rescues** (`boltz2:8k2m`, `boltz2:8qtt`; offset by `18` raw regressions).
  - `pocket_aimnet2`: **`1/79` raw rescue** (`boltz2:8qtt`; offset by `14` raw regressions).
  - `classical_mm_pocket_tethered` & `pocket_aimnet2_tethered`: **`0/79` raw rescues and `0/79` Joint rescues**.
- **Required Fix:** Correct the Abstract, `README.md`, and `PROJECT_PLAN.md` to match §3.2 (`line 102`) and Fig 2A: state explicitly that **tethered arms rescue `0/79` inaccurate holdout poses**, while **untethered arms rescue only `1–2/79` raw poses (`0–1/79` Joint) at the cost of `14–28` raw regressions on already-correct poses**.

#### N3. Chemically Erroneous Hydrogen Count (`H = 3/396 = 0.76%`) in `element_coverage_and_failures.csv` + `gt_pocket_class_audit.csv` Target/PTM Discrepancies

- **Exact Locations:**
  - `src/jcim_post_audit_suite.py:1171-1175` & `work/jcim_manuscript/element_coverage_and_failures.csv:10` (`H,3,6,0.76`) vs `JCIM_MANUSCRIPT_DRAFT.md:151` (silently omits `H`).
  - `src/jcim_post_audit_suite.py:1420` & `work/jcim_manuscript/gt_pocket_class_audit.csv` (`395` rows vs `396` split targets).
  - `JCIM_MANUSCRIPT_DRAFT.md:46` (`PTR, SEP, TPO, M3L, CSO, KCX across 26 targets`).
- **Independent Verification:**
  1. **`element_coverage_and_failures.csv`:** `Chem.MolFromSmiles()` only iterates over explicit atoms in SMILES, so `H` was counted solely on the `3` imine ligands whose SMILES strings happen to contain explicit `[H]` (`7y0f`, `8typ`, `8ujy`). After `Chem.AddHs()`, **`396/396` (`100.0%`)** of ligands contain hydrogen. Releasing a chemistry denominator table stating `"H: 3 targets (0.76%)"` is an immediate red flag for a *JCIM* chemistry reviewer. Fix by either restricting the table explicitly to heavy elements (`a.GetAtomicNum() > 1`, column `heavy_element`) or running `Chem.AddHs()` before counting.
  2. **Missing `8t1q` from `gt_pocket_class_audit.csv`:** Because `dev_df` drops `bad_keys` before `build_gt_pocket_classes()`, `gt_pocket_class_audit.csv` has `395` rows (`309` dev + `86` test), silently omitting `8t1q__1__1.A__1.B_1.F_1.G` (`XYX` boron ligand + `2×Fe` metal cofactor). Classify all `396` split targets from `split.csv` (marking `scorable=False` for `8t1q`).
  3. **Modified amino acids (`26` vs `30` targets + receptor stripping):** `gt_pocket_class_audit.csv` records **`30`** targets (`18` dev, `12` test) with non-empty `gt_receptor_modified_aas` (`TPO`, `SEP`, `PTR`, `CSO`, `KCX`, `M3L`, **plus `MSE` on `4` dev targets**: `8avq`, `8f71`, `8jb3`×2). Line 46 omits `MSE` and quotes `26`. Moreover, independent inspection of prepared `receptor_pdb` files confirms **`0/12`** holdout modified-AA targets retain non-standard residues (including `9` `clean_organic` targets: `8atb`, `8atl`, `8br5`, `8br6`, `8qel`, `8u37`, `8u8j`, `8u8k`, `8uak`), because co-folder inputs use canonical 1-letter sequences and `refine_poses.py` retains only standard 20 residues. On sampled complexes (`8atb`, `8br5`, `8qel`), all modified AAs sit far from the binding site (`11.28–26.66 Å`), so classifying them as `clean_organic` is defensible—but should be documented accurately (`30` targets including `MSE`, noting distal PTMs are represented as canonical amino acids).

---

### Minor Findings

- **m5. Table 2 Holm header mislabels `redock` rows as `dock14`:** `JCIM_MANUSCRIPT_DRAFT.md:112` labels the column `Holm p2 (dock14 / all28)`, whereas rows 1, 2, 4, 5, and 6 are `redock` rows whose first adjusted value is `redock14` (`joint_comp_perm_p2_holm_phase_trigger`). Change header to `Holm p2 (trig14 / all28)` (as already done in `CURRENT_STATUS.md:25`).
- **m6. Stale `0/59` stripped-cofactor denominator:** `JCIM_MANUSCRIPT_DRAFT.md:17,124,174`, `CURRENT_STATUS.md:20`, and `DEV310_FINDINGS_AND_TEST86_PLAN_2026-11-24.md:31` cite `0/59` cofactors retained (the legacy `orig_cofactor_pockets` holdout pose count) even directly alongside `"30 GT-cofactor targets (60 poses)"`. Update to `0/60` holdout GT-cofactor poses (`0/276` dev+test GT-cofactor poses; `0/172` holdout prepared receptors contain any HETATM).
- **m7. Figure 2B legend collision & Figure 5B convergence label:**
  - Visually inspecting `fig2_start_regimes_and_triggered_drift.png` shows the bottom-right legend overlaps a gray scatter point near `(0.17, -0.06)` and crowds the teal point near `(0.10, -0.053)`. Expand `ylim` slightly or place the legend above/outside the axes.
  - `fig5_strain_and_reliability.png` Panel B labels all `nc` segments `"Non-Converged (>500 steps)"`. While the 5 ASE L-BFGS arms use `max_steps=500`, `classical_mm` (`10nc`) uses OpenMM `minimizeEnergy` with up to `2000` polish iterations (`src/refine_poses.py:922-932`). Clarify label to `"Non-Converged (step/iter limit)"`.
- **m8. Minor homology denominator & Tanimoto scale precision:** `JCIM_MANUSCRIPT_DRAFT.md:41` states `66.3% with pocket_fident >= 80%` without noting the denominator is the `83` targets with non-missing `pocket_fident` in `annotations.csv` (`55/83 = 66.27%`; `55/86 = 63.95%` of all `86` targets, `3` `NaN`). Line 173 writes `morgan_tanimoto < 0.30` whereas `annotations.csv` stores `morgan_tanimoto` on a `0–100` percentage scale (`< 30` gives `6/83`; `< 0.30` gives `0`).
- **m9. Manifest figure/manuscript hashes & crystallization-additive footnote:** `post_audit_manifest.json` locks `4` scripts and `15` CSV/JSON files (`0` mismatches) but omits `figures/*.png`, `figures/*.pdf`, and `JCIM_MANUSCRIPT_DRAFT.md`. Also, in `test_86_locked`, `7/12` `organic_cofactor` targets (`7t4t` EDO, `7umo` CRY, `8a34` ACT, `8dj6` ACT, `8e5i` PEG, `8ivg` DTT, `8t2h` PG4/CRY) are crystallization buffers/additives rather than biological cofactors (`8f8m`, `8ix9`, `8qtt`, `8ase`). Keeping them out of `gt_clean` is conservative and defensible (since co-folders modeled them and `refine_poses.py` stripped them), but adding a one-sentence footnote distinguishing additives from biological cofactors will preempt chemistry-referee queries.

---

## 4. Independent Recomputation & Visual/Integrity Audit Table

| Audit Target | Independently Recomputed Value | Status vs. V2 Manuscript / CSVs |
|---|---|---|
| **Frozen source SHA-256 chain (`7/7`) + `payload_sha256`** | `7/7` exact match; `payload_sha256 = 21db0cf5...` match; `0` dev/test overlap across all 6 keys | **PASS** |
| **`post_audit_manifest.json` (`4` scripts + `15` CSV/JSONs)** | `4/4` scripts match; `15/15` outputs match (`0` mismatches) | **PASS** *(figures/MD omitted: `m9`)* |
| **Persisted CPU SDFs (`cpu_baseline_artifacts_sha256.json`)** | `428/428` files on disk, exact path match, `0` SHA-256 mismatches | **PASS** |
| **Raw OST JSONs (`516`) vs `cpu_baselines_ost_scores.csv`** | `516/516` exact match (`<1e-9`), `100%` `ost_status == ok` | **PASS** |
| **OST untouched parity (`172/172`)** | `max \|ΔRMSD\| = 0.000000000000 Å`, `max \|ΔLDDT\| = 0.000000000000`, `172/172` exact `correct` | **PASS** |
| **Multi-copy `assigned_copy_idx` alignment (`dev` + `test`)** | `score_poses.py` recorded `0` on `5,460/5,460` rows; `277` dev & `120` test rows had `true_copy_idx > 0`; `protenix:8hyp` (`copy1`) FAILS `double_bond_flatness` in `pocket_aimnet2_tethered` | **FAIL — Critical (`N1`)** |
| **Table 1 (all 7 rows × 7 arms, `dev` + `test` ITT)** | Matches `component_inference_summary.csv` & `go_nogo_summary.csv` (`pooled_both`) identically on current CSVs (`100%`) | **PASS on current CSVs** *(AIMNet2 test rows shift `-0.58 pp` all / `-1.67 pp` cofactor after `N1`)* |
| **Table 2 (all 9 rows × 8 columns, `test_86_locked`)** | Every number matches `gate_head_to_head_table.csv` identically; all 5 Holm families `0` mismatches | **PASS on current CSVs** *(header `m5`; AIMNet2 rows shift `-1` rescue after `N1`)* |
| **Table 3 (`cpu_baselines_summary.csv` & `rescue_overlap_audit.csv`)** | Every cell matches current CSVs (`6/12` MM, `7/11` AIMNet2, `raw_net = -1` ITT, `20` collateral fails, `boltz2:8ix9` `LDDT 0.8134→0.7946`) | **PASS on current CSVs** *(AIMNet2 overlap shifts `7/11 → 6/10` after `N1`)* |
| **Wrong holdout poses (`N=79`) rescued** | Tethered arms: `0/79`; untethered arms: `1–2/79` raw (`1/79` Joint `classical_mm` on `protenix:8i2n`) | **FAIL in Abstract/README/Plan (`N2`)** |
| **`gt_pocket_class` adjudication (`396` targets)** | `28/28` `homomultimer_clean` & `229/229` `clean_organic` clean (`0` extra CCDs/metals/ions/nucleic acids); `8t1q` missing (`395` rows); `30` modified-AA targets (`4` `MSE` omitted in prose) | **PARTIAL (`N3`)** |
| **`element_coverage_and_failures.csv` & `arm_failure_breakdown.csv`** | Failure counts (`2p, 6v/0v, nc`) exact vs `scored_results.csv`; `element_coverage` falsely reports `H = 3/396 (0.76%)` | **FAIL on `H` row (`N3`)** |
| **Unit tests (`python -m unittest discover -s src -p "test_*.py" -v`)** | `25/25` passing in `6.3s` | **PASS** *(add `N1` regex test)* |
| **Fig 1 (`fig1_protocol_ablation_and_accuracy_cost.png`)** | Clean layout, legible labels, exact match to GT-clean & all-pose raw deltas | **PASS** |
| **Fig 2 (`fig2_start_regimes_and_triggered_drift.png`)** | Panel A clear (`10`/`9`, `0/79`); **Panel B legend overlaps scatter point at `(0.17, -0.06)`**; AIMNet2 bar shifts `9 → 8` after `N1` | **MINOR VISUAL DEFECT (`m7`) + `N1` update** |
| **Fig 3 (`fig3_confounders_and_cpu_baselines.png`)** | Clean, legible, shows `collat:20`, `raw -1`, exploratory `dock` title; AIMNet2 bar shifts `52.3% → 51.7%` after `N1` | **PASS** *(`N1` update)* |
| **Fig 4 (`fig4_component_concentration_and_five_pose.png`)** | Clean layout, clear oracle labeling; Panel A `8gwd` AIMNet2 bar shifts `6 → 5` (`5/8` total) after `N1` | **PASS** *(`N1` update)* |
| **Fig 5 (`fig5_strain_and_reliability.png`)** | Clean layout, separated `p/v/nc`; Panel B legend `>500 steps` imprecise for OpenMM `classical_mm` (`2000` iter polish) | **MINOR LABEL DEFECT (`m7`) + strain check after `N1`** |

---

## 5. Exact Remaining Action Items for Q1 JCIM Submission

1. **Fix `N1` deterministically (CPU-only, zero GPU compute):**
   - Repair `_infer_assigned_copy_idx()` to match `r"copy_?(\d+)"` (matching both `_ligand_copy{k}.sdf` and `_copy_{k}.sdf`).
   - Run a deterministic post-audit PoseBusters (`redock` + `dock`) and `copy_strain_metrics` rescore on the **exact `ost_model_ligand` copy** across all `277` mismatched `dev_310` rows and all `120` mismatched `test_86_locked` rows (using the already-persisted multi-copy SDFs on disk).
   - Check whether `dev_310` clean-pocket gate selection (`0.07094` vs `0.06924`) changes; document the Protocol v6 → v6.1 scoring erratum transparently; regenerate all downstream CSVs, Tables 1–3, and Figs 2–5 (`pocket_aimnet2_tethered` `redock +8`, `dock +10`, overlap `6/10`, uncond Joint `41.86%`).
   - Add a unit test in `src/test_jcim_post_audit.py` asserting `_infer_assigned_copy_idx(".../seed-1_sample-0_ligand_copy1.sdf", 2) == 1` and verifying zero copy-index mismatches between `ost_model_ligand` and the PoseBusters-scored SDF across all arms.
2. **Fix `N2` across prose:** Update `JCIM_MANUSCRIPT_DRAFT.md:14`, `README.md:18`, and `PROJECT_PLAN.md:32` so `"0/79"` is accurately scoped to the **two tethered arms**, explicitly noting that untethered arms rescue `1–2/79` raw poses (`0–1/79` Joint) while causing `14–28` raw regressions.
3. **Fix `N3` chemistry & cohort tables:**
   - Fix `build_element_and_failure_breakdown()` (`src/jcim_post_audit_suite.py:1171`) to exclude hydrogen (heavy-element table) or run `Chem.AddHs()` (`H = 396/396 = 100%`), regenerating `element_coverage_and_failures.csv`.
   - Include `8t1q` in `gt_pocket_class_audit.csv` (`396/396` targets, with `scorable=False`).
   - Update `JCIM_MANUSCRIPT_DRAFT.md:46` from `26` to `30` modified-AA targets (including `MSE` on `4` dev targets) and add one sentence noting distal PTMs are represented as canonical amino acids in co-folded/prepared protein-only receptors.
4. **Resolve Minor Polish (`m5–m9`):**
   - Change Table 2 Holm header (`JCIM_MANUSCRIPT_DRAFT.md:112`) from `dock14 / all28` to `trig14 / all28`.
   - Update stale `0/59` retained cofactor text to `0/60` holdout GT-cofactor poses (`0/276` total GT-cofactor poses).
   - Adjust Fig 2B legend placement to eliminate point overlap and update Fig 5B legend from `(>500 steps)` to `(step/iter limit)`.
   - Clarify `55/83 (66.3%; 55/86 overall)` for `pocket_fident >= 80%`, fix `morgan_tanimoto < 30` (on 0–100 scale), add a one-sentence footnote distinguishing crystallization additives from biological cofactors in `organic_cofactor`, and include `figures/*.png` + `JCIM_MANUSCRIPT_DRAFT.md` in `post_audit_manifest.json`.

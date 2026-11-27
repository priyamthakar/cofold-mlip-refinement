# Independent Adversarial Audit — NEON (Hostile JCIM Reviewer & Scientific Design Lens)

**Auditor:** NEON (Independent Adversarial Review — Primary Lens: Hostile Journal Reviewer & Scientific Design, Checks G, D, B, I; Full Coverage A–I)  
**Date:** 2026-11-25  
**Target Study:** `E:\JCIM\projects\01_cofold_mlip_refinement` (Protocol v6; `dev_310` + `test_86_locked`)  
**Status:** Complete. All checks A–I independently verified on disk; zero project files modified.

---

## 1. Verdict (3 Sentences)

**The headline claim is NOT supported as a scientifically meaningful or MLIP-justified refinement result, and is only narrowly, tautologically supported as a PoseBusters-checker repair artefact.** While the exact arithmetic on `test_86_locked` (`38.95%` to `44.19%`, `+9` rescues, `0` regressions) reproduces from `scored_results.csv`, the "0 regressions" claim is a mathematical tautology of gating solely on PoseBusters failure when PoseBusters pass is a conjunct of the endpoint, and the frozen gate actually **degrades** crystal accuracy (`0` raw accuracy rescues, `2` raw accuracy regressions, `9/9` rescued poses showing worse `LDDT-PLI`, `6/9` worse `RMSD`). Worse, the classical MM control (`classical_mm_pocket_tethered`) outperforms the MLIP arm (`pocket_aimnet2_tethered`) both unconditionally (`43.60%` vs `42.44%`) and under the identical PoseBusters-fail gate (`44.77%`, `10` rescues, `0` regressions, equal-component gain `+4.57%` vs `+2.74%`), the pre-specified D2 primary clean-pocket cohort is completely null (`+3` rescues, `+2.65 pp`, `p = 0.25`, 95% CI includes zero), and 6 of the 9 holdout rescues come from a single cobalt-oxidoreductase component (`8gwd`) whose catalytic metal was stripped from the receptor and whose flattened non-aromatic rings are trivially puckered on a laptop CPU in 56–101 ms without protein, GPU, or MLIP.

---

## 2. Ranked Findings

### F-01 — Mathematical Tautology of "0 Regressions" & Hidden Destruction of Crystal Accuracy
- **Severity:** **Critical**
- **Checks:** D (Endpoint validity & circularity), I (Claim vs evidence)
- **Claim affected:** Headline claim ("raises the joint endpoint from 38.95% to 44.19% (9 rescues, 0 regressions)" — `CURRENT_STATUS.md:122`, `PROJECT_PLAN.md:78`, `DEV310_FINDINGS_AND_TEST86_PLAN_2026-11-24.md:48`).
- **Exact evidence:**
  - `work/dev_310/frozen_gate_config.json:41-42`: `strain_thresh_kcal: 999.0`, `trigger_on_pb_fail: true`. Across all poses, `max(mmff_global_strain_kcal)` is `217.79` (`test_86_locked`) and `218.672` (`dev_310`), so `0` poses ever trigger on strain. The gate triggers **exclusively** when `pb_all_pass_base == False` (`src/gate_and_figures.py:179-181`).
  - The primary endpoint is `joint_acc_pb = correct & pb_all_pass` (`src/analyze_pilot.py:168`). Whenever `pb_all_pass_base == False`, `joint_acc_pb_base` is **necessarily `False`**. Because poses with `joint_acc_pb_base == True` can **never** trigger the gate, `joint_regressions == 0` is a mathematical identity (`0/0` eligible) regardless of what the refiner does — even adding Gaussian noise or translating the ligand 100 Å into space guarantees `0` joint regressions.
  - Meanwhile, raw crystal accuracy (`RMSD < 2.0 Å & LDDT-PLI > 0.8`) is **net negative** under the frozen gate on both splits:
    - `work/test_86_locked/frozen_gate_evaluation.json:104-106`: `raw_acc_rescues = 0`, `raw_acc_regressions = 2`, `raw_acc_net_gain = -2` (`54.07% -> 52.91%`; specifically `boltz2 8ix9__1__2.A__2.D_2.E_2.F` `lDDT 0.8134 -> 0.7948` and `protenix 8hx4__1__2.A__2.B_2.C_2.D` `lDDT 0.8376 -> 0.7819`).
    - `work/dev_310/frozen_gate_config.json:58-60`: `raw_acc_rescues = 1`, `raw_acc_regressions = 8`, `raw_acc_net_gain = -7` (`53.68% -> 51.96%`).
  - Across the `66` triggered-and-converged holdout poses, median `ΔRMSD = +0.0169 Å` (`40/66 = 60.6%` worsened) and median `ΔLDDT-PLI = -0.0120` (`49/66 = 74.2%` worsened). Across the **9 "rescued" holdout poses themselves**, **9/9 (100%)** suffered worse `LDDT-PLI` (median `-0.0481`) and **6/9 (66.7%)** suffered worse `RMSD` (median `+0.0175 Å`).
- **Why it matters:** Presenting "0 regressions" implies the refinement method is safe and non-destructive, when in reality zero joint regressions is a trivial arithmetic consequence of gating on a failing conjunct of the endpoint while silently breaking accurate crystal poses (`0` rescues vs `2` regressions on holdout; `1` vs `8` on dev).
- **What would resolve it:** Explicitly state that `0` joint regressions is a mathematical identity of a PB-fail-only gate; promote raw crystal accuracy (`+0/-2` on holdout) and continuous `ΔRMSD`/`ΔLDDT-PLI` on triggered poses to co-headline status; never market "0 regressions" as an empirical property of AIMNet2.
- **Confidence:** High.

---

### F-02 — MLIP (`AIMNet2`) Adds Zero Value Over Classical MM (`classical_mm_pocket_tethered` Wins on Every Holdout Cohort, Both Unconditionally and Gated)
- **Severity:** **Critical**
- **Checks:** G (Baselines & controls), A (Recompute), I (Claim vs evidence)
- **Claim affected:** Study premise (`PROJECT_PLAN.md:31`, `README.md:14`, `CURRENT_STATUS.md:69`, `DEV310_FINDINGS_AND_TEST86_PLAN_2026-11-24.md:23`) that AIMNet2 MLIP provides a meaningful advantage (at least in cofactor pockets) or justifies selecting `pocket_aimnet2_tethered`.
- **Exact evidence:**
  - **Unconditional ITT on `test_86_locked`** (`work/test_86_locked/go_nogo_summary.csv:39,42,49`; `primary_clean_pockets_itt.csv:39,42,49`; `secondary_special_pockets_itt.csv:39,42,49`):
    - **All poses (`N=172`):** `classical_mm_pocket_tethered` = **43.60%** (`+10/-2`, net `+8`, EqComp `+3.99%`) vs `pocket_aimnet2_tethered` = **42.44%** (`+9/-3`, net `+6`, EqComp `+1.20%`). Head-to-head AIMNet2 minus MM: `1` win vs `3` losses (net `-2`, EqComp `-2.79% [-7.69%, +0.19%]`).
    - **Primary clean pockets (`N=113`):** `classical_mm_pocket_tethered` = **46.02%** (`+3/-1`, EqComp `+2.43%`) vs `pocket_aimnet2_tethered` = **45.13%** (`+3/-2`, EqComp `+1.04%`).
    - **Secondary cofactor pockets (`N=59`) — where `dev_310` claimed AIMNet2 uniquely shined:** `classical_mm_pocket_tethered` = **38.98%** (`+7/-1`, EqComp **`+6.32%`**) vs `pocket_aimnet2_tethered` = **37.29%** (`+6/-1`, EqComp **`+1.32%`**).
  - **Identical PB-fail Gate on `test_86_locked` (independently recomputed):**
    - `classical_mm_pocket_tethered` gate: **44.77%** (`77/172`, `+10/-0`, `5/52` components improved, **EqComp `+4.57% [+0.72%, +9.86%]`**, component Wilcoxon `p=0.0422`, RawAcc `+0/-1`) — beating the frozen `pocket_aimnet2_tethered` gate (**44.19%**, `76/172`, `+9/-0`, `4/52` components, **EqComp `+2.74% [+0.24%, +5.87%]`**, component Wilcoxon `p=0.0656`, RawAcc `+0/-2`) on **all poses, cofactor pockets (`40.68%` vs `38.98%`, EqComp `+6.58%` vs `+1.58%`), Boltz-2 (`47.67%` vs `46.51%`), raw-accuracy preservation (`-1` vs `-2`), and runtime (`3.60 s` vs `4.44 s`)**, while tying identically on clean pockets (`46.90%`, `+3/-0`, with `0` triggered failures vs AIMNet2's `1`).
    - **Head-to-head gated (`AIMNet2 gate - MM gate`, `N=172`):** `1` AIMNet2 win vs `2` MM wins (net `-1`, `-0.58% [-3.75%, +1.43%]`, **EqComp `-1.83% [-5.77%, +0.29%]`**). The **sole** AIMNet2 win (`protenix 8i2u`, `8gwd` component) occurred only because OpenFF Sage 2.2 lacks silicon parameters (`arm_failed: UnassignedBondError: (C1 C)-(Si1 Si)`), NOT because AIMNet2 physics beat MM. Conversely, on **both** `boltz2 8ix9` and `protenix 8ix9` (organic cofactor `NDP`, `q=-4`), **both arms converged cleanly and classical MM rescued both while AIMNet2 failed both** — AIMNet2 even broke `boltz2 8ix9`'s crystal accuracy (`lDDT 0.8134 -> 0.7948`) while MM preserved it (`0.8056`), and on `protenix 8ix9` AIMNet2 compressed an internal `O36–H65` contact to `1.742 Å` (failing PB) while MM kept it at `2.062 Å`.
  - **Clean-pocket invariance:** On `test_86_locked` clean pockets (`N=113`), **ALL 6 refined arms** — including unconstrained full-protein `classical_mm` — produce the **exact same `+3/-0` (`44.25% -> 46.90%`, EqComp `+3.12%`)** under the PB-fail gate!
  - **Fragility of dev selection:** Even on `dev_310` clean pockets (`work/dev_310/frozen_gate_config.json:368-419`), gated `classical_mm_pocket_tethered` had MORE rescues (`31` vs `29`), higher Joint% (`44.83%` vs `44.12%`), and half as many raw-accuracy regressions (`4` vs `8`), losing selection by a `0.0017` equal-component tiebreaker (`0.06924` vs `0.07094`) solely because of **one single pose** (`protenix 8jg8` in 4-pose component `8c1m`) failing OpenFF `UnassignedTorsionError: (O-S-O-C)`. Leaving out component `8c1m` in nested LOCO (`frozen_gate_config.json:191-199`) immediately flipped gate selection to `classical_mm_pocket_tethered`.
- **Why it matters:** The entire MLIP motivation collapses on the locked holdout: the observed PoseBusters-pass gain comes from the **PB-fail gate + 5 Å pocket + `k=2.0` tether**, not from AIMNet2. In head-to-head converged comparisons, AIMNet2 underperforms classical Amber14SB/OpenFF Sage 2.2 on every holdout cohort.
- **What would resolve it:** Reframe the manuscript honestly as a negative/diagnostic finding showing classical tethered minimization matches or outperforms AIMNet2 on both clean and cofactor holdout pockets, and report the classical-tethered gate directly alongside the frozen AIMNet2 gate.
- **Confidence:** High.

---

### F-03 — Pre-Specified Primary Cohort (D2 Clean Pockets) Is Null & Headline Switches to All Poses Driven by One Single Cofactor Cluster
- **Severity:** **Critical**
- **Checks:** C (Freeze integrity / post-hoc choices), F (Statistics), I (Claim vs evidence)
- **Claim affected:** Headline claim ("raises the joint endpoint from 38.95% to 44.19% ... clean pockets 44.25% to 46.90%; cofactor pockets 28.81% to 38.98%" — `CURRENT_STATUS.md:122`, `PROJECT_PLAN.md:78`, `DEV310_FINDINGS_AND_TEST86_PLAN_2026-11-24.md:42-48`).
- **Exact evidence:**
  - Protocol v6 Decision D2 (`PROJECT_PLAN.md:66`, `CURRENT_STATUS.md:12`, `work/dev_310/frozen_gate_config.json:5-6`) explicitly pre-specified **Clean Pockets (`clean_organic`, `homomultimer_clean`)** as the **PRIMARY cohort** and cofactor pockets as a **secondary stratum** specifically because the receptor strips cofactors/metals.
  - On the **pre-specified Primary Clean-Pocket Holdout (`N=113, K=36`)**:
    - Frozen gate (`frozen_gate_evaluation.json:45-50`): `50/113 (44.25%) -> 53/113 (46.90%)`, only **`+3` rescues** (`+2.65 pp`), across `3/36` components.
    - Independent inference: Pose-weighted cluster bootstrap 95% CI = **`[+0.00%, +5.97%]`**, Equal-component 95% CI = **`+3.12% [+0.00%, +7.64%]`**, exact McNemar **`p = 0.250`**, component sign test **`p = 0.250`**, component Wilcoxon **`p = 0.1025`**. Completely non-significant.
  - On the **Secondary Cofactor Holdout (`N=59, K=19`)**:
    - All **6 of 6 rescues** come from **ONE SINGLE COMPONENT** (`8gwd__1__2.A__2.B_2.C`, a congeneric cobalt-oxidoreductase series: `boltz2 8hx2`, `protenix 8i2u, 8j3c, 8hym, 8hxh, 8hyp`).
    - Component-level inference: **`1 / 19` components improved**, **EqComp = `+1.58% [+0.00%, +4.74%]`**, component sign test **`p = 1.000`**, component Wilcoxon **`p = 0.3173`**.
  - On **All Poses (`N=172, K=52`)**: Only **`4 / 52` components** improved (`8gwd`: 6 poses; `8atb`, `8wjy`, `8qel`: 1 pose each). Component sign test **`p = 0.125`**, component Wilcoxon **`p = 0.0656`** — NOT significant at $\alpha = 0.05$ at the independent-component level (only naive pose-level McNemar `p = 0.0039`, which falsely treats 6 correlated `8gwd` poses as independent, appears significant).
  - Yet `PROJECT_PLAN.md:78` and `CURRENT_STATUS.md:122` promote the pooled "All poses" number (`38.95% -> 44.19%`) to the headline instead of the pre-specified D2 primary clean-pocket null result (`+3` poses, `p = 0.25`), while omitting all CIs and *p*-values from `frozen_gate_evaluation.json`.
  - Additionally, Decision D1 (`2026-11-23`, `CURRENT_STATUS.md:11,23,25`; `PROJECT_PLAN.md:95`) switched the primary endpoint from raw crystal accuracy to Joint `Acc & PB` and added tethered arms *after* inspecting the 40-target pilot v4/v5 where raw crystal accuracy regressed across all arms (`-1` to `-6`), and those same 40 targets remained inside `dev_310`.
- **Why it matters:** Leading with a pooled cohort where 67% of rescues come from `1/19` cofactor components after the pre-specified primary cohort comes back null (`p = 0.25`) is textbook outcome-reporting bias.
- **What would resolve it:** Report the pre-specified D2 primary clean-pocket cohort first with its exact component-clustered CI and `p = 0.25` (null); disclose prominently that all 6 cofactor rescues belong to 1 of 19 components (`8gwd`); report component-level p-values for every headline claim.
- **Confidence:** High.

---

### F-04 — "Zero-Crystal-Knowledge Gate" Actually Requires Crystal `mol_true` via `PoseBusters(config="redock")`
- **Severity:** **Critical**
- **Checks:** D (Endpoint validity & circularity), B (Leakage)
- **Claim affected:** `src/gate_and_figures.py:122` ("Evaluate a zero-crystal-knowledge gate"), `DEV310_FINDINGS_AND_TEST86_PLAN_2026-11-24.md:30` (presenting the PB-fail gate as a deployable prospective rule).
- **Exact evidence:**
  - `src/score_poses.py:160-162`: `cfg = "redock" if (ref_lig_sdf is not None and ref_lig_sdf.is_file()) else "dock"`, passing `str(ref_lig_sdf)` (the ground-truth crystal ligand `mol_true`) to `PoseBusters(config="redock")`.
  - In `work/test_86_locked/scored_results.csv`, **172/172** untouched poses (and `618/618` in `dev_310`) have `pb_config == 'redock'` and `pb_total_checks == 27`.
  - Unlike crystal-blind `PoseBusters(config="dock")` (22 checks), `config="redock"` compares predicted poses against **crystal `mol_true`** for `tetrahedral_chirality`, `double_bond_stereochemistry`, `molecular_formula`, and `molecular_bonds`.
  - In `test_86_locked`, **`40 / 67` (59.7%)** of gate-triggered poses failed `pb_chirality` and `3/67` failed `pb_double_bond_stereo`; by `pb_pass_count == 26/27` (or `25/27` with both stereo False), **`28 / 67` (41.8%)** of all holdout gate triggers failed **EXCLUSIVELY crystal-dependent stereochemistry checks** with ZERO physical clashes, bond, angle, or energy violations (`dev_310`: **`55 / 182` = 30.2%**).
  - Crucially, **`protenix 8hx4`** — one of the 2 holdout raw-accuracy regressions (`lDDT 0.8376 -> 0.7819`) — triggered with `pb_chirality == False` (`25/27 -> 26/27`), demonstrating that crystal-dependent triggering directly caused avoidable damage.
- **Why it matters:** A gate requiring experimental `mol_true` to trigger cannot be deployed prospectively on unsolved structures. Moreover, local energy minimization cannot invert tetrahedral chirality to match `mol_true`, so triggering on `redock` chirality failures wastes GPU compute and degrades already-accurate poses (`8hx4`).
- **What would resolve it:** Recompute all triggers and prospective gate evaluations strictly using crystal-blind `PoseBusters(config="dock")` (`mol_true=None`), separating physical-validity repair from crystal-identity stereochemistry checks.
- **Confidence:** High.

---

### F-05 — 100% of Holdout Rescues Repair Already-Correct Poses (`0/79` Wrong Poses Rescued), and 7–8/9 Are Trivial `AddHs`/Checker Artefacts Fixable in 33–101 ms on CPU
- **Severity:** **Critical**
- **Checks:** D (Endpoint validity), G (Baselines & missing controls), I (Claim vs evidence)
- **Claim affected:** Scientific motivation (`PROJECT_PLAN.md:24` — "Nearly half of all top-pose failures ... are local geometry near-misses ... within `< 3 Å`") and chemical significance of the 9 holdout rescues.
- **Exact evidence:**
  - **Zero rescue of wrong poses on holdout (`work/test_86_locked/stratified_by_start_bucket.csv:10-13,22-25`):** Across all **79 wrong holdout poses** (`2_RMSD<2_LDDT_Fail`: 17; `3_RMSD_2_to_3`: 17; `4_RMSD>=3`: 45), BOTH `pocket_aimnet2_tethered` and `classical_mm_pocket_tethered` achieve **0 raw rescues and 0 Joint rescues** (`0 / 34` local `<3 Å` near-misses rescued; median `ΔRMSD` is positive/worse and median `ΔLDDT-PLI` is negative/worse in every near-miss bucket). **100% (`9/9` AIMNet2; `10/10` MM)** of holdout rescues occur in `1_Already_Correct` (`base_acc == True`). Even on `dev_310`, **29/29 (100%)** clean-pocket gated rescues and **42/43 (97.7%)** all-pose gated rescues were already crystal-accurate before refinement (`24/29` clean rescues failed `pb_no_clashes`).
  - **3D geometric audit + local CPU MMFF94s controls on all 9 frozen-gate holdout rescues** (`neon_deep_dive_out.txt`, `neon_r2_controls_out.txt`; raw Boltz-2/Protenix CIFs contain **0 hydrogens**):
    1. **`boltz2 8br5` (clean, `pb_internal_energy=False`):** Pipeline `Chem.AddHs(addCoords=True)` (`src/refine_poses.py:474`) placed two unrelaxed hydrogens **`0.980 Å` apart** (`H35–H36`, topological separation 6; heavy-atom min dist `2.659 Å` vs crystal `2.643 Å`). Local CPU **H-only MMFF94s (`105 ms`, `0.0033 Å` heavy shift)** drops energy by `84.5 kcal/mol` and opens `H35–H36` to `1.617 Å`; **ligand-only tethered MMFF94s (`75.5 ms`, no protein/GPU/MLIP)** opens it to `2.409 Å` (`ΔE = 117.5 kcal/mol`).
    2. **`boltz2 8wjy` (clean, `pb_no_clashes=False`):** Minimum ligand-to-protein heavy-atom distance is `2.436 Å`, while minimum all-atom distance is **`0.944 Å`** — an unrelaxed `PDBFixer`/`AddHs` hydrogen clash (`0.944 -> 1.846 Å`), NOT a heavy-atom steric collision. Across ALL `20` `pb_no_clashes=False` triggered holdout poses, **`10 / 20` (50%)** have NO heavy-atom clash (`>= 2.2 Å`) and ONLY hydrogen-involved clashes (`< 1.5 Å`) introduced by `PDBFixer`/`AddHs` (`neon_r2_controls_out.txt:62`).
    3. **`protenix 8qel` (clean, `fails=[]` among 6 logged PB cols):** Passed **ALL 26 PoseBusters checks (`fails=[]`)** in the original Runs N' Poses `posebusters_results/protenix.csv` for the **exact same `seed=1854063340, sample=0`** (`neon_deep_dive_out.txt:142`)! In the pipeline's `untouched` SDF (`neon_r2_controls_out.txt:40`), exocyclic alkene `C6=C7` has max plane deviation `0.3172 Å` heavy-only / **`0.3969 Å` with `AddHs` H25** (above PoseBusters' `0.25 Å` `double_bond_flatness` cutoff). **Local CPU in-vacuo ligand-only tethered MMFF94s (`32.6 ms`, zero protein/GPU/MLIP)** flattens `C6=C7` to **`0.0315 Å`** — 7× flatter than GPU `pocket_aimnet2_tethered` (`0.2292 Å`)!
    4. **All 6 `8gwd` cofactor rescues (`boltz2 8hx2`, `protenix 8hxh, 8hym, 8hyp, 8i2u, 8j3c`):** None failed any of the 6 logged PB columns; original Runs N' Poses `protenix.csv` confirms **`non-aromatic_ring_non-flatness`** on all 5 Protenix structures (`neon_deep_dive_out.txt:136-141`). Direct 3D check confirms all 6 have a flat non-aromatic 6-membered `CCCCCC` ring (`0.016–0.025 Å` vs `0.05 Å` PB cutoff; crystal `0.256–0.400 Å`). **Local CPU in-vacuo ligand-only tethered MMFF94s (`56–101 ms`, zero protein/GPU/MLIP)** puckers **5 of 6** (`8hxh, 8hym, 8hyp, 8i2u, 8j3c`) to **`0.313–0.350 Å`** — including Si-containing `8i2u` (`0.016 -> 0.313 Å` in `76.9 ms`)! Meanwhile, GPU `pocket_aimnet2_tethered` **degraded `LDDT-PLI` by `-0.044` to `-0.055` on all 6 poses**.
- **Why it matters:** The study rescues **0/79** wrong poses on the holdout, and its entire apparent "gain" consists of fixing `AddHs`/`PDBFixer` hydrogen artefacts (`8br5`, `8wjy`, plus half of all `pb_no_clashes` triggers), flattening one alkene (`8qel`), and puckering flat cyclohexyl rings in one congeneric oxidoreductase series (`8gwd`) — 7/9 of which are solved in **33–101 ms on CPU** without a protein pocket, GPU, or MLIP.
- **What would resolve it:** Add (a) an H-only relaxed `untouched` baseline (so `AddHs`/`PDBFixer` clashes are not misattributed to co-folders), (b) a CPU ligand-only tethered MMFF94s/OpenFF repair baseline, and (c) log all 27 PoseBusters sub-checks explicitly (not just 6).
- **Confidence:** High.

---

### F-06 — All Metal Ions and Organic Cofactors Are Silently Stripped From Every Receptor PDB (Including `untouched`), Invalidating Cofactor Physics & PoseBusters Scoring
- **Severity:** **Critical**
- **Checks:** D (Endpoint validity), G (Scientific design / physical validity)
- **Claim affected:** Cofactor-pocket gain (`28.81% -> 38.98%`, `+10.17 pp`) and `CURRENT_STATUS.md:69` ("Where MLIP shines (`N = 212` metal/organic-cofactor pockets)").
- **Exact evidence:**
  - `src/refine_poses.py:497-525` retains ONLY residues in `PROTEIN_RESNAMES` (standard amino acids + protonation variants + MSE). Every metal ion (`Co`, `Zn`, `Mg`, `Fe`, etc.) and organic cofactor (`NAD`, `FAD`, `HEM`, `ATP`, etc.) is stripped BEFORE `PDBFixer`, BEFORE refinement, and BEFORE writing `*_receptor.pdb`.
  - Direct verification on `work/test_86_locked/refined/untouched/`: **`0 / 59` cofactor-pocket receptor PDBs retain any non-protein residue**.
  - Direct 3D measurement against the stripped heterogens in the raw predicted CIFs: **`43 / 59`** cofactor poses have a stripped metal/cofactor within `5.0 Å` of the ligand (`15` within `2.0 Å`, including all 6 `8gwd` rescues where the catalytic `Co` ion sits at **`1.94–2.05 Å`** coordination distance from the ligand).
  - In `9 / 43` cases, `pocket_aimnet2_tethered` moved the ligand `>0.05 Å` *into* the empty void left by the deleted cofactor/metal; `5` refined ligands end `<2.0 Å` from the stripped heterogen's coordinates.
  - Because `score_with_posebusters()` receives this stripped protein-only `receptor_pdb` (`src/score_poses.py:313`), PoseBusters' `minimum_distance_to_inorganic_cofactors`, `minimum_distance_to_organic_cofactors`, and cofactor volume-overlap checks pass trivially by vacuity!
  - Moreover, AIMNet2's supported element set (`src/refine_poses.py:59`) contains **ZERO metals**. Claiming AIMNet2 "shines in metal-cofactor pockets" when the metal was deleted and AIMNet2 cannot simulate metals is physically indefensible.
- **Why it matters:** Running minimization in an unphysical apo cavity with catalytic metals/cofactors deleted causes `classical_mm` to explode from unscreened chelating side-chain charges (`46.23% -> 21.23%` dev; `28.81% -> 16.95%` test), artificially inflates tethered arms merely for refusing to move, and blinds PoseBusters to cofactor clashes.
- **What would resolve it:** Exclude cofactor/metal pockets from protein-only refinement claims altogether (as D2 originally intended) or parameterize and retain all cofactors/metals during both refinement and PoseBusters scoring.
- **Confidence:** High.

---

### F-07 — Model-Dependent `pocket_class` Assignment Splits the Exact Same PDB Target Across Primary & Secondary Cohorts (`18/86` Test Targets Discordant)
- **Severity:** **Major**
- **Checks:** D (Cohort validity), E (Denominators)
- **Claim affected:** Primary clean-pocket (`N=113`) vs secondary cofactor (`N=59`) cohort definitions (`CURRENT_STATUS.md:12,122`, `DEV310_FINDINGS_AND_TEST86_PLAN_2026-11-24.md:46-47`).
- **Exact evidence:**
  - `src/refine_poses.py:481-490` assigns `pocket_class` dynamically from each model's **predicted CIF** rather than the experimental crystal structure.
  - Consequently, **`18 / 86` (20.9%) targets in `test_86_locked`** and **`27 / 310` (8.7%) targets in `dev_310`** receive **different `pocket_class` labels for Boltz-2 vs Protenix on the exact same PDB complex**.
  - Direct CIF inspection (`neon_deep_dive_out.txt:102-122`) identifies the exact failure modes:
    - **Element corruption in Boltz-2 CIFs:** On all 10 `8gwd` cobalt-oxidoreductase targets (e.g., `8hx2`, `8i2u`), Protenix outputs catalytic cobalt properly as `L01({'Co': 1})` (`metal_cofactor`), whereas Boltz-2 outputs the cobalt atom as carbon `LIG1({'C': 1})`, causing `refine_poses.py` to misclassify all 10 Boltz-2 predictions as `organic_cofactor`!
    - **Primary/Secondary boundary crossings:** On `8fwz__1__1.B__1.E`, Boltz-2 outputs only 1 ligand copy and omits `PO4` (`clean_organic`, **Primary cohort**), whereas Protenix outputs 2 ligand copies + `PO4` (`organic_cofactor`, **Secondary cohort**), creating asymmetric odd denominators (`57` Boltz-2 vs `56` Protenix = `113` clean; `29` Boltz-2 vs `30` Protenix = `59` cofactor). In `dev_310`, **6 targets** (`8b5s, 8ftr, 8i1o, 8ooj, 8r42, 9eun`) similarly cross the primary/secondary boundary (`207` Boltz-2 vs `201` Protenix clean).
- **Why it matters:** A cohort stratification label must be a fixed biological property of the ground-truth target, not a bug in how one co-folder writes metal elements or drops heterogens. Model-dependent cohort assignment breaks paired Boltz-2/Protenix comparability within cohorts.
- **What would resolve it:** Define `pocket_class` strictly from ground-truth crystal metadata (`annotations.csv` / PDB chemical components), never from predicted CIFs.
- **Confidence:** High.

---

### F-08 — Severe Benchmark Redundancy & Training-Set Memorization (`dev_310` Kish $N_{\text{eff}}=2.32$; `test_86` Median `pocket_fident = 100%`)
- **Severity:** **Major**
- **Checks:** B (Leakage & contamination), F (Statistics)
- **Claim affected:** Generalizability and benchmark representativeness (`PROJECT_PLAN.md:13,36`, `README.md:14`).
- **Exact evidence:**
  - **Development split collapse (`analysis/pose_study/split.csv`):** Although nominal $N = 310$ targets (`34` components), **`202 / 310` (65.2%)** belong to **ONE single transitive mega-component** (`7fw3__1__1.A__1.B`, spanning 99 unique Murcko scaffolds chained via common purine-nucleoside/nucleotide/cofactor edges across transferases, hydrolases, and lipid-binding proteins), yielding a **Kish effective target sample size of $N_{\text{eff}} = 2.32$**! In nested LOCO CV (`work/dev_310/frozen_gate_config.json:81-89`), `7fw3` alone drove **`21 / 28` (75.0%)** of clean-pocket rescues while `19/27` components had `0`.
  - **Holdout concentration:** `test_86_locked` has `52` components (`Kish N_eff = 28.89` targets), with largest component `8gwd` (`10` cobalt-oxidoreductase structures with `pocket_fident = 96–100%`) driving **`6 / 9` (66.7%)** of all frozen-gate rescues.
  - **High structural similarity to co-folder training data (`data/runs_n_poses_v6/annotations.csv`):** Although PDB release dates are strictly post-cutoff (`2023-06-07` to `2024-05-29`, after Boltz-2's `2023-06-01` and Protenix-v1's `2021-09-30` cutoffs), **`test_86_locked` has median `pocket_fident = 100.00%`** (`55/83 = 66.3%` have `pocket_fident >= 80%`; `47/83 = 56.6%` have `>= 95%`), and **`60/86` (69.8%)** have either `pocket_fident >= 80%` or `morgan_tanimoto >= 70%`. Only **`6 / 86` (7.0%)** are truly out-of-distribution (`pocket_fident < 50%` AND `morgan_tanimoto < 30%`).
  - **`7 / 9` holdout rescues** (`8hx2: 97%`, `8br5: 100%`, `8i2u: 96%`, `8j3c: 100%`, `8hym: 100%`, `8hxh: 96%`, `8hyp: 100%`) occur on near-memorized pockets (`pocket_fident >= 96%`); only **`1 / 9`** (`8wjy`, `pfid=43%`) has `pocket_fident < 50%`.
- **Why it matters:** Post-cutoff release dates ensure chronological separation, not structural novelty. Co-folders already produce `0.3–1.1 Å` crystal-accurate poses on memorized pockets, providing almost no evidence on genuine OOD targets where co-folding actually fails.
- **What would resolve it:** Add a second independent, low-homology temporal benchmark (post-2025 PDB complexes filtered to `<50%` pocket identity) and report OOD-stratified gated metrics explicitly.
- **Confidence:** High.

---

### F-09 — Statistical Methodology Flaws: Correlated-Pose McNemar, Uncorrected Multiplicity, Missing Gate Uncertainty, & ITT/PP Denominator Nuances
- **Severity:** **Major**
- **Checks:** F (Statistics), E (Denominators)
- **Claim affected:** Statistical significance claims across `work/dev_310/*.csv`, `work/test_86_locked/*.csv`, and `DEV310_FINDINGS_AND_TEST86_PLAN_2026-11-24.md:18-21,46-48`.
- **Exact evidence:**
  - **Anti-conservative pose-level McNemar (`src/analyze_pilot.py:213-217,302,322`):** Applies `binomtest` directly to **correlated poses** (pooling Boltz-2 and Protenix on the same PDB complex as 2 independent observations, AND treating all 202 `7fw3` targets or 10 `8gwd` targets as independent). On `test_86_locked` cofactor pockets, pose-level McNemar yields `p = 0.0312` for `+6/-0` poses that all sit inside **1 single component (`1/19`, component sign `p = 1.000`, component Wilcoxon `p = 0.3173`)**; on all poses, pose-level `p = 0.0039` masks non-significant component tests (`p_sign = 0.125`, `p_wilc = 0.0656`).
  - **Zero uncertainty reported on the confirmatory gate:** `work/test_86_locked/frozen_gate_evaluation.json` reports **zero confidence intervals and zero *p*-values** — only raw point counts.
  - **Massive uncorrected multiplicity:** `summarize_comparisons()` emits `51` hypothesis rows × `3` cohorts × `2` regimes (ITT/PP) × `2` endpoints = `612` unadjusted p-values per split, while `fit_best_gate()` searches `55` candidate rules (`1 + 6 arms × 9 rules`) on `dev_310`.
  - **Zero-event Clopper-Pearson bound:** Even ignoring the tautology in F-01, claiming "0 regressions" on clean-pocket raw accuracy (`0/39` triggered) carries a 95% Clopper-Pearson upper bound of `9.0%` (`0/67` still allows up to `5.4%`).
  - **ITT/PP asymmetry (`Check E`):** On `test_86_locked` clean pockets, PP (`N=112`, `frozen_gate_evaluation.json:21`) drops the 1 triggered non-converged pose (`protenix 7g90`, `base_acc=False`), inflating final Joint% from `46.90%` (ITT) to `47.32%` (PP). Meanwhile, in unconditional cofactor `classical_mm_pocket_tethered`, ITT fallback to `untouched` converts failed `boltz2 8i2u` (`base_joint=True`) back to `True` (`38.98%` ITT vs `37.29%` raw unimputed).
- **Why it matters:** Treating clustered poses and paired Boltz-2/Protenix runs as i.i.d. inflates apparent significance by an order of magnitude, converting a non-significant 4-component shift into a false confirmatory win.
- **What would resolve it:** Make component-level Wilcoxon/sign/permutation tests and cluster-bootstrap 95% CIs the primary inferential test for the frozen gate; average/pair Boltz-2 and Protenix within target; apply Holm-Bonferroni correction to secondary contrasts.
- **Confidence:** High.

---

### F-10 — Missing Essential Baselines & Straw-Man Untethered Arms
- **Severity:** **Major**
- **Checks:** G (Baselines & missing controls)
- **Claim affected:** Claim that 5 Å GPU pocket refinement (especially AIMNet2) is required to obtain the observed PoseBusters/joint gain.
- **Exact evidence:**
  - **Four essential controls missing:**
    1. **Untouched + H-only relaxation:** Mandatory because raw co-folder CIFs have 0 hydrogens and `Chem.AddHs`/`PDBFixer` create `0.94–0.98 Å` H-clashes (`8br5`, `8wjy`; `10/20` holdout `pb_no_clashes` fails).
    2. **CPU ligand-only tethered MMFF94s/OpenFF repair (zero protein, zero GPU):** Directly demonstrated in F-05 (`neon_r2_controls_out.txt:1-34`) to fix the failing PoseBusters geometry on **7/9** holdout rescues (`8br5`, `8qel`, and 5/6 `8gwd` flat rings including Si-containing `8i2u`) in **33–101 ms on CPU**!
    3. **5-pose confidence / PoseBusters-filtered reranking:** Directly computed from `data/runs_n_poses_v6/predictions.tar.gz`, best-of-5 oracle accuracy on `test_86_locked` is **`66.28%`** for Boltz-2 (`+9.30 pp` over top-1 `56.98%`) and **`58.14%`** for Protenix (`+6.98 pp` over `51.16%`) — dwarfing the `-1.16 pp` raw-accuracy loss from GPU refinement. Selecting the highest-confidence PoseBusters-passing sample out of the 5 already-generated diffusion poses was never tested.
    4. **Built-in co-folder steering potentials (e.g., Boltz-1x / FK steering):** Explicitly cited as prior art in `PROJECT_PLAN.md:39` (`boltz1x.csv` even resides inside `data/runs_n_poses_v6/posebusters_results.tar.gz`), yet never compared.
  - **Straw-man untethered arms:** `classical_mm` runs full-receptor implicit GBn2 in an apo cavity stripped of metals/cofactors without ligand restraints (`-24.29 pp` collapse in dev cofactors; `-11.86 pp` in test cofactors). All four untethered arms (`classical_mm`, `classical_mm_pocket`, `mlmm_aimnet2_pocket`, `pocket_aimnet2`) catastrophically degrade raw crystal accuracy on the holdout (`-7.56 pp` to `-15.70 pp`). Comparing tethered arms against untethered arms (`go_nogo_summary.csv:44-45,50-51`) demonstrates only that tethering prevents minimization drift, not that refinement improves binding modes.
- **Why it matters:** Without H-relaxed untouched, CPU ligand-only MMFF94s, and 5-pose PB-filtered reranking baselines, the study cannot justify deploying GPU pocket minimization or MLIPs.
- **What would resolve it:** Benchmark all three lightweight controls (H-only relax, ligand-only tethered MMFF94s, 5-pose PB-filtered reranking) on `dev_310` and `test_86_locked`.
- **Confidence:** High.

---

### F-11 — Freeze-Verification Dead Code, Skipped Holdout Preflight, Unpinned L4 Runtime, & Nondeterministic Retries
- **Severity:** **Major**
- **Checks:** C (Freeze integrity), H (Reproducibility)
- **Claim affected:** Cryptographic freeze enforcement (`src/gate_and_figures.py:11-13`), holdout execution sequence (`DEV310_FINDINGS_AND_TEST86_PLAN_2026-11-24.md:60-66`), and full reproducibility.
- **Exact evidence:**
  - **Dead `source_sha256` check:** `work/dev_310/frozen_gate_config.json:27-35` records SHA-256 hashes of 7 `src/*.py` files, and `src/gate_and_figures.py:11-13` claims it cryptographically pins source SHA-256s. Yet `verify_frozen_gate()` (`src/gate_and_figures.py:69-82`) **never reads or validates `source_sha256`**. (Independently verified: all 7 `src/*.py` files on disk and in `p1_test86_bundle.tar.gz` DO still match the frozen hashes, and `refinement_log.jsonl` records `code_sha256 = 9ba4a08d432a653e`.)
  - **Broken documented holdout script bypassed:** `run_test86_locked_gpu.sh:16,23,25` invokes nonexistent CLI flags (`gate_and_figures.py --verify-gate` and `preflight_chemistry.py --phase test_86_locked --unlock-test`, neither existing in `src/gate_and_figures.py` or `src/preflight_chemistry.py:212`). Actual holdout execution ran ad-hoc `colab_test86_run.sh`, which **skipped `preflight_chemistry.py`**, **skipped unit tests**, and ran unpinned `pip install --quiet gemmi` (line 6).
  - **Preflight false-negative on `dev_310`:** `work/dev_310/preflight_chemistry_summary.json` and `CURRENT_STATUS.md:116` claim `620/620` passed OpenFF preflight with `0` fails — yet actual `dev_310` refinement suffered **2 `prep_failed` (`8t1q` NAGL/AM1-BCC charge failure) and 4 `arm_failed: UnassignedTorsionError` (`8jg8` + 1 target)** in OpenFF!
  - **Missing L4 environment lock & stale 1-byte output:** `work/env_lock/env_manifest.json` is from the `dev_310` G4 Blackwell VM (`2026-11-23`), NOT the `test_86_locked` L4 VM; `test86_summary.tar.gz` omits `env_manifest.json` and preflight files. `setup_gpu_env.sh` uses unpinned versions (`openmm>=8.5`, `aimnet[ase]`, `posebusters`), and `env_manifest.json` lists `"openmm-ml": null`, `"openff-nagl": "0.0.0"`, and omits `openstructure`. Also `work/test_86_locked/itt_parity_clean_sensitivity.csv` is a stale 1-byte newline (`b'\n'`).
  - **Nondeterministic retries (`refinement_log.jsonl`):**
    - `work/dev_310/refinement_log.jsonl` has `4,383` lines for `4,340` unique keys (`26` repeated keys): **`15` differ in final energy by `>0.01 kJ/mol`** (up to `9,933.78 kJ/mol` on `8jjk`) and **`7` flipped convergence status** (`non_converged -> ok`, including `7fu7 pocket_aimnet2_tethered`, `1,090.25 kJ/mol` shift).
    - `work/test_86_locked/refinement_log.jsonl` has `3,612` lines (`3×` full passes: pass 1 failed `No module named 'openmm'`, pass 2 failed `matplotlib_inline.backend_inline`, pass 3 succeeded).
  - **Unit test gaps:** `src/test_pipeline.py` has `17` tests (docs claim `16`), all passing locally (`17/17`), but `test_harmonic_tether_calculator_matches_finite_difference` silently returns if `ase` is absent (`src/test_pipeline.py:468-469`), and zero tests exercise OpenMM, AIMNet2, PoseBusters, OST, or `source_sha256` checking.
- **Why it matters:** Unpinned L4 dependencies, skipped preflight, dead freeze-verification code, and GPU nondeterminism that flips convergence status across retries breach JCIM computational reproducibility standards.
- **What would resolve it:** Enforce `source_sha256` inside `verify_frozen_gate()`, archive an exact L4 `conda`/`pip` lockfile, fix `run_test86_locked_gpu.sh`, remove stale `itt_parity_clean_sensitivity.csv`, and document GPU nondeterminism & retries.
- **Confidence:** High.

---

### F-12 — Prose Documentation Contradictions, Stale Unimputed Numbers, & Arithmetic/Reporting Errors
- **Severity:** **Minor**
- **Checks:** A (Recompute), I (Claim vs evidence)
- **Claim affected:** Internal consistency of `README.md`, `PROJECT_PLAN.md`, `CURRENT_STATUS.md`, `DEV310_FINDINGS_AND_TEST86_PLAN_2026-11-24.md`.
- **Exact evidence:**
  - `README.md:3,27` ("`test_86_locked` strictly untouched"; "`analyze_pilot.py` stopped") contradict `README.md:18` ("`test_86` holdout has completed").
  - `PROJECT_PLAN.md:13,49,105` ("strictly locked" / "being staged") contradict `PROJECT_PLAN.md:78` ("COMPLETE").
  - `CURRENT_STATUS.md:118` ("Current next gate: Stage the 172 registered holdout poses...") contradicts `CURRENT_STATUS.md:3,7,9,122` (holdout complete).
  - `README.md:22,25,26` and `CURRENT_STATUS.md:41,50,56,65` quote **raw unimputed `dev_310` percentages** (`43.14%`, `46.23%`, `51.42%`, `40.16%`, `45.16%`) that disagree with the official ITT tables in `work/dev_310/*.csv` and `DEV310_FINDINGS_AND_TEST86_PLAN_2026-11-24.md:18-21` (`43.38%`, `46.67%`, `51.90%`, `40.29%`, `45.31%`).
  - `DEV310_FINDINGS_AND_TEST86_PLAN_2026-11-24.md:48` reports `+5.24 pp` (subtracting rounded `44.19 - 38.95`), whereas the exact value is `9/172 = +5.2326%` (`+5.23 pp`).
  - `README.md:42`, `PROJECT_PLAN.md:88`, `CURRENT_STATUS.md:26,115` state `16` unit tests; `src/test_pipeline.py` has `17`.
  - `DEV310_FINDINGS_AND_TEST86_PLAN_2026-11-24.md:62` states chemistry preflight ran on `test_86_locked` ("plan as executed"), whereas `colab_test86_run.sh` skipped preflight entirely.
- **Why it matters:** Contradictory numbers and inaccurate execution narratives undermine reviewer trust on first read.
- **What would resolve it:** Synchronize all markdown summaries to official ITT CSV/JSON outputs and document the exact commands actually run on `test_86_locked`.
- **Confidence:** High.

---

## 3. Recomputation Table

All values independently recomputed from `work/test_86_locked/scored_results.csv` (`1,204` rows) and `work/dev_310/scored_results.csv` (`4,340` rows) via `audit_2026-11-25/neon_verify_all.py`.

| Metric / Cohort / Split | Independent Value | Project Value | Source of Project Value | Match? |
|---|---:|---:|---|---|
| `test_86` Untouched Joint `Acc & PB` (All, N=172) | 38.95% (67/172) | 38.95% | `go_nogo_summary.csv:36`, `CURRENT_STATUS.md:122` | Yes |
| `test_86` Frozen Gate Joint `Acc & PB` (All, ITT, N=172) | 44.19% (76/172; +9/-0; EqC +2.74%) | 44.19% (+9/-0) | `frozen_gate_evaluation.json:97-101`, `CURRENT_STATUS.md:122` | Yes |
| `test_86` Frozen Gate Net Change (All, ITT, N=172) | +5.23 pp (9/172 = 5.2326%) | +5.24 pp | `DEV310_FINDINGS...:48` | **No** (0.01 pp rounding error) |
| `test_86` Frozen Gate Joint `Acc & PB` (Clean, ITT, N=113) | 46.90% (53/113; +3/-0; base 44.25%; `p=0.25`) | 46.90% (+3/-0; base 44.25%) | `frozen_gate_evaluation.json:45-49`, `CURRENT_STATUS.md:122` | Yes |
| `test_86` Frozen Gate Joint `Acc & PB` (Clean, PP, N=112) | 47.32% (53/112; +3/-0) | 47.32% (+3/-0) | `frozen_gate_evaluation.json:13-23` | Yes |
| `test_86` Frozen Gate Joint `Acc & PB` (Cofactor, ITT, N=59) | 38.98% (23/59; +6/-0; 1/19 comp; EqC +1.58%) | 38.98% (+6/-0; base 28.81%) | `frozen_gate_evaluation.json:71-75`, `CURRENT_STATUS.md:122` | Yes |
| `test_86` Frozen Gate Raw Acc (All, ITT, N=172) | 52.91% (+0/-2; base 54.07%) | 52.91% (+0/-2) | `frozen_gate_evaluation.json:103-106` | Yes (omitted from prose) |
| `test_86` Uncond `pocket_aimnet2_tethered` Joint (All, ITT) | 42.44% (+9/-3; EqC +1.20%) | 42.44% (+9/-3) | `go_nogo_summary.csv:42`, `CURRENT_STATUS.md:122` | Yes |
| `test_86` Uncond `classical_mm_pocket_tethered` Joint (All, ITT) | 43.60% (+10/-2; EqC +3.99%) | 43.60% (+10/-2) | `go_nogo_summary.csv:39` | Yes (omitted from prose) |
| `test_86` **Classical-Tethered PB Gate** (All, ITT, N=172) | **44.77% (77/172; +10/-0; EqC +4.57%; `p_wilc=0.042`)** | *Not reported* | — | N/A (beats frozen gate) |
| `test_86` **Classical-Tethered PB Gate** (Clean, ITT, N=113) | **46.90% (53/113; +3/-0; EqC +3.12%; `0` fails)** | *Not reported* | — | N/A (ties frozen gate) |
| `test_86` **Classical-Tethered PB Gate** (Cofactor, ITT, N=59) | **40.68% (24/59; +7/-0; 2/19 comp; EqC +6.58%)** | *Not reported* | — | N/A (beats frozen gate) |
| `dev_310` Clean Untouched Joint (N=408) | 37.01% (151/408) | 37.01% | `primary_clean_pockets_itt.csv:36` | Yes |
| `dev_310` Clean `classical_mm_pocket_tethered` Joint (ITT vs Raw) | ITT 43.38% (+34/-8); Raw 43.14% | 43.38% (`DEV310:18`) vs 43.14% (`README:22`) | Docs internally inconsistent | Partial |
| `dev_310` Clean `pocket_aimnet2_tethered` Joint (ITT) | 41.91% (+31/-11) | 41.91% (+31/-11) | `primary_clean_pockets_itt.csv:42` | Yes |
| `dev_310` Cofactor Untouched / `pocket_aimnet2_tethered` (ITT N=210) | 46.67% -> 51.90% (+16/-5) | 46.67% -> 51.90% (`DEV310:20`) vs 46.23% -> 51.42% (`README:25`) | Docs internally inconsistent | Partial |
| `dev_310` All Untouched / `pocket_aimnet2_tethered` (ITT N=618) | 40.29% -> 45.31% (+47/-16) | 40.29% -> 45.31% (`DEV310:21`) vs 40.16% -> 45.16% (`README:26`) | Docs internally inconsistent | Partial |
| `dev_310` Frozen Gate Clean (PP/ITT, N=408) | 44.12% (+29/-0; EqC +7.094%; RawAcc +1/-8) | 44.12% (+29/-0; EqC 0.07094; RawAcc +1/-8) | `frozen_gate_config.json:51-60` | Yes |

---

## 4. Checked and Found Sound

1. **Dev/test split hygiene:** Zero overlap between `dev_310` and `test_86_locked` by `target`, 4-character PDB ID, `component`, `ligand_ccd_code`, `ligand_smiles`, and Bemis-Murcko scaffold; maximum cross-split Morgan Tanimoto (r=2, 2048-bit) independently verified as `0.6364` (`8ix9` vs `8c47`, matching `analysis/pose_study/README.md:13`). Protein sequence verification against `data/runs_n_poses_v6/inputs.json` found `0/62` exact sequence overlap and only `1/62` test chain (`8w4s`) sharing a 21-aa N-terminal expression tag (`6.1%` coverage).
2. **Temporal release-date cutoff hygiene:** All 396 targets (`310` dev, `86` test) have PDB `release_date` between `2023-06-07` and `2024-05-29` (`0` on or before Boltz-2's `2023-06-01` cutoff or Protenix-v1's `2021-09-30` cutoff).
3. **Cryptographic integrity of frozen files:** Recomputed SHA-256 of `frozen_gate_config.json` payload matches `21db0cf5ed172e207aeb07ff454dbef2b099f81d8f8e7d3ca879a617655d392b`; `split.csv`, `dev_310/scored_results.csv`, `dev_310/untouched_parity.csv`, and all 7 `src/*.py` files on disk and inside `p1_test86_bundle.tar.gz` match their frozen SHA-256 hashes, and `refinement_log.jsonl` on both splits records the identical `code_sha256 = 9ba4a08d432a653e`.
4. **Crystal-blind refinement coordinates:** `src/refine_poses.py` never opens ground-truth crystal files; symmetric homomultimers refine all copies and defer symmetry assignment to OpenStructure at scoring time.
5. **Untouched OST parity on holdout:** `172 / 172` (100%) untouched holdout poses pass strict RMSD (`<=0.05 Å`) and LDDT-PLI (`<=0.01`) parity against the released Runs N' Poses v6 scores (`work/test_86_locked/untouched_parity.csv`).
6. **Transparent handling of `8t1q` prep failures:** The 2 shared `8t1q` charge-prep failures in `dev_310` are explicitly logged in `work/dev_310/unscored_base_poses.csv` without corrupting clean-pocket denominators.

---

## 5. Things You Could Not Check, and Why

1. **Direct local execution of `PoseBusters(config="dock")` vs `config="redock"`:** The `posebusters` package is not installed locally (`ModuleNotFoundError: No module named 'posebusters'`). Unlogged PoseBusters failures were inferred via direct 3D geometry inspection of the saved SDF/PDB files plus cross-referencing `data/runs_n_poses_v6/posebusters_results.tar.gz` (`protenix.csv`; note `boltz2` is absent from that archive).
2. **Direct re-execution of OpenMM, AIMNet2, OpenFF, and OpenStructure (`ost`):** Excluded by Hard Rule 2 (no GPU/Colab pipeline re-runs) and local environment absence.
3. **All-vs-all BLOSUM62/MMseqs2 pairwise sequence-identity matrix between `dev_310` and `test_86_locked`:** `biopython`/`mmseqs2` are not installed locally; exact sequence identity and substring checks were performed on `inputs.json`, leaving remote-homology detection (`30–60%` sequence identity) `UNVERIFIED` beyond the released `split_lock.json` graph metadata.
4. **Remote Colab L4 execution logs and exact installed package versions for `test_86_locked`:** Not archived in `colab_runs/test_86_locked/results/test86_summary.tar.gz` or `work/env_lock/`.

---

## 6. Simulated Reviewer 2 Report for *Journal of Chemical Information and Modeling (JCIM)*

**Manuscript:** *Controlled Physics Refinement of Co-Folded Protein–Ligand Poses*  
**Recommendation:** **REJECT** *(with an optional invitation to substantially re-execute and resubmit as a negative/diagnostic study only if all six major flaws below are resolved)*

### Summary
The authors benchmark seven energy-minimization protocols — spanning classical molecular mechanics (Amber14SB + OpenFF Sage 2.2) and the AIMNet2 machine-learned interatomic potential (MLIP) — on top-1 poses predicted by Boltz-2 and Protenix across a 310-target development set and an 86-target holdout drawn from Runs N' Poses v6. After fitting a selective gate on the development set (`pocket_aimnet2_tethered` applied only when the untouched pose fails PoseBusters), they report that gated refinement improves the joint endpoint (`RMSD < 2.0 Å & LDDT-PLI > 0.8 & PoseBusters pass`) on the holdout from `38.95%` to `44.19%` (`+9` rescues, `0` regressions; clean pockets `44.25% -> 46.90%`; cofactor pockets `28.81% -> 38.98%`).

While I commend the authors for locking a holdout split and releasing their scripts and intermediate structures, **the central scientific claims do not survive scrutiny of their own data**. In its current form, the manuscript packages a mathematical tautology and a handful of PoseBusters-checker/hydrogen-placement artefacts as a triumph of MLIP-based physics refinement.

### Major Concerns

1. **The MLIP component is not shown to matter — in fact, Classical MM beats AIMNet2 on every cohort of the locked holdout.**
   The authors' primary research question asks whether MLIP/ML-MM refinement improves accuracy and physical validity more than classical MM under matched restraint protocols. On the locked holdout, the answer is an unambiguous **no**. Unconditionally, `classical_mm_pocket_tethered` beats `pocket_aimnet2_tethered` on all poses (`43.60%` vs `42.44%`), clean pockets (`46.02%` vs `45.13%`), **and** cofactor pockets (`38.98%` vs `37.29%`, equal-component `+6.32%` vs `+1.32%`) — completely overturning the development-set claim that AIMNet2 "shines" in cofactor pockets. Even more damagingly, applying the **identical PoseBusters-fail gate** to `classical_mm_pocket_tethered` on the holdout yields **`44.77%` (`77/172`, `+10/-0`, `5/52` components, equal-component `+4.57% [+0.72%, +9.86%]`, Wilcoxon `p = 0.042`, only `1` raw-accuracy regression)**, outperforming the frozen `pocket_aimnet2_tethered` gate (**`44.19%`**, `76/172`, `+9/-0`, `4/52` components, equal-component `+2.74%`, Wilcoxon `p = 0.066`, `2` raw-accuracy regressions) at lower runtime (`3.60 s` vs `4.44 s`). On clean pockets (`N=113`), **all six refined arms** — including unconstrained `classical_mm` — tie identically at `+3/-0` (`46.90%`). In head-to-head gated comparison, AIMNet2 wins only one pose (`protenix 8i2u`) solely because OpenFF lacks `C–Si` bond parameters, whereas on both `boltz2` and `protenix` `8ix9` (where both converged), classical MM rescues both poses while AIMNet2 fails both and destroys `boltz2 8ix9`'s crystal accuracy. There is zero evidence that AIMNet2 adds value over the pocket restriction and harmonic tether alone.

2. **The "0 regressions" headline is a mathematical tautology that hides net degradation of crystal accuracy, and 0 of 79 wrong poses are rescued.**
   Because `strain_thresh_kcal = 999.0` never fires (`max = 217.8`), the gate triggers **solely** when `pb_all_pass_base == False`. Since `pb_all_pass` is a required conjunct of `joint_acc_pb`, no passing pose can ever enter the gate, making `0` joint regressions an algebraic certainty regardless of how destructive the refiner is. When we look at actual binding-mode fidelity (`RMSD < 2.0 Å & LDDT-PLI > 0.8`), the frozen gate is **net harmful** on both splits (`+0/-2` on holdout; `+1/-8` on dev), worsening `LDDT-PLI` on `74.2%` of triggered poses and on **9/9 (100%) of the rescued poses themselves** (median `ΔLDDT-PLI = -0.0481`, `6/9` worse `RMSD`). Moreover, the stratified start-bucket tables demolish the paper's motivating premise ("~50% of failures are `< 3 Å` near-misses"): across **79 wrong holdout poses** (`34` within `< 3 Å`), the refiner achieves **0 rescues** (`0/79`). All `9/9` holdout rescues — and `29/29` clean-pocket dev rescues — merely patch PoseBusters flags on poses that were *already* crystal-accurate.

3. **The effect is largely a PoseBusters-checker and hydrogen-preparation artefact, not chemically meaningful complex refinement.**
   Inspecting the 3D structures of the 9 holdout rescues reveals why this cannot be published as a physics-refinement advance. First, raw Boltz-2/Protenix CIFs contain no hydrogens; on `boltz2 8br5` (1 of 3 clean rescues), `Chem.AddHs` created a `0.980 Å` internal H–H clash (`pb_internal_energy = False`), and on `boltz2 8wjy` (2nd clean rescue), heavy-atom protein–ligand clearance is `2.436 Å` while `PDBFixer`/`AddHs` left a `0.944 Å` H-clash (indeed, **50% (`10/20`)** of all `pb_no_clashes` holdout triggers have no heavy-atom clash `< 2.2 Å`!). Second, the 3rd clean rescue (`protenix 8qel`) *already passed all 26 PoseBusters checks* in the original Runs N' Poses benchmark (`fails=[]`) and only failed an exocyclic alkene flatness check (`0.397 Å` with `AddHs`) that is flattened to `0.032 Å` in **33 ms on CPU** via in-vacuo ligand-only MMFF94s. Third, **all 6 cofactor rescues** come from a single congeneric cobalt-oxidoreductase series (`8gwd`) whose flat non-aromatic `CCCCCC` rings (`0.016–0.025 Å`) fail `non-aromatic_ring_non-flatness` and are puckered to `0.31–0.35 Å` in **56–101 ms on CPU** via ligand-only tethered MMFF94s (including Si-containing `8i2u`!) with zero protein, GPU, or MLIP. Meanwhile, the gate itself is not even crystal-blind: `PoseBusters(config="redock")` uses ground-truth `mol_true`, causing `41.8%` (`28/67`) of holdout triggers to fire *solely* on crystal stereochemistry checks — directly causing one of the two holdout crystal-accuracy regressions (`protenix 8hx4`).

4. **Pre-specified primary endpoint failure, single-cluster fragility, stripped cofactors, and model-dependent cohort corruption.**
   Protocol v6 pre-specified clean pockets (D2) as the primary cohort because `refine_poses.py` **strips every metal ion and organic cofactor from every receptor PDB** (`0/59` retained; `43/59` stripped `< 5 Å`, including catalytic `Co` at `1.94–2.05 Å` in all 6 `8gwd` rescues) and AIMNet2 supports zero metals. Yet on the pre-specified clean-pocket holdout, the frozen gate is completely null (`+3/113`, `p = 0.25`, CI includes zero). Pivoting the headline to pooled all-poses (`+9/172`) where 6/9 rescues come from `1/19` cofactor components (`8gwd`, component `p = 1.00`) — inside an unphysical apo cavity where PoseBusters cannot even detect cofactor clashes — is unacceptable outcome-switching. Furthermore, `pocket_class` is parsed from predicted CIFs rather than crystal structures, causing `18/86` holdout targets to receive different labels for Boltz-2 vs Protenix (Boltz-2 miswrites `Co` as `C` on all 10 `8gwd` structures, and `8fwz` lands in clean pockets for Boltz-2 vs cofactors for Protenix). Finally, pose-level McNemar tests violate independence across clustered components and paired models; proper component-level inference yields `p = 0.125` (sign) and `p = 0.066` (Wilcoxon) even on all poses.

5. **Untethered arms are straw men, benchmark representativeness is poor, and generality is unestablished.**
   Running full-protein GBn2 `classical_mm` in an apo cavity missing its catalytic metals/cofactors guarantees catastrophic drift (`-11.9` to `-24.3 pp`), making the four untethered arms straw men against which any stiff tether looks favorable. Meanwhile, `dev_310` collapses into one 202-target mega-component (`Kish N_eff = 2.32`), `test_86_locked` has median `pocket_fident = 100%` with `7/9` rescues at `>= 96%` pocket identity (only `6/86` true OOD), and evaluating two co-folding models on a single benchmark without comparing against 5-pose PoseBusters-filtered reranking (where best-of-5 oracle is `66.3%` Boltz-2 / `58.1%` Protenix) or built-in steering potentials (`Boltz-1x`) falls far short of *JCIM* generality standards.

### Required Revisions Before Any Resubmission
To be reconsiderable at *JCIM* (most plausibly as a candid diagnostic/negative study rather than a method paper), the authors must:
1. **Replace `config="redock"` with crystal-blind `PoseBusters(config="dock")`** for all gating triggers and report crystal-accuracy regressions and continuous `ΔRMSD`/`ΔLDDT-PLI` prominently alongside joint endpoints (dropping the tautological "0 regressions" framing).
2. **Add three mandatory lightweight baselines:** (a) H-only relaxed `untouched` poses (isolating `AddHs`/`PDBFixer` artefacts), (b) CPU ligand-only tethered MMFF94s/OpenFF repair (no protein/GPU), and (c) 5-pose PoseBusters-filtered confidence reranking (plus a built-in steering baseline such as Boltz-1x/2x).
3. **Retain and properly parameterize metals/cofactors** (or restrict all claims strictly to ground-truth-defined clean pockets, fixing the model-dependent `pocket_class` bug).
4. **Reframe the MLIP vs MM conclusion honestly:** show the gated `classical_mm_pocket_tethered` result head-to-head against `pocket_aimnet2_tethered` and acknowledge that classical MM matches or beats AIMNet2 on the holdout.
5. **Fix statistical inference and benchmark generality:** use component-level hypothesis tests and cluster-bootstrap CIs as primary inference, fix the `dev_310` mega-component clustering, and validate on a second independent, genuinely low-homology (`<50%` pocket identity) post-2025 benchmark across at least one additional co-folder (e.g., Chai-1 or AlphaFold3/OpenFold3).
6. **Restore full reproducibility:** enforce `source_sha256` inside `verify_frozen_gate()`, archive an exact L4 environment lockfile, reconcile all contradictory markdown tables to official ITT numbers, and log all 27 PoseBusters sub-checks individually.

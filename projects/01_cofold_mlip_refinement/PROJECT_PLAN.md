# Project 1: Controlled Physics Refinement of Co-Folded Protein–Ligand Poses

**Priority:** #1 (Post-V5 Minor Revision Polish Complete — Staged for Public Reviewer Deposit)  
**Target Journal:** *Journal of Chemical Information and Modeling (JCIM)* — Research Article (Diagnostic Benchmark & Methodological Study)  
**Status (2026-11-27):** Phases 1–4 COMPLETE (`pilot_dev40` + `dev_310` [`4,340` planned records] + locked `test_86_locked` [`1,204` records] + Rounds 1–5 adversarial audits + Protocol v6.2 per-copy single-SDF `OpenStructure 2.12.0` rescoring [`1,836` total archived JSONs] + `428` persisted CPU SDFs + chemically adjudicated `396`-target GT inventory, exact heavy-atom vdW clash audit, crystal-free all-copy `dock` sensitivity, exact full-precision Holm multiplicity control, paired arm-to-arm contrasts, V4 manifest & Windows host `environment_pip_freeze.txt`, 5 rebuilt 300-DPI figures, and JCIM manuscript draft with 19 references in [`work/jcim_manuscript/JCIM_MANUSCRIPT_DRAFT.md`](./work/jcim_manuscript/JCIM_MANUSCRIPT_DRAFT.md)). Sol 6.2 V5 review returned **Minor Revision** (0 Critical/Major validity defects); all local polish items applied, leaving only external Zenodo/GitHub deposit prior to JCIM submission. **`30/30` unit tests passing; `0` active Colab GPU sessions (`712.97` CUs remaining).**

---

## 1. Scientific Motivation & Empirical Evidence (Verified)

From our SHA-256-locked **Runs N' Poses v6** development split (`310` paired **Boltz-2 v2.0.3** and **Protenix v0.3.4** target ligands; `86` holdout target ligands across `52` component groups with zero overlap on audited split keys in `../../analysis/pose_study/split.csv`):

| Development Metric (`n = 310`, Runs N' Poses Archive Scores) | Boltz-2 | Protenix |
|---|---:|---:|
| Native top-1 correct (`RMSD < 2.0 Å` AND `LDDT-PLI > 0.8`) | 177 (57.1%) | 162 (52.3%) |
| Wrong top-1 poses total | 133 | 148 |
| Ranking failures (correct pose exists in 5-pose pool) | 22 (7.1%) | 26 (8.4%) |
| **Wrong top-1 poses ALREADY at `RMSD < 2.0 Å`** *(failed LDDT-PLI only)* | **33 (24.8% of failures)** | **39 (26.4% of failures)** |
| **Wrong top-1 poses ALREADY at `RMSD < 3.0 Å`** *(local geometry near-misses)* | **64 (48.1% of failures)** | **74 (50.0% of failures)** |
| Median RMSD / LDDT-PLI of `< 3.0 Å` wrong top poses | `1.96 Å` / `0.722` | `1.96 Å` / `0.720` |

**Core hypothesis tested:** Nearly half of top-pose failures in both Boltz-2 (`48.1%`) and Protenix (`50.0%`) sit within `< 3 Å` of the crystal pose. Our study tested whether local physics minimization (classical MM, intra-ligand ML/MM, or full-pocket AIMNet2 MLIP) actually rescues these near-misses—and established empirically that **the frozen primary holdout policy is inconclusive (`p₂ = 0.2500`)** and **both tethered arms rescue `0/79` wrong holdout poses** (while untethered arms rescue only `1–2/79` raw poses at the cost of `14–28` raw regressions on already-correct poses).

---

## 2. Exact Research Question & Audit-Hardened V5 Positioning

### Primary Question
> On the exact same starting co-folded poses (Boltz-2 and Protenix) under matched restraint protocols, does **universal ML interatomic potential (MLIP) / ML-MM refinement** improve **crystal-reference accuracy** (`RMSD < 2 Å & LDDT-PLI > 0.8`) and **physical validity** (PoseBusters + ligand strain) **more than classical molecular mechanics (MM) minimization or fast per-copy CPU MMFF94s baselines**—and **how often does each refiner damage poses that were already correct (regressions)**?

### Final Outcome (Outcome B — Honest Negative / Diagnostic Methodological Contribution for JCIM)
- **Frozen primary holdout policy is inconclusive (`p₂ = 0.2500`):** `orig_clean_pockets` (`50/113 → 53/113`, `44.25% → 46.90%`, `+3/36` components, companion Raw Acc `0`); post-hoc `dock` gating is strictly exploratory (`p_holm_trig16 >= 0.2500`), and GT-clean `dock` gating gives `+4/36` components (`p₂ = 0.1250`, `0` raw regressions, tied across both tethered arms; orig-clean ties at `46.90%` `redock` / `55.75%` `dock`).
- **Local minimization rarely rescues wrong binding modes:** **Both tethered arms rescue `0/79` wrong holdout poses**; untethered arms rescue only `1–2/79` raw (`0–1/79` Joint) while regressing `14–28` already-correct poses (`7.56–15.70 pp` raw accuracy loss; `1.74–15.70 pp` across all six unconditional arms; `0.58` and `1.16 pp` pooled gated).
- **Tethered pocket protocols mitigate drift across tested bundles:** Tethered classical MM matches tethered AIMNet2 on GT-clean and orig-clean gated cohorts and numerically leads unconditionally (`43.60%` vs `41.86%`, paired `p₂ = 0.500`) and on pooled gated cohorts (`redock`: `44.77%` vs `43.60%`; exploratory `dock`: `52.91%` vs `51.74%`).
- **AIMNet2's reproducible advantages are model-specific strain & bypassing OpenFF valence assignment:** `2.60×` (dev) / `3.46×` (holdout) lower matched model-specific AIMNet2 relaxation strain (`30.24 vs 11.65` dev, `26.02 vs 7.53 kcal/mol` holdout) and `0/790` OpenFF valence parameterization failures vs `6/790` (`8i2u` [`Si`], `8jg8`, `8am2`; both share `2/792` charge-prep failures on `8t1q` [`B`], while classical tethered MM has `1` vs `3` non-converged runs).
- **Heavy-atom clashes, CPU baselines, cofactor omission, & multi-sample headroom:** (i) `20/20` (`100%`) of holdout `dock` protein-distance failures are confirmed heavy-atom vdW clashes (`ratio 0.4658–0.7496`, hydrogens ignored by PoseBusters `0.6.5`), with `0/20` observed clearance after H-only relaxation; (ii) `28/67` (`41.8%`) of `redock` triggers are crystal-reference-only stereochemistry flags; (iii) per-copy OST-rescored CPU ligand-only tethered MMFF94s (`37.0 ms` med. / `273.5 ms` max min./copy; all `214/214` MMFF94s) repairs `16/39` `dock` fails, intersects `6/12` (`50%`) of GPU classical MM and `6/10` (`60%`) of GPU AIMNet2 rescues, causes `-1` same-copy OST raw regression (`boltz2:8ix9`, `8/8` rescues lose LDDT-PLI median `-0.0175`), and induces `20` unconditional collateral `dock` PB failures; meanwhile, multi-sample diffusion pools hold `+9.30 pp` (Boltz-2), `+6.98 pp` (Protenix), and `+9.52 pp` (Boltz-1x, `75/84` 5-pose pools) oracle upper-bound headroom as a testable follow-up.

---

## 3. Experimental Arms & Protocol Design (Frozen Protocol v6 — `7/7` Source SHA-256 Verified)

All 7 frozen arms started from identical co-folded coordinates (`match_and_transfer_coords()`, Dimorphite-DL pH 7.4, PDBFixer hydrogens, NAGL/AM1-BCC charges):
1. **Arm 0 — `untouched`:** Prepared Boltz-2 and Protenix top-1 poses.
2. **Arm 1 — `classical_mm`:** Full-receptor OpenMM Amber14SB + OpenFF Sage 2.2.0 (GBn2 implicit solvent, backbone `k = 5.0 kcal/mol/Å²`, OpenMM `minimizeEnergy`).
3. **Arm 2 — `classical_mm_pocket`:** Matched 5 Å pocket, vacuum, ASE L-BFGS (`maxstep = 0.2 Å`, `fmax = 0.05 eV/Å`, `max_steps = 500`).
4. **Arm 3 — `classical_mm_pocket_tethered`:** Arm 2 + soft harmonic tether (`k = 2.0 kcal/mol/Å²`) on ligand heavy atoms.
5. **Arm 4 — `mlmm_aimnet2_pocket`:** Matched 5 Å pocket, OpenMM-ML AIMNet2 (`aimnet2_wb97m_d3_0.pt`) on ligand + Amber14SB environment, vacuum, ASE L-BFGS (`0.2 Å`, `500` steps).
6. **Arm 5 — `pocket_aimnet2`:** Full 5 Å valence-capped pocket fragment under AIMNet2 (`aimnet2_wb97m_d3_0.pt`), ASE L-BFGS (`0.2 Å`, `500` steps).
7. **Arm 6 — `pocket_aimnet2_tethered`:** Arm 5 + soft harmonic tether (`k = 2.0 kcal/mol/Å²`) on ligand heavy atoms.
8. **Post-Audit Paired Rescoring & Controls (`src/ost_rescore_per_copy.py`, `src/jcim_post_audit_suite.py`, `src/ost_rescore_cpu_baselines.py`):** Protocol v6.2 per-copy single-SDF `OpenStructure 2.12.0` rescoring (`1,836` total archived JSONs) + same-copy trajectory sensitivity, persisted (`428` SDFs) CPU `cpu_h_only_mmff94s` and `cpu_lig_only_tethered_mmff94s`, assigned-copy & crystal-free all-copy `PoseBusters(config="dock")` analyses, and multi-sample / Boltz-1x baselines.

---

## 4. Execution Progress & Compute Summary

| Phase | Milestone | Status | Actual Compute |
|---|---|---|---:|
| **Phase 1** | Env setup, v3 smoke debug, v4 pilot (`320` runs), Steps 1 & 3 diagnostics, v5 6-arm matched pilot (`480` runs) | **COMPLETE** | **~17.2 CUs** |
| **Phase 2** | Frozen 7-arm Protocol v6 across `dev_310` (`620` poses = `4,340` planned records) on Colab G4 + CPU stats + nested LOCO gate freeze (`frozen_gate_config.json`) | **COMPLETE** | **~62 CUs** |
| **Phase 3** | Locked holdout `test_86_locked` (`86` targets / `52` components / `172` poses = `1,204` records) on Colab L4 via `colab_test86_run.sh` + download + cleanup | **COMPLETE** | **~29 CUs** |
| **Phase 4** | Rounds 1–5 adversarial audits (`audit_2026-11-25/`, `audit_2026-11-26/`), Protocol v6.1 multi-copy erratum (`397` rows), official `OpenStructure 2.12.0` CPU rescoring (`516` runs, `0.35` CUs) + Protocol v6.2 per-copy single-SDF OST rescoring (`1,836` runs, `0.85` CUs on T4), `396`-target GT inventory (`BCT` classified inorganic), heavy-atom vdW clash audit, crystal-free all-copy sensitivity, full-precision Holm, paired contrasts, 5 300-DPI figures, `30/30` tests, & post-V5 JCIM manuscript (`work/jcim_manuscript/`) | **COMPLETE (Deposit Queued)** | **1.20 CUs total (T4 OST)** |

---

## 5. Generated Manuscript Figures (`work/jcim_manuscript/figures/`)
1. **Fig. 1 (`fig1_protocol_ablation_and_accuracy_cost.{png,pdf}`):** 7-arm protocol ablation on adjudicated GT-clean pockets (`dev_310 N=402` vs `test_86_locked N=112`, v6.2 paired) & unconditional pooled raw crystal accuracy change across all arms.
2. **Fig. 2 (`fig2_start_regimes_and_triggered_drift.{png,pdf}`):** Starting-pose regime stratification (`0/79` inaccurate holdout poses rescued by either tethered arm; `10`/`8` `redock` Joint repairs) & paired `ΔRMSD` vs `ΔLDDT-PLI` drift on triggered holdout poses with hollow orange regression diamonds and leader callouts (`8ix9`, `8hx4`).
3. **Fig. 3 (`fig3_confounders_and_cpu_baselines.{png,pdf}`):** Assigned-copy PB trigger decomposition (`28` crystal-reference-only stereo flags; `20/20` confirmed heavy-atom vdW clashes) & exploratory assigned-copy `dock` gate comparison of per-copy OST-scored CPU vs. GPU baselines (with explicit median & max per-copy minimization timings, repairs, raw net, and collateral PB failures).
4. **Fig. 4 (`fig4_component_concentration_and_five_pose.{png,pdf}`):** Holdout `redock` rescue concentration across `52` components (`5/8` under frozen policy on pooled holdout in cofactor-omitted `8gwd`) & multi-sample oracle upper bound (`Boltz-2 +9.3`, `Protenix +7.0`, `Boltz-1x +9.5 pp` with `75/84` 5-pose pool note) vs. top-1 refinement.
5. **Fig. 5 (`fig5_strain_and_reliability.{png,pdf}`):** Median model-specific AIMNet2 relaxation strain with exact available denominators (`n=613/170`, `617/170`) & strictly separated Shared Charge-Prep (`p`), OpenFF Valence Parameterization (`v`), and Non-Convergence (`nc`) failures across all `792` planned runs/arm.

# Project 1 Current Status — Full `dev_310`, Locked `test_86_locked`, & V5 Post-Audit JCIM Manuscript Package

**Updated:** 2026-11-28 IST  
**Public Release:** `https://github.com/priyamthakar/cofold-mlip-refinement` (release tag `v1.0.1`, MIT License)  
**Audit State:** Independent **GPT-6.2 Sol V5 Sign-Off Audit** (`audit_2026-11-26/PEER_REVIEW_SOL62_JCIM_V5_SIGNOFF.md`) returned **Minor Revision** with **0 Critical** and **0 Major validity defects** (independently confirming all `1,836` per-copy single-SDF OST JSONs, `20/20` parity checks, 3 disputed rescues, `20/20` heavy-atom vdW clashes, Tables 1–3, exact Holm adjustments, and `30/30` unit tests). All local V5 polish items and pre-submission retraction-minimization alignment fixes (standalone GitHub clone `30/30` unit test pass, explicit `SUPPORTING_INFORMATION.md`, converged-relaxation strain CSV columns `n=500`/`n=155`, exact Refs `[4]`/`[5]`/`[12]`/`[15]`/`[18]`/`[19]`, updated §6/S1 verification scope and provenance wording, and tagged public GitHub release `v1.0.1`) are complete.

**Colab GPU State:** **`0` active Colab sessions (`0.00 CU/hr`, `712.97` CUs remaining)** — T4 per-copy OST session `jcim-ost-percopy-20261126` (`0.85` CUs for `1,836` OpenStructure `2.12.0` runs) terminated cleanly after SHA-256-verified download.

---

## 1. Locked Holdout Results (`test_86_locked`: `N = 172` Poses, `52` Component Groups, ITT, Protocol v6.2 Paired Single Copy)

> **Key Methodological Guardrails (Post-Audit V5):**
> 1. **Historical frozen Protocol v6 holdout policy is inconclusive:** The archived Protocol v6 policy, cohort, and Joint endpoint (`orig_clean_pockets`, `N=113, K=36`, `pb_redock_gate:pocket_aimnet2_tethered`; preserved in `historical_frozen_v6_primary.json`, with configuration digest verified in `frozen_gate_config.json` though public history does not establish lock timing relative to holdout unblinding) gives **`50/113 → 53/113` (`44.25% → 46.90%`)**, `+3` single-copy rescues across `3/36` components, post-audit sign-flip `p₂ = 0.2500`, companion Raw Acc net `0`.
> 2. **Protocol v6.2 Single-Copy Paired Rescoring (`F1`, PASS in V5):** `1,836` total single-SDF `OpenStructure 2.12.0` calls (`1,816` multi-copy + `20` parity at `0.00000000 Å`) resolved `120` dev (`3` flips; dev tiebreak unchanged `0.07079` vs `0.06923`), `47` holdout GPU (`1` raw flip on `mlmm_aimnet2_pocket protenix:8hyp`, `0` Joint flips), and `18` CPU chimeric rows (`0` flips). All 3 previously mixed-copy `dock` rescues (`protenix:8hyp`, `boltz2:8hx2`, `protenix:8hx4`) are confirmed on single physical copies, and same-physical-copy trajectory sensitivity reproduces identical counts (`12/10/1/8` dock rescues; `0` raw rescues).
> 3. **Heavy-atom clashes (`F2`, PASS in V5):** PoseBusters `0.6.5` `dock` `"Distance to protein"` ignores hydrogens and flags heavy-atom pairs `< 0.75 × (r_vdW_lig + r_vdW_prot)`. Direct audit confirms **`20/20` (`100%`)** heavy-atom clashes (`ratio 0.4658–0.7496`, smallest `protenix:8im2` `F–C 1.491 Å`), with `0/20` observed clearance under `cpu_h_only_mmff94s`.
> 4. **Exploratory `dock` gate & exact Holm multiplicity:** All `dock` analyses are post-hoc exploratory (`pb_dock_fail_assigned_copy`, `"dock geometry checks on crystal-assigned single copies"`). None survive full-precision Holm–Bonferroni across the 16 holdout `dock` tests (`p_holm_trig16 >= 0.2500`) or 32 total holdout gate tests (`p_holm_all32 >= 0.5000`). Both the `134`-single-copy subset (`1/2/5/5` rescues) and a crystal-free all-copy `dock` trigger (`39/172` triggers identically) confirm identical qualitative results.
> 5. **Structural gating property & cofactor omission:** `"0 joint regressions"` is a structural identity on the corresponding Joint endpoint with the same PB predicate; companion Raw Crystal Accuracy is reported beside every row (`-0.58` / `-1.16 pp` pooled gated; `1.74–15.70 pp` unconditional losses). Because receptors omit cofactors (`0/60` holdout and `0/276` dev+test scorable GT-cofactor poses retained; holdout GT-cofactor = `17` metal, `11` organic, `2` inorganic ion [`8fwz` `PO4`, `8sqg` `BCT`]; `8sqg` PTM `KCX` at `4.94 Å`), physical-validity interpretation is restricted to `GT-clean` targets (`N=112, K=36`).

### 1A. Frozen Primary (`redock`) vs. Post-Hoc Exploratory `dock` Gate — Head-to-Head

| Cohort (`test_86_locked`, v6.2 Paired) | Status & Mode | Arm | Base → Final Joint (%) | Rescues (Comp / Total) | Eq-Comp Δ [95% CI] | Nominal *p*₂ | Exact Holm *p*₂ (`trig16` / `all32`) | Raw Acc Net |
|---|---|---|---:|---:|---|---:|---:|---:|
| **Orig Clean (`N=113, K=36`)** | **Frozen Primary (`redock`)** | `pocket_aimnet2_tethered` | 44.25 → 46.90 | +3 (3/36) | `+3.12 [0.00, 7.29]` | `0.250000` | `1.00000` / `1.00000` | `0` |
| **GT-Clean (`N=112, K=36`)** | Secondary (`redock`) | Both tethered arms (tied) | 44.64 → 47.32 | +3 (3/36) | `+3.12 [0.00, 7.29]` | `0.250000` | `1.00000` / `1.00000` | `0` |
| **GT-Clean (`N=112, K=36`)** | **Exploratory (`dock`)** | **Both tethered arms (tied)** | **51.79 → 55.36** | **+4 (4/36)** | **`+3.82 [0.35, 8.33]`** | `0.125000` | `1.00000` / `1.00000` | **`0`** |
| **Single-Copy Only (`N=134, K=46`)** | **Exploratory (`dock`)** | Both tethered arms (tied) | 48.51 → 52.24 | +5 (5/46) | `+3.53 [0.82, 7.07]` | `0.062500` | `0.81250` / `1.00000` | `0` |
| **GT-Cofactor (`N=60, K=19`)** | Secondary (`redock`) | `pocket_aimnet2_tethered` | 28.33 → 36.67 | +5 (1/19: `8gwd`) | `+1.32 [0.00, 3.95]` | `1.000000` | `1.00000` / `1.00000` | `-2` |
| **All Poses (`N=172, K=52`)** | Secondary (`redock`) | `pocket_aimnet2_tethered` | 38.95 → 43.60 (`+4.65 pp`) | +8 (4/52) | `+2.64 [0.24, 5.77]` | `0.125000` | `1.00000` / `1.00000` | `-2` |
| **All Poses (`N=172, K=52`)** | Secondary (`redock`) | `classical_mm_pocket_tethered` | 38.95 → 44.77 (`+5.81 pp`) | +10 (5/52) | `+4.57 [0.72, 9.62]` | `0.062500` | `1.00000` / `1.00000` | `-1` |
| **All Poses (`N=172, K=52`)** | **Exploratory (`dock`)** | `pocket_aimnet2_tethered` | 45.93 → 51.74 (`+5.81 pp`) | +10 (6/52) | `+3.37 [0.72, 6.73]` | `0.031250` | `0.46875` / `0.96875` | `-2` |
| **All Poses (`N=172, K=52`)** | **Exploratory (`dock`)** | `classical_mm_pocket_tethered` | 45.93 → 52.91 (`+6.98 pp`) | +12 (7/52) | `+5.29 [1.44, 10.58]` | `0.015625` | `0.25000` / `0.50000` | `-1` |
| **Excl. `8gwd` (`N=152, K=51`)** | **Exploratory (`dock`)** | `classical_mm_pocket_tethered` | 44.74 → 49.34 (`+4.61 pp`) | +7 (6/51) | `+4.90 [0.98, 10.29]` | `0.031250` | `0.46875` / `0.96875` | `0` |

### 1B. Unconditional Holdout Comparison (`N = 172`, ITT, v6.2) & Per-Copy OST CPU Baselines (`cpu_baselines_summary.csv`)

- **Unconditional Holdout Joint `Acc & PB (redock)` (`N=172`, baseline `38.95%` / Raw Acc `54.07%`):**
  - `classical_mm`: `32.56%` (Raw Acc `38.37%`, `-15.70 pp`)
  - `classical_mm_pocket`: `34.88%` (Raw Acc `44.19%`, `-9.88 pp`)
  - **`classical_mm_pocket_tethered`: `43.60%`** (`+10/-2`, GT-clean `46.43%`, GT-cofactor `38.33%`, Raw Acc `52.33%`, `-1.74 pp`; paired arm-to-arm vs AIMNet2 `p₂ = 0.500`)
  - `mlmm_aimnet2_pocket`: `33.72%` (Raw Acc `44.19%`, `-9.88 pp`)
  - `pocket_aimnet2`: `37.79%` (Raw Acc `46.51%`, `-7.56 pp`)
  - `pocket_aimnet2_tethered`: `41.86%` (`+8/-3`, GT-clean `45.54%`, GT-cofactor `35.00%`, Raw Acc `51.16%`, `-2.91 pp`; `8/8` `redock` repairs lose LDDT-PLI, median `-0.0495`)
- **Persisted, Per-Copy OST-Rescored CPU Baselines vs. GPU Pocket Refinement (Exploratory Assigned-Copy `dock` Gate; `39/172` fail `dock` vs `67/172` `redock`; `20/20` protein-distance fails are heavy-atom vdW clashes `ratio 0.4658–0.7496`):**
  - `cpu_h_only_mmff94s` (`41.4 ms` med. / `187.7 ms` max min./copy, `0.0032 Å` shift): repairs `4/39` intra-ligand `dock` fails (`0/20` protein clashes), `1` collateral PB fail (`79.07%` `dock` PB), Joint `dock` `46.51%` (`+1`: `boltz2:8br5`), Raw Acc `0`.
  - `cpu_lig_only_tethered_mmff94s` (`37.0 ms` med. / `273.5 ms` max min./copy, `0.2630 Å` shift; all `214/214` MMFF94s): repairs `16/39` `dock` fails, **`20` collateral unconditional PB fails** (`75.00%` `dock` PB), paired OST Joint `dock` **`50.58%`** (`+8`, `3` components, `8/8` lose LDDT-PLI median `-0.0175`, nominal `p₂ = 0.2500`, `p_holm4 = 0.5000`), **Raw Acc `-1` (`boltz2:8ix9`, same-copy `copy1` LDDT `0.8134 → 0.7946`)**; exact pose-key overlap = **`6/12` (`50.0%`)** of GPU classical MM (`6/10` = `60.0%` of GPU AIMNet2).
  - `gpu_classical_mm_pocket_tethered` (`3.60 s` med. GPU refine): repairs `38/39` (`99.42%` ITT / `98.84%` raw `dock` PB, `0` collateral ITT fails), Joint `dock` `52.91%` (`+12`, `7/52` components, nominal `p₂ = 0.015625`, `p_holm4 = 0.06250`, Raw Acc `-1`).
  - `gpu_pocket_aimnet2_tethered` (`4.44 s` med. GPU refine): repairs `35/39` (`97.67%` ITT / `97.09%` raw `dock` PB, `0` collateral ITT fails), Joint `dock` `51.74%` (`+10`, `6/52` components, nominal `p₂ = 0.031250`, `p_holm4 = 0.09375`, Raw Acc `-2`).
- **Multi-Sample Oracle Upper Bound & Boltz-1x (`five_pose_and_boltz1x_baseline.csv`):** Holdout Best-of-5 oracle raw accuracy = **`66.28%` (`+9.30 pp`)** for Boltz-2 (`86/86` 5-pose pools), **`58.14%` (`+6.98 pp`)** for Protenix (`86/86`), **`58.33%` (`+9.52 pp`)** for Boltz-1x (`N=84`, `75/84` complete 5-pose pools; separate published per-target archive PB = `71/84 = 84.52%` `redock`, `72/84 = 85.71%` `dock`).

---

## 2. Official Development Set Results (`dev_310`: `N = 618` Scorable Poses, Official ITT, v6.2 Paired)

*Two shared `8t1q` (`B`) charge-prep failures logged in `work/dev_310/unscored_base_poses.csv` (`613/620` dev parity). Kish $N_{\text{eff}} = 2.33$ due to `7fw3` (`202/310` targets); `dev_excl_7fw3` (`N=216, K=33`, Kish $N_{\text{eff}} = 21.52$) gives `p₂ = 0.000977`.*

| Cohort (`dev_310`, ITT, v6.2) | Untouched Joint | `classical_mm` | `classical_mm_pocket` | `classical_mm_pocket_tethered` | `mlmm_aimnet2_pocket` | `pocket_aimnet2` | `pocket_aimnet2_tethered` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Orig Clean (`N=408, K=27`)** | 37.25% | 37.25% | 41.42% | **43.38%** | 41.91% | 39.95% | 41.67% |
| **GT-Clean (`N=402, K=25`)** | 37.06% | 37.31% | 41.54% | **43.53%** | 42.04% | 40.05% | 41.79% |
| **GT-Cofactor (`N=216, K=16`)** | 46.76% | 22.22% | 42.59% | 46.76% | 44.91% | 46.76% | **51.39%** |
| **All Scorable (`N=618, K=34`)** | 40.45% | 32.04% | 41.91% | 44.66% | 43.04% | 42.39% | **45.15%** |
| **PB-Redock Gate (Orig Clean, `N=408`)** | 37.25% | — | — | **44.85%** (`+31/-0`, Raw `-3`) | — | — | 44.12% (`+28/-0`, Raw `-7`) |

---

## 3. Key Active Artifacts & Pre-Submission Deliverables
- **Manuscript & SI Package (`work/jcim_manuscript/`):**
  - [`JCIM_MANUSCRIPT_DRAFT.md`](./work/jcim_manuscript/JCIM_MANUSCRIPT_DRAFT.md) — Post-V5 Research Article draft (single-paragraph abstract, integrated figure captions, 19 verified references, live GitHub `v1.0.1` Data & Software Availability Statement)
  - [`SUPPORTING_INFORMATION.md`](./work/jcim_manuscript/SUPPORTING_INFORMATION.md) — Standalone Supporting Information (Tables S1–S12 index, converged-relaxation strain table, standalone clone verification guide)
  - [`AUDIT_RESOLUTION_MATRIX.md`](./work/jcim_manuscript/AUDIT_RESOLUTION_MATRIX.md) — Point-by-point tracking across Rounds 1–5
  - Provenance, Per-Copy OST, & Env Lock: `provenance_verification.json`, `historical_frozen_v6_primary.json`, `post_audit_manifest.json` (`jcim_post_audit_v4` incl. `source_inputs_sha256` & `environment_scope_note`), `environment_pip_freeze.txt`, `per_copy_ost_scores.csv`, `per_copy_ost_json/` (`1,836` JSONs), `per_copy_ost_json_sha256.json`, `raw_ost_json_sha256.json` (`1,702` JSONs), `scored_results_*_v62_single_copy_paired.csv`, `single_copy_chimera_audit.csv`, `same_copy_trajectory_audit.csv`, `cpu_baselines_sdfs/` (`428` SDFs)
  - 300-DPI Figures (`PNG` + `PDF`): `figures/fig1_protocol_ablation_and_accuracy_cost.*` through `figures/fig5_strain_and_reliability.*`
- **Frozen Protocol v6 Source (`7/7` SHA-256 verified intact):** `src/extract_runs_n_poses.py`, `src/refine_poses.py`, `src/score_poses.py`, `src/analyze_pilot.py`, `src/gate_and_figures.py`, `src/preflight_chemistry.py`, `src/verify_dev310_readiness.py`
- **Post-Audit Code & Tests (`30/30` passing):** `src/rescore_multicopy_erratum.py`, `src/ost_rescore_cpu_baselines.py`, `src/ost_rescore_per_copy.py`, `src/jcim_post_audit_suite.py`, `src/make_jcim_figures.py`, `src/test_pipeline.py`, `src/test_jcim_post_audit.py`

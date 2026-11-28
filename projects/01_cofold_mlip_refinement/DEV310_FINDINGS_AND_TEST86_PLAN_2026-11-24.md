# `dev_310` Findings, Locked `test_86_locked` Results, & Post-V5 Single-Copy Paired Summary

**Updated:** 2026-11-27 IST *(originally drafted 2026-11-24 pre-holdout; updated with exact holdout results, Rounds 1–5 audit remediations, Protocol v6.2 per-copy single-SDF `OpenStructure 2.12.0` paired scoring, exact PoseBusters heavy-atom vdW clash audit, crystal-free all-copy `dock` sensitivity, and full-precision Holm multiplicity adjustments from `work/jcim_manuscript/`)*  
**Protocol:** v6, seven symmetric arms (`7/7` frozen source SHA-256 verified intact; v6.2 single-copy paired post-audit tables in `work/jcim_manuscript/scored_results_*_v62_single_copy_paired.csv`)  
**Development split:** 310 target ligands (`309` scorable, `2` `8t1q` prep fails; `613/620` dev parity), 34 component groups (`Kish N_eff = 2.33`), 618 scorable starting poses  
**Locked holdout:** 86 target ligands, 52 component groups (`Kish N_eff = 28.89`), 172 poses (`0` overlap on audited split keys)

## 1. Verified Development Results (`dev_310`, Official ITT, v6.2 Paired)

The two shared `8t1q` (`B`) metal-cofactor charge-preparation failures are recorded in `work/dev_310/unscored_base_poses.csv`. Under Protocol v6.2 per-copy single-SDF `OpenStructure 2.12.0` rescoring (`1,122` dev multi-copy calls + `10` dev single-copy parity checks at `0.00000000 Å`), `120` chimeric dev rows were resolved with `3` raw/joint flips (`classical_mm boltz2:8ai1`, `classical_mm protenix:8hf8`, `pocket_aimnet2_tethered protenix:8hf8`), leaving the clean-pocket gate winner unchanged (`pocket_aimnet2_tethered` `0.07079` vs `classical_mm_pocket_tethered` `0.06923`).

| Cohort (`dev_310`, ITT, v6.2) | Untouched Joint `Acc & PB` | `classical_mm_pocket_tethered` | `pocket_aimnet2_tethered` |
|---|---:|---:|---:|
| Orig clean pockets (`N=408, K=27`) | 37.25% | **43.38%** | 41.67% |
| Adjudicated GT-clean pockets (`N=402, K=25`) | 37.06% | **43.53%** | 41.79% |
| Adjudicated GT-cofactor pockets (`N=216, K=16`) | 46.76% | 46.76% | **51.39%** |
| All scorable poses (`N=618, K=34`) | 40.45% | 44.66% | **45.15%** |
| `dev_excl_7fw3` (`N=216, K=33`, gated `redock`) | 43.06% | **49.07%** (`+13`, comp `p₂=0.000977`) | 48.61% (`+12`, comp `p₂=0.000977`) |

## 2. Frozen Gate Configuration (`work/dev_310/frozen_gate_config.json`)

- **Selected arm:** `pocket_aimnet2_tethered` (narrowly edged `classical_mm_pocket_tethered` on equal-component tiebreaker: frozen v6 `0.07094` vs `0.06924`; v6.1/v6.2 `0.07079` vs `0.06923`, despite fewer total rescues `28` vs `31`)
- **Trigger:** `trigger_on_pb_fail = true`, `strain_thresh_kcal = 999.0` (inactive)
- **Payload SHA-256 (`config_sha256`):** `21db0cf5ed172e207aeb07ff454dbef2b099f81d8f8e7d3ca879a617655d392b` (`7/7` recorded `source_sha256` hashes verified matching disk)

## 3. Frozen Primary Holdout Result (`test_86_locked`, ITT, v6.2 Paired) & Exploratory `dock` Audit

> **Key Audit Clarifications (Post-V5):**
> - **Frozen primary holdout policy is inconclusive:** On `orig_clean_pockets` (`N=113, K=36`), the pre-specified frozen Protocol v6 policy, cohort, and Joint endpoint gives `50/113 → 53/113` (`44.25% → 46.90%`, `+3` single-copy rescues across `3/36` components, post-audit sign-flip `p₂ = 0.2500`, companion Raw Acc `0` net; identical under v6.2; GT-clean `N=112, K=36`: `44.64% → 47.32%`, `+3`, `p₂ = 0.2500`).
> - **Protocol v6.2 Single-Copy Paired Rescoring (`F1`, PASS in V5):** Across `534` holdout GPU + `160` CPU single-SDF OST calls (`47` GPU + `18` CPU chimeric rows resolved), only `1` holdout row flipped (`mlmm_aimnet2_pocket protenix:8hyp`), with `0` Joint flips. All `3` previously mixed-copy `dock` rescues (`protenix:8hyp`, `boltz2:8hx2`, `protenix:8hx4`) are confirmed on single physical copies, and same-copy trajectory sensitivity reproduces identical counts (`12/10/1/8` dock rescues).
> - **Heavy-atom clashes (`F2`, PASS in V5):** `20/20` (`100%`) of holdout `dock` protein-distance failures are heavy-atom vdW clashes (`ratio 0.4658–0.7496`, hydrogens ignored by PoseBusters `0.6.5`), with `0/20` observed clearance under H-only relaxation.
> - **All `dock` gate analyses are strictly post-hoc exploratory:** None survive exact full-precision Holm–Bonferroni correction (`p_holm_trig16 >= 0.2500`, `p_holm_all32 >= 0.5000`), and physical-validity conclusions are limited to GT-clean targets (`N=112, K=36`, `+4` Joint repairs, `p₂ = 0.1250`, `0` raw regressions, tied across both tethered arms; orig-clean ties at `46.90%` `redock` / `55.75%` `dock`). Both the `134`-single-copy subset and the crystal-free all-copy `dock` trigger (`39/172` triggers identically) confirm identical qualitative findings.
> - **Tethered classical MM matches or numerically leads AIMNet2 on holdout cohorts** unconditionally (`43.60%` vs `41.86%`, paired `p₂ = 0.500`; all 4 untethered arms fall to `32.56%–37.79%`) and under identical PB gating (`redock`: `44.77%` vs `43.60%`; exploratory `dock`: `52.91%` vs `51.74%`, tying exactly on GT-clean and orig-clean).

| Holdout Cohort (`test_86_locked`, ITT, v6.2) | Status & Trigger | Arm | Untouched → Gated Joint | Net Change (Rescues / Comp) | Nominal *p*₂ | Exact Holm *p*₂ (`trig16` / `all32`) | Raw Acc Net |
|---|---|---|---:|---|---:|---:|---:|
| **Orig Clean (`N=113, K=36`)** | **Frozen Primary (`redock`)** | `pocket_aimnet2_tethered` | 44.25% → 46.90% | +2.65 pp (+3 / 3 comp) | `0.250000` | `1.00000` / `1.00000` | `0` |
| **GT-Clean (`N=112, K=36`)** | **Exploratory (`dock`)** | **Both tethered arms (tied)** | **51.79% → 55.36%** | **+3.57 pp (+4 / 4 comp)** | `0.125000` | `1.00000` / `1.00000` | **`0`** |
| **Single-Copy Only (`N=134, K=46`)** | **Exploratory (`dock`)** | Both tethered arms (tied) | 48.51% → 52.24% | +3.73 pp (+5 / 5 comp) | `0.062500` | `0.81250` / `1.00000` | `0` |
| **GT-Cofactor (`N=60, K=19`)** | Secondary (`redock`) | `pocket_aimnet2_tethered` | 28.33% → 36.67% | +8.33 pp (+5 / 1 comp `8gwd`) | `1.000000` | `1.00000` / `1.00000` | `-2` |
| **All Poses (`N=172, K=52`)** | Secondary (`redock`) | `pocket_aimnet2_tethered` | 38.95% → 43.60% | +4.65 pp (+8 / 4 comp) | `0.125000` | `1.00000` / `1.00000` | `-2` |
| **All Poses (`N=172, K=52`)** | Secondary (`redock`) | `classical_mm_pocket_tethered` | 38.95% → 44.77% | +5.81 pp (+10 / 5 comp) | `0.062500` | `1.00000` / `1.00000` | `-1` |
| **All Poses (`N=172, K=52`)** | **Exploratory (`dock`)** | `pocket_aimnet2_tethered` | 45.93% → 51.74% | +5.81 pp (+10 / 6 comp) | `0.031250` | `0.46875` / `0.96875` | `-2` |
| **All Poses (`N=172, K=52`)** | **Exploratory (`dock`)** | `classical_mm_pocket_tethered` | 45.93% → 52.91% | +6.98 pp (+12 / 7 comp) | `0.015625` | `0.25000` / `0.50000` | `-1` |
| **Excl. `8gwd` (`N=152, K=51`)** | **Exploratory (`dock`)** | `classical_mm_pocket_tethered` | 44.74% → 49.34% | +4.61 pp (+7 / 6 comp) | `0.031250` | `0.46875` / `0.96875` | `0` |

## 4. Actual Execution Record (Transparent Audit Trail)

- **Holdout GPU run:** Executed as detached Colab job `test86run5` on session `jcim-test86-20261124b` (L4 GPU) via `colab_test86_run.sh` (did not re-run `preflight_chemistry.py` or unit tests on the L4 VM and installed `gemmi` unpinned).
- **Post-audit OST CPU & Protocol v6.2 per-copy rescoring:** Persisted `428` CPU SDFs locally (`src/ost_rescore_cpu_baselines.py --generate-sdfs`), scored `516` CPU-sweep poses on T4 (`0.35` CUs), and ran `1,836` total per-copy single-SDF `OpenStructure 2.12.0` (`--lddt-pli-add-mdl-contacts`) calls (`1,816` multi-copy + `20` parity checks at `max |ΔRMSD| = 0.00000000 Å`, `max |ΔLDDT-PLI| = 0.00000000`) on temporary Colab T4 session `jcim-ost-percopy-20261126` (`0.85` CUs, terminated immediately after verified download). All post-audit scripts, source CSV inputs, raw OST JSON indices, refinement logs, Windows host `environment_pip_freeze.txt`, tables, figures, `SUPPORTING_INFORMATION.md`, and synchronized Markdown docs are SHA-256-locked in `work/jcim_manuscript/post_audit_manifest.json` and published at `https://github.com/priyamthakar/cofold-mlip-refinement/releases/tag/v1.0.1` (`30/30` unit tests passing in both full workspace and standalone GitHub clone).

# Project 1: Controlled Physics Refinement of Co-Folded Protein–Ligand Poses

**Status:** **PUBLISHED GITHUB RELEASE `v1.0.1` (`https://github.com/priyamthakar/cofold-mlip-refinement`) — ALL PRE-SUBMISSION ALIGNMENT CHECKS VERIFIED** (`dev_310`: `4,340` planned pose-by-arm records + locked `test_86_locked`: `1,204` records + Protocol v6.2 per-copy single-SDF `OpenStructure 2.12.0` rescoring [`1,836` total archived JSONs: `1,816` multi-copy + `20` parity at `0.00000000 Å`] + `428` persisted CPU SDFs + chemically adjudicated `396`-target GT inventory, exact heavy-atom vdW clash audit, assigned-copy & crystal-free all-copy `dock` sensitivities, full-precision Holm multiplicity control, paired arm-to-arm contrasts, V4 manifest + Windows host `environment_pip_freeze.txt`, 5 rebuilt 300-DPI figures, `SUPPORTING_INFORMATION.md`, and manuscript draft with 19 verified references; `0` active Colab GPU sessions, `712.97` CUs remaining; **`30/30` unit tests passing** in both full workspace and standalone GitHub clone)  
**Updated:** 2026-11-28 IST  
**Manuscript & SI Package:** [`work/jcim_manuscript/JCIM_MANUSCRIPT_DRAFT.md`](./work/jcim_manuscript/JCIM_MANUSCRIPT_DRAFT.md) · [`work/jcim_manuscript/SUPPORTING_INFORMATION.md`](./work/jcim_manuscript/SUPPORTING_INFORMATION.md) · [`AUDIT_RESOLUTION_MATRIX.md`](./work/jcim_manuscript/AUDIT_RESOLUTION_MATRIX.md)  
**Live Status & Tables:** [`CURRENT_STATUS.md`](./CURRENT_STATUS.md)  
**Full Experimental Plan:** [`PROJECT_PLAN.md`](./PROJECT_PLAN.md)  
**Licenses & Data Hygiene:** [`LICENSE_AND_DATA_CHECKLIST.md`](./LICENSE_AND_DATA_CHECKLIST.md)

---

## Overview

7-arm comparative ablation comparing classical molecular mechanics (**Amber14SB + OpenFF Sage 2.2.0 / NAGL AM1-BCC**), intra-ligand ML/MM (**OpenMM-ML + AIMNet2**), full-pocket MLIP (**AIMNet2** `aimnet2_wb97m_d3_0.pt`, untethered and `k = 2.0 kcal/mol/Å²` heavy-atom tethered), and **persisted, per-copy `OpenStructure 2.12.0`-rescored CPU controls** (`H-only MMFF94s`, `ligand-only tethered MMFF94s`, and multi-sample diffusion-pool / Boltz-1x benchmarks) on identical **Boltz-2 v2.0.3** and **Protenix v0.3.4** poses from **Runs N' Poses v6** (`310` development / `86` locked holdout target ligands across `52` component groups; `0` overlap on all audited split keys).

### Core Verified Findings (Protocol v6.2 Single-Copy Paired + Frozen Historical v6 Primary)

1. **Historical frozen Protocol v6 holdout policy is inconclusive (`p₂ = 0.2500`), and tethered refinement rescues `0/79` wrong holdout poses:**
   - **Historical frozen primary (`orig_clean_pockets`, `N=113, K=36`, archived `redock` gate on `pocket_aimnet2_tethered` in `work/dev_310/frozen_gate_config.json`; public history verifies digest, not lock timing relative to holdout unblinding):** `50/113 → 53/113` (`44.25% → 46.90%`, `+3` single-copy rescues across `3/36` components, post-audit sign-flip `p₂ = 0.2500`, companion Raw Acc net `0`; identical under v6.2 paired scoring; GT-clean `N=112, K=36`: `44.64% → 47.32%`, `+3`, `p₂ = 0.2500`).
   - Across all `79` inaccurate holdout poses (`34` local `<3.0 Å` near-misses), **both tethered arms rescue `0/79`** into crystal accuracy, while **untethered arms rescue only `1–2/79` raw poses (`0–1/79` Joint `redock`: `classical_mm` on `protenix:8i2n`) at the cost of `14–28` raw regressions** (`7.56–15.70 pp` net raw accuracy loss on holdout; `1.74–15.70 pp` across all six unconditional arms; `5.01–17.63 pp` on development).
2. **Tethered pocket protocols mitigate accuracy loss, and classical tethered MM matches or numerically leads AIMNet2 on holdout:**
   - **Development (`dev_310`, ITT v6.2; `2` `8t1q` shared prep fails; `618` scorable poses):** GT-clean (`N=402, K=25`): `untouched` `37.06%` → `classical_mm_pocket_tethered` **`43.53%`** vs `pocket_aimnet2_tethered` `41.79%`; all scorable (`N=618`): `40.45%` → `44.66%` vs `45.15%`.
   - **Locked Holdout (`test_86_locked`, `N=172`, `52` component groups, ITT v6.2):**
     - **Unconditional (`redock` Joint):** `untouched` `38.95%` → **`classical_mm_pocket_tethered` `43.60%`** (`+10/-2`, GT-clean `46.43%`, GT-cofactor `38.33%`, Raw Acc `52.33%`) numerically leads `pocket_aimnet2_tethered` `41.86%` (`+8/-3`, GT-clean `45.54%`, GT-cofactor `35.00%`, Raw Acc `51.16%`, paired `p₂ = 0.500`), while all four untethered arms drop below `untouched` (`32.56%–37.79%`).
     - **Post-hoc exploratory `PoseBusters(config="dock")` gate** (assigned single copies, removing `28/67` crystal-reference-only stereo triggers; NOT confirmatory, no family-wise significance `p_holm_trig16 >= 0.2500`):
       - GT-clean (`N=112, K=36`, zero omitted cofactors): `51.79% → 55.36%` (`+4` Joint repairs across `4/36` components, `p₂ = 0.1250`, `0` raw regressions, **tied across both tethered arms**; orig-clean `N=113` also ties at `46.90%` `redock` and `55.75%` `dock`).
       - Pooled all poses (`N=172, K=52`, includes omitted-cofactor targets): `45.93% → 52.91%` classical MM (`+12`, `7/52`, nominal `p₂ = 0.015625`, `p_holm_trig16 = 0.2500`, Raw Acc `-1` [`-0.58 pp`]) vs `51.74%` AIMNet2 (`+10`, `6/52`, nominal `p₂ = 0.031250`, `p_holm_trig16 = 0.46875`, Raw Acc `-2` [`-1.16 pp`]). Identical counts hold under same-physical-copy trajectory evaluation and under a crystal-free all-copy `dock` trigger (`39/172` triggers identically).
3. **Heavy-atom clashes, per-copy OST CPU controls, model-specific AIMNet2 strain, & valence coverage:**
   - **100% (`20/20`)** of holdout `dock` protein-distance failures are confirmed heavy-atom vdW clashes (`ratio 0.4658–0.7496`, hydrogens ignored by PoseBusters `0.6.5`), with `0/20` observed clearance after `cpu_h_only_mmff94s` (`41.4 ms` med. / `187.7 ms` max min./copy, repairs `4/39` intra-ligand flags only, `+1` Joint rescue `boltz2:8br5`).
   - `cpu_lig_only_tethered_mmff94s` (`37.0 ms` med. / `273.5 ms` max min./copy, `0.2630 Å` shift; all `214/214` MMFF94s): repairs `16/39` `dock` fails, causes `20` collateral PB fails (`77.33% → 75.00%`), paired OST Joint `dock` `50.58%` (`+8`, `3` components, `8/8` lose LDDT-PLI median `-0.0175`, `p₂ = 0.2500`, **Raw Acc `-1` on `boltz2:8ix9` `copy1`**), intersecting **`6/12` (`50.0%`)** of GPU classical MM and **`6/10` (`60.0%`)** of GPU AIMNet2 rescues.
   - **Multi-sample oracle headroom:** Boltz-2 `+9.30 pp` (`66.28%`), Protenix `+6.98 pp` (`58.14%`), Boltz-1x `+9.52 pp` (`58.33%`, `75/84` complete 5-pose pools). **AIMNet2's verified strengths** are **`2.60×` (dev) / `3.46×` (holdout) lower model-specific AIMNet2 relaxation strain** (`30.24 vs 11.65` dev, `26.02 vs 7.53 kcal/mol` holdout matched; `25.94 vs 8.85` [`n=500`] / `25.31 vs 7.34` [`n=155`] converged) and **bypassing OpenFF valence parameterization** (`0/790` vs `6/790`; both share `2/792` charge-prep failures on `8t1q` [`B`], while classical tethered MM has `1` vs `3` non-converged runs).

---

## Local Verification & Reproduction Commands

```powershell
# Run full unit test suite (30 tests: 17 frozen Protocol v6 pipeline tests + 13 V4/V5 post-audit tests)
python -m unittest discover -s src -p "test_*.py" -v

# Regenerate Protocol v6.2 paired single-copy tables & same-copy PoseBusters sensitivity
# (requires omitted prepared receptor/ligand coordinates + ground-truth structures; rewrites derived files and per_copy_ost_json_sha256.json)
python -u src/ost_rescore_per_copy.py --apply-v62

# Run full V4 post-audit suite (7/7 frozen source SHA-256, 396-target GT inventory, heavy-atom vdW clash audit,
# crystal-free all-copy dock sensitivity, full-precision Holm, paired contrasts, strain sensitivity, V4 manifest)
python -u src/jcim_post_audit_suite.py
# (Or reuse cached holdout_dock_pb_and_cpu_baselines.csv:)
python -u src/jcim_post_audit_suite.py --skip-dock-pb

# Regenerate all 5 publication-grade 300-DPI JCIM figures (PNG + PDF) and refresh manifest hashes
python -u src/make_jcim_figures.py
python -u src/jcim_post_audit_suite.py --refresh-manifest-only
```

## Directory Layout
- `src/` — 7 frozen Protocol v6 files (untouched, `7/7` SHA-256 verified) + `rescore_multicopy_erratum.py`, `ost_rescore_cpu_baselines.py`, `ost_rescore_per_copy.py`, `jcim_post_audit_suite.py`, `make_jcim_figures.py`, `test_pipeline.py`, `test_jcim_post_audit.py`
- `work/jcim_manuscript/` — Provenance & V4 SHA-256 manifests (`post_audit_manifest.json`, Windows host `environment_pip_freeze.txt`, `historical_frozen_v6_primary.json`, `raw_ost_json_sha256.json`, `per_copy_ost_json_sha256.json`), `per_copy_ost_json/` (`1,836` JSONs), `scored_results_*_v62_single_copy_paired.csv`, `single_copy_chimera_audit.csv`, `same_copy_trajectory_audit.csv`, `cpu_baselines_sdfs/` (`428` SDFs), `396`-target GT inventory, component inference & exact Holm CSVs, `arm_to_arm_contrasts.csv`, `dock_failure_code_transitions.csv`, `crystal_free_all_copy_dock_sensitivity.csv`, `strain_summary_and_matched_sensitivity.csv`, 5 300-DPI figures (`PNG` + `PDF`), `AUDIT_RESOLUTION_MATRIX.md`, and `JCIM_MANUSCRIPT_DRAFT.md`
- `work/dev_310/`, `colab_runs/dev_310_v6/results/`, & `work/test_86_locked/` — Completed frozen Protocol v6 outputs and refined structures
- `audit_2026-11-25/` & `audit_2026-11-26/` — Rounds 1–5 independent audit archives (`PEER_REVIEW_SOL62_JCIM_V2.md`, `PEER_REVIEW_NEON_JCIM_V3.md`, `PEER_REVIEW_SOL62_JCIM_V4_FINAL.md`, `PEER_REVIEW_SOL62_JCIM_V5_SIGNOFF.md`)

# Project 1: License, Software & Data Checklist

Verify every box below before running the full benchmark or publishing derived artifacts.

---

## 1. Datasets & Output Terms

| Resource | Source / DOI | License / Terms | Notes for Our Study |
|---|---|---|---|
| **Runs N' Poses v6** (annotations, Boltz-2 & Protenix scores, predicted coordinates) | Zenodo `10.5281/zenodo.18366081` | **CC BY 4.0** *(Note: AlphaFold 3 outputs in the same bundle carry separate AF3 Output Terms)* | Use **only** Boltz-2 and Protenix tables/coordinates; keep AF3 outputs excluded to stay 100% clean on redistribution & terms. |
| **Experimental Crystal References** | wwPDB / RCSB PDB | **CC0 1.0 Public Domain** | Freely reusable for scoring and for optional external 2025–2026 temporal cohort. |
| **Locked Dev/Test Split** | `../../analysis/pose_study/split.csv` | Local project artifact | SHA-256 locked (`310` dev / `86` test across `52` test components). Do **not** touch `test` until refinement protocol is frozen. |

---

## 2. Models & Software Stack

| Component | Package / Repo | License | Academic / JCIM Paper Use | Redistribution Notes |
|---|---|---|---|---|
| **Boltz-2** | `jwohlwend/boltz` | **MIT** | Fully permitted | Permissive open-source. |
| **Protenix** | `bytedance/Protenix` | **Apache-2.0** | Fully permitted | Permissive open-source. |
| **OpenMM** | `openmm/openmm` | **MIT / LGPL** | Fully permitted | Standard open MD/minimization engine. |
| **OpenFF Toolkit & Sage FF** | `openforcefield/openff-toolkit` | **MIT** | Fully permitted | Clean classical MM baseline for drug-like ligands. |
| **OpenMM-ML** | `openmm/openmm-ml` | **MIT** | Fully permitted | Standard bridge for ML/MM hybrid minimization. |
| **AIMNet2** | `isayevlab/aimnetcentral` | **MIT** | Fully permitted | Primary MLIP: supports formal charges & broad organic element set (`H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I`). |
| **MACE-OFF23 / 24** *(optional secondary MLIP)* | `ACEsuit/mace` (code) + `ACEsuit/mace-off` (weights) | Code: **MIT**; Pretrained weights: **Academic Software License (ASL — non-commercial academic only)** | Permitted for academic research | Clearly disclose ASL restriction in Methods; do not bundle weights in our MIT repo (download via upstream script). |
| **PoseBusters** | `maabuu/posebusters` | **BSD-3-Clause** | Fully permitted | Physical validity checks. |
| **OpenStructure (`ost`) / LDDT-PLI** | `openstructure` | **LGPL-3.0** | Fully permitted | Exact benchmark metric matching Runs N' Poses. |

---

## 3. Pre-Pilot Technical Checks (Completed & Verified 2026-11-22)
- [x] **Local archive & zero-Zenodo-on-GPU workflow:** Extracted and cached all `310` dev Boltz-2/Protenix poses (`620` `.cif` files) in `colab_bundle/dev310_poses.tar.gz` (`51.97 MB`, SHA-256 verified) plus `pilot_dev40` ground truth in `colab_bundle/p1_pilot_bundle.tar.gz` (`54.12 MB`). AF3 outputs strictly excluded.
- [x] **Chemistry & element/charge coverage audit:** `src/preflight_chemistry.py --phase pilot_dev40 --require-openff` passed **`80/80`** poses with zero radicals via `match_and_transfer_coords()` + Dimorphite-DL pH 7.4 + NAGL/AM1-BCC (`620/620` verified locally on `dev_310`). OpenFF Sage 2.2 fails `UnassignedTorsionError` on `2/80` poses (`8jg8`), logged transparently in ITT rather than dropped; AIMNet2 covers `80/80` pilot ligands.
- [x] **Exact OST `lDDT-PLI` / `RMSD` untouched parity:** Verified **`79/80`** exact match (`ΔRMSD ≤ 1e-4 Å`, including `7/7` homomultimers via crystal-blind multi-copy refinement). The single mismatch (`boltz2 8ppf`, `RMSD` identical to `1.4e-6 Å`, `lDDT-PLI` `0.769 → 0.891`) was empirically traced in `work/pilot_dev40/diagnostic_8ppf_mlmm.json` to OST `--fault-tolerant` heuristic connectivity on `LIG1`; both full-cohort and parity-clean ITT summaries are reported.

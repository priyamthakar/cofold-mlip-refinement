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
| **MACE-OFF23 / 24** *(not used in final 7-arm study)* | `ACEsuit/mace` (code) + `ACEsuit/mace-off` (weights) | Code: **MIT**; Pretrained weights: **Academic Software License (ASL — non-commercial academic only)** | Evaluated during planning only; excluded from final Protocol v6 study | No ASL weights used or bundled. |
| **PoseBusters** | `maabuu/posebusters` | **BSD-3-Clause** | Fully permitted | Physical validity checks. |
| **OpenStructure (`ost`) / LDDT-PLI** | `openstructure` | **LGPL-3.0** | Fully permitted | Exact benchmark metric matching Runs N' Poses. |

---

## 3. Historical Pre-Pilot Technical Checks (Completed 2026-11-22; Local Staging Notes)
- [x] **Local archive & zero-Zenodo-on-GPU workflow:** Extracted all `310` dev Boltz-2/Protenix poses (`620` `.cif` files) locally from Runs N' Poses v6 (`doi:10.5281/zenodo.18366081`) prior to Colab execution (local staging tarballs are omitted from GitHub; AF3 outputs strictly excluded).
- [x] **Chemistry & element/charge coverage audit:** `src/preflight_chemistry.py --phase pilot_dev40 --require-openff` passed **`80/80`** poses with zero radicals via `match_and_transfer_coords()` + Dimorphite-DL pH 7.4 + NAGL/AM1-BCC (`620/620` parseable locally on `dev_310`; `2/792` shared NAGL/AM1-BCC charge failures on `8t1q` [`B`] logged in `work/dev_310/unscored_base_poses.csv`). OpenFF Sage 2.2 fails valence parameterization on `6/790` scorable runs (`8am2`, `8i2u`, `8jg8`), logged transparently in ITT; full-pocket AIMNet2 covers `790/790`.
- [x] **Exact OST `lDDT-PLI` / `RMSD` untouched parity:** Verified `79/80` pilot parity, `613/620` dev parity, and `172/172` holdout parity, plus `20/20` single-copy parity (`max |ΔRMSD| = 0.00000000 Å`) under Protocol v6.2 per-copy single-SDF `OpenStructure 2.12.0` rescoring.

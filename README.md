# Why Local Physics Refinement Rarely Rescues Co-Folded Protein–Ligand Poses

**7-Arm Comparative Ablation of Classical MM, ML/MM, and Universal MLIPs Across Boltz-2 and Protenix (Diagnostic Benchmark & Reproducibility Release)**

This repository contains the complete source code, frozen Protocol v6 provenance lock, Protocol v6.2 per-copy single-SDF `OpenStructure 2.12.0` rescoring archive (`1,836` raw JSONs), persisted CPU baseline SDFs (`428` SDFs) and OST JSONs (`516` JSONs), holdout GPU raw OST JSONs (`1,186` JSONs), refinement logs, derived statistical/inference tables, 300-DPI figures (`PNG` + `PDF`), independent adversarial audit trail (Rounds 1–5), standalone unit tests (`30/30`), Supporting Information, and manuscript draft.

## Verification from GitHub Tag `v1.0.1`

The checksum check requires Python; the unit tests also require the analysis dependencies listed in `projects/01_cofold_mlip_refinement/work/jcim_manuscript/environment_pip_freeze.txt`. Both run directly on the tagged files without a benchmark download:

```bash
git clone --branch v1.0.1 --single-branch https://github.com/priyamthakar/cofold-mlip-refinement.git
cd cofold-mlip-refinement

# 1. Verify all 4,000+ SHA-256 digests (frozen Protocol v6 + V4 manifest + 3,538 OST JSONs + 428 CPU SDFs)
python verify_release_hashes.py

# 2. Run all 30 unit tests (17 frozen Protocol v6 pipeline tests + 13 post-audit tests)
python -m unittest discover -s projects/01_cofold_mlip_refinement/src -p "test_*.py" -v
```

The standalone provenance test verifies the 7 frozen source digests and checks target, PDB ID, component, and CCD overlap live from released files, reading SMILES, scaffold, and release-date results from `provenance_verification.json` when upstream annotations are absent.

## Key Artifacts
- **Manuscript Draft:** [`projects/01_cofold_mlip_refinement/work/jcim_manuscript/JCIM_MANUSCRIPT_DRAFT.md`](./projects/01_cofold_mlip_refinement/work/jcim_manuscript/JCIM_MANUSCRIPT_DRAFT.md)
- **Supporting Information (Tables S1–S12 & Verification Guide):** [`projects/01_cofold_mlip_refinement/work/jcim_manuscript/SUPPORTING_INFORMATION.md`](./projects/01_cofold_mlip_refinement/work/jcim_manuscript/SUPPORTING_INFORMATION.md)
- **Live Summary & Tables:** [`projects/01_cofold_mlip_refinement/CURRENT_STATUS.md`](./projects/01_cofold_mlip_refinement/CURRENT_STATUS.md)
- **Audit Resolution Matrix (Rounds 1–5):** [`projects/01_cofold_mlip_refinement/work/jcim_manuscript/AUDIT_RESOLUTION_MATRIX.md`](./projects/01_cofold_mlip_refinement/work/jcim_manuscript/AUDIT_RESOLUTION_MATRIX.md)
- **Publication Figures (300 DPI PNG + PDF):** [`projects/01_cofold_mlip_refinement/work/jcim_manuscript/figures/`](./projects/01_cofold_mlip_refinement/work/jcim_manuscript/figures/)
- **Provenance & Environment Lock:** [`projects/01_cofold_mlip_refinement/work/jcim_manuscript/post_audit_manifest.json`](./projects/01_cofold_mlip_refinement/work/jcim_manuscript/post_audit_manifest.json) · [`environment_pip_freeze.txt`](./projects/01_cofold_mlip_refinement/work/jcim_manuscript/environment_pip_freeze.txt)
- **Locked Dev/Holdout Split:** [`analysis/pose_study/split.csv`](./analysis/pose_study/split.csv) · [`split_lock.json`](./analysis/pose_study/split_lock.json)

## Regeneration Scope & Omitted Coordinate Archives
- **Protocol v6.2 regeneration:** Archived `per_copy_ost_scores.csv`, per-copy OST JSONs, v6.2 tables, and same-copy sensitivity tables are already included in `v1.0.1`. Running `python projects/01_cofold_mlip_refinement/src/ost_rescore_per_copy.py --apply-v62` rewrites derived files, rebuilds `per_copy_ost_json_sha256.json`, and runs same-copy PoseBusters checks requiring omitted prepared receptor/ligand coordinates and ground-truth crystal structures; run it only in a separate working copy after restoring those coordinates.
- **Upstream & multi-GB archives:** Raw predicted structures, ground-truth crystal structures, and `annotations.csv` / `inputs.json` come from **Runs N' Poses v6** (`doi:10.5281/zenodo.18366081`, CC BY 4.0; AlphaFold 3 excluded) and are required only for full end-to-end extraction or live upstream adjudication (`src/jcim_post_audit_suite.py`). Multi-gigabyte refined full-protein PDB trees (`work/test_86_locked/refined/` and `colab_runs/dev_310_v6/results/work/dev_310/refined/`) exceed GitHub repository size limits and are omitted from Git; all `428` CPU baseline SDFs, all `3,538` raw OpenStructure JSONs (`1,186` holdout GPU + `516` CPU sweep + `1,836` per-copy single-SDF), both `refinement_log.jsonl` files, and all derived CSV/JSON tables are included directly in this repository for full independent verification.

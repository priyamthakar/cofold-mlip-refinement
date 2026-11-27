# Why Local Physics Refinement Rarely Rescues Co-Folded Protein–Ligand Poses

**7-Arm Comparative Ablation of Classical MM, ML/MM, and Universal MLIPs Across Boltz-2 and Protenix (Diagnostic Benchmark & Reproducibility Release)**

This repository contains the complete source code, frozen Protocol v6 provenance lock, Protocol v6.2 per-copy single-SDF `OpenStructure 2.12.0` rescoring archive (`1,836` raw JSONs), persisted CPU baseline SDFs (`428` SDFs) and OST JSONs (`516` JSONs), holdout GPU raw OST JSONs (`1,186` JSONs), refinement logs, derived statistical/inference tables, 300-DPI figures (`PNG` + `PDF`), independent adversarial audit trail (Rounds 1–5), standalone unit tests (`30/30`), Supporting Information, and manuscript draft.

## Quick Verification (2 Seconds After Clone)

```bash
# 1. Verify all 4,000+ SHA-256 digests (frozen Protocol v6 + V4 manifest + 3,538 OST JSONs + 428 CPU SDFs)
python verify_release_hashes.py

# 2. Run all 30 unit tests cleanly in a standalone clone (no external Zenodo download required)
python -m unittest discover -s projects/01_cofold_mlip_refinement/src -p "test_*.py" -v

# 3. Re-apply Protocol v6.2 paired single-copy scoring from archived per-copy OST JSONs
python projects/01_cofold_mlip_refinement/src/ost_rescore_per_copy.py --apply-v62
```

## Key Artifacts
- **Manuscript Draft:** [`projects/01_cofold_mlip_refinement/work/jcim_manuscript/JCIM_MANUSCRIPT_DRAFT.md`](./projects/01_cofold_mlip_refinement/work/jcim_manuscript/JCIM_MANUSCRIPT_DRAFT.md)
- **Supporting Information (Tables S1–S12 & Verification Guide):** [`projects/01_cofold_mlip_refinement/work/jcim_manuscript/SUPPORTING_INFORMATION.md`](./projects/01_cofold_mlip_refinement/work/jcim_manuscript/SUPPORTING_INFORMATION.md)
- **Live Summary & Tables:** [`projects/01_cofold_mlip_refinement/CURRENT_STATUS.md`](./projects/01_cofold_mlip_refinement/CURRENT_STATUS.md)
- **Audit Resolution Matrix (Rounds 1–5):** [`projects/01_cofold_mlip_refinement/work/jcim_manuscript/AUDIT_RESOLUTION_MATRIX.md`](./projects/01_cofold_mlip_refinement/work/jcim_manuscript/AUDIT_RESOLUTION_MATRIX.md)
- **Publication Figures (300 DPI PNG + PDF):** [`projects/01_cofold_mlip_refinement/work/jcim_manuscript/figures/`](./projects/01_cofold_mlip_refinement/work/jcim_manuscript/figures/)
- **Provenance & Environment Lock:** [`projects/01_cofold_mlip_refinement/work/jcim_manuscript/post_audit_manifest.json`](./projects/01_cofold_mlip_refinement/work/jcim_manuscript/post_audit_manifest.json) · [`environment_pip_freeze.txt`](./projects/01_cofold_mlip_refinement/work/jcim_manuscript/environment_pip_freeze.txt)
- **Locked Dev/Holdout Split:** [`analysis/pose_study/split.csv`](./analysis/pose_study/split.csv) · [`split_lock.json`](./analysis/pose_study/split_lock.json)

## Large Coordinate Archives & Upstream Data Scope
Raw predicted structures, ground-truth crystal structures, and `annotations.csv` / `inputs.json` come from **Runs N' Poses v6** (`doi:10.5281/zenodo.18366081`, CC BY 4.0; AlphaFold 3 excluded) and are required only if re-running full end-to-end extraction or live upstream adjudication (`src/jcim_post_audit_suite.py`). Multi-gigabyte refined full-protein PDB trees (`work/test_86_locked/refined/` and `colab_runs/dev_310_v6/results/work/dev_310/refined/`) exceed GitHub repository size limits and are omitted from Git; all `428` CPU baseline SDFs, all `3,538` raw OpenStructure JSONs (`1,186` holdout GPU + `516` CPU sweep + `1,836` per-copy single-SDF), both `refinement_log.jsonl` files, and all derived CSV/JSON tables are included directly in this repository for full independent verification.

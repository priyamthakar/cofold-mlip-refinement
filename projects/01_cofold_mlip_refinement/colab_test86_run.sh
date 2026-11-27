#!/usr/bin/env bash
set -euo pipefail
unset MPLBACKEND
cd /content/jcim_repo/projects/01_cofold_mlip_refinement
MAMBA=/root/.local/bin/micromamba
"$MAMBA" run -n cofold_refine pip install --quiet gemmi
"$MAMBA" run -n cofold_refine python -u src/extract_runs_n_poses.py --phase test_86_locked --unlock-test
echo EXTRACT_OK
"$MAMBA" run -n cofold_refine python -u src/refine_poses.py --phase test_86_locked --platform CUDA
"$MAMBA" run -n cofold_refine python -u src/score_poses.py --phase test_86_locked
"$MAMBA" run -n cofold_refine python -u src/analyze_pilot.py --phase test_86_locked
"$MAMBA" run -n cofold_refine python -u src/gate_and_figures.py --phase test_86_locked --apply-gate work/dev_310/frozen_gate_config.json
echo TEST86_OK

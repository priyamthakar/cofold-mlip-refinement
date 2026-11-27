#!/usr/bin/env bash
set -euo pipefail

echo "[1/3] Installing micromamba + openstructure 2.12.0..."
mkdir -p /content/per_copy_work /content/per_copy_out /content/mamba_bin
if [ ! -x /content/mamba_bin/micromamba ]; then
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C /content/mamba_bin --strip-components=1 bin/micromamba
fi

if [ ! -x /content/ost_env/bin/ost ]; then
  /content/mamba_bin/micromamba create -y -p /content/ost_env -c conda-forge -c bioconda openstructure=2.12.0 python=3.11 pandas numpy
fi

echo "[2/3] Verifying OpenStructure binary..."
/content/ost_env/bin/ost --version

echo "[3/3] Running per-copy OpenStructure 2.12.0 rescoring..."
/content/ost_env/bin/python -u /content/ost_rescore_per_copy.py \
  --score-bundle \
  --bundle /content/per_copy_ost_bundle.tar.gz \
  --out-dir /content/per_copy_out \
  --ost-bin /content/ost_env/bin/ost \
  --workers 4

echo "[DONE] Per-copy OpenStructure rescoring finished successfully."
ls -lh /content/per_copy_out/

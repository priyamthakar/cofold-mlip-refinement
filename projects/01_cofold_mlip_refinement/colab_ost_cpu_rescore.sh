#!/usr/bin/env bash
set -euo pipefail
mkdir -p /content/proj /root/.local/bin
echo "=== [1/4] Extracting OST bundle ==="
tar -xzf /content/ost_bundle.tar.gz -C /content/proj
if [ ! -x /root/.local/bin/micromamba ]; then
  echo "=== [2/4] Installing micromamba ==="
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C /root/.local/bin --strip-components=1 bin/micromamba
fi
if [ ! -x /root/micromamba/envs/ost_env/bin/ost ]; then
  echo "=== [3/4] Creating openstructure conda env ==="
  /root/.local/bin/micromamba create -y -r /root/micromamba -n ost_env -c conda-forge -c bioconda openstructure pandas numpy
fi
echo "=== [4/4] Running OpenStructure crystal rescoring ==="
/root/micromamba/envs/ost_env/bin/python -u /content/proj/src/ost_rescore_cpu_baselines.py \
  --proj-dir /content/proj \
  --score-ost \
  --ost-bin /root/micromamba/envs/ost_env/bin/ost \
  --workers 4
tar -czf /content/ost_results.tar.gz -C /content/proj/work/jcim_manuscript \
  cpu_baselines_ost_scores.csv \
  cpu_baselines_ost_meta.json \
  cpu_baselines_ost_json
ls -lh /content/ost_results.tar.gz
echo "[DONE] OST rescoring complete"

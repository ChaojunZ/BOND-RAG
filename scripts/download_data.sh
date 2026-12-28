#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m bond_rag_core --config configs/hotpot300_10clients.yaml download --what data
bash scripts/data/download_2wiki.sh
mkdir -p data/raw/emanual_ragbench
for split in train test; do
  dest="data/raw/emanual_ragbench/$split-00000-of-00001.parquet"
  if [[ ! -s "$dest" ]]; then
    curl -fL --retry 3 --connect-timeout 30 \
      "https://huggingface.co/datasets/galileo-ai/ragbench/resolve/${RAGBENCH_REVISION:-746fbed}/emanual/$split-00000-of-00001.parquet" \
      -o "$dest.part"
    mv "$dest.part" "$dest"
  fi
done
python scripts/verify_data.py

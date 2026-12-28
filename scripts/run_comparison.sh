#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
METHODS="bond_rag random dense_centroid ragroute mkp_qa ragspot_full fedgrag_route resllm" exec bash scripts/run_experiment.sh "$@"

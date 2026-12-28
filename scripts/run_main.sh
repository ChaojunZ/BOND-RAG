#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
METHODS=bond_rag exec bash scripts/run_experiment.sh "$@"

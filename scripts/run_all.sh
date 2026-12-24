#!/usr/bin/env bash
# Runs the paid steps only when TINKER_API_KEY is in the environment. Usage: bash scripts/run_all.sh [base-model]
# Never writes the key to disk.
set -euo pipefail
cd "$(dirname "$0")/.."
BASE="${1:-thinkingmachines/Inkling-2-Small}"
if [ -z "${TINKER_API_KEY:-}" ]; then
  echo "TINKER_API_KEY is not in the environment. Nothing was run."; exit 1
fi
.venv/bin/python scripts/02_build_dpo_pairs.py --sample --base-model "$BASE"
cd weekend-tinker-starter
../.venv/bin/python scripts/02_train_tinker_sft_dpo.py --base-model "$BASE" --run-tag srinivas_voice_v1 \
  --rank 32 --sft-epochs 2 --dpo-epochs 1 --max-usd 2.0

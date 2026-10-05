#!/bin/bash
set -euo pipefail
cd /fscratch/dgurgurov/comp-gates
for m in llama-3.1-8b-instruct llama-3.2-3b-instruct qwen2.5-3b-instruct \
        qwen2.5-7b-instruct qwen2.5-14b-instruct gemma-2-2b-it \
        gemma-2-9b-it mistral-7b-instruct-v0.3 aya-expanse-8b; do
  echo "===== $m ====="
  python3 mech/direction_similarity.py --run_dir "runs/$m"
done

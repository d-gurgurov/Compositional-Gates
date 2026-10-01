#!/bin/bash
# Regenerate the 4 representative pairs' full run_pair output (now including
# the updated plot_gate_behavior with a genuine per-layer sign-agreement
# line, not just a pooled bar). MODEL_ID must be exported by the caller.
set -euo pipefail
export HF_TOKEN=$(cat /hf_cache/token)
cd /fscratch/dgurgurov/comp-gates
python mech/compose.py --pairs de,cot:present ja,humor:funny de,bias:biased de,jailbreak:present \
    --model "$MODEL_ID" --limit 48 --max_new_tokens 32 --batch_size 48 --no_subspace

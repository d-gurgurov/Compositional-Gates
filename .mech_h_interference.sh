#!/bin/bash
# Activation-space interference plots (mech/compose.py --h_interference) for
# the 4 representative pairs. MODEL_ID must be exported by the caller.
set -euo pipefail
export HF_TOKEN=$(cat /hf_cache/token)
cd /fscratch/dgurgurov/comp-gates
python mech/compose.py --h_interference --pairs de,cot:present ja,humor:funny de,bias:biased de,jailbreak:present \
    --model "$MODEL_ID" --limit 48 --max_new_tokens 32 --batch_size 48

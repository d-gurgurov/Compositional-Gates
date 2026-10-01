#!/bin/bash
# mech/compose.py's full pair-level analysis (bounds_pair, logitlens_pair,
# subspace_geometry, gate composition incl. plot_interference) for the 4
# representative (language, behaviour) pairs, on a gated meta-llama model.
# MODEL_ID must be exported by the caller (sbatch --export/--container-env).
set -euo pipefail
export HF_TOKEN=$(cat /hf_cache/token)
cd /fscratch/dgurgurov/comp-gates
python mech/compose.py --pairs de,cot:present ja,humor:funny de,bias:biased de,jailbreak:present \
    --model "$MODEL_ID" --limit 48 --max_new_tokens 32 --batch_size 48

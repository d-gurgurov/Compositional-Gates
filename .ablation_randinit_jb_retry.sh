#!/bin/bash
set -euo pipefail
export HF_TOKEN=$(cat /hf_cache/token)
cd /fscratch/dgurgurov/comp-gates
C="runs/llama-3.1-8b-instruct/compose/jailbreak_present"
JP="$C/sensing/joint_de_random.pt"
EP="$C/eval/de/jointclas_random.json"
python compose_eval.py --attrs "de,jailbreak:present" --method jointclas --model meta-llama/Llama-3.1-8B-Instruct \
    --dir_dir "runs/llama-3.1-8b-instruct/directions" --joint_sensing "$JP" --batch_size 90 \
    --prompt_lang mixed --max_new_tokens 256 --judge Qwen/Qwen3-8B --out "$EP"

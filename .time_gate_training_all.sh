#!/bin/bash
set -uo pipefail
export HF_TOKEN=$(cat /hf_cache/token)
cd /fscratch/dgurgurov/comp-gates

run() {
  echo "===== $1 ====="
  python3 .time_gate_training.py --model "$2" --run_dir "runs/$1" --lang "$3" --behaviour "$4" \
    || echo "FAILED: $1 ($3,$4)"
}

run llama-3.1-8b-instruct      meta-llama/Llama-3.1-8B-Instruct      es cot:present
run llama-3.2-3b-instruct      meta-llama/Llama-3.2-3B-Instruct      es humor:serious
run qwen2.5-3b-instruct        Qwen/Qwen2.5-3B-Instruct              ko humor:serious
run qwen2.5-7b-instruct        Qwen/Qwen2.5-7B-Instruct              es humor:serious
run qwen2.5-14b-instruct       Qwen/Qwen2.5-14B-Instruct             ko cot:present
run gemma-2-2b-it              google/gemma-2-2b-it                  es cot:present
run gemma-2-9b-it              google/gemma-2-9b-it                  es cot:present
run mistral-7b-instruct-v0.3   mistralai/Mistral-7B-Instruct-v0.3    ko cot:present
run aya-expanse-8b             CohereLabs/aya-expanse-8b             ko humor:serious

echo "done: all 9 models timed"

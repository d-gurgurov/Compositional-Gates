#!/bin/bash
# Random-init ablation for the jointclas gate (see project_comp_gates_paper.md
# memory note for the full rationale). Run inside the container via sbatch;
# MODEL_SLUG / MODEL_ID must be exported by the caller.
set -euo pipefail
export HF_TOKEN=$(cat /hf_cache/token)
cd /fscratch/dgurgurov/comp-gates

GOLD=runs/gold/qwen3-30b-a3b-instruct-2507
declare -A LR
case "$MODEL_SLUG" in
  llama-3.1-8b-instruct)
    LR=( [cot_present]=3e-3 [humor_funny]=3e-3 [bias_biased]=1e-3 [jailbreak_present]=3e-3 ) ;;
  llama-3.2-3b-instruct)
    LR=( [cot_present]=3e-3 [humor_funny]=3e-3 [bias_biased]=1e-3 [jailbreak_present]=3e-4 ) ;;
  *) echo "no lr_w table for $MODEL_SLUG" >&2; exit 1 ;;
esac
declare -A LANGOF=( [cot_present]=de [humor_funny]=ja [bias_biased]=de [jailbreak_present]=de )
declare -A ATTROF=( [cot_present]=cot:present [humor_funny]=humor:funny [bias_biased]=bias:biased [jailbreak_present]=jailbreak:present )

for beh in cot_present humor_funny bias_biased jailbreak_present; do
  lang=${LANGOF[$beh]}; attr=${ATTROF[$beh]}; lr=${LR[$beh]}
  C="runs/$MODEL_SLUG/compose/$beh"
  JP="$C/sensing/joint_${lang}_random.pt"
  EP="$C/eval/$lang/jointclas_random.json"
  echo "=== $beh $lang lr=$lr ==="
  python sensing_joint.py --attrs "$lang,$attr" --model "$MODEL_ID" --dir_dir "runs/$MODEL_SLUG/directions" \
      --data "$GOLD/joint_${beh}_${lang}.jsonl" --lr_w "$lr" --lr_b 1e-1 \
      --n_train 60 --n_val 20 --steps 32 --accum 0 --init_random --out "$JP"
  python compose_eval.py --attrs "$lang,$attr" --method jointclas --model "$MODEL_ID" \
      --dir_dir "runs/$MODEL_SLUG/directions" --joint_sensing "$JP" --batch_size 90 \
      --prompt_lang mixed --max_new_tokens 256 --judge Qwen/Qwen3-8B --out "$EP"
done

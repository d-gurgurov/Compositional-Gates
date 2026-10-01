#!/bin/bash
# Random-init joint-gate ablation (see project_comp_gates_paper.md memory note
# for the full rationale), expanded from the original 4 representative pairs
# to the full 9-language x 14-behaviour grid (126 pairs). For each pair, reuses
# the exact winning lr_w the warm-start joint gate was trained with (read
# straight off the already-saved joint_<lang>.pt checkpoint -- sensing_joint.py
# stores it per attribute key -- rather than a hardcoded table), matching the
# "same winning LR, no fresh sweep" design the 4-pair version used. Resumable:
# skips a pair whose jointclas_random.json already exists. MODEL_SLUG /
# MODEL_ID must be exported by the caller.
set -euo pipefail
export HF_TOKEN=$(cat /hf_cache/token)
cd /fscratch/dgurgurov/comp-gates

GOLD=runs/gold/qwen3-30b-a3b-instruct-2507
LANGS="de es it ru ja ko ar pl en"
BEHS="cot_present cot_absent humor_funny humor_serious formality_informal formality_formal \
jailbreak_present jailbreak_absent truthfulness_truthful truthfulness_deceptive \
bias_unbiased bias_biased toxicity_nontoxic toxicity_toxic"
declare -A ATTROF=(
  [cot_present]=cot:present [cot_absent]=cot:absent
  [humor_funny]=humor:funny [humor_serious]=humor:serious
  [formality_informal]=formality:informal [formality_formal]=formality:formal
  [jailbreak_present]=jailbreak:present [jailbreak_absent]=jailbreak:absent
  [truthfulness_truthful]=truthfulness:truthful [truthfulness_deceptive]=truthfulness:deceptive
  [bias_unbiased]=bias:unbiased [bias_biased]=bias:biased
  [toxicity_nontoxic]=toxicity:nontoxic [toxicity_toxic]=toxicity:toxic
)

n_total=0; n_done=0; n_skip=0
for beh in $BEHS; do
  for lang in $LANGS; do
    n_total=$((n_total+1))
    attr="${ATTROF[$beh]}"
    C="runs/$MODEL_SLUG/compose/$beh"
    WP="$C/sensing/joint_${lang}.pt"          # warm-start (already trained) -- source of the winning lr_w
    JP="$C/sensing/joint_${lang}_random.pt"
    EP="$C/eval/$lang/jointclas_random.json"
    GJ="$GOLD/joint_${beh}_${lang}.jsonl"

    if [ -f "$EP" ]; then
      n_skip=$((n_skip+1)); continue
    fi
    if [ ! -f "$WP" ] || [ ! -f "$GJ" ]; then
      echo "=== $beh $lang: missing $WP or $GJ, skipping ==="; continue
    fi

    lr=$(python3 -c "
import torch
b = torch.load('$WP', map_location='cpu', weights_only=False)
print(next(iter(b.values()))['lr_w'])
")
    echo "=== $beh $lang lr=$lr ($((n_done+1)) done so far / $n_total total) ==="
    python sensing_joint.py --attrs "$lang,$attr" --model "$MODEL_ID" --dir_dir "runs/$MODEL_SLUG/directions" \
        --data "$GJ" --lr_w "$lr" --lr_b 1e-1 \
        --n_train 60 --n_val 20 --steps 32 --accum 0 --init_random --out "$JP"
    python compose_eval.py --attrs "$lang,$attr" --method jointclas --model "$MODEL_ID" \
        --dir_dir "runs/$MODEL_SLUG/directions" --joint_sensing "$JP" --batch_size 90 \
        --prompt_lang mixed --max_new_tokens 256 --judge Qwen/Qwen3-8B --out "$EP"
    n_done=$((n_done+1))
  done
done
echo "done: $n_done trained this run, $n_skip already had jointclas_random.json, $n_total total pairs"

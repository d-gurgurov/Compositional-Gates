#!/bin/bash
set -euo pipefail
export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token")}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

# MAT-Steer baseline over the same LANGS x COMBOS matrix run-comp.sh evaluated
# with LAS/CLAS/K-Steer. Compositional only: each (language, behaviour) pair
# trains its own steering vectors and gates (src/mat_steer.py), then evaluates
# on the same held-out items as every other method, into
# $C/eval/$L/mat-steer.json -- same layout as las.json/clas.json/k-steer.json.
# Resumable: skip a pair whose mat-steer.json already exists.

MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
SLUG=$(python -c "from utils import model_slug; print(model_slug('$MODEL'))")
LANGS="${LANGS:-ru ja de it ko es ar pl en}"
IFS=' ' read -r -a COMBOS <<< "${COMBOS:-cot:present cot:absent humor:funny humor:serious formality:informal formality:formal jailbreak:present jailbreak:absent truthfulness:truthful truthfulness:deceptive bias:unbiased bias:biased toxicity:nontoxic toxicity:toxic}"

JUDGE_MODEL=Qwen/Qwen3-8B
PROMPT_LANG="${PROMPT_LANG:-mixed}"
BATCH_SIZE="${BATCH_SIZE:-90}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
N_PROBE="${N_PROBE:-900}"  # match run.sh/run-comp.sh's NPROBE
EPOCHS="${EPOCHS:-100}"
LR="${LR:-1e-3}"
SIGMA="${SIGMA:-2}"            # released code: fixed 2.0; 0 = median pairwise distance
THETA_INIT="${THETA_INIT:-randn}"  # released code: randn

for COMBO in "${COMBOS[@]}"; do
  SLUG_C=$(python -c "from attributes import parse_attrs; print(parse_attrs('$COMBO')[0].slug)")
  C=runs/$SLUG/compose/$SLUG_C
  for L in $LANGS; do
    E=$C/eval/$L
    mkdir -p "$E"
    [ -f "$E/mat-steer.json" ] || python src/mat_steer.py --attrs "$L,$COMBO" --model "$MODEL" \
        --n_probe "$N_PROBE" --epochs "$EPOCHS" --lr "$LR" --sigma "$SIGMA" --theta_init "$THETA_INIT" \
        --prompt_lang "$PROMPT_LANG" --batch_size "$BATCH_SIZE" --max_new_tokens "$MAX_NEW_TOKENS" \
        --judge "$JUDGE_MODEL" --out "$E/mat-steer.json"
    echo "===== $COMBO / $L done ====="
  done
done

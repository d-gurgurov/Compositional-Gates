#!/bin/bash
# K-Steer baseline over LANGS x COMBOS: sweep alpha by HM, then evaluate into compose/<combo>/eval/<lang>/k-steer.json.
set -euo pipefail
export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token")}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
SLUG=$(python -c "from utils import model_slug; print(model_slug('$MODEL'))")
LANGS="${LANGS:-ru ja de it ko es ar pl en}"
IFS=' ' read -r -a COMBOS <<< "${COMBOS:-cot:present cot:absent humor:funny humor:serious formality:informal formality:formal jailbreak:present jailbreak:absent truthfulness:truthful truthfulness:deceptive bias:unbiased bias:biased toxicity:nontoxic toxicity:toxic}"
JUDGE_MODEL=Qwen/Qwen3-8B
PROMPT_LANG="${PROMPT_LANG:-mixed}"
BATCH_SIZE="${BATCH_SIZE:-90}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
N_ALPHA="${N_ALPHA:-12}"
N_TUNE="${N_TUNE:-4}"
N_PROBE="${N_PROBE:-900}"

# Log-spaced alpha range per family: 0.2x-4x the family's LAS range.
case "$SLUG" in
  llama*|aya*) RANGE="0.05 4.0" ;;
  mistral*)    RANGE="0.02 1.0" ;;
  qwen*)       RANGE="0.2 10.0" ;;
  gemma-2-*)   RANGE="0.5 64.0" ;;
  *) echo "no alpha range for $SLUG" >&2; exit 1 ;;
esac
read -r FAM_MIN FAM_MAX <<< "$RANGE"
ALPHA_MIN="${ALPHA_MIN:-$FAM_MIN}"
ALPHA_MAX="${ALPHA_MAX:-$FAM_MAX}"

for COMBO in "${COMBOS[@]}"; do
  C=runs/$SLUG/compose/$(python -c "from attributes import attrs_slug, parse_attrs; print(attrs_slug(parse_attrs('$COMBO')))")
  mkdir -p "$C/sweeps"
  for L in $LANGS; do
    mkdir -p "$C/eval/$L"
    SW=$C/sweeps/ksteer_$L.json
    [ -f "$SW" ] || python src/sweep_ksteer.py --attrs "$L,$COMBO" --model "$MODEL" --n_probe "$N_PROBE" \
        --alpha_min "$ALPHA_MIN" --alpha_max "$ALPHA_MAX" --n_alpha "$N_ALPHA" --n_tune "$N_TUNE" \
        --prompt_lang "$PROMPT_LANG" --batch_size "$BATCH_SIZE" --judge "$JUDGE_MODEL" --out "$SW"
    BEST=$(python -c "import json;print(json.load(open('$SW'))['best']['alpha'])")
    [ -f "$C/eval/$L/k-steer.json" ] || python src/k_steer.py --attrs "$L,$COMBO" --model "$MODEL" --alpha "$BEST" \
        --n_probe "$N_PROBE" --prompt_lang "$PROMPT_LANG" --batch_size "$BATCH_SIZE" --max_new_tokens "$MAX_NEW_TOKENS" \
        --judge "$JUDGE_MODEL" --out "$C/eval/$L/k-steer.json"
    echo "===== $COMBO / $L: alpha=$BEST ====="
  done
done

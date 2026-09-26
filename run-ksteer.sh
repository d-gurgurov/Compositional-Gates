#!/bin/bash
set -euo pipefail

# K-Steering baseline over the same LANGS x COMBOS matrix run-comp.sh already
# evaluated with LAS/CLAS: for each combo, sweep_ksteer.py picks alpha by HM
# on a held-out slice (cached under $C/sweeps/), then k_steer.py evaluates the
# full set at that alpha into $C/eval/$L/k-steer.json -- same two-step split
# as sweep_las.py -> compose_eval.py, and the same file layout, so this drops
# in next to las.json/clas.json for comparison. Resumable: skip a combo whose
# k-steer.json already exists.

MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
SLUG=$(python -c "from utils import model_slug; print(model_slug('$MODEL'))")
LANGS="${LANGS:-ru ja de it ko es ar pl en}"
IFS=' ' read -r -a COMBOS <<< "${COMBOS:-cot:present cot:absent humor:funny humor:serious formality:informal formality:formal jailbreak:present jailbreak:absent truthfulness:truthful truthfulness:deceptive bias:unbiased bias:biased toxicity:nontoxic toxicity:toxic}"

JUDGE_MODEL=Qwen/Qwen3-8B
PROMPT_LANG="${PROMPT_LANG:-mixed}"
BATCH_SIZE="${BATCH_SIZE:-80}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
ALPHA_MIN="${ALPHA_MIN:-0.02}"
ALPHA_MAX="${ALPHA_MAX:-0.5}"
N_ALPHA="${N_ALPHA:-8}"
N_TUNE="${N_TUNE:-4}"
N_PROBE="${N_PROBE:-900}"  # match run.sh/run-comp.sh's NPROBE for directions/CLAS

for COMBO in "${COMBOS[@]}"; do
  SLUG_C=$(python -c "from attributes import parse_attrs; print(parse_attrs('$COMBO')[0].slug)")
  C=runs/$SLUG/compose/$SLUG_C
  SW=$C/sweeps
  mkdir -p "$SW"
  for L in $LANGS; do
    ATTRS="$L,$COMBO"
    E=$C/eval/$L
    mkdir -p "$E"
    SWJ="$SW/ksteer_${L}.json"
    [ -f "$SWJ" ] || python sweep_ksteer.py --attrs "$ATTRS" --model "$MODEL" --n_probe "$N_PROBE" \
        --alpha_min "$ALPHA_MIN" --alpha_max "$ALPHA_MAX" --n_alpha "$N_ALPHA" --n_tune "$N_TUNE" \
        --prompt_lang "$PROMPT_LANG" --batch_size "$BATCH_SIZE" --judge "$JUDGE_MODEL" --out "$SWJ"
    BEST=$(python -c "import json;print(json.load(open('$SWJ'))['best']['alpha'])")
    [ -f "$E/k-steer.json" ] || python k_steer.py --attrs "$ATTRS" --model "$MODEL" --alpha "$BEST" \
        --n_probe "$N_PROBE" --prompt_lang "$PROMPT_LANG" --batch_size "$BATCH_SIZE" --max_new_tokens "$MAX_NEW_TOKENS" \
        --judge "$JUDGE_MODEL" --out "$E/k-steer.json"
    echo "===== $COMBO / $L done: alpha=$BEST ====="
  done
done

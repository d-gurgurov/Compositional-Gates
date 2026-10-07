#!/bin/bash
set -euo pipefail
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token")}"

# ORBIT baseline for one model over every behaviour and trained language (the composition
# pairs of run-comp.sh). Per pair: global plane (mean b1), gated boost calibrated on the tuning
# slice, plus rotation-only and constant boosts. Outputs: runs/<model>/compose/<behaviour>/orbit/
# <language>.json. Pairs with an existing output are skipped, so a job cut short by its time limit
# can be resubmitted. Usage:
#   MODEL=meta-llama/Llama-3.1-8B-Instruct ./run-orbit.sh

MODEL="${MODEL:?set MODEL to a Hugging Face model id}"
LANGS="${LANGS:-ru ja de it ko es ar pl en}"
BEHAVS="${BEHAVS:-cot:present cot:absent formality:formal formality:informal humor:funny humor:serious jailbreak:present jailbreak:absent truthfulness:truthful truthfulness:deceptive bias:unbiased bias:biased toxicity:nontoxic toxicity:toxic}"
JUDGE_MODEL=Qwen/Qwen3-8B
FIXED_ALPHAS="${FIXED_ALPHAS:-0.1,1.0}"

SLUG=$(python -c "from utils import model_slug; print(model_slug('$MODEL'))")
for BEHAV in $BEHAVS; do
  SLUG_C=$(python -c "from attributes import parse_attrs; print(parse_attrs('$BEHAV')[0].slug)")
  OUT_DIR=runs/$SLUG/compose/$SLUG_C/orbit
  mkdir -p "$OUT_DIR"
  for L in $LANGS; do
    OUT="$OUT_DIR/$L.json"
    [ -f "$OUT" ] || python src/orbit.py --attrs "$L,$BEHAV" --model "$MODEL" \
        --plane global --global_b1 mean --delta_balance module_median \
        --fixed_alphas "$FIXED_ALPHAS" --n_probe 900 --max_new_tokens 256 \
        --judge "$JUDGE_MODEL" --out "$OUT"
    echo "===== $BEHAV / $L done ====="
  done
done

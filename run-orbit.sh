#!/bin/bash
# ORBIT baseline over LANGS x BEHAVS (entries may be comma-joined combos): compose/<combo>/orbit/<lang>.json.
set -euo pipefail
export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token")}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

MODEL="${MODEL:?set MODEL to a Hugging Face model id}"
LANGS="${LANGS:-ru ja de it ko es ar pl en}"
BEHAVS="${BEHAVS:-cot:present cot:absent formality:formal formality:informal humor:funny humor:serious jailbreak:present jailbreak:absent truthfulness:truthful truthfulness:deceptive bias:unbiased bias:biased toxicity:nontoxic toxicity:toxic}"
FIXED_ALPHAS="${FIXED_ALPHAS:-0.1,1.0}"

SLUG=$(python -c "from utils import model_slug; print(model_slug('$MODEL'))")
for BEHAV in $BEHAVS; do
  OUT_DIR=runs/$SLUG/compose/$(python -c "from attributes import attrs_slug, parse_attrs; print(attrs_slug(parse_attrs('$BEHAV')))")/orbit
  mkdir -p "$OUT_DIR"
  for L in $LANGS; do
    [ -f "$OUT_DIR/$L.json" ] || python src/orbit.py --attrs "$L,$BEHAV" --model "$MODEL" \
        --plane global --global_b1 mean --delta_balance module_median \
        --fixed_alphas "$FIXED_ALPHAS" --n_probe 900 --max_new_tokens 256 \
        --judge Qwen/Qwen3-8B --out "$OUT_DIR/$L.json"
    echo "===== $BEHAV / $L done ====="
  done
done

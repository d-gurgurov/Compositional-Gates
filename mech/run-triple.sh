#!/bin/bash
# Mechanistic figures and tables for (language, style, safety) triples.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token")}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

MODEL="${MODEL:-meta-llama/Llama-3.2-3B-Instruct}"
RUN="runs/$(python -c "from utils import model_slug; print(model_slug('$MODEL'))")"
MNT="${MNT:-32}"
LIM="${LIM:-48}"
JOINT_LANGS="${JOINT_LANGS:-de ru ja}"
STYLE_SAFETY="${STYLE_SAFETY:-cot:present,jailbreak:present humor:funny,truthfulness:truthful formality:formal,bias:unbiased}"
if [ -z "${TRIPLES:-}" ]; then
  TRIPLES=""
  for L in $JOINT_LANGS; do for C in $STYLE_SAFETY; do TRIPLES="$TRIPLES $L,$C"; done; done
  TRIPLES="${TRIPLES# }"
fi

python src/mech/compose.py --triples $TRIPLES --model "$MODEL" --run_dir "$RUN" --limit "$LIM" --max_new_tokens "$MNT"

if [ "${JOINT_AUGMENT:-1}" = 1 ]; then
  python src/mech/compose.py --triples_joint_augment --triples $TRIPLES --model "$MODEL" --run_dir "$RUN" \
      --limit "$LIM" --max_new_tokens "$MNT"
  for T in compose_triple compose_bounds_triple compose_logitlens_triple compose_emd_triple compose_summary_triple; do
    python src/mech/tables.py "$T" --run_dir "$RUN"
  done
fi

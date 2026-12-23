#!/bin/bash
# Mechanistic figures and tables for single attributes and (language, behaviour) pairs.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token")}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

MODEL="${MODEL:-meta-llama/Llama-3.2-3B-Instruct}"
RUN="runs/$(python -c "from utils import model_slug; print(model_slug('$MODEL'))")"
MNT="${MNT:-32}"
LIM="${LIM:-48}"
LANGS="${LANGS:-de es it ja ko ru ar pl en}"
BEHAVIOURS="${BEHAVIOURS:-cot:present cot:absent formality:informal humor:funny jailbreak:present jailbreak:absent truthfulness:truthful truthfulness:deceptive bias:unbiased bias:biased toxicity:nontoxic toxicity:toxic}"
JOINT_LANGS="${JOINT_LANGS:-de ru ja}"
ATTRS="${ATTRS:-$(echo "$LANGS $BEHAVIOURS" | tr ' ' ,)}"
if [ -z "${PAIRS:-}" ]; then
  PAIRS=""
  for L in $JOINT_LANGS; do for B in $BEHAVIOURS; do PAIRS="$PAIRS $L,$B"; done; done
fi

python src/mech/direction_similarity.py --run_dir "$RUN"
python src/mech/contextual.py --attrs "$ATTRS" --run_dir "$RUN"
python src/mech/bounds.py --attrs "$ATTRS" --model "$MODEL" --run_dir "$RUN" --limit "$LIM" --max_new_tokens "$MNT"
python src/mech/compose.py --pairs "$PAIRS" --model "$MODEL" --run_dir "$RUN" --limit "$LIM" --max_new_tokens "$MNT"
python src/mech/position.py --attrs "$ATTRS" --pairs "$PAIRS" --model "$MODEL" --run_dir "$RUN" --max_new_tokens 40
python src/mech/logitlens.py --attrs "$ATTRS" --model "$MODEL" --run_dir "$RUN"
python src/mech/manifold.py --pairs "$PAIRS" --model "$MODEL" --run_dir "$RUN" --limit "$LIM"

# Add the jointly trained gates to the pair JSONs and build the aggregate tables (JOINT_AUGMENT=0 to skip).
if [ "${JOINT_AUGMENT:-1}" = 1 ]; then
  python src/mech/compose.py --joint_augment --pairs "$PAIRS" --model "$MODEL" --run_dir "$RUN" \
      --limit "$LIM" --max_new_tokens "$MNT"
  for T in compose compose_bounds compose_logitlens compose_emd compose_summary; do
    python src/mech/tables.py "$T" --run_dir "$RUN"
  done
fi

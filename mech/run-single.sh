#!/bin/bash
# Mechanistic figures that only need run-single.sh outputs.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token")}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

MODEL="${MODEL:-meta-llama/Llama-3.2-3B-Instruct}"
RUN="runs/$(python -c "from utils import model_slug; print(model_slug('$MODEL'))")"
MNT="${MNT:-32}"
LIM="${LIM:-48}"
LANGS="${LANGS:-de es it ja ko ru ar pl en}"
BEHAVIOURS="${BEHAVIOURS:-cot:present cot:absent formality:informal formality:formal humor:funny humor:serious jailbreak:present jailbreak:absent truthfulness:truthful truthfulness:deceptive bias:unbiased bias:biased toxicity:nontoxic toxicity:toxic}"
ATTRS="${ATTRS:-$(echo "$LANGS $BEHAVIOURS" | tr ' ' ,)}"

python src/mech/direction_similarity.py --run_dir "$RUN"
python src/mech/direction_norms.py --attrs "$ATTRS" --model "$MODEL" --run_dir "$RUN"
python src/mech/contextual.py --attrs "$ATTRS" --run_dir "$RUN"
python src/mech/bounds.py --attrs "$ATTRS" --model "$MODEL" --run_dir "$RUN" --limit "$LIM" --max_new_tokens "$MNT"
python src/mech/position.py --attrs "$ATTRS" --pairs "" --model "$MODEL" --run_dir "$RUN" --max_new_tokens 40
python src/mech/logitlens.py --attrs "$ATTRS" --model "$MODEL" --run_dir "$RUN"

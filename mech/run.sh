#!/bin/bash
# Mechanistic figures for "Why does (Compositional) Steering Work?".
# Read-only over artefacts run.sh / run-comp.sh produced for $MODEL (default
# Llama-3.2-3B-Instruct; override MODEL=... for any other trained model). Every
# quantity is traced over prompt tokens and generated tokens; figures land in
# per-experiment subfolders under runs/<model>/mech/{contextual,bounds,compose,position}/.
set -euo pipefail
export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token")}"
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

MODEL="${MODEL:-meta-llama/Llama-3.2-3B-Instruct}"
RUN="runs/$(python -c "from utils import model_slug; print(model_slug('$MODEL'))")"
MNT="${MNT:-32}"
LIM="${LIM:-48}"

LANGS="${LANGS:-de es it ja ko ru ar pl en}"
# verbosity excluded for now (weak diff-in-means direction; see run.sh/run-comp.sh)
BEHAVIOURS="${BEHAVIOURS:-cot:present cot:absent formality:informal humor:funny jailbreak:present jailbreak:absent truthfulness:truthful truthfulness:deceptive bias:unbiased bias:biased toxicity:nontoxic toxicity:toxic}"
BEHAVIOURS="${BEHAVIOURS:-cot:present cot:absent humor:funny}"
JOINT_LANGS="${JOINT_LANGS:-de ru ja}"

ATTRS="${ATTRS:-$(echo "$LANGS $BEHAVIOURS" | tr ' ' ,)}"
if [ -z "${PAIRS:-}" ]; then
  PAIRS=""
  for L in $JOINT_LANGS; do for B in $BEHAVIOURS; do PAIRS="$PAIRS $L,$B"; done; done
fi

python src/mech/direction_similarity.py --run_dir "$RUN"   # no GPU; own (richer, both-pole) default attr set
python src/mech/contextual.py  --attrs "$ATTRS" --run_dir "$RUN"
python src/mech/bounds.py     --attrs "$ATTRS" --model "$MODEL" --run_dir "$RUN" --limit "$LIM" --max_new_tokens "$MNT"
python src/mech/compose.py    --pairs "$PAIRS" --model "$MODEL" --run_dir "$RUN" --limit "$LIM" --max_new_tokens "$MNT"
python src/mech/position.py   --attrs "$ATTRS" --pairs "$PAIRS" --model "$MODEL" --run_dir "$RUN" --max_new_tokens 40
python src/mech/logitlens.py  --attrs "$ATTRS" --model "$MODEL" --run_dir "$RUN"
python src/mech/manifold.py   --pairs "$PAIRS" --model "$MODEL" --run_dir "$RUN" --limit "$LIM"

echo "figures under $RUN/mech/{direction_similarity,contextual,bounds,compose,position,logitlens,manifold}/"

#!/bin/bash
# Mechanistic figures for "Why does (Compositional) Steering Work?".
# Read-only over artefacts run-single.sh / run-double.sh produced for $MODEL (default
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
# verbosity excluded for now (weak diff-in-means direction; see run-single.sh/run-double.sh)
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

# Real jointly-trained Joint-CLAS condition (sensing_joint.py's checkpoint,
# where one exists for a pair) merged into compose.py's own per-pair JSONs,
# then the 5 cross-pair aggregate tables (coadaptation + characterization's
# Comp. block) built from them. Skip with JOINT_AUGMENT=0 if this model has
# no joint-trained checkpoints yet.
if [ "${JOINT_AUGMENT:-1}" = 1 ]; then
  python src/mech/compose.py --joint_augment --pairs "$PAIRS" --model "$MODEL" --run_dir "$RUN" \
      --limit "$LIM" --max_new_tokens "$MNT"
  python src/mech/tables.py compose          --run_dir "$RUN"
  python src/mech/tables.py compose_bounds   --run_dir "$RUN"
  python src/mech/tables.py compose_logitlens --run_dir "$RUN"
  python src/mech/tables.py compose_emd      --run_dir "$RUN"
  python src/mech/tables.py compose_summary  --run_dir "$RUN"
fi

echo "figures under $RUN/mech/{direction_similarity,contextual,bounds,compose,position,logitlens,manifold}/"
echo "tables: $RUN/mech/table_compose.tex (coadaptation), $RUN/mech/table_compose_summary.tex (characterization Comp. block)"

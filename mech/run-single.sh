#!/bin/bash
# Mechanistic figures that only need the single-attribute stage (run-single.sh),
# not run-double.sh's compositional artefacts. A restricted subset of
# mech/run-single.sh's pipeline: direction_similarity/contextual/bounds/logitlens
# never touch compose/, and position.py handles --attrs and --pairs
# independently (skips --pairs cleanly via its own try/except when the
# compositional data isn't there yet -- passed empty here on purpose).
set -euo pipefail
export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token")}"
cd "$(dirname "$0")/.."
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
python src/mech/contextual.py  --attrs "$ATTRS" --run_dir "$RUN"
python src/mech/bounds.py     --attrs "$ATTRS" --model "$MODEL" --run_dir "$RUN" --limit "$LIM" --max_new_tokens "$MNT"
python src/mech/position.py   --attrs "$ATTRS" --pairs "" --model "$MODEL" --run_dir "$RUN" --max_new_tokens 40
python src/mech/logitlens.py  --attrs "$ATTRS" --model "$MODEL" --run_dir "$RUN"

echo "single-attribute figures under $RUN/mech/{direction_similarity,contextual,bounds,position,logitlens}/"
echo "note: compose.py and manifold.py skipped -- they need run-double.sh's compositional artefacts"

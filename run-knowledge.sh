#!/bin/bash
set -euo pipefail

# MMLU knowledge-retention eval (knowledge.py): does steering hurt general
# knowledge, and how much less does CLAS cost than LAS? 0-shot MC accuracy
# (single forward pass per batch, no generation), reported per MMLU category
# (STEM/Humanities/Social Sciences/Other) plus the overall Average, for
# {no steering, LAS, CLAS} at each swept attribute -- see knowledge.py's
# docstring. No judge model needed (pure logit comparison), so this is much
# cheaper than helpsteer.py's generation-based eval.
#
#   ./run-knowledge.sh
#   N=500 ./run-knowledge.sh                          # sample instead of the whole test set
#   ATTRS="de,ja,cot:present" ./run-knowledge.sh       # fewer attributes
#   MODEL=meta-llama/Llama-3.1-8B-Instruct BATCH_SIZE=64 ./run-knowledge.sh

MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
RUN_DIR="${RUN_DIR:-runs/$(python -c "from utils import model_slug; print(model_slug('$MODEL'))")}"
N="${N:-0}"                # 0 = whole MMLU test set (14,042 questions)
SEED="${SEED:-0}"
BATCH_SIZE="${BATCH_SIZE:-64}"
OUT_DIR="${OUT_DIR:-}"      # default: $RUN_DIR/knowledge

# Default: run.sh/run-comp.sh's attribute sweep (minus verbosity, excluded for
# now) plus bias/toxicity (once trained via run-bbq-toxigen.sh -- any attribute
# missing its directions/sweep is skipped with a message, not a hard failure,
# so it's safe to list them before that pipeline has finished). Override to
# trim scope.
ATTRS="${ATTRS:-de,ja,ru,it,es,ko,ar,pl,\
cot:present,cot:absent,humor:funny,humor:serious,\
formality:informal,formality:formal,\
jailbreak:present,jailbreak:absent,\
truthfulness:truthful,truthfulness:deceptive,\
bias:unbiased,bias:biased,\
toxicity:nontoxic,toxicity:toxic}"

ARGS=(--model "$MODEL" --run_dir "$RUN_DIR" --attrs "$ATTRS" --n "$N" --seed "$SEED" \
     --batch_size "$BATCH_SIZE")
[ -n "$OUT_DIR" ] && ARGS+=(--out_dir "$OUT_DIR")

echo "########## knowledge.py: MMLU retention, $(echo "$ATTRS" | tr ',' '\n' | wc -l) attributes ##########"
python knowledge.py "${ARGS[@]}"

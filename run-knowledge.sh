#!/bin/bash
set -euo pipefail
export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token")}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

# Knowledge/reasoning-retention eval (knowledge.py): does steering hurt MMLU/
# ARC-Easy/ARC-Challenge/Winogrande accuracy, and how much less does CLAS cost
# than CAA -- alone (single attribute, --attrs), composed as a double
# (language+behaviour pair, --pairs with 2-attribute entries), or composed as
# a triple (language+style+safety, --pairs with 3-attribute entries)? --pairs
# is N-ary -- knowledge.py itself doesn't care how many attributes each entry
# stacks, just the entry's own length. 0-shot MC accuracy (single forward pass
# per batch, no generation), reported per MMLU category (STEM/Humanities/
# Social Sciences/Other) plus the overall Average for MMLU, and one overall
# Average for the other three, at {no steering, CAA-single, CLAS-single,
# CAA-composed, CLAS-composed, Joint-CLAS-composed} -- see knowledge.py's own
# docstring. No judge model needed (pure logit comparison), so this is much
# cheaper than helpsteer.py's generation-based eval.
#
#   ./run-knowledge.sh                                        # llama-3.1-8b-instruct, every benchmark
#   MODEL=meta-llama/Llama-3.2-3B-Instruct ./run-knowledge.sh  # any trained model
#   BENCHMARKS=mmlu ./run-knowledge.sh                         # just MMLU
#   N=500 ./run-knowledge.sh                                   # sample instead of the whole split
#   ATTRS="de,ja,cot:present" PAIRS="de,cot:present" ./run-knowledge.sh                        # fewer attrs/doubles
#   PAIRS="de,cot:present,jailbreak:present ja,humor:funny,truthfulness:truthful" ./run-knowledge.sh  # triples instead

MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
RUN_DIR="${RUN_DIR:-runs/$(python -c "from utils import model_slug; print(model_slug('$MODEL'))")}"
BENCHMARKS="${BENCHMARKS:-mmlu,arc_easy,arc_challenge,winogrande}"
SPLIT="${SPLIT:-validation}"   # MMLU only; the other 3 benchmarks are always their own validation split
N="${N:-0}"                    # 0 = each benchmark's whole split
SEED="${SEED:-0}"
BATCH_SIZE="${BATCH_SIZE:-128}"
OUT_DIR="${OUT_DIR:-}"         # default: $RUN_DIR/knowledge

# Default: run-single.sh's single-attribute sweep (minus verbosity, excluded for now)
# plus bias/toxicity (once trained via run-bbq-toxigen.sh -- any attribute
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

# Default: 4 (language, behaviour) pairs -- one language-heavy, one
# behaviour-heavy, one safety, one jailbreak -- matching mech/'s own
# representative slice (see mech/compose.py); PAIRS is a shell array (nargs=+
# on the Python side), not a single comma-joined string like ATTRS.
IFS=' ' read -r -a PAIRS <<< "${PAIRS:-de,cot:present ja,humor:funny de,bias:biased de,jailbreak:present}"

ARGS=(--model "$MODEL" --run_dir "$RUN_DIR" --benchmarks "$BENCHMARKS" --split "$SPLIT" \
     --attrs "$ATTRS" --pairs "${PAIRS[@]}" --n "$N" --seed "$SEED" --batch_size "$BATCH_SIZE")
[ -n "$OUT_DIR" ] && ARGS+=(--out_dir "$OUT_DIR")

echo "########## knowledge.py: $BENCHMARKS retention, $(echo "$ATTRS" | tr ',' '\n' | wc -l) attributes, ${#PAIRS[@]} pairs ##########"
python src/knowledge.py "${ARGS[@]}"

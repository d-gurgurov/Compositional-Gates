#!/bin/bash
set -euo pipefail

# HelpSteer2 generation-quality eval: does steering hurt general usefulness,
# and how does that cost compare to prompting? Two independent modes, mirroring
# run.sh's LANGS/BEHAVIORS split:
#
#   1. single-attribute (helpsteer.py, no --lang): each of DEFAULT_ATTRS alone
#      vs. {no steering, prompted, LAS, CLAS}. One call covers all of them.
#   2. compose (--lang): language x behavior -- for each language, compose it
#      with every behavior in BEHAVIORS and report the HelpSteer judge score
#      alongside LFS (does adding a behavior push on top of language-steering
#      cost quality or the language itself?). One call per language already
#      covers every behavior internally, so this is len(LANGS) calls, not
#      len(LANGS) * len(BEHAVIORS).
#
# Cost warning: mode 2 is several times more generation than mode 1 alone
# (len(LANGS) extra full sweeps over the behavior list, each on the full
# HelpSteer2 prompt set). Trim LANGS/BEHAVIORS below for a cheaper run, or set
# SKIP_COMPOSE=1 to only run the single-attribute sweep.
#
#   ./run-helpsteer.sh
#   SKIP_COMPOSE=1 ./run-helpsteer.sh                      # single-attribute only
#   LANGS="de ja" ./run-helpsteer.sh                       # fewer languages
#   MODEL=meta-llama/Llama-3.1-8B-Instruct N=100 ./run-helpsteer.sh   # smaller sample

MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
RUN_DIR="${RUN_DIR:-runs/$(python -c "from utils import model_slug; print(model_slug('$MODEL'))")}"
JUDGE="${JUDGE:-Qwen/Qwen3-8B}"
N="${N:-0}"                       # 0 = whole HelpSteer2 validation set (519 unique prompts)
BATCH_SIZE="${BATCH_SIZE:-48}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
SKIP_SINGLE="${SKIP_SINGLE:-0}"
SKIP_COMPOSE="${SKIP_COMPOSE:-0}"

LANGS="${LANGS:-de ja ru it es ko ar pl}"
# verbosity excluded for now (weak diff-in-means direction; see run.sh/run-comp.sh)
IFS=' ' read -r -a BEHAVIORS <<< "${BEHAVIORS:-cot:present cot:absent humor:funny humor:serious formality:informal formality:formal jailbreak:present jailbreak:absent truthfulness:truthful truthfulness:deceptive}"
BEHAVIOR_CSV=$(IFS=,; echo "${BEHAVIORS[*]}")
# single-attribute mode's attrs, explicit rather than helpsteer.py's own
# DEFAULT_ATTRS (which still includes verbosity) -- langs + BEHAVIORS above
SINGLE_ATTRS="${SINGLE_ATTRS:-$(echo "$LANGS" | tr ' ' ,),$BEHAVIOR_CSV}"

COMMON=(--model "$MODEL" --run_dir "$RUN_DIR" --judge "$JUDGE" --n "$N" \
       --batch_size "$BATCH_SIZE" --max_new_tokens "$MAX_NEW_TOKENS")

if [ "$SKIP_SINGLE" != 1 ]; then
  echo "########## helpsteer.py: single-attribute mode ($(echo "$SINGLE_ATTRS" | tr ',' '\n' | wc -l) attrs) ##########"
  python helpsteer.py "${COMMON[@]}" --attrs "$SINGLE_ATTRS"
fi

if [ "$SKIP_COMPOSE" != 1 ]; then
  for L in $LANGS; do
    echo "########## helpsteer.py: compose mode, lang=$L x ${#BEHAVIORS[@]} behaviors ##########"
    python helpsteer.py "${COMMON[@]}" --lang "$L" --attrs "$BEHAVIOR_CSV"
  done
fi

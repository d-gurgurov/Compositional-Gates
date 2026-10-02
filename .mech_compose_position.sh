#!/bin/bash
# Full compositional mech sweep for one model: mech/compose.py then
# mech/position.py, both over all 9 languages x 14 behaviours = 126 pairs
# (single-attribute mech is already done separately for all 9 models --
# --attrs "" here skips position.py's single-attribute loop, only its
# --pairs path runs). MODEL / RUN must be exported by the caller.
set -euo pipefail
export HF_TOKEN=$(cat /hf_cache/token)
cd /fscratch/dgurgurov/comp-gates

LANGS="de es it ja ko ru ar pl en"
BEHAVIOURS="cot:present cot:absent formality:informal formality:formal humor:funny humor:serious jailbreak:present jailbreak:absent truthfulness:truthful truthfulness:deceptive bias:unbiased bias:biased toxicity:nontoxic toxicity:toxic"
PAIRS=""
for L in $LANGS; do for B in $BEHAVIOURS; do PAIRS="$PAIRS $L,$B"; done; done

echo "===== mech/compose.py: $MODEL (126 pairs) ====="
# compose.py's --pairs is nargs="+" (separate shell words), unlike
# position.py's --pairs (one string it splits itself) -- must be
# word-split here (unquoted $PAIRS), not passed as one quoted string.
python mech/compose.py --pairs $PAIRS --model "$MODEL" --run_dir "$RUN" --limit 48 --max_new_tokens 32

echo "===== mech/position.py --pairs: $MODEL (126 pairs) ====="
python mech/position.py --attrs "" --pairs "$PAIRS" --model "$MODEL" --run_dir "$RUN" --max_new_tokens 40

echo "done: $RUN/mech/{compose,position}/"

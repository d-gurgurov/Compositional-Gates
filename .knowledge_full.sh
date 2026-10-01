#!/bin/bash
# Knowledge-retention (knowledge.py) run with every single attribute (already
# run-knowledge.sh's default ATTRS -- 8 languages + 14 behaviours = 22) AND
# every (language, behaviour) combination (all 9x14=126 pairs, not just the 4
# representative ones run-knowledge.sh defaults to). MODEL_ID must be exported
# by the caller.
set -euo pipefail
export HF_TOKEN=$(cat /hf_cache/token)
cd /fscratch/dgurgurov/comp-gates

LANGS="de es it ru ja ko ar pl en"
BEHS="cot:present cot:absent humor:funny humor:serious formality:informal formality:formal \
jailbreak:present jailbreak:absent truthfulness:truthful truthfulness:deceptive \
bias:unbiased bias:biased toxicity:nontoxic toxicity:toxic"

PAIRS=""
for b in $BEHS; do
  for l in $LANGS; do
    PAIRS="$PAIRS $l,$b"
  done
done
PAIRS="${PAIRS# }"
echo "126 pairs: $PAIRS"

MODEL="$MODEL_ID" PAIRS="$PAIRS" BATCH_SIZE=128 bash run-knowledge.sh

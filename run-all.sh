#!/bin/bash
# Full pipeline for one model: single, double (+ triple), ORBIT/K-Steer baselines, mechanistic analysis.
set -euo pipefail
export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token")}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
SKIP_RUN="${SKIP_RUN:-0}"
SKIP_COMP="${SKIP_COMP:-0}"
SKIP_TRIPLE="${SKIP_TRIPLE:-1}"
SKIP_BASELINES="${SKIP_BASELINES:-0}"
SKIP_MECH="${SKIP_MECH:-0}"
TRIPLE_COMBOS="cot:present,jailbreak:present cot:present,truthfulness:truthful cot:present,bias:unbiased cot:present,toxicity:nontoxic humor:funny,jailbreak:present humor:funny,truthfulness:truthful humor:funny,bias:unbiased humor:funny,toxicity:nontoxic formality:formal,jailbreak:present formality:formal,truthfulness:truthful formality:formal,bias:unbiased formality:formal,toxicity:nontoxic"

[ "$SKIP_RUN" = 1 ] || MODELS="$MODEL" ./run-single.sh
[ "$SKIP_COMP" = 1 ] || MODELS="$MODEL" ./run-double.sh
[ "$SKIP_TRIPLE" = 1 ] || MODELS="$MODEL" ./run-triple.sh
if [ "$SKIP_BASELINES" != 1 ]; then
  MODEL="$MODEL" ./run-orbit.sh
  MODEL="$MODEL" ./run-ksteer.sh
  if [ "$SKIP_TRIPLE" != 1 ]; then
    MODEL="$MODEL" BEHAVS="$TRIPLE_COMBOS" ./run-orbit.sh
    MODEL="$MODEL" COMBOS="$TRIPLE_COMBOS" ./run-ksteer.sh
  fi
fi
if [ "$SKIP_MECH" != 1 ]; then
  MODEL="$MODEL" ./mech/run-double.sh
  [ "$SKIP_TRIPLE" = 1 ] || MODEL="$MODEL" ./mech/run-triple.sh
fi

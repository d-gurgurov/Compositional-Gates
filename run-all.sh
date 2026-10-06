#!/bin/bash
set -euo pipefail
export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token")}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
SKIP_RUN="${SKIP_RUN:-0}"
SKIP_COMP="${SKIP_COMP:-0}"
SKIP_MECH="${SKIP_MECH:-0}"

echo "########## run-all.sh: $MODEL ##########"

if [ "$SKIP_RUN" != 1 ]; then
  echo "===== run.sh (single-attribute: languages + behaviours incl. bias/toxicity) ====="
  MODELS="$MODEL" ./run.sh
fi

if [ "$SKIP_COMP" != 1 ]; then
  echo "===== run-comp.sh (composition: language x behaviour, incl. bias/toxicity) ====="
  MODELS="$MODEL" ./run-comp.sh
fi

if [ "$SKIP_MECH" != 1 ]; then
  echo "===== mech/run.sh (mechanistic figures, read-only) ====="
  MODEL="$MODEL" ./mech/run.sh
fi

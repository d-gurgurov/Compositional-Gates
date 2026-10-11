#!/bin/bash
set -euo pipefail
export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token")}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
SKIP_RUN="${SKIP_RUN:-0}"
SKIP_COMP="${SKIP_COMP:-0}"
SKIP_TRIPLE="${SKIP_TRIPLE:-1}"   # off by default -- the full triples campaign is large; see run-triple.sh
SKIP_BASELINES="${SKIP_BASELINES:-0}"  # ORBIT + K-Steer (the two composition baselines COMPOSE_METHODS reports --
                                       # not MAT-Steer, dropped from the final tables)
SKIP_MECH="${SKIP_MECH:-0}"

# Same 12 style+safety combos run-triple.sh defaults COMBOS to, for ORBIT's
# BEHAVS / K-Steer's COMBOS when SKIP_TRIPLE=0.
TRIPLE_COMBOS="cot:present,jailbreak:present cot:present,truthfulness:truthful cot:present,bias:unbiased cot:present,toxicity:nontoxic humor:funny,jailbreak:present humor:funny,truthfulness:truthful humor:funny,bias:unbiased humor:funny,toxicity:nontoxic formality:formal,jailbreak:present formality:formal,truthfulness:truthful formality:formal,bias:unbiased formality:formal,toxicity:nontoxic"

echo "########## run-all.sh: $MODEL ##########"

if [ "$SKIP_RUN" != 1 ]; then
  echo "===== run-single.sh (single-attribute: languages + behaviours incl. bias/toxicity) ====="
  MODELS="$MODEL" ./run-single.sh
fi

if [ "$SKIP_COMP" != 1 ]; then
  echo "===== run-double.sh (composition: language x behaviour, incl. bias/toxicity) ====="
  MODELS="$MODEL" ./run-double.sh
fi

if [ "$SKIP_TRIPLE" != 1 ]; then
  echo "===== run-triple.sh (composition: language x style x safety) ====="
  MODELS="$MODEL" ./run-triple.sh
fi

if [ "$SKIP_BASELINES" != 1 ]; then
  echo "===== run-orbit.sh (ORBIT baseline, double) ====="
  MODEL="$MODEL" ./run-orbit.sh
  echo "===== run-ksteer.sh (K-Steer baseline, double) ====="
  MODEL="$MODEL" ./run-ksteer.sh
  if [ "$SKIP_TRIPLE" != 1 ]; then
    echo "===== run-orbit.sh (ORBIT baseline, triple) ====="
    MODEL="$MODEL" BEHAVS="$TRIPLE_COMBOS" ./run-orbit.sh
    echo "===== run-ksteer.sh (K-Steer baseline, triple) ====="
    MODEL="$MODEL" COMBOS="$TRIPLE_COMBOS" ./run-ksteer.sh
  fi
fi

if [ "$SKIP_MECH" != 1 ]; then
  echo "===== mech/run-double.sh (mechanistic figures incl. pair composition, read-only) ====="
  MODEL="$MODEL" ./mech/run-double.sh
  if [ "$SKIP_TRIPLE" != 1 ]; then
    echo "===== mech/run-triple.sh (mechanistic figures for triple composition, read-only) ====="
    MODEL="$MODEL" ./mech/run-triple.sh
  fi
fi

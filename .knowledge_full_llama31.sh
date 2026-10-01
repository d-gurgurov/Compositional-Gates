#!/bin/bash
set -euo pipefail
export HF_TOKEN=$(cat /hf_cache/token)
cd /fscratch/dgurgurov/comp-gates
LANGS="de es it ru ja ko ar pl en"
BEHS="cot:present cot:absent humor:funny humor:serious formality:informal formality:formal \
jailbreak:present jailbreak:absent truthfulness:truthful truthfulness:deceptive \
bias:unbiased bias:biased toxicity:nontoxic toxicity:toxic"
PAIRS=""
for b in $BEHS; do for l in $LANGS; do PAIRS="$PAIRS $l,$b"; done; done
PAIRS="${PAIRS# }"
MODEL="meta-llama/Llama-3.1-8B-Instruct" PAIRS="$PAIRS" BATCH_SIZE=64 bash run-knowledge.sh

#!/bin/bash
# Knowledge retention (MMLU, ARC-Easy/Challenge, Winogrande) under single, composed and joint steering.
# PAIRS entries may have two (double) or three (triple) attributes.
set -euo pipefail
export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token")}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
RUN_DIR="${RUN_DIR:-runs/$(python -c "from utils import model_slug; print(model_slug('$MODEL'))")}"
BENCHMARKS="${BENCHMARKS:-mmlu,arc_easy,arc_challenge,winogrande}"
SPLIT="${SPLIT:-validation}"
N="${N:-0}"  # 0 = whole split
SEED="${SEED:-0}"
BATCH_SIZE="${BATCH_SIZE:-128}"
OUT_DIR="${OUT_DIR:-}"
ATTRS="${ATTRS:-de,ja,ru,it,es,ko,ar,pl,cot:present,cot:absent,humor:funny,humor:serious,formality:informal,formality:formal,jailbreak:present,jailbreak:absent,truthfulness:truthful,truthfulness:deceptive,bias:unbiased,bias:biased,toxicity:nontoxic,toxicity:toxic}"
IFS=' ' read -r -a PAIRS <<< "${PAIRS:-de,cot:present ja,humor:funny de,bias:biased de,jailbreak:present}"

ARGS=(--model "$MODEL" --run_dir "$RUN_DIR" --benchmarks "$BENCHMARKS" --split "$SPLIT"
      --attrs "$ATTRS" --pairs "${PAIRS[@]}" --n "$N" --seed "$SEED" --batch_size "$BATCH_SIZE")
[ -n "$OUT_DIR" ] && ARGS+=(--out_dir "$OUT_DIR")
python src/knowledge.py "${ARGS[@]}"

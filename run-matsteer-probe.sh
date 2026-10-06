#!/bin/bash
set -euo pipefail
export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token")}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

# MAT-Steer LR calibration probe on Llama-3.1-8B: PAIR in {cot, humor, jailbreak}.
MODEL=meta-llama/Llama-3.1-8B-Instruct
OUT=runs/llama-3.1-8b-instruct/compose/mat-steer-normtheta
case "$PAIR" in
  cot)       ATTRS="de,cot:present" ;;
  humor)     ATTRS="de,humor:funny" ;;
  jailbreak) ATTRS="de,jailbreak:present" ;;
esac
for LR in 1e-4 1e-3 1e-2; do
  OUTJ="$OUT/$(echo "$ATTRS" | tr ",:" "__")_lr${LR}.json"
  [ -f "$OUTJ" ] || python src/mat_steer.py --attrs "$ATTRS" --model "$MODEL" --n_probe 900 --epochs 100 --lr "$LR" \
      --limit 24 --batch_size 24 --judge Qwen/Qwen3-8B --out "$OUTJ"
done

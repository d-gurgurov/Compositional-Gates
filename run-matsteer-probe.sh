#!/bin/bash
set -euo pipefail

# MAT-Steer LR calibration probe on Llama-3.1-8B: PAIR in {cot, humor, jailbreak}.
MODEL=meta-llama/Llama-3.1-8B-Instruct
OUT=runs/llama-3.1-8b-instruct/compose/mat-steer-test
case "$PAIR" in
  cot)       ATTRS="de,cot:present" ;;
  humor)     ATTRS="de,humor:funny" ;;
  jailbreak) ATTRS="de,jailbreak:present" ;;
esac
for LR in 1e-3 1e-2 1e-1; do
  OUTJ="$OUT/$(echo "$ATTRS" | tr ",:" "__")_lr${LR}.json"
  [ -f "$OUTJ" ] || python mat_steer.py --attrs "$ATTRS" --model "$MODEL" --n_probe 900 --steps 200 --lr "$LR" \
      --limit 24 --batch_size 24 --judge Qwen/Qwen3-8B --out "$OUTJ"
done

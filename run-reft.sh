#!/bin/bash
# ReFT baselines (src/reft.py) on the same data, layers and lr-sweep protocol as
# Joint-CLAS; the best lr by HM -> runs/<model>/compose/<tag>/eval/<lang>/reft_<kind>.json
#   MODEL=meta-llama/Llama-3.2-3B-Instruct KIND=loreft ./run-reft.sh de,cot:present
set -euo pipefail
export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token" 2>/dev/null || true)}"
unset TRANSFORMERS_CACHE PYTORCH_TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE HF_DATASETS_CACHE
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
KIND="${KIND:-loreft}"
STEPS="${STEPS:-32}"
LIMIT="${LIMIT:-0}"
NAME="${NAME:-reft_$KIND}"
GOLD=runs/gold/qwen3-30b-a3b-instruct-2507
if [ "$KIND" = direft_init ]; then LRS="${LRS:-3e-4 1e-3 3e-3}"; LR_B=1e-1
else LRS="${LRS:-1e-3 3e-3 1e-2}"; LR_B=0; fi

SLUG=$(python -c "from utils import model_slug; print(model_slug('$MODEL'))")
R=runs/$SLUG

for COMBO in "$@"; do
  L=${COMBO%%,*}; BEH=${COMBO#*,}
  TAG=$(python -c "from attributes import attrs_slug, parse_attrs; print(attrs_slug(parse_attrs('$BEH')))")
  E=$R/compose/$TAG/eval/$L; S=$R/compose/$TAG/reft/$L; mkdir -p "$E" "$S"
  DATA=()
  python -c "from attributes import parse_attrs; import sys
sys.exit(0 if all(x.steerable_target for x in parse_attrs('$COMBO')) else 1)" \
    || DATA=(--data "$GOLD/joint_${TAG}_$L.jsonl")
  OUTS=()
  for LR in $LRS; do
    P=$S/${NAME}_lr$LR.pt; O=$E/${NAME}_lr$LR.json
    [ -f "$P" ] || python src/reft.py --attrs "$COMBO" --kind "$KIND" --model "$MODEL" \
        --dir_dir "$R/directions" --sens_dir "$R/sensing" "${DATA[@]}" \
        --steps "$STEPS" --lr "$LR" --lr_b "$LR_B" --out "$P"
    [ -f "$O" ] || python src/compose_eval.py --attrs "$COMBO" --method reft --reft "$P" \
        --model "$MODEL" --batch_size 90 --prompt_lang mixed --max_new_tokens 256 \
        --judge Qwen/Qwen3-8B --limit "$LIMIT" --out "$O"
    OUTS+=("$O")
  done
  python - "$E/$NAME.json" "${OUTS[@]}" <<'PY'
import json, shutil, sys
dst, runs = sys.argv[1], sys.argv[2:]
best = max(runs, key=lambda p: json.load(open(p))["metrics"].get("HM") or 0.0)
shutil.copy(best, dst)
print(f"{dst}: {best.rsplit('/', 1)[-1]} HM={json.load(open(best))['metrics']['HM']:.3f}")
PY
done

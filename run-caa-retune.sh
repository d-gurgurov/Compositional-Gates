#!/bin/bash
# Composed CAA with constant strengths re-tuned per combination, best kept by HM
# on the same eval set Joint-CLAS's lr_w is selected on.
#   SHARED=1 (default): one alpha for every attribute, h + a*sum_i d_i, over the
#            family grid -> las_shared.json (any number of attributes)
#   SHARED=0: independent 2-D grid over (alpha_A, alpha_B) -> las_retuned.json (pairs only)
# Each argument is one combination: lang,attr[,attr...]
# Grid points land in runs/<model>/compose/<tag>/eval/<lang>/las_grid/ and are reused.
#   MODEL=meta-llama/Llama-3.1-8B-Instruct ./run-caa-retune.sh de,cot:present ja,humor:funny
set -euo pipefail
export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token")}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
PAIRS="${*:-${PAIRS:-de,cot:present ja,humor:funny de,bias:biased de,jailbreak:present}}"
SHARED="${SHARED:-1}"
COMMON="--batch_size 90 --prompt_lang mixed --max_new_tokens 256 --judge Qwen/Qwen3-8B"
if [ "$SHARED" = 1 ]; then
  GRID="${GRID:-0.25 0.5 0.75 1.0}"; OUTNAME=las_shared.json
else
  GRID="${GRID:-0.125 0.25 0.5 0.75 1.0}"; OUTNAME=las_retuned.json
fi

SLUG=$(python -c "from utils import model_slug; print(model_slug('$MODEL'))")
R=runs/$SLUG

for PAIR in $PAIRS; do
  L=${PAIR%%,*}; BEH=${PAIR#*,}
  TAG=$(python -c "from attributes import attrs_slug, parse_attrs; print(attrs_slug(parse_attrs('$BEH')))")
  E=$R/compose/$TAG/eval/$L; G=$E/las_grid; mkdir -p "$G"
  OUTS=()
  for AL in $GRID; do
    for AB in $GRID; do
      if [ "$SHARED" = 1 ]; then
        [ "$AL" != "$AB" ] && continue
        ALPHA=$AL
      else
        ALPHA=$AL,$AB
      fi
      OUT=$G/a${AL}_${AB}.json
      [ -f "$OUT" ] || python src/compose_eval.py --attrs "$PAIR" --method las --alpha "$ALPHA" \
          --model "$MODEL" --dir_dir "$R/directions" --sens_dir "$R/sensing" $COMMON --out "$OUT"
      OUTS+=("$OUT")
    done
  done
  python - "$E/$OUTNAME" "${OUTS[@]}" <<'PY'
import json, shutil, sys
dst, runs = sys.argv[1], sys.argv[2:]
best = max(runs, key=lambda p: json.load(open(p))["metrics"].get("HM") or 0.0)
shutil.copy(best, dst)
print(f"{dst}: {best.rsplit('/', 1)[-1]} HM={json.load(open(best))['metrics']['HM']:.3f}")
PY
done

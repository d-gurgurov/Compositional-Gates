#!/bin/bash
# Single-attribute steering: prompting vs. constant-alpha LAS (CAA) vs. CLAS, per language and behaviour.
set -euo pipefail
source "$(dirname "$0")/common.sh"

LANGS="${LANGS:-ja es ko de ru it ar pl en}"
IFS=' ' read -r -a BEHAVIORS <<< "${BEHAVIORS:-$BEHAVIORS_DEFAULT}"
LANGS_ONLY="${LANGS_ONLY:-0}"          # only the language section
BEHAVIORS_ONLY="${BEHAVIORS_ONLY:-0}"  # only the behaviour section
RUN_LANGS="${RUN_LANGS:-}"             # restrict the language loop (directions still use all LANGS)
SWEEP_ONLY="${SWEEP_ONLY:-0}"          # only run the LAS alpha sweep for SWEEP_LANGS
SWEEP_LANGS="${SWEEP_LANGS:-es ar}"
CLAS_ONLY="${CLAS_ONLY:-0}"            # language loop: only (re)train and evaluate CLAS
if [ "$SWEEP_ONLY" = 1 ]; then LANGS_ONLY=1; RUN_LANGS="${RUN_LANGS:-$SWEEP_LANGS}"; fi

if [ "$LANGS_ONLY" != 1 ]; then distill_gold "${BEHAVIORS[@]}"; fi

for M in "${MODELS[@]}"; do
  setup_model "$M"
  S=$R/single

  if [ "$BEHAVIORS_ONLY" != 1 ]; then
    lang_dirs $LANGS
    for L in $LANGS; do
      if [ -n "$RUN_LANGS" ] && [[ " $RUN_LANGS " != *" $L "* ]]; then continue; fi
      echo "===== $L ====="
      E=$S/eval/$L; A=$S/alphas/$L; D=$DIRS/directions_$L.pt
      mkdir -p "$E" "$A"
      if [ "$CLAS_ONLY" != 1 ]; then
        BEST=$(sweep_alpha "$L")
        if [ "$SWEEP_ONLY" = 1 ]; then continue; fi
        [ -f "$E/las.json" ] || python src/evaluate.py --lang "$L" --method las --alpha "$BEST" --model "$MODEL" \
            --directions "$D" "${GEN_ARGS[@]}" "${EVAL_LIMIT_ARGS[@]}" $JUDGE --record_alphas "$A/las.pt" --out "$E/las.json"
        [ -f "$E/prompt.json" ] || python src/evaluate.py --lang "$L" --method prompt --model "$MODEL" \
            --directions "$D" "${GEN_ARGS[@]}" "${EVAL_LIMIT_ARGS[@]}" $JUDGE --out "$E/prompt.json"
      fi
      lang_gate "$L" 1
      python src/analyze.py las="$A/las.pt" clas="$A/clas.pt" \
          --csv "$S/figures/alpha_stats_$L.csv" --fig "$S/figures/alpha_by_layer_$L.pdf"
    done
    [ "$SWEEP_ONLY" = 1 ] || python src/table.py --langs "$(echo ${RUN_LANGS:-$LANGS} | tr ' ' ,)" \
        --eval_dir "$S/eval" --out_dir "$S/tables" --model_name "$MODEL"
  fi

  if [ "$LANGS_ONLY" = 1 ]; then continue; fi

  python src/directions.py --attrs "$(IFS=,; echo "${BEHAVIORS[*]}")" --model "$MODEL" \
      --n_probe "$NPROBE" --batch_size "$BATCH_SIZE" --out_dir "$DIRS"
  for B in "${BEHAVIORS[@]}"; do
    echo "===== $B ====="
    SB=$(attr_slug "$B")
    E=$S/eval_behaviors/$SB; A=$S/alphas/$SB
    mkdir -p "$E" "$A"
    BEST=$(sweep_alpha "$B")
    [ -f "$E/las.json" ] || python src/compose_eval.py --attrs "$B" --method las --alpha "$BEST" --model "$MODEL" \
        --dir_dir "$DIRS" "${GEN_ARGS[@]}" "${EVAL_LIMIT_ARGS[@]}" $JUDGE --record_alphas "$A/las" --out "$E/las.json"
    [ -f "$E/prompt.json" ] || python src/compose_eval.py --attrs "$B" --method prompt --model "$MODEL" \
        --dir_dir "$DIRS" "${GEN_ARGS[@]}" "${EVAL_LIMIT_ARGS[@]}" $JUDGE --out "$E/prompt.json"
    behaviour_gate "$B" 1
    [ "$GATE_OK" = 1 ] || continue
    python src/analyze.py las="$A/las/$SB.pt" clas="$A/clas/$SB.pt" \
        --csv "$S/figures/alpha_stats_$SB.csv" --fig "$S/figures/alpha_by_layer_$SB.pdf"
  done
  python src/compose_table.py --dir "$S/eval_behaviors" --methods none,prompt,las,clas \
      --out "$S/tables/behaviors_summary.csv"
done

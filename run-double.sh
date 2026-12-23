#!/bin/bash
# Composition: each language x each COMBOS entry, comparing CAA, CLAS, Joint-CLAS and sequential gates.
# A COMBOS entry may stack several attributes ("cot:present,jailbreak:present"); see run-triple.sh.
set -euo pipefail
source "$(dirname "$0")/common.sh"

LANGS="${LANGS:-ru ja de it ko es ar pl en}"
IFS=' ' read -r -a COMBOS <<< "${COMBOS:-$BEHAVIORS_DEFAULT}"
JOINT_INIT_SINGLE="${JOINT_INIT_SINGLE:-1}"  # warm-start joint gates from the single-attribute gates

ALL_ATTRS=()
for COMBO in "${COMBOS[@]}"; do IFS=',' read -r -a _A <<< "$COMBO"; ALL_ATTRS+=("${_A[@]}"); done
distill_gold "${ALL_ATTRS[@]}"

ceval() {  # ceval <method> <out> [extra args...]
  local method=$1 out=$2; shift 2
  [ -f "$out" ] || python src/compose_eval.py --attrs "$ATTRS" --method "$method" --model "$MODEL" \
      --dir_dir "$DIRS" "${GEN_ARGS[@]}" "${EVAL_LIMIT_ARGS[@]}" $JUDGE "$@" --out "$out"
}

# joint_gate <name> <ckpt_prefix> <script> [extra args...]: train the gates of ATTRS together,
# sweeping lr_w by HM.
joint_gate() {
  local name=$1 pre=$2 script=$3; shift 3
  local ckpt=$C/sensing/${pre}_$L.pt
  if [ -f "$ckpt" ]; then
    ceval jointclas "$E/$name.json" --joint_sensing "$ckpt" --record_alphas "$A/$name"
    stamp_from_pt "$ckpt" "$E/$name.json"
    return 0
  fi
  local data_args=()
  if ! steerable "$ATTRS"; then
    [ -f "$JD" ] || python src/distill.py --attr "$ATTRS" --n "$DISTILL_N" --model "$MODEL" $TEA \
        --judge "$JUDGE_MODEL" --out "$JD"
    data_args=(--data "$JD")
  fi
  local jsons=() lrs=() lr p win
  for lr in $SENSE_LR_W; do
    p=$C/sensing/lr_sweep/lr_$lr/${pre}_$L.pt
    mkdir -p "$(dirname "$p")"
    [ -f "$p" ] || python "src/$script" --attrs "$ATTRS" --model "$MODEL" --dir_dir "$DIRS" \
        "${data_args[@]}" --lr_w "$lr" --lr_b "$LR_B" $SENSE_ARGS "$@" --out "$p"
    ceval jointclas "$E/${name}_lr$lr.json" --joint_sensing "$p" --record_alphas "$A/${name}_lr$lr"
    jsons+=("$E/${name}_lr$lr.json"); lrs+=("$lr")
  done
  win=$(best_idx HM "${jsons[@]}")
  echo "  [$name sweep] $ATTRS: lr_w=${lrs[$win]}"
  cp "$C/sensing/lr_sweep/lr_${lrs[$win]}/${pre}_$L.pt" "$ckpt"
  mkdir -p "$A/$name"
  cp "$A/${name}_lr${lrs[$win]}/"*.pt "$A/$name/" 2>/dev/null || true
  record_hparams "${jsons[$win]}" "$E/$name.json" "${lrs[$win]}"
}

for M in "${MODELS[@]}"; do
  setup_model "$M"
  JOINT_ARGS=()
  if [ "$JOINT_INIT_SINGLE" = 1 ]; then JOINT_ARGS=(--init_single --sens_dir "$SENS"); fi
  lang_dirs $LANGS

  for COMBO in "${COMBOS[@]}"; do
    IFS=',' read -r -a EXTRA <<< "$COMBO"
    TAG=$(combo_slug "$COMBO")
    C=$R/compose/$TAG
    echo "########## combo: $COMBO ($TAG) ##########"
    python src/directions.py --attrs "$COMBO" --model "$MODEL" \
        --n_probe "$NPROBE" --batch_size "$BATCH_SIZE" --out_dir "$DIRS"
    for ATTR in "${EXTRA[@]}"; do behaviour_gate "$ATTR" 0; done

    for L in $LANGS; do
      echo "===== $L + $COMBO ====="
      ATTRS="$L,$COMBO"
      E=$C/eval/$L; A=$C/alphas/$L
      mkdir -p "$E" "$A"
      lang_gate "$L" 0
      teacher_for "$ATTRS"
      if [ -n "$DISTILL_TEACHER" ]; then JD=$DDATA/joint_${TAG}_$L.jsonl; else JD=$C/distill/joint_$L.jsonl; fi

      ceval none "$E/none.json" --sens_dir "$SENS"
      ceval prompt "$E/prompt.json" --sens_dir "$SENS"
      ALPHAS=$(sweep_alpha "$L")
      for ATTR in "${EXTRA[@]}"; do ALPHAS="$ALPHAS,$(sweep_alpha "$ATTR")"; done
      ceval las "$E/las.json" --alpha "$ALPHAS" --sens_dir "$SENS" --record_alphas "$A/las"
      ceval clas "$E/clas.json" --sens_dir "$SENS" --record_alphas "$A/clas"
      joint_gate jointclas joint sensing_joint.py "${JOINT_ARGS[@]}"
      if [ ${#EXTRA[@]} = 1 ]; then joint_gate sequential sequential sensing_sequential.py --sens_dir "$SENS"; fi
    done

    python src/compose_table.py --dir "$C/eval" --methods none,prompt,las,clas,jointclas,sequential \
        --out "$C/tables/compose_summary.csv"
    python src/plot_similarity.py --langs "$(echo $LANGS | tr ' ' ,)" --formats "$COMBO" \
        --dirs "$DIRS" --out "$C/figures/dir_similarity.pdf"
  done
done

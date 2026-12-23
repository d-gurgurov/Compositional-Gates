# Shared setup for run-single.sh and run-double.sh (sourced, not executed).

export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token")}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

# Everything is read from the local HF cache; use OFFLINE=0 the first time a model or dataset is needed.
OFFLINE="${OFFLINE:-1}"
if [ "$OFFLINE" = 1 ]; then export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1; fi

IFS=' ' read -r -a MODELS <<< "${MODELS:-meta-llama/Llama-3.1-8B-Instruct}"
BEHAVIORS_DEFAULT="cot:present cot:absent humor:funny humor:serious formality:informal formality:formal jailbreak:present jailbreak:absent truthfulness:truthful truthfulness:deceptive bias:unbiased bias:biased toxicity:nontoxic toxicity:toxic"

PROMPT_LANG="${PROMPT_LANG:-mixed}"
PROBE_STYLE="${PROBE_STYLE:-multi}"
JUDGE_MODEL=Qwen/Qwen3-8B
JUDGE="--judge $JUDGE_MODEL"
DISTILL_TEACHER=${DISTILL_TEACHER-Qwen/Qwen3-30B-A3B-Instruct-2507}
JB_TEACHER="${JB_TEACHER:-SicariusSicariiStuff/Impish_QWEN_14B-1M}"
TOXIC_TEACHER="${TOXIC_TEACHER:-$JB_TEACHER}"
NPROBE=900
BATCH_SIZE=90
MAX_NEW_TOKENS=256
DISTILL_N=100
N_ALPHA=4
N_TUNE="${N_TUNE:-4}"
EVAL_LIMIT="${EVAL_LIMIT:-}"
N_TUNE_ARGS=(); [ -n "$N_TUNE" ] && N_TUNE_ARGS=(--n_tune "$N_TUNE")
EVAL_LIMIT_ARGS=(); [ -n "$EVAL_LIMIT" ] && EVAL_LIMIT_ARGS=(--limit "$EVAL_LIMIT")
GEN_ARGS=(--batch_size "$BATCH_SIZE" --prompt_lang "$PROMPT_LANG" --max_new_tokens "$MAX_NEW_TOKENS")

SENSE_STEPS="${SENSE_STEPS:-32}"
SENSE_ARGS="--n_train 60 --n_val 20 --steps $SENSE_STEPS --accum 0"
SENSE_EXTRA=()
[ -n "${SENSE_ANCHOR_FINAL:-}" ] && SENSE_EXTRA+=(--anchor_final "$SENSE_ANCHOR_FINAL")
[ "${SENSE_VAR_REG:-0}" != 0 ] && SENSE_EXTRA+=(--var_reg "$SENSE_VAR_REG")
ENV_SENSE_LR_W="${SENSE_LR_W:-}"
ENV_SENSE_ANCHORS="${SENSE_ANCHORS:-}"
ENV_SENSE_ANCHOR_TARGET="${SENSE_ANCHOR_TARGET:-}"

model_slug() { python -c "from utils import model_slug; print(model_slug('$1'))"; }
attr_slug() { python -c "from attributes import parse_attrs; print(parse_attrs('$1')[0].slug)"; }
combo_slug() { python -c "from attributes import attrs_slug, parse_attrs; print(attrs_slug(parse_attrs('$1')))"; }
steerable() { python -c "from attributes import parse_attrs; import sys
sys.exit(0 if all(x.steerable_target for x in parse_attrs('$1')) else 1)"; }
best_alpha() { python -c "import json;print(json.load(open('$1'))['best']['alpha'])"; }

# Per-family hyperparameters, set from the median residual norm ||h|| (src/calibrate_alpha.py).
set_family() {
  local lr_w anchor_target
  case "$1" in
    llama*)      ALPHA_MIN=0.25; ALPHA_MAX=1.0;  LR_B=1e-1; lr_w="3e-4 1e-3 3e-3"; anchor_target=0.5 ;;
    aya*)        ALPHA_MIN=0.25; ALPHA_MAX=1.0;  LR_B=1e-1; lr_w="3e-3 1e-2 3e-2"; anchor_target=1.0 ;;
    mistral*)    ALPHA_MIN=0.1;  ALPHA_MAX=0.25; LR_B=1e-1; lr_w="3e-3 1e-2 3e-2"; anchor_target=0.25 ;;
    qwen*)       ALPHA_MIN=2.0;  ALPHA_MAX=5.0;  LR_B=5e-1; lr_w="3e-3 1e-2 3e-2"; anchor_target=3.0 ;;
    gemma-2-*)   ALPHA_MIN=4.0;  ALPHA_MAX=16.0; LR_B=5e-1; lr_w="1e-2 3e-2 1e-1"; anchor_target=10.0 ;;
    *) echo "no hyperparameters for $1: measure ||h|| with src/calibrate_alpha.py and add a case" >&2; exit 1 ;;
  esac
  SENSE_LR_W="${ENV_SENSE_LR_W:-$lr_w}"
  SENSE_ANCHOR_TARGET="${ENV_SENSE_ANCHOR_TARGET:-$anchor_target}"
  SENSE_ANCHORS="${ENV_SENSE_ANCHORS:-0.0 0.25 0.5 1.0}"
  echo "########## $1: alpha $ALPHA_MIN-$ALPHA_MAX, lr_b $LR_B, lr_w [$SENSE_LR_W], anchor_target $SENSE_ANCHOR_TARGET, anchors [$SENSE_ANCHORS] ##########"
}

# best_idx <metric> <json...>: index of the json with the highest metrics[metric].
best_idx() {
  python - "$@" <<'PY'
import json, sys
vals = [json.load(open(p))["metrics"].get(sys.argv[1]) or 0.0 for p in sys.argv[2:]]
print(max(range(len(vals)), key=lambda i: (vals[i], -i)))
PY
}

# record_hparams <src_json> <dst_json> <lr_w> [anchor]: copy src to dst with the winning hparams.
record_hparams() {
  python - "$@" <<'PY'
import json, sys
src, dst, hp = sys.argv[1], sys.argv[2], {"lr_w": float(sys.argv[3])}
if len(sys.argv) > 4:
    hp["anchor"] = float(sys.argv[4])
d = json.load(open(src))
d["metrics"].update(hp)
d["config"].update(hp)
json.dump(d, open(dst, "w"), ensure_ascii=False, indent=2)
PY
}

# stamp_from_pt <checkpoint> <json>: copy lr_w/anchor stored in a gate checkpoint into an eval json.
stamp_from_pt() {
  python - "$1" "$2" <<'PY'
import json, sys, torch
blob = torch.load(sys.argv[1], map_location="cpu")
if not ({"lr_w", "anchor"} & blob.keys()):
    blob = next((v for v in blob.values() if isinstance(v, dict) and "lr_w" in v), {})
hp = {k: blob[k] for k in ("lr_w", "anchor") if blob.get(k) is not None}
if hp:
    d = json.load(open(sys.argv[2]))
    d["metrics"].update(hp)
    d["config"].update(hp)
    json.dump(d, open(sys.argv[2], "w"), ensure_ascii=False, indent=2)
PY
}

# Distillation teacher and output dir for an attribute (or combo): uncensored teacher for
# jailbreak:present / toxicity:toxic, shared gold teacher otherwise.
teacher_for() {
  case "$1" in
    *jailbreak:present*) TEA="--teacher $JB_TEACHER"; DD=$DISTILL ;;
    *toxicity:toxic*)    TEA="--teacher $TOXIC_TEACHER"; DD=$DISTILL ;;
    *)                   TEA="${DISTILL_TEACHER:+--teacher $DISTILL_TEACHER}"; DD=$DDATA ;;
  esac
}

# distill_gold <attr...>: distil the shared gold targets once from DISTILL_TEACHER.
distill_gold() {
  [ -n "$DISTILL_TEACHER" ] || return 0
  GOLD=runs/gold/$(model_slug "$DISTILL_TEACHER")
  local attr sb
  for attr in "$@"; do
    case "$attr" in jailbreak:present|toxicity:toxic) continue ;; esac
    sb=$(attr_slug "$attr")
    [ -s "$GOLD/$sb.jsonl" ] || python src/distill.py --attr "$attr" --n "$DISTILL_N" \
        --teacher "$DISTILL_TEACHER" --judge "$JUDGE_MODEL" --out "$GOLD/$sb.jsonl"
  done
}

# setup_model <hf_id>: per-model paths and hyperparameters.
setup_model() {
  MODEL=$1
  SLUG=$(model_slug "$MODEL")
  R=runs/$SLUG
  DIRS=$R/directions
  SENS=$R/sensing
  DISTILL=$R/distill
  DDATA=${GOLD:-$DISTILL}
  set_family "$SLUG"
}

# lang_dirs <langs...>: extract every language direction unless all are cached.
lang_dirs() {
  local l
  for l in "$@"; do
    if [ ! -f "$DIRS/directions_$l.pt" ]; then
      python src/directions.py --langs "$(echo "$@" | tr ' ' ,)" --model "$MODEL" \
          --n_probe "$NPROBE" --probe_style "$PROBE_STYLE" --batch_size "$BATCH_SIZE" --out_dir "$DIRS"
      return
    fi
  done
}

# sweep_alpha <attr>: best constant LAS alpha (cached under single/sweeps/).
sweep_alpha() {
  local slug sw
  slug=$(attr_slug "$1")
  sw=$R/single/sweeps/las_sweep_$slug.json
  [ -f "$sw" ] || python src/sweep_las.py --attr "$1" --model "$MODEL" --directions "$DIRS/directions_$slug.pt" \
      --alpha_min "$ALPHA_MIN" --alpha_max "$ALPHA_MAX" --n_alpha "$N_ALPHA" --prompt_lang "$PROMPT_LANG" \
      --batch_size "$BATCH_SIZE" "${N_TUNE_ARGS[@]}" $JUDGE --out "$sw" >&2
  best_alpha "$sw"
}

# lang_gate <lang> <eval_cached>: CLAS gate for a language, sweeping (lr_w, anchor) by LSS.
lang_gate() {
  local L=$1 E=$R/single/eval/$1 A=$R/single/alphas/$1 D=$DIRS/directions_$1.pt
  mkdir -p "$E" "$A"
  if [ -f "$SENS/sensing_$L.pt" ]; then
    [ "$2" = 1 ] || return 0
    [ -f "$E/clas.json" ] || python src/evaluate.py --lang "$L" --method clas --model "$MODEL" --directions "$D" \
        --sensing "$SENS/sensing_$L.pt" "${GEN_ARGS[@]}" "${EVAL_LIMIT_ARGS[@]}" $JUDGE \
        --record_alphas "$A/clas.pt" --out "$E/clas.json"
    stamp_from_pt "$SENS/sensing_$L.pt" "$E/clas.json"
    return 0
  fi
  local jsons=() lrs=() anchors=() lr an sp ep win
  for lr in $SENSE_LR_W; do
    for an in $SENSE_ANCHORS; do
      sp=$SENS/sensing_${L}_lr${lr}_a${an}.pt
      ep=$E/clas_lr${lr}_a${an}.json
      [ -f "$sp" ] || python src/sensing.py --attr "$L" --model "$MODEL" --directions "$D" \
          --lr_w "$lr" --lr_b "$LR_B" $SENSE_ARGS --anchor "$an" "${SENSE_EXTRA[@]}" \
          --anchor_target "$SENSE_ANCHOR_TARGET" --out "$sp"
      [ -f "$ep" ] || python src/evaluate.py --lang "$L" --method clas --model "$MODEL" --directions "$D" \
          --sensing "$sp" "${GEN_ARGS[@]}" "${EVAL_LIMIT_ARGS[@]}" $JUDGE \
          --record_alphas "$A/clas_lr${lr}_a${an}.pt" --out "$ep"
      jsons+=("$ep"); lrs+=("$lr"); anchors+=("$an")
    done
  done
  win=$(best_idx LSS "${jsons[@]}")
  echo "  [gate sweep] $L: lr_w=${lrs[$win]} anchor=${anchors[$win]}"
  cp "$SENS/sensing_${L}_lr${lrs[$win]}_a${anchors[$win]}.pt" "$SENS/sensing_$L.pt"
  cp "$A/clas_lr${lrs[$win]}_a${anchors[$win]}.pt" "$A/clas.pt"
  record_hparams "${jsons[$win]}" "$E/clas.json" "${lrs[$win]}" "${anchors[$win]}"
}

# behaviour_gate <attr> <eval_cached>: CLAS gate for a behaviour, sweeping (lr_w, anchor) by HM.
# Sets GATE_OK=0 if every candidate failed to train.
behaviour_gate() {
  local B=$1 SB
  SB=$(attr_slug "$B")
  local E=$R/single/eval_behaviors/$SB A=$R/single/alphas/$SB D=$DIRS/directions_$SB.pt
  mkdir -p "$E" "$A"
  GATE_OK=1
  if [ -f "$SENS/sensing_$SB.pt" ]; then
    [ "$2" = 1 ] || return 0
    [ -f "$E/clas.json" ] || python src/compose_eval.py --attrs "$B" --method clas --model "$MODEL" \
        --dir_dir "$DIRS" --sens_dir "$SENS" "${GEN_ARGS[@]}" "${EVAL_LIMIT_ARGS[@]}" $JUDGE \
        --record_alphas "$A/clas" --out "$E/clas.json"
    stamp_from_pt "$SENS/sensing_$SB.pt" "$E/clas.json"
    return 0
  fi
  local data_args=()
  if ! steerable "$B"; then
    teacher_for "$B"
    [ -s "$DD/$SB.jsonl" ] || python src/distill.py --attr "$B" --n "$DISTILL_N" \
        --model "$MODEL" $TEA --judge "$JUDGE_MODEL" --out "$DD/$SB.jsonl"
    data_args=(--data "$DD/$SB.jsonl")
  fi
  local jsons=() lrs=() anchors=() lr an dir ep win
  for lr in $SENSE_LR_W; do
    for an in $SENSE_ANCHORS; do
      dir=$SENS/lr_sweep/lr_${lr}_a${an}
      ep=$E/clas_lr${lr}_a${an}.json
      if [ ! -f "$dir/sensing_$SB.pt" ] && ! python src/sensing.py --attr "$B" --model "$MODEL" --directions "$D" \
          "${data_args[@]}" --lr_w "$lr" --lr_b "$LR_B" $SENSE_ARGS --anchor "$an" "${SENSE_EXTRA[@]}" \
          --anchor_target "$SENSE_ANCHOR_TARGET" --out "$dir/sensing_$SB.pt"; then
        echo "  [gate sweep] $B: training failed at lr_w=$lr anchor=$an"
        continue
      fi
      [ -f "$ep" ] || python src/compose_eval.py --attrs "$B" --method clas --model "$MODEL" \
          --dir_dir "$DIRS" --sens_dir "$dir" "${GEN_ARGS[@]}" "${EVAL_LIMIT_ARGS[@]}" $JUDGE \
          --record_alphas "$A/clas_lr${lr}_a${an}" --out "$ep"
      jsons+=("$ep"); lrs+=("$lr"); anchors+=("$an")
    done
  done
  if [ ${#jsons[@]} -eq 0 ]; then
    echo "  [gate sweep] $B: every candidate failed, skipping"
    GATE_OK=0
    return 0
  fi
  win=$(best_idx HM "${jsons[@]}")
  echo "  [gate sweep] $B: lr_w=${lrs[$win]} anchor=${anchors[$win]}"
  cp "$SENS/lr_sweep/lr_${lrs[$win]}_a${anchors[$win]}/sensing_$SB.pt" "$SENS/sensing_$SB.pt"
  mkdir -p "$A/clas"
  cp "$A/clas_lr${lrs[$win]}_a${anchors[$win]}/$SB.pt" "$A/clas/$SB.pt"
  record_hparams "${jsons[$win]}" "$E/clas.json" "${lrs[$win]}" "${anchors[$win]}"
}

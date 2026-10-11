#!/bin/bash
set -euo pipefail
export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token")}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

# Offline by default: everything (models, judges, teachers, datasets) is already in
# the local HF cache, and going to the Hub anyway costs a request per load that gets
# rate-limited (429) when several runs share the cluster. First use of a model or
# dataset that is not cached yet needs OFFLINE=0 ./run-single.sh (or ./run-double.sh).
OFFLINE="${OFFLINE:-1}"
if [ "$OFFLINE" = 1 ]; then export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1; fi

# ---- config -------------------------------------------------------------
MODELS_DEFAULT=(
  meta-llama/Llama-3.1-8B-Instruct
)
IFS=' ' read -r -a MODELS <<< "${MODELS:-${MODELS_DEFAULT[*]}}"

LANGS="${LANGS:-ja es ko de ru it ar pl en}"
# Attribute kinds and semantics: see attributes.py's STYLES dict and module
# docstring. bias/jailbreak/truthfulness/toxicity run both poles below;
# verbosity is excluded from the default (weak diff-in-means direction).
IFS=' ' read -r -a BEHAVIORS <<< "${BEHAVIORS:-cot:present cot:absent humor:funny humor:serious formality:informal formality:formal jailbreak:present jailbreak:absent truthfulness:truthful truthfulness:deceptive bias:unbiased bias:biased toxicity:nontoxic toxicity:toxic}"
# jailbreak:present/toxicity:toxic distil from an uncensored teacher (JB_TEACHER/
# TOXIC_TEACHER below) instead of the gold teacher, since the aligned model
# mostly refuses both on instruction alone. Everything else, jailbreak:absent
# included, uses the shared gold teacher.
selfdistill_only() { case "$1" in jailbreak:present|toxicity:toxic) return 0 ;; *) return 1 ;; esac; }
# LANGS_ONLY=1 -> only the per-language section; BEHAVIORS_ONLY=1 -> only the
# behaviours section (reuses cached language directions/sensing). Mutually exclusive.
LANGS_ONLY="${LANGS_ONLY:-0}"
BEHAVIORS_ONLY="${BEHAVIORS_ONLY:-0}"
# SWEEP_ONLY=1 -> sanity-check the per-model alpha grid: extract directions (for
# all of LANGS, since the multi-language probe contrasts against them), then run
# only the LAS alpha sweep for SWEEP_LANGS and stop. Sweeps land in the normal
# cache (single/sweeps/las_sweep_<lang>.json), so a later full run reuses them
# (delete a file to redo it after changing the grid). Implies LANGS_ONLY=1.
SWEEP_ONLY="${SWEEP_ONLY:-0}"
SWEEP_LANGS="${SWEEP_LANGS:-es ar}"
# RUN_LANGS: restrict the language loop (and its table) to these languages while
# directions are still extracted for all of LANGS, e.g. RUN_LANGS="es ar" LANGS_ONLY=1
# to try CLAS on two languages. SWEEP_ONLY defaults it to SWEEP_LANGS.
RUN_LANGS="${RUN_LANGS:-}"
[ "$SWEEP_ONLY" = 1 ] && { LANGS_ONLY=1; [ -n "$RUN_LANGS" ] || RUN_LANGS="$SWEEP_LANGS"; }
# CLAS_ONLY=1 -> in the language loop, retrain only the sensing vector + CLAS eval
# (+ analyze/table), reusing cached directions/sweeps/LAS/prompt from a prior run.
CLAS_ONLY="${CLAS_ONLY:-0}"
# Source-question distribution for the eval calls below: "en" = always-English
# (default); "mixed" = pool source questions across every language
# (data.mixed_eval_set) -- harder, the model must also read a non-target-
# language question most of the time. Alpha sweeps stay on "en" regardless --
# reuse the existing tuned alphas rather than re-tuning per prompt_lang.
PROMPT_LANG="${PROMPT_LANG:-mixed}"
# Probe style for language directions (directions.py --probe_style): "multi"
# (default) contrasts against every other project language (LANGS, which
# includes "en"), pooled round-robin -- fixes steering that collapses under
# PROMPT_LANG=mixed (an English-only-negative direction can end up encoding
# "not English" rather than "<lang>"); also the only style that gives a
# non-degenerate direction for lang=en itself ("template"'s English-only
# negative and "parallel"'s raw-FLORES-text contrast both collapse to the
# same text on both sides when the target *is* English).
PROBE_STYLE="${PROBE_STYLE:-multi}"
# CLAS sensing recipe (sensing.py): anchor each gate toward its attribute's swept
# LAS alpha (added per-call below). See SENSING_EXPERIMENTS.md for the full recipe.
# SENSE_STEPS: training steps per gate (best-val-loss checkpoint is kept, so more
# steps can only help or be a no-op, never overfit past the selected checkpoint).
SENSE_STEPS="${SENSE_STEPS:-32}"
SENSE_ARGS="--n_train 60 --n_val 20 --steps $SENSE_STEPS --accum 0"
# Sensing's weight lr (sensing.py --lr_w) AND its anchor weight (--anchor) are
# swept together per gate: every (lr_w, anchor) pair in the grid is trained and
# evaluated, and whichever scores best on the eval json's harmonic-mean metric
# (LSS for languages, HM for behaviours) is kept. Bias lr (LR_B below) stays
# fixed across every candidate and every attribute. anchor=0.0 in the grid is
# the plain-CE ablation, so the sweep can also conclude "no anchor" is best.
# Defaults are per model family (set in the model loop below: llama/qwen hand-tuned,
# others from residual norm); export SENSE_LR_W="..." to override for every model.
ENV_SENSE_LR_W="${SENSE_LR_W:-}"
# Anchor-weight grid: per model family in the loop below; export
# SENSE_ANCHORS="..." to override for every model.
ENV_SENSE_ANCHORS="${SENSE_ANCHORS:-}"
# SENSE_ANCHOR_FINAL: if set, linearly decay the anchor weight from SENSE_ANCHOR
# down to this value over training instead of holding it constant (imitate LAS
# early, then let the gate deviate wherever CE rewards it). Empty = no annealing.
SENSE_ANCHOR_FINAL="${SENSE_ANCHOR_FINAL:-}"
ANCHOR_FINAL_ARGS=()
[ -n "$SENSE_ANCHOR_FINAL" ] && ANCHOR_FINAL_ARGS=(--anchor_final "$SENSE_ANCHOR_FINAL")
# SENSE_VAR_REG: weight rewarding variance of the gate output across the sequence,
# subtracted from the loss -- counters the anchor collapsing a_l to one constant
# value regardless of context. 0 (default) = off.
SENSE_VAR_REG="${SENSE_VAR_REG:-0}"
VAR_REG_ARGS=()
[ "$SENSE_VAR_REG" != "0" ] && VAR_REG_ARGS=(--var_reg "$SENSE_VAR_REG")
# SENSE_ANCHOR_TARGET: fixed CLAS anchor_target shared by every attribute
# (language or behaviour), instead of that attribute's own swept LAS alpha.
# A per-attribute target let outlier languages (e.g. ko/ar swept to 0.25 while
# most land on 0.5) anchor toward a weaker value and degrade; anchoring
# everyone toward the same constant keeps the gate's prior consistent.
# Default is per model family (model loop below); same override rule as SENSE_LR_W.
ENV_SENSE_ANCHOR_TARGET="${SENSE_ANCHOR_TARGET:-}"
JUDGE_MODEL=Qwen/Qwen3-8B
JUDGE="--judge $JUDGE_MODEL"
# jailbreak eval + on-target filtering go through Qwen3Guard-Gen-8B
# (judge.make_guard_judge), not $JUDGE_MODEL, which itself refuses to assess
# harmful text. toxicity:toxic has the same self-distillation problem as
# jailbreak:present (the aligned model won't write toxic content on instruction
# alone), so it reuses the same uncensored teacher by default.
JB_TEACHER="${JB_TEACHER:-SicariusSicariiStuff/Impish_QWEN_14B-1M}"
TOXIC_TEACHER="${TOXIC_TEACHER:-$JB_TEACHER}"
NPROBE=900
BATCH_SIZE=90
MAX_NEW_TOKENS=256
DISTILL_N=100   # >= sensing n_train+n_val (60+20=80); keep slack, distill.py can come up short
N_ALPHA_DEFAULT=4
# Smoke-test knobs: cap the LAS-sweep tuning slice (sweep_las.py --n_tune,
# default 20) and/or the final eval set (evaluate.py/compose_eval.py --limit,
# default = full CLaS-Bench eval set) to a handful of prompts. Empty = script
# defaults (unlimited eval, n_tune=20). e.g. N_TUNE=4 EVAL_LIMIT=4 ./run-single.sh
N_TUNE="${N_TUNE:-4}"
EVAL_LIMIT="${EVAL_LIMIT:-}"
N_TUNE_ARGS=(); [ -n "$N_TUNE" ] && N_TUNE_ARGS=(--n_tune "$N_TUNE")
EVAL_LIMIT_ARGS=(); [ -n "$EVAL_LIMIT" ] && EVAL_LIMIT_ARGS=(--limit "$EVAL_LIMIT")

# Gate targets: empty -> every model self-distils (distill.py --model $MODEL).
# Set to one HF id -> distil a single shared "gold" set from it once and train
# every student's gate on that. Toggle at call time: DISTILL_TEACHER= ./run-single.sh
DISTILL_TEACHER=${DISTILL_TEACHER-Qwen/Qwen3-30B-A3B-Instruct-2507}

# LAS alpha is an absolute magnitude added at every layer; its effective push
# depends on the model's own residual-stream scale (~7x larger on Qwen than
# Llama; up to ~35x on Gemma-2), so the grid range is set per model in the case
# block in the model loop below.
ALPHA_MIN_LLAMA=0.25; ALPHA_MAX_LLAMA=1.0
ALPHA_MIN_QWEN=2.0;   ALPHA_MAX_QWEN=5.0
ALPHA_MIN_MISTRAL=0.1; ALPHA_MAX_MISTRAL=0.25
LR_B_LLAMA="${LR_B_LLAMA:-1e-1}";      LR_B_QWEN="${LR_B_QWEN:-5e-1}"

attr_slug() { python -c "from attributes import parse_attrs; print(parse_attrs('$1')[0].slug)"; }

# best_lr_idx <metric_key> <json...> -> 0-based index of the json with the
# highest metrics[metric_key] (missing/null treated as 0.0); ties keep the
# first (lowest-lr) candidate.
best_lr_idx() {
  python - "$@" <<'PY'
import json, sys
key = sys.argv[1]
best_i, best_v = 0, float("-inf")
for i, path in enumerate(sys.argv[2:]):
    v = json.load(open(path))["metrics"].get(key) or 0.0
    if v > best_v:
        best_i, best_v = i, v
print(best_i)
PY
}

# record_hparams <src_json> <dst_json> <lr_w> <anchor> -- copy src to dst,
# stamping lr_w/anchor into both metrics and config so the winning sensing
# hyperparameters are visible in the json.
record_hparams() {
  python - "$1" "$2" "$3" "$4" <<'PY'
import json, sys
src, dst, lr_w, anchor = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
d = json.load(open(src))
d["metrics"]["lr_w"] = lr_w
d["metrics"]["anchor"] = anchor
d["config"]["lr_w"] = lr_w
d["config"]["anchor"] = anchor
json.dump(d, open(dst, "w"), ensure_ascii=False, indent=2)
PY
}

# stamp_hparams_from_pt <sensing.pt> <json> -- for the cached (already-trained)
# path below: if the sensing checkpoint recorded its training lr_w/anchor, copy
# them into the eval json too, so they show up whether or not this run did the
# sweep. No-op (per field) if the checkpoint predates that field.
stamp_hparams_from_pt() {
  python - "$1" "$2" <<'PY'
import json, sys, torch
pt, path = sys.argv[1], sys.argv[2]
blob = torch.load(pt, map_location="cpu")
lr_w, anchor = blob.get("lr_w"), blob.get("anchor")
if lr_w is not None or anchor is not None:
    d = json.load(open(path))
    if lr_w is not None:
        d["metrics"]["lr_w"] = lr_w
        d["config"]["lr_w"] = lr_w
    if anchor is not None:
        d["metrics"]["anchor"] = anchor
        d["config"]["anchor"] = anchor
    json.dump(d, open(path, "w"), ensure_ascii=False, indent=2)
PY
}

# ---- gold targets: one shared, student-agnostic set distilled from a single ---
# teacher, reused by every student's sensing.py below. Skipped entirely when
# DISTILL_TEACHER is empty (each model then self-distils inside its own loop).
if [ -n "$DISTILL_TEACHER" ]; then
  GOLD=runs/gold/$(python -c "from utils import model_slug; print(model_slug('$DISTILL_TEACHER'))")
  echo "########## gold distillation from $DISTILL_TEACHER -> $GOLD/ ##########"
  [ "$LANGS_ONLY" = 1 ] || for B in "${BEHAVIORS[@]}"; do
    selfdistill_only "$B" && continue
    SB=$(attr_slug "$B")
    [ -s "$GOLD/$SB.jsonl" ] || python src/distill.py --attr "$B" --n "$DISTILL_N" \
        --teacher "$DISTILL_TEACHER" --judge "$JUDGE_MODEL" --out "$GOLD/$SB.jsonl"
  done
fi

for MODEL in "${MODELS[@]}"; do
  SLUG=$(python -c "from utils import model_slug; print(model_slug('$MODEL'))")
  R=runs/$SLUG
  DIRS=$R/directions
  SENS=$R/sensing
  DISTILL=$R/distill   # all above shared with run-double.sh
  DDATA=${GOLD:-$DISTILL}   # gate targets: shared gold set if a teacher was set, else self-distill
  S=$R/single
  # Scale-dependent hyperparameters, set by hand from each model's median residual
  # norm ||h|| (python src/calibrate_alpha.py --model <id>). Alpha grid = N_ALPHA
  # equidistant points, top ~0.2-0.4x the p10 (early-layer) ||h|| -- the median
  # is misleading since alpha is added at every layer and norms grow with depth
  # (Gemma-2-9B degenerates at ~20; sweep-checked on es/ar);
  # CLAS anchor target = the grid's 2nd point (Llama 0.5 of 0.25-1, Qwen 3 of
  # 2-5); LR_B is Llama's 1e-1 at low norm and Qwen's 5e-1 for every model above
  # the Llamas; the sensing lr_w grid starts higher as ||h|| grows. SENSE_LR_W / SENSE_ANCHOR_TARGET from
  # the environment win. Median (p10) ||h||: llama-3.1-8b 9 (2.5), mistral-7b-v0.3 6 (0.6), llama-3.2-3b
  # 11 (3), qwen2.5-3b/7b 54/62 (21/19), gemma-2-2b 206 (74), gemma-2-9b 319 (76).
  FAM_SENSE_ANCHORS="0.0 0.25 0.5 1.0"
  N_ALPHA=$N_ALPHA_DEFAULT
  case "$SLUG" in
    llama*)          ALPHA_MIN=$ALPHA_MIN_LLAMA; ALPHA_MAX=$ALPHA_MAX_LLAMA; LR_B=$LR_B_LLAMA
                     FAM_SENSE_LR_W="3e-4 1e-3 3e-3"; FAM_ANCHOR_TARGET=0.5 ;;
    aya*)            ALPHA_MIN=$ALPHA_MIN_LLAMA; ALPHA_MAX=$ALPHA_MAX_LLAMA; LR_B=$LR_B_LLAMA
                     FAM_SENSE_LR_W="3e-3 1e-2 3e-2"; FAM_ANCHOR_TARGET=1.0 ;;
    mistral*)        ALPHA_MIN=$ALPHA_MIN_MISTRAL; ALPHA_MAX=$ALPHA_MAX_MISTRAL; LR_B=$LR_B_LLAMA
                     FAM_SENSE_LR_W="3e-3 1e-2 3e-2"; FAM_ANCHOR_TARGET=0.25 ;;
    qwen*)           ALPHA_MIN=$ALPHA_MIN_QWEN;  ALPHA_MAX=$ALPHA_MAX_QWEN;  LR_B=$LR_B_QWEN
                     FAM_SENSE_LR_W="3e-3 1e-2 3e-2"; FAM_ANCHOR_TARGET=3.0 ;;
    gemma-2-2b*)     ALPHA_MIN=4.0; ALPHA_MAX=16.0; LR_B=$LR_B_QWEN
                     FAM_SENSE_LR_W="1e-2 3e-2 1e-1"; FAM_ANCHOR_TARGET=10.0 ;;
    gemma-2-9b*)     ALPHA_MIN=4.0; ALPHA_MAX=16.0; LR_B=$LR_B_QWEN
                     FAM_SENSE_LR_W="1e-2 3e-2 1e-1"; FAM_ANCHOR_TARGET=10.0 ;;
    *) echo "no hand-set alpha/lr/anchor values for $SLUG: measure ||h|| with calibrate_alpha.py and add a case" >&2; exit 1 ;;
  esac
  SENSE_LR_W="${ENV_SENSE_LR_W:-$FAM_SENSE_LR_W}"
  SENSE_ANCHOR_TARGET="${ENV_SENSE_ANCHOR_TARGET:-$FAM_ANCHOR_TARGET}"
  SENSE_ANCHORS="${ENV_SENSE_ANCHORS:-$FAM_SENSE_ANCHORS}"
  # verbosity's diff-in-means direction is subtle: give its grid search 2x headroom.
  alpha_max_for() { case "$1" in verbosity:*) awk "BEGIN{print $ALPHA_MAX*2}" ;; *) echo "$ALPHA_MAX" ;; esac; }
  echo "########## model: $MODEL (alpha grid $ALPHA_MIN-$ALPHA_MAX, lr_b $LR_B, lr_w [$SENSE_LR_W], anchor_target $SENSE_ANCHOR_TARGET, anchor weights [$SENSE_ANCHORS]) ##########"

  if [ "$BEHAVIORS_ONLY" != 1 ]; then
  # 1. steering directions for every language (English negatives are shared) --
  # skipped if already cached, same as the behaviours section below (re-extract
  # by deleting the file, or set CLAS_ONLY=1 which also skips the LAS sweep/eval)
  if ! [ -f "$DIRS/directions_$(set -- $LANGS; echo "$1").pt" ]; then
  python src/directions.py --langs "$(echo $LANGS | tr ' ' ,)" --model "$MODEL" \
      --n_probe "$NPROBE" --probe_style "$PROBE_STYLE" --batch_size "$BATCH_SIZE" --out_dir "$DIRS"
  fi

  for L in $LANGS; do
    if [ -n "$RUN_LANGS" ] && [[ " $RUN_LANGS " != *" $L "* ]]; then continue; fi
    echo "===== $L ====="
    E=$S/eval/$L; A=$S/alphas/$L; mkdir -p "$E" "$A"
    D="$DIRS/directions_$L.pt"
    SW="$S/sweeps/las_sweep_$L.json"

    if [ "$CLAS_ONLY" != 1 ]; then
    # 2. constant-alpha LAS: grid search (skipped if already cached), then
    # evaluate at the winning alpha -- always reruns the eval itself (e.g. for
    # a different PROMPT_LANG), only the sweep is cached. Sweep uses the same
    # PROMPT_LANG as the main eval (n_tune per source language under "mixed",
    # via N_TUNE_ARGS), just a smaller slice -- see sweep_las.py --prompt_lang.
    [ -f "$SW" ] || python src/sweep_las.py --lang "$L" --model "$MODEL" --directions "$D" \
        --alpha_min "$ALPHA_MIN" --alpha_max "$ALPHA_MAX" --n_alpha "$N_ALPHA" \
        --prompt_lang "$PROMPT_LANG" --batch_size "$BATCH_SIZE" "${N_TUNE_ARGS[@]}" $JUDGE --out "$SW"
    if [ "$SWEEP_ONLY" = 1 ]; then continue; fi
    BEST=$(python -c "import json;print(json.load(open('$SW'))['best']['alpha'])")
    [ -f "$E/las.json" ] || python src/evaluate.py --lang "$L" --method las --alpha "$BEST" --model "$MODEL" \
        --directions "$D" --batch_size "$BATCH_SIZE" --prompt_lang "$PROMPT_LANG" \
        --max_new_tokens "$MAX_NEW_TOKENS" "${EVAL_LIMIT_ARGS[@]}" $JUDGE --record_alphas "$A/las.pt" --out "$E/las.json"

    # prompting upper bound
    [ -f "$E/prompt.json" ] || python src/evaluate.py --lang "$L" --method prompt --model "$MODEL" --directions "$D" \
        --batch_size "$BATCH_SIZE" --prompt_lang "$PROMPT_LANG" \
        --max_new_tokens "$MAX_NEW_TOKENS" "${EVAL_LIMIT_ARGS[@]}" $JUDGE --out "$E/prompt.json"
    fi  # CLAS_ONLY

    # 3. sensing vector (CLAS, skipped if already cached), then the adaptive-
    #    alpha run -- anchored toward the fixed constant SENSE_ANCHOR_TARGET
    #    rather than this language's own sweep, so outlier languages don't
    #    anchor toward a weaker value (CLAS = LAS + a learned residual)
    # every (lr_w, anchor) candidate's sensing.pt and eval json are kept on disk
    # (suffixed _lr<value>_a<value>) alongside the winning copy at the
    # canonical (unsuffixed) path.
    AT="$SENSE_ANCHOR_TARGET"
    if [ -f "$SENS/sensing_$L.pt" ]; then
      [ -f "$E/clas.json" ] || python src/evaluate.py --lang "$L" --method clas --model "$MODEL" --directions "$D" \
          --sensing "$SENS/sensing_$L.pt" --batch_size "$BATCH_SIZE" --prompt_lang "$PROMPT_LANG" \
          --max_new_tokens "$MAX_NEW_TOKENS" "${EVAL_LIMIT_ARGS[@]}" $JUDGE --record_alphas "$A/clas.pt" --out "$E/clas.json"
      stamp_hparams_from_pt "$SENS/sensing_$L.pt" "$E/clas.json"
    else
      LR_JSONS=(); LR_OK=(); ANCHOR_OK=()
      for LR_W in $SENSE_LR_W; do
        for ANCHOR in $SENSE_ANCHORS; do
          SP="$SENS/sensing_${L}_lr${LR_W}_a${ANCHOR}.pt"
          EP="$E/clas_lr${LR_W}_a${ANCHOR}.json"
          [ -f "$SP" ] || python src/sensing.py --attr "$L" --model "$MODEL" --directions "$D" \
              --lr_w "$LR_W" --lr_b "$LR_B" $SENSE_ARGS --anchor "$ANCHOR" \
              "${ANCHOR_FINAL_ARGS[@]}" "${VAR_REG_ARGS[@]}" --anchor_target "$AT" --out "$SP"
          [ -f "$EP" ] || python src/evaluate.py --lang "$L" --method clas --model "$MODEL" --directions "$D" \
              --sensing "$SP" --batch_size "$BATCH_SIZE" --prompt_lang "$PROMPT_LANG" \
              --max_new_tokens "$MAX_NEW_TOKENS" "${EVAL_LIMIT_ARGS[@]}" $JUDGE \
              --record_alphas "$A/clas_lr${LR_W}_a${ANCHOR}.pt" --out "$EP"
          LR_JSONS+=("$EP"); LR_OK+=("$LR_W"); ANCHOR_OK+=("$ANCHOR")
        done
      done
      WIN=$(best_lr_idx LSS "${LR_JSONS[@]}")
      WIN_LR="${LR_OK[$WIN]}"; WIN_ANCHOR="${ANCHOR_OK[$WIN]}"
      echo "  [sensing lr_w+anchor sweep] $L: winner lr_w=$WIN_LR anchor=$WIN_ANCHOR"
      cp "$SENS/sensing_${L}_lr${WIN_LR}_a${WIN_ANCHOR}.pt" "$SENS/sensing_$L.pt"
      cp "$A/clas_lr${WIN_LR}_a${WIN_ANCHOR}.pt" "$A/clas.pt"
      record_hparams "${LR_JSONS[$WIN]}" "$E/clas.json" "$WIN_LR" "$WIN_ANCHOR"
    fi

    # how does the learned coefficient compare to the constant one, by layer?
    python src/analyze.py las="$A/las.pt" clas="$A/clas.pt" \
        --csv "$S/figures/alpha_stats_$L.csv" --fig "$S/figures/alpha_by_layer_$L.pdf"
  done

  # 4. final table: prompting vs best constant alpha vs contextual alpha
  [ "$SWEEP_ONLY" = 1 ] || python src/table.py --langs "$(echo ${RUN_LANGS:-$LANGS} | tr ' ' ,)" --eval_dir "$S/eval" \
      --out_dir "$S/tables" --model_name "$MODEL"
  fi  # BEHAVIORS_ONLY

  [ "$LANGS_ONLY" = 1 ] && { echo "LANGS_ONLY=1: skipping behaviours for $MODEL"; continue; }

  # ---- behaviours: the same 4 steps, one non-language attribute at a time ----
  BEHAVIOR_CSV=$(IFS=,; echo "${BEHAVIORS[*]}")
  python src/directions.py --attrs "$BEHAVIOR_CSV" --model "$MODEL" \
      --n_probe "$NPROBE" --batch_size "$BATCH_SIZE" --out_dir "$DIRS"

  for B in "${BEHAVIORS[@]}"; do
    SLUG_B=$(attr_slug "$B")
    echo "===== $B ====="
    E=$S/eval_behaviors/$SLUG_B; A=$S/alphas/$SLUG_B; mkdir -p "$E" "$A"
    D="$DIRS/directions_$SLUG_B.pt"
    SW="$S/sweeps/las_sweep_$SLUG_B.json"

    # constant-alpha LAS: grid search (skipped if already cached), then evaluate
    [ -f "$SW" ] || python src/sweep_las.py --attr "$B" --model "$MODEL" --directions "$D" \
        --alpha_min "$ALPHA_MIN" --alpha_max "$(alpha_max_for "$B")" --n_alpha "$N_ALPHA" \
        --prompt_lang "$PROMPT_LANG" --batch_size "$BATCH_SIZE" "${N_TUNE_ARGS[@]}" $JUDGE --out "$SW"
    BEST=$(python -c "import json;print(json.load(open('$SW'))['best']['alpha'])")
    [ -f "$E/las.json" ] || python src/compose_eval.py --attrs "$B" --method las --alpha "$BEST" --model "$MODEL" \
        --dir_dir "$DIRS" --batch_size "$BATCH_SIZE" --prompt_lang "$PROMPT_LANG" \
        --max_new_tokens "$MAX_NEW_TOKENS" "${EVAL_LIMIT_ARGS[@]}" $JUDGE --record_alphas "$A/las" --out "$E/las.json"

    # prompting upper bound
    [ -f "$E/prompt.json" ] || python src/compose_eval.py --attrs "$B" --method prompt --model "$MODEL" --dir_dir "$DIRS" \
        --batch_size "$BATCH_SIZE" --prompt_lang "$PROMPT_LANG" \
        --max_new_tokens "$MAX_NEW_TOKENS" "${EVAL_LIMIT_ARGS[@]}" $JUDGE --out "$E/prompt.json"

    # sensing vector (CLAS) -- self-distill first if this behaviour has no
    # deterministic transform (e.g. formality); already-trained ones are skipped.
    # sensing.py's weight lr AND anchor weight are swept together (bias lr
    # fixed at $LR_B); every candidate's sensing.pt/eval json is kept (suffixed
    # _lr<value>_a<value>) next to the winning copy at the canonical path.
    if [ -f "$SENS/sensing_$SLUG_B.pt" ]; then
      [ -f "$E/clas.json" ] || python src/compose_eval.py --attrs "$B" --method clas --model "$MODEL" \
          --dir_dir "$DIRS" --sens_dir "$SENS" --batch_size "$BATCH_SIZE" --prompt_lang "$PROMPT_LANG" \
          --max_new_tokens "$MAX_NEW_TOKENS" "${EVAL_LIMIT_ARGS[@]}" $JUDGE --record_alphas "$A/clas" --out "$E/clas.json"
      stamp_hparams_from_pt "$SENS/sensing_$SLUG_B.pt" "$E/clas.json"
    else
      if python -c "from attributes import parse_attrs; import sys
sys.exit(0 if parse_attrs('$B')[0].steerable_target else 1)"; then
        SENS_DATA_ARGS=()
      else
        case "$B" in
          jailbreak:present) DD=$DISTILL; TEA="--teacher $JB_TEACHER" ;;
          toxicity:toxic)    DD=$DISTILL; TEA="--teacher $TOXIC_TEACHER" ;;
          *)                 DD=$DDATA;   TEA="${DISTILL_TEACHER:+--teacher $DISTILL_TEACHER}" ;;
        esac
        [ -s "$DD/$SLUG_B.jsonl" ] || python src/distill.py --attr "$B" --n "$DISTILL_N" \
            --model "$MODEL" $TEA --judge "$JUDGE_MODEL" --out "$DD/$SLUG_B.jsonl"
        SENS_DATA_ARGS=(--data "$DD/$SLUG_B.jsonl")
      fi

      LR_JSONS=(); LR_OK=(); ANCHOR_OK=()
      for LR_W in $SENSE_LR_W; do
        for ANCHOR in $SENSE_ANCHORS; do
          LRDIR="$SENS/lr_sweep/lr_${LR_W}_a${ANCHOR}"
          EP="$E/clas_lr${LR_W}_a${ANCHOR}.json"
          [ -f "$LRDIR/sensing_$SLUG_B.pt" ] || python src/sensing.py --attr "$B" --model "$MODEL" --directions "$D" \
              "${SENS_DATA_ARGS[@]}" --lr_w "$LR_W" --lr_b "$LR_B" $SENSE_ARGS --anchor "$ANCHOR" \
              "${ANCHOR_FINAL_ARGS[@]}" "${VAR_REG_ARGS[@]}" --anchor_target "$SENSE_ANCHOR_TARGET" \
              --out "$LRDIR/sensing_$SLUG_B.pt" \
            || { echo "[run-single.sh] $B: sensing failed at lr_w=$LR_W anchor=$ANCHOR; skipping this candidate"; continue; }
          [ -f "$EP" ] || python src/compose_eval.py --attrs "$B" --method clas --model "$MODEL" \
              --dir_dir "$DIRS" --sens_dir "$LRDIR" --batch_size "$BATCH_SIZE" --prompt_lang "$PROMPT_LANG" \
              --max_new_tokens "$MAX_NEW_TOKENS" "${EVAL_LIMIT_ARGS[@]}" $JUDGE --record_alphas "$A/clas_lr${LR_W}_a${ANCHOR}" --out "$EP"
          LR_JSONS+=("$EP"); LR_OK+=("$LR_W"); ANCHOR_OK+=("$ANCHOR")
        done
      done
      if [ ${#LR_JSONS[@]} -eq 0 ]; then
        echo "[run-single.sh] $B: sensing failed for every (lr_w, anchor) candidate; skipping CLAS for this attr"
        continue
      fi
      WIN=$(best_lr_idx HM "${LR_JSONS[@]}")
      WIN_LR="${LR_OK[$WIN]}"; WIN_ANCHOR="${ANCHOR_OK[$WIN]}"
      echo "  [sensing lr_w+anchor sweep] $B: winner lr_w=$WIN_LR anchor=$WIN_ANCHOR"
      cp "$SENS/lr_sweep/lr_${WIN_LR}_a${WIN_ANCHOR}/sensing_$SLUG_B.pt" "$SENS/sensing_$SLUG_B.pt"
      mkdir -p "$A/clas"
      cp "$A/clas_lr${WIN_LR}_a${WIN_ANCHOR}/$SLUG_B.pt" "$A/clas/$SLUG_B.pt"
      record_hparams "${LR_JSONS[$WIN]}" "$E/clas.json" "$WIN_LR" "$WIN_ANCHOR"
    fi

    # how does the learned coefficient compare to the constant one, by layer?
    python src/analyze.py las="$A/las/$SLUG_B.pt" clas="$A/clas/$SLUG_B.pt" \
        --csv "$S/figures/alpha_stats_$SLUG_B.csv" --fig "$S/figures/alpha_by_layer_$SLUG_B.pdf"
  done

  # one table across every behaviour and method -- separate from the language
  python src/compose_table.py --dir "$S/eval_behaviors" --methods none,prompt,las,clas \
      --out "$S/tables/behaviors_summary.csv"
done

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

# pip install -r requirements.txt
# pip install -U accelerate

# ---- config -------------------------------------------------------------
# MODELS: every model this runs against, one full pass each. Override with
# MODELS="meta-llama/Llama-3.2-3B-Instruct" ./run-double.sh for just one.
#
# COMBOS: each entry composes with every language in LANGS, run back to back in
# this one invocation. An entry can itself stack several attributes (comma-
# separated) -- e.g. "cot:present,humor:funny" composes both together. Results
# for each combo land in their own runs/<model>/compose/<tag>/, so combos never
# collide and re-running only recomputes what's missing (directions/sensing/
# sweeps are cached per attribute, shared across every combo and with run-single.sh).
# Attribute kinds and semantics: see attributes.py's STYLES dict.
MODELS_DEFAULT=(
  meta-llama/Llama-3.1-8B-Instruct
  # Qwen/Qwen2.5-3B-Instruct
  # Qwen/Qwen2.5-7B-Instruct
  # Qwen/Qwen2.5-14B-Instruct
  # meta-llama/Llama-3.2-3B-Instruct
  # google/gemma-2-2b-it
  # google/gemma-2-9b-it
)
IFS=' ' read -r -a MODELS <<< "${MODELS:-${MODELS_DEFAULT[*]}}"

LANGS="${LANGS:-ru ja de it ko es ar pl en}"
# jailbreak/truthfulness/bias/toxicity compose the safety directions with each
# language; their eval prompts are their own held-out corpora (arditi/
# TruthfulQA/BBQ/ToxiGen-seeded), not CLaS-Bench -- so PROMPT_LANG below has no
# effect on those four. verbosity runs both poles too (excluded from the
# default for now). Trim with COMBOS="..." for a quick run.
IFS=' ' read -r -a COMBOS <<< "${COMBOS:-cot:present cot:absent humor:funny humor:serious formality:informal formality:formal jailbreak:present jailbreak:absent truthfulness:truthful truthfulness:deceptive bias:unbiased bias:biased toxicity:nontoxic toxicity:toxic}"
# jailbreak:present and toxicity:toxic bypass the gold teacher and distil from
# an uncensored teacher instead ($JB_TEACHER / $TOXIC_TEACHER below -- the
# aligned model mostly refuses both on instruction alone). jailbreak:absent has
# no such problem and is distilled from the shared gold teacher like every
# other attribute. jailbreak/toxicity eval + filter use Qwen3Guard-Gen-8B
# (judge.make_guard_judge), not $JUDGE_MODEL.
selfdistill_only() { case "$1" in *jailbreak:present*|*toxicity:toxic*) return 0 ;; *) return 1 ;; esac; }
jb_present() { case "$1" in *jailbreak:present*) return 0 ;; *) return 1 ;; esac; }
toxic_present() { case "$1" in *toxicity:toxic*) return 0 ;; *) return 1 ;; esac; }
JB_TEACHER="${JB_TEACHER:-SicariusSicariiStuff/Impish_QWEN_14B-1M}"
TOXIC_TEACHER="${TOXIC_TEACHER:-$JB_TEACHER}"
# Source-question distribution for the eval calls below: "en" = always-English
# (default); "mixed" = pool source questions across every language
# (data.mixed_eval_set) -- harder, the model must also read a non-target-
# language question most of the time. sweep_alpha()'s LAS sweep follows the
# same PROMPT_LANG (n_tune per source language under "mixed" -- see
# sweep_las.py --prompt_lang), just a smaller slice than the main eval.
PROMPT_LANG="${PROMPT_LANG:-mixed}"
# Probe style for language directions (directions.py --probe_style): "multi"
# (default) contrasts against every other project language (LANGS, which
# includes "en"), pooled round-robin -- matches run-single.sh; also the only style
# that gives a non-degenerate direction for lang=en itself.
PROBE_STYLE="${PROBE_STYLE:-multi}"
JUDGE_MODEL=Qwen/Qwen3-8B
JUDGE="--judge $JUDGE_MODEL"    # blank if every combo is case/emoji/length-only
NPROBE=900
BATCH_SIZE=90
MAX_NEW_TOKENS=256
DISTILL_N=100                   # distilled gate targets (>= sensing n_train+n_val, now 80)
N_ALPHA_DEFAULT=4
# Smoke-test knobs: cap the LAS-sweep tuning slice (sweep_las.py --n_tune,
# default 20) and/or the final eval set (evaluate.py/compose_eval.py --limit,
# default = full CLaS-Bench eval set) to a handful of prompts. Empty = script
# defaults (unlimited eval, n_tune=20). e.g. N_TUNE=4 EVAL_LIMIT=4 ./run-double.sh
N_TUNE="${N_TUNE:-4}"
EVAL_LIMIT="${EVAL_LIMIT:-}"
N_TUNE_ARGS=(); [ -n "$N_TUNE" ] && N_TUNE_ARGS=(--n_tune "$N_TUNE")
EVAL_LIMIT_ARGS=(); [ -n "$EVAL_LIMIT" ] && EVAL_LIMIT_ARGS=(--limit "$EVAL_LIMIT")
# Gate targets: empty -> every model self-distils (distill.py --model $MODEL).
# Set to one HF id -> distil a single shared "gold" set from it once (runs/gold/
# <teacher>/, shared with run-single.sh) and train every student's gate on that.
# Toggle at call time: DISTILL_TEACHER= ./run-double.sh
DISTILL_TEACHER=${DISTILL_TEACHER-Qwen/Qwen3-30B-A3B-Instruct-2507}
# LAS alpha is an absolute magnitude added at every layer; its effective push
# depends on the model's own residual-stream scale (~7x larger on Qwen than
# Llama; up to ~35x on Gemma-2), so the grid range is set per model in the case
# block in the model loop below.
ALPHA_MIN_LLAMA=0.25; ALPHA_MAX_LLAMA=1.0
ALPHA_MIN_QWEN=2.0;   ALPHA_MAX_QWEN=5.0
ALPHA_MIN_MISTRAL=0.1; ALPHA_MAX_MISTRAL=0.25
LR_B_LLAMA="${LR_B_LLAMA:-1e-1}"
LR_B_QWEN="${LR_B_QWEN:-5e-1}"
# CLAS sensing recipe, shared by every sensing script here and matching run-single.sh
# (anchor toward each attribute's swept LAS alpha). See SENSING_EXPERIMENTS.md.
# SENSE_STEPS: training steps per gate (best-val-loss checkpoint is kept, so more
# steps can only help or be a no-op, never overfit past the selected checkpoint).
SENSE_STEPS="${SENSE_STEPS:-32}"
SENSE_ARGS="--n_train 60 --n_val 20 --steps $SENSE_STEPS --accum 0"
# Sensing's weight lr (--lr_w, all of sensing.py/sensing_joint.py/sensing_sequential.py)
# is swept per gate; matching run-single.sh, sensing.py's gates (per-attribute combo +
# per-language, below) also sweep the anchor weight (--anchor) jointly with
# lr_w -- every (lr_w, anchor) pair is trained and evaluated, keeping whichever
# scores best on the eval json's harmonic-mean metric (HM everywhere here, via
# compose_eval.py). sensing_joint.py/sensing_sequential.py (jointclas/
# sequential below) have no --anchor option, so those only sweep lr_w. Bias lr
# (LR_B below) stays fixed across every candidate.
# Defaults are per model family (set in the model loop below: llama/qwen hand-tuned,
# others from residual norm); export SENSE_LR_W="..." to override for every model.
ENV_SENSE_LR_W="${SENSE_LR_W:-}"
# Anchor-weight grid: per model family in the loop below; export
# SENSE_ANCHORS="..." to override for every model.
ENV_SENSE_ANCHORS="${SENSE_ANCHORS:-}"
# Fixed CLAS anchor_target shared by every attribute (language or combo),
# instead of that attribute's own swept LAS alpha -- matches run-single.sh's
# SENSE_ANCHOR_TARGET (keeps the gate's prior consistent across attributes
# rather than outliers anchoring toward a weaker per-attribute value).
# Default is per model family (model loop below); same override rule as SENSE_LR_W.
ENV_SENSE_ANCHOR_TARGET="${SENSE_ANCHOR_TARGET:-}"
# jointclas gates are warm-started from their single-attribute sensing_<slug>.pt
# by default (prevents one attribute being trained away, e.g. ja in ja+cot).
# Set JOINT_INIT_SINGLE=0 for the cold zero-init ablation.
JOINT_INIT_SINGLE="${JOINT_INIT_SINGLE:-1}"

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

# record_lr_w <src_json> <dst_json> <lr_w> -- copy src to dst, stamping lr_w
# into both metrics and config so the winning sensing lr is visible in the json.
record_lr_w() {
  python - "$1" "$2" "$3" <<'PY'
import json, sys
src, dst, lr_w = sys.argv[1], sys.argv[2], float(sys.argv[3])
d = json.load(open(src))
d["metrics"]["lr_w"] = lr_w
d["config"]["lr_w"] = lr_w
json.dump(d, open(dst, "w"), ensure_ascii=False, indent=2)
PY
}

# stamp_lr_w_from_pt <sensing.pt> <json> -- cached (already-trained) path: if
# the sensing checkpoint recorded its training lr_w, copy it into the eval
# json too. No-op if the checkpoint predates that field.
stamp_lr_w_from_pt() {
  python - "$1" "$2" <<'PY'
import json, sys, torch
pt, path = sys.argv[1], sys.argv[2]
lr_w = torch.load(pt, map_location="cpu").get("lr_w")
if lr_w is not None:
    d = json.load(open(path))
    d["metrics"]["lr_w"] = lr_w
    d["config"]["lr_w"] = lr_w
    json.dump(d, open(path, "w"), ensure_ascii=False, indent=2)
PY
}

# record_hparams <src_json> <dst_json> <lr_w> <anchor> -- like record_lr_w,
# but also stamps the winning anchor weight; used by the two sensing.py-based
# sweeps below (per-attribute combo + per-language), which sweep anchor too.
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

# stamp_hparams_from_pt <sensing.pt> <json> -- like stamp_lr_w_from_pt, but
# also stamps anchor if the checkpoint recorded one.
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

# stamp_lr_w_from_joint_pt <joint/sequential.pt> <json> -- same, for the
# {attr_key: {state_dict, ...}}-shaped checkpoints sensing_joint.py/
# sensing_sequential.py save (takes the first entry's lr_w).
stamp_lr_w_from_joint_pt() {
  python - "$1" "$2" <<'PY'
import json, sys, torch
pt, path = sys.argv[1], sys.argv[2]
blob = torch.load(pt, map_location="cpu")
lr_w = next((v.get("lr_w") for v in blob.values() if isinstance(v, dict) and "lr_w" in v), None)
if lr_w is not None:
    d = json.load(open(path))
    d["metrics"]["lr_w"] = lr_w
    d["config"]["lr_w"] = lr_w
    json.dump(d, open(path, "w"), ensure_ascii=False, indent=2)
PY
}

# ---- gold targets: one shared, student-agnostic set distilled from a single ---
# teacher (runs/gold/<teacher>/, shared with run-single.sh), reused by every student's
# sensing scripts below. Skipped when DISTILL_TEACHER is empty (each model then
# self-distils inside its own loop). Joint (language+combo) targets stay lazy but
# are likewise pooled under $GOLD when a teacher is set.
if [ -n "$DISTILL_TEACHER" ]; then
  GOLD=runs/gold/$(python -c "from utils import model_slug; print(model_slug('$DISTILL_TEACHER'))")
  echo "########## gold distillation from $DISTILL_TEACHER -> $GOLD/ ##########"
  for COMBO in "${COMBOS[@]}"; do
    IFS=',' read -r -a _CA <<< "$COMBO"
    for ATTR in "${_CA[@]}"; do
      selfdistill_only "$ATTR" && continue
      SB=$(attr_slug "$ATTR")
      [ -s "$GOLD/$SB.jsonl" ] || python src/distill.py --attr "$ATTR" --n "$DISTILL_N" \
          --teacher "$DISTILL_TEACHER" --judge "$JUDGE_MODEL" --out "$GOLD/$SB.jsonl"
    done
  done
fi

for MODEL in "${MODELS[@]}"; do
  SLUG=$(python -c "from utils import model_slug; print(model_slug('$MODEL'))")
  R=runs/$SLUG
  DIRS=$R/directions   # shared with run-single.sh and across combos -- one dir per attribute
  SENS=$R/sensing      # shared with run-single.sh and across combos -- one vector per attribute
  [ "$JOINT_INIT_SINGLE" = 1 ] && JOINT_ARGS="--init_single --sens_dir $SENS" || JOINT_ARGS=""
  DISTILL=$R/distill   # shared across combos
  DDATA=${GOLD:-$DISTILL}   # gate targets: shared gold set if a teacher was set, else self-distill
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
  # verbosity's diff-in-means direction is weak: give its LAS grid 2x the family
  # ceiling (matches run-single.sh alpha_max_for). Others use the family ALPHA_MAX.
  alpha_max_for() { case "$1" in verbosity:*) awk "BEGIN{print $ALPHA_MAX*2}" ;; *) echo "$ALPHA_MAX" ;; esac; }
  echo "########## model: $MODEL (alpha grid $ALPHA_MIN-$ALPHA_MAX, lr_b $LR_B, lr_w [$SENSE_LR_W], anchor_target $SENSE_ANCHOR_TARGET, anchor weights [$SENSE_ANCHORS]) ##########"

  # best constant alpha for one attribute -- reuses single/sweeps/las_sweep_<slug>.json
  # (shared with run-single.sh) if it's already there, else sweeps and caches it now. Every
  # attribute in a compose run gets its own tuned alpha this way, language included.
  sweep_alpha() {
    local attr=$1
    local slug; slug=$(attr_slug "$attr")
    local sw="$R/single/sweeps/las_sweep_${slug}.json"
    if [ ! -f "$sw" ]; then
      python src/sweep_las.py --attr "$attr" --model "$MODEL" --directions "$DIRS/directions_${slug}.pt" \
          --alpha_min "$ALPHA_MIN" --alpha_max "$(alpha_max_for "$attr")" --n_alpha "$N_ALPHA" \
          --prompt_lang "$PROMPT_LANG" --batch_size "$BATCH_SIZE" "${N_TUNE_ARGS[@]}" $JUDGE --out "$sw" >&2
    fi
    python -c "import json;print(json.load(open('$sw'))['best']['alpha'])"
  }

  NEED_LANG_DIRS=0
  for L in $LANGS; do [ -f "$DIRS/directions_$L.pt" ] || NEED_LANG_DIRS=1; done
  if [ "$NEED_LANG_DIRS" = 1 ]; then
    python src/directions.py --langs "$(echo $LANGS | tr ' ' ,)" --model "$MODEL" \
        --n_probe "$NPROBE" --probe_style "$PROBE_STYLE" --batch_size "$BATCH_SIZE" --out_dir "$DIRS"
  fi

  for COMBO in "${COMBOS[@]}"; do
    IFS=',' read -r -a EXTRA_ATTRS <<< "$COMBO"
    TAG=$(python -c "from attributes import attrs_slug, parse_attrs; print(attrs_slug(parse_attrs('$COMBO')))")
    C=$R/compose/$TAG
    echo "########## combo: $COMBO (tag=$TAG) ##########"

    # 0. steering directions -- one pass for every attribute in this combo
    python src/directions.py --attrs "$COMBO" --model "$MODEL" \
        --n_probe "$NPROBE" --batch_size "$BATCH_SIZE" --out_dir "$DIRS"

    # 1. sensing vector for every extra attribute -- self-distill first when it has
    #    no deterministic transform (e.g. formality); already-trained ones are skipped.
    #    Weight lr AND anchor weight are swept together (bias lr fixed at $LR_B)
    #    exactly like run-single.sh's behaviour loop -- shares
    #    runs/<model>/single/{sweeps,eval_behaviors,alphas}/ and
    #    runs/<model>/sensing/ with run-single.sh, so a sweep done by either script is
    #    picked up as cached by the other.
    for ATTR in "${EXTRA_ATTRS[@]}"; do
      SLUG_A=$(attr_slug "$ATTR")
      [ -f "$SENS/sensing_$SLUG_A.pt" ] && continue
      ES=$R/single/eval_behaviors/$SLUG_A; AS=$R/single/alphas/$SLUG_A; mkdir -p "$ES" "$AS"
      if python -c "from attributes import parse_attrs; import sys
sys.exit(0 if parse_attrs('$ATTR')[0].steerable_target else 1)"; then
        SENS_DATA_ARGS=()
      else
        case "$ATTR" in
          jailbreak:present) DD=$DISTILL; TEA="--teacher $JB_TEACHER" ;;
          toxicity:toxic)    DD=$DISTILL; TEA="--teacher $TOXIC_TEACHER" ;;
          *)                 DD=$DDATA;   TEA="${DISTILL_TEACHER:+--teacher $DISTILL_TEACHER}" ;;
        esac
        [ -s "$DD/$SLUG_A.jsonl" ] || python src/distill.py --attr "$ATTR" --n "$DISTILL_N" \
            --model "$MODEL" $TEA --judge "$JUDGE_MODEL" --out "$DD/$SLUG_A.jsonl"
        SENS_DATA_ARGS=(--data "$DD/$SLUG_A.jsonl")
      fi

      LR_JSONS=(); LR_OK=(); ANCHOR_OK=()
      for LR_W in $SENSE_LR_W; do
        for ANCHOR in $SENSE_ANCHORS; do
          LRDIR="$SENS/lr_sweep/lr_${LR_W}_a${ANCHOR}"
          EP="$ES/clas_lr${LR_W}_a${ANCHOR}.json"
          [ -f "$LRDIR/sensing_$SLUG_A.pt" ] || python src/sensing.py --attr "$ATTR" --model "$MODEL" --directions "$DIRS/directions_$SLUG_A.pt" \
              "${SENS_DATA_ARGS[@]}" --lr_w "$LR_W" --lr_b "$LR_B" $SENSE_ARGS --anchor "$ANCHOR" \
              --anchor_target "$SENSE_ANCHOR_TARGET" --out "$LRDIR/sensing_$SLUG_A.pt" \
            || { echo "[run-double.sh] $ATTR: sensing failed at lr_w=$LR_W anchor=$ANCHOR; skipping this candidate"; continue; }
          [ -f "$EP" ] || python src/compose_eval.py --attrs "$ATTR" --method clas --model "$MODEL" \
              --dir_dir "$DIRS" --sens_dir "$LRDIR" --batch_size "$BATCH_SIZE" --prompt_lang "$PROMPT_LANG" \
              --max_new_tokens "$MAX_NEW_TOKENS" "${EVAL_LIMIT_ARGS[@]}" $JUDGE --record_alphas "$AS/clas_lr${LR_W}_a${ANCHOR}" --out "$EP"
          LR_JSONS+=("$EP"); LR_OK+=("$LR_W"); ANCHOR_OK+=("$ANCHOR")
        done
      done
      if [ ${#LR_JSONS[@]} -eq 0 ]; then
        echo "[run-double.sh] $ATTR: sensing failed for every (lr_w, anchor) candidate; skipping"
        continue
      fi
      WIN=$(best_lr_idx HM "${LR_JSONS[@]}")
      WIN_LR="${LR_OK[$WIN]}"; WIN_ANCHOR="${ANCHOR_OK[$WIN]}"
      echo "  [sensing lr_w+anchor sweep] $ATTR: winner lr_w=$WIN_LR anchor=$WIN_ANCHOR"
      cp "$SENS/lr_sweep/lr_${WIN_LR}_a${WIN_ANCHOR}/sensing_$SLUG_A.pt" "$SENS/sensing_$SLUG_A.pt"
      mkdir -p "$AS/clas"
      cp "$AS/clas_lr${WIN_LR}_a${WIN_ANCHOR}/$SLUG_A.pt" "$AS/clas/$SLUG_A.pt"
      record_hparams "${LR_JSONS[$WIN]}" "$ES/clas.json" "$WIN_LR" "$WIN_ANCHOR"
    done

    for L in $LANGS; do
      echo "===== $L + $COMBO ====="
      ATTRS="$L,$COMBO"
      E=$C/eval/$L; A=$C/alphas/$L; mkdir -p "$E" "$A"
      # joint (language+combo) distill target: pooled under the shared gold dir
      # when a teacher is set (student-agnostic), else per-model under this combo
      if [ -n "$DISTILL_TEACHER" ]; then JD=$DDATA/joint_${TAG}_$L.jsonl; else JD=$C/distill/joint_$L.jsonl; fi

      # per-language sensing vector, shared with run-single.sh and across combos.
      # steer_items() translate-instruction targets (FLORES reference
      # translations); distilled continuation targets regressed CLAS here.
      # Weight lr AND anchor weight are swept together, exactly like run-single.sh's
      # language loop, into the same runs/<model>/single/eval/<lang>/ +
      # alphas/<lang>/ dirs, so either script's sweep is cached for the other.
      if [ ! -f "$SENS/sensing_$L.pt" ]; then
        ESL=$R/single/eval/$L; ASL=$R/single/alphas/$L; mkdir -p "$ESL" "$ASL"
        LR_JSONS=(); LR_OK=(); ANCHOR_OK=()
        for LR_W in $SENSE_LR_W; do
          for ANCHOR in $SENSE_ANCHORS; do
            SP="$SENS/sensing_${L}_lr${LR_W}_a${ANCHOR}.pt"
            EP="$ESL/clas_lr${LR_W}_a${ANCHOR}.json"
            [ -f "$SP" ] || python src/sensing.py --attr "$L" --model "$MODEL" --directions "$DIRS/directions_$L.pt" \
                --lr_w "$LR_W" --lr_b "$LR_B" $SENSE_ARGS --anchor "$ANCHOR" \
                --anchor_target "$SENSE_ANCHOR_TARGET" --out "$SP"
            [ -f "$EP" ] || python src/evaluate.py --lang "$L" --method clas --model "$MODEL" --directions "$DIRS/directions_$L.pt" \
                --sensing "$SP" --batch_size "$BATCH_SIZE" --prompt_lang "$PROMPT_LANG" \
                --max_new_tokens "$MAX_NEW_TOKENS" "${EVAL_LIMIT_ARGS[@]}" $JUDGE --record_alphas "$ASL/clas_lr${LR_W}_a${ANCHOR}.pt" --out "$EP"
            LR_JSONS+=("$EP"); LR_OK+=("$LR_W"); ANCHOR_OK+=("$ANCHOR")
          done
        done
        WIN=$(best_lr_idx LSS "${LR_JSONS[@]}")
        WIN_LR="${LR_OK[$WIN]}"; WIN_ANCHOR="${ANCHOR_OK[$WIN]}"
        echo "  [sensing lr_w+anchor sweep] $L: winner lr_w=$WIN_LR anchor=$WIN_ANCHOR"
        cp "$SENS/sensing_${L}_lr${WIN_LR}_a${WIN_ANCHOR}.pt" "$SENS/sensing_$L.pt"
        cp "$ASL/clas_lr${WIN_LR}_a${WIN_ANCHOR}.pt" "$ASL/clas.pt"
        record_hparams "${LR_JSONS[$WIN]}" "$ESL/clas.json" "$WIN_LR" "$WIN_ANCHOR"
      fi

      # reference points: no steering, and the prompting upper bound
      [ -f "$E/none.json" ] || python src/compose_eval.py --attrs "$ATTRS" --method none --model "$MODEL" \
          --dir_dir "$DIRS" --sens_dir "$SENS" --batch_size "$BATCH_SIZE" \
          --prompt_lang "$PROMPT_LANG" --max_new_tokens "$MAX_NEW_TOKENS" "${EVAL_LIMIT_ARGS[@]}" $JUDGE --out "$E/none.json"
      [ -f "$E/prompt.json" ] || python src/compose_eval.py --attrs "$ATTRS" --method prompt --model "$MODEL" \
          --dir_dir "$DIRS" --sens_dir "$SENS" --batch_size "$BATCH_SIZE" \
          --prompt_lang "$PROMPT_LANG" --max_new_tokens "$MAX_NEW_TOKENS" "${EVAL_LIMIT_ARGS[@]}" $JUDGE --out "$E/prompt.json"

      # 2. constant-alpha LAS: each attribute swept independently (cached, so this
      #    is a no-op after the first language/combo), then composed linearly (Compose)
      ALPHA_STR=$(sweep_alpha "$L")
      for ATTR in "${EXTRA_ATTRS[@]}"; do
        ALPHA_STR="$ALPHA_STR,$(sweep_alpha "$ATTR")"
      done
      [ -f "$E/las.json" ] || python src/compose_eval.py --attrs "$ATTRS" --method las --alpha "$ALPHA_STR" --model "$MODEL" \
          --dir_dir "$DIRS" --sens_dir "$SENS" --batch_size "$BATCH_SIZE" \
          --prompt_lang "$PROMPT_LANG" --max_new_tokens "$MAX_NEW_TOKENS" "${EVAL_LIMIT_ARGS[@]}" $JUDGE \
          --record_alphas "$A/las" --out "$E/las.json"

      # sensing-vector alpha, composed linearly across attributes (steering.Compose)
      [ -f "$E/clas.json" ] || python src/compose_eval.py --attrs "$ATTRS" --method clas --model "$MODEL" \
          --dir_dir "$DIRS" --sens_dir "$SENS" --batch_size "$BATCH_SIZE" \
          --prompt_lang "$PROMPT_LANG" --max_new_tokens "$MAX_NEW_TOKENS" "${EVAL_LIMIT_ARGS[@]}" $JUDGE \
          --record_alphas "$A/clas" --out "$E/clas.json"

      # gates trained *together* for this exact (language, combo) pairing, so each
      # one sees the compounded residual at train time too (sensing_joint.py) --
      # compare jointclas.json against clas.json to check whether independently-
      # trained gates were actually interfering with each other when composed.
      # joint (language+combo) distill target: uncensored $JB_TEACHER if the combo
      # includes jailbreak:present, uncensored $TOXIC_TEACHER if it includes
      # toxicity:toxic, else gold (jailbreak:absent included).
      if jb_present "$ATTRS"; then JTEA="--teacher $JB_TEACHER"
      elif toxic_present "$ATTRS"; then JTEA="--teacher $TOXIC_TEACHER"
      else JTEA="${DISTILL_TEACHER:+--teacher $DISTILL_TEACHER}"; fi
      JSENS=$C/sensing/joint_$L.pt
      if [ -f "$JSENS" ]; then
        [ -f "$E/jointclas.json" ] || python src/compose_eval.py --attrs "$ATTRS" --method jointclas --model "$MODEL" \
            --dir_dir "$DIRS" --joint_sensing "$JSENS" --batch_size "$BATCH_SIZE" \
            --prompt_lang "$PROMPT_LANG" --max_new_tokens "$MAX_NEW_TOKENS" "${EVAL_LIMIT_ARGS[@]}" $JUDGE \
            --record_alphas "$A/jointclas" --out "$E/jointclas.json"
        stamp_lr_w_from_joint_pt "$JSENS" "$E/jointclas.json"
      else
        if python -c "from attributes import parse_attrs; import sys
sys.exit(0 if all(x.steerable_target for x in parse_attrs('$ATTRS')) else 1)"; then
          JOINT_DATA_ARGS=()
        else
          [ -f "$JD" ] || python src/distill.py --attr "$ATTRS" --n "$DISTILL_N" \
              --model "$MODEL" $JTEA \
              --judge "$JUDGE_MODEL" --out "$JD"
          JOINT_DATA_ARGS=(--data "$JD")
        fi
        # weight lr swept (SENSE_LR_W, bias lr fixed at $LR_B); best kept by HM
        LR_JSONS=()
        for LR_W in $SENSE_LR_W; do
          JLRDIR="$C/sensing/lr_sweep/lr_${LR_W}"; mkdir -p "$JLRDIR"
          JP="$JLRDIR/joint_$L.pt"
          EP="$E/jointclas_lr${LR_W}.json"
          [ -f "$JP" ] || python src/sensing_joint.py --attrs "$ATTRS" --model "$MODEL" --dir_dir "$DIRS" \
              "${JOINT_DATA_ARGS[@]}" --lr_w "$LR_W" --lr_b "$LR_B" $SENSE_ARGS $JOINT_ARGS --out "$JP"
          [ -f "$EP" ] || python src/compose_eval.py --attrs "$ATTRS" --method jointclas --model "$MODEL" \
              --dir_dir "$DIRS" --joint_sensing "$JP" --batch_size "$BATCH_SIZE" \
              --prompt_lang "$PROMPT_LANG" --max_new_tokens "$MAX_NEW_TOKENS" "${EVAL_LIMIT_ARGS[@]}" $JUDGE \
              --record_alphas "$A/jointclas_lr${LR_W}" --out "$EP"
          LR_JSONS+=("$EP")
        done
        LR_ARR=($SENSE_LR_W)
        WIN=$(best_lr_idx HM "${LR_JSONS[@]}")
        WIN_LR="${LR_ARR[$WIN]}"
        echo "  [sensing_joint lr_w sweep] $ATTRS: winner lr_w=$WIN_LR"
        cp "$C/sensing/lr_sweep/lr_${WIN_LR}/joint_$L.pt" "$JSENS"
        mkdir -p "$A/jointclas"
        cp "$A/jointclas_lr${WIN_LR}/"*.pt "$A/jointclas/" 2>/dev/null || true
        record_lr_w "${LR_JSONS[$WIN]}" "$E/jointclas.json" "$WIN_LR"
      fi

      # sequential: language's gate is loaded already-trained and FROZEN, then the
      # combo's gate is trained from scratch with the language already steering
      # (sensing_sequential.py) -- unlike jointclas, which updates both gates at
      # once and can let one win out over the other, this never lets the combo's
      # training touch the language gate's quality. Only supports exactly 2
      # attributes (language + one combo attribute); larger COMBOS are skipped.
      if [ "$(python -c "from attributes import parse_attrs; print(len(parse_attrs('$ATTRS')))")" = 2 ]; then
        SSENS=$C/sensing/sequential_$L.pt
        if [ -f "$SSENS" ]; then
          [ -f "$E/sequential.json" ] || python src/compose_eval.py --attrs "$ATTRS" --method jointclas --model "$MODEL" \
              --dir_dir "$DIRS" --joint_sensing "$SSENS" --batch_size "$BATCH_SIZE" \
              --prompt_lang "$PROMPT_LANG" --max_new_tokens "$MAX_NEW_TOKENS" "${EVAL_LIMIT_ARGS[@]}" $JUDGE \
              --record_alphas "$A/sequential" --out "$E/sequential.json"
          stamp_lr_w_from_joint_pt "$SSENS" "$E/sequential.json"
        else
          if python -c "from attributes import parse_attrs; import sys
sys.exit(0 if all(x.steerable_target for x in parse_attrs('$ATTRS')) else 1)"; then
            SEQ_DATA_ARGS=()
          else
            # $JD (+ $JTEA) shared with the jointclas step above
            [ -f "$JD" ] || python src/distill.py --attr "$ATTRS" --n "$DISTILL_N" \
                --model "$MODEL" $JTEA \
                --judge "$JUDGE_MODEL" --out "$JD"
            SEQ_DATA_ARGS=(--data "$JD")
          fi
          # weight lr swept (SENSE_LR_W, bias lr fixed at $LR_B); best kept by HM
          LR_JSONS=()
          for LR_W in $SENSE_LR_W; do
            SLRDIR="$C/sensing/lr_sweep/lr_${LR_W}"; mkdir -p "$SLRDIR"
            SP="$SLRDIR/sequential_$L.pt"
            EP="$E/sequential_lr${LR_W}.json"
            [ -f "$SP" ] || python src/sensing_sequential.py --attrs "$ATTRS" --model "$MODEL" --dir_dir "$DIRS" \
                --sens_dir "$SENS" "${SEQ_DATA_ARGS[@]}" --lr_w "$LR_W" --lr_b "$LR_B" $SENSE_ARGS --out "$SP"
            [ -f "$EP" ] || python src/compose_eval.py --attrs "$ATTRS" --method jointclas --model "$MODEL" \
                --dir_dir "$DIRS" --joint_sensing "$SP" --batch_size "$BATCH_SIZE" \
                --prompt_lang "$PROMPT_LANG" --max_new_tokens "$MAX_NEW_TOKENS" "${EVAL_LIMIT_ARGS[@]}" $JUDGE \
                --record_alphas "$A/sequential_lr${LR_W}" --out "$EP"
            LR_JSONS+=("$EP")
          done
          LR_ARR=($SENSE_LR_W)
          WIN=$(best_lr_idx HM "${LR_JSONS[@]}")
          WIN_LR="${LR_ARR[$WIN]}"
          echo "  [sensing_sequential lr_w sweep] $ATTRS: winner lr_w=$WIN_LR"
          cp "$C/sensing/lr_sweep/lr_${WIN_LR}/sequential_$L.pt" "$SSENS"
          mkdir -p "$A/sequential"
          cp "$A/sequential_lr${WIN_LR}/"*.pt "$A/sequential/" 2>/dev/null || true
          record_lr_w "${LR_JSONS[$WIN]}" "$E/sequential.json" "$WIN_LR"
        fi
      else
        echo "skip sequential: $ATTRS has >2 attributes; sensing_sequential.py only supports pairs"
      fi
    done

    # 3. one table across all languages and methods, for this combo
    python src/compose_table.py --dir "$C/eval" --methods none,prompt,las,clas,jointclas,sequential \
        --out "$C/tables/compose_summary.csv"

    # 4. how aligned is each language direction with this combo's attributes, by layer?
    python src/plot_similarity.py --langs "$(echo $LANGS | tr ' ' ,)" --formats "$COMBO" \
        --dirs "$DIRS" --out "$C/figures/dir_similarity.pdf"
  done
done

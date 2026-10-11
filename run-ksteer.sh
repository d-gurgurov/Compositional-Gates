#!/bin/bash
set -euo pipefail
export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token")}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

# K-Steering baseline over the same LANGS x COMBOS matrix run-double.sh already
# evaluated with LAS/CLAS: for each combo, sweep_ksteer.py picks alpha by HM
# on a held-out slice (cached under $C/sweeps/), then k_steer.py evaluates the
# full set at that alpha into $C/eval/$L/k-steer.json -- same two-step split
# as sweep_las.py -> compose_eval.py, and the same file layout, so this drops
# in next to las.json/clas.json for comparison. Resumable: skip a combo whose
# k-steer.json already exists. COMBOS entries are N-ary, same convention as
# run-double.sh: a single-token entry (default) composes with the language
# into a double (2-attribute) combo; a comma-joined entry (e.g.
# "cot:present,jailbreak:present") composes into a triple (3-attribute)
# combo, matching run-triple.sh's own COMBOS.

MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
SLUG=$(python -c "from utils import model_slug; print(model_slug('$MODEL'))")
LANGS="${LANGS:-ru ja de it ko es ar pl en}"
IFS=' ' read -r -a COMBOS <<< "${COMBOS:-cot:present cot:absent humor:funny humor:serious formality:informal formality:formal jailbreak:present jailbreak:absent truthfulness:truthful truthfulness:deceptive bias:unbiased bias:biased toxicity:nontoxic toxicity:toxic}"

JUDGE_MODEL=Qwen/Qwen3-8B
PROMPT_LANG="${PROMPT_LANG:-mixed}"
BATCH_SIZE="${BATCH_SIZE:-90}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
N_ALPHA="${N_ALPHA:-12}"  # log-spaced (sweep_ksteer.py)
N_TUNE="${N_TUNE:-4}"
N_PROBE="${N_PROBE:-900}"  # match run-single.sh/run-double.sh's NPROBE for directions/CLAS

# K-Steer's gradient direction doesn't share LAS's fixed mean-diff vector's
# magnitude-to-effect relationship, so its sweet spot can sit well outside
# LAS's own tuned window (confirmed empirically: Llama's LAS range 0.25-1.0
# happened to bracket it, but Mistral's 0.1-0.25 gave HM=0 everywhere, and
# Aya's 0.25-1.0 was flat/too-weak with no collapse in range). Ranges below
# are 0.2x-4x each family's own LAS range in run-single.sh, wide enough that the
# log-spaced sweep can find wherever K-Steer's own window actually is.
ENV_ALPHA_MIN="${ALPHA_MIN:-}"; ENV_ALPHA_MAX="${ALPHA_MAX:-}"
case "$SLUG" in
  llama*|aya*)     FAM_ALPHA_MIN=0.05; FAM_ALPHA_MAX=4.0 ;;
  mistral*)        FAM_ALPHA_MIN=0.02; FAM_ALPHA_MAX=1.0 ;;
  qwen*)           FAM_ALPHA_MIN=0.2;  FAM_ALPHA_MAX=10.0 ;;
  gemma-2-2b*)     FAM_ALPHA_MIN=0.5;  FAM_ALPHA_MAX=64.0 ;;
  gemma-2-9b*)     FAM_ALPHA_MIN=0.5;  FAM_ALPHA_MAX=64.0 ;;
  *) echo "no hand-set alpha range for $SLUG: add a case (base it on run-single.sh's own LAS range for this family, 0.2x-4x)" >&2; exit 1 ;;
esac
ALPHA_MIN="${ENV_ALPHA_MIN:-$FAM_ALPHA_MIN}"
ALPHA_MAX="${ENV_ALPHA_MAX:-$FAM_ALPHA_MAX}"

for COMBO in "${COMBOS[@]}"; do
  SLUG_C=$(python -c "from attributes import attrs_slug, parse_attrs; print(attrs_slug(parse_attrs('$COMBO')))")
  C=runs/$SLUG/compose/$SLUG_C
  SW=$C/sweeps
  mkdir -p "$SW"
  for L in $LANGS; do
    ATTRS="$L,$COMBO"
    E=$C/eval/$L
    mkdir -p "$E"
    SWJ="$SW/ksteer_${L}.json"
    [ -f "$SWJ" ] || python src/sweep_ksteer.py --attrs "$ATTRS" --model "$MODEL" --n_probe "$N_PROBE" \
        --alpha_min "$ALPHA_MIN" --alpha_max "$ALPHA_MAX" --n_alpha "$N_ALPHA" --n_tune "$N_TUNE" \
        --prompt_lang "$PROMPT_LANG" --batch_size "$BATCH_SIZE" --judge "$JUDGE_MODEL" --out "$SWJ"
    BEST=$(python -c "import json;print(json.load(open('$SWJ'))['best']['alpha'])")
    [ -f "$E/k-steer.json" ] || python src/k_steer.py --attrs "$ATTRS" --model "$MODEL" --alpha "$BEST" \
        --n_probe "$N_PROBE" --prompt_lang "$PROMPT_LANG" --batch_size "$BATCH_SIZE" --max_new_tokens "$MAX_NEW_TOKENS" \
        --judge "$JUDGE_MODEL" --out "$E/k-steer.json"
    echo "===== $COMBO / $L done: alpha=$BEST ====="
  done
done

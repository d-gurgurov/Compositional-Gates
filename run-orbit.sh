#!/bin/bash
set -euo pipefail
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token")}"

# ORBIT baseline for one model over every behaviour (or BEHAVS-style comma-joined
# multi-attribute combo, e.g. "cot:present,jailbreak:present" for the triples
# campaign) and trained language. Per combo: global plane (mean b1), gated boost
# calibrated on the tuning slice, plus rotation-only and constant boosts. Outputs:
# runs/<model>/compose/<combo-slug>/orbit/<language>.json, <combo-slug> being
# attrs_slug() of the combo (e.g. "cot_present+jailbreak_present" for a triple),
# matching run-double.sh's TAG convention so a triple never collides with its pair's
# directory. Combos with an existing output are skipped, so a job cut short by its
# time limit can be resubmitted. BEHAVS entries are N-ary: a single-token
# entry (e.g. "cot:present") composes with the language into a double
# (2-attribute) combo -- the default, matching run-double.sh's own BEHAVIOURS;
# a comma-joined entry (e.g. "cot:present,jailbreak:present") composes into a
# triple (3-attribute) combo -- matching run-triple.sh's COMBOS. Usage:
#   MODEL=meta-llama/Llama-3.1-8B-Instruct ./run-orbit.sh                              # double (default)
#   MODEL=... BEHAVS="cot:present,jailbreak:present cot:present,truthfulness:truthful" ./run-orbit.sh  # triple

MODEL="${MODEL:?set MODEL to a Hugging Face model id}"
LANGS="${LANGS:-ru ja de it ko es ar pl en}"
BEHAVS="${BEHAVS:-cot:present cot:absent formality:formal formality:informal humor:funny humor:serious jailbreak:present jailbreak:absent truthfulness:truthful truthfulness:deceptive bias:unbiased bias:biased toxicity:nontoxic toxicity:toxic}"
JUDGE_MODEL=Qwen/Qwen3-8B
FIXED_ALPHAS="${FIXED_ALPHAS:-0.1,1.0}"

SLUG=$(python -c "from utils import model_slug; print(model_slug('$MODEL'))")
for BEHAV in $BEHAVS; do
  SLUG_C=$(python -c "from attributes import attrs_slug, parse_attrs; print(attrs_slug(parse_attrs('$BEHAV')))")
  OUT_DIR=runs/$SLUG/compose/$SLUG_C/orbit
  mkdir -p "$OUT_DIR"
  for L in $LANGS; do
    OUT="$OUT_DIR/$L.json"
    [ -f "$OUT" ] || python src/orbit.py --attrs "$L,$BEHAV" --model "$MODEL" \
        --plane global --global_b1 mean --delta_balance module_median \
        --fixed_alphas "$FIXED_ALPHAS" --n_probe 900 --max_new_tokens 256 \
        --judge "$JUDGE_MODEL" --out "$OUT"
    echo "===== $BEHAV / $L done ====="
  done
done

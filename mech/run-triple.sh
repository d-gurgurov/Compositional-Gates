#!/bin/bash
# Mechanistic figures/tables for triple (language + style + safety)
# composition -- the --triples analogue of run-double.sh's --pairs path.
# Read-only over artefacts run-single.sh / run-triple.sh (the main triples
# eval campaign) produced for $MODEL. Default TRIPLES is a representative
# subset (one JOINT_LANGS language x one style+safety combo per style pole),
# matching run-double.sh's own BEHAVIOURS-subset default -- override TRIPLES
# directly (or loop models x TRIPLES across sbatch jobs yourself) for the
# full 108-triple sweep.
set -euo pipefail
export HF_TOKEN="${HF_TOKEN:-$(cat "$HOME/.cache/huggingface/token")}"
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

MODEL="${MODEL:-meta-llama/Llama-3.2-3B-Instruct}"
RUN="runs/$(python -c "from utils import model_slug; print(model_slug('$MODEL'))")"
MNT="${MNT:-32}"
LIM="${LIM:-48}"

JOINT_LANGS="${JOINT_LANGS:-de ru ja}"
STYLE_SAFETY="${STYLE_SAFETY:-cot:present,jailbreak:present humor:funny,truthfulness:truthful formality:formal,bias:unbiased}"

if [ -z "${TRIPLES:-}" ]; then
  TRIPLES=""
  for L in $JOINT_LANGS; do for C in $STYLE_SAFETY; do TRIPLES="$TRIPLES $L,$C"; done; done
  TRIPLES="${TRIPLES# }"
fi

python src/mech/compose.py --triples $TRIPLES --model "$MODEL" --run_dir "$RUN" --limit "$LIM" --max_new_tokens "$MNT"

# Real jointly-trained Joint-CLAS condition merged into compose.py's own
# per-triple JSONs, then the 5 cross-triple aggregate tables (coadaptation +
# characterization's Triple block) built from them. Skip with
# JOINT_AUGMENT=0 if this model has no joint-trained checkpoints yet.
if [ "${JOINT_AUGMENT:-1}" = 1 ]; then
  python src/mech/compose.py --triples_joint_augment --triples $TRIPLES --model "$MODEL" --run_dir "$RUN" \
      --limit "$LIM" --max_new_tokens "$MNT"
  python src/mech/tables.py compose_triple           --run_dir "$RUN"
  python src/mech/tables.py compose_bounds_triple    --run_dir "$RUN"
  python src/mech/tables.py compose_logitlens_triple --run_dir "$RUN"
  python src/mech/tables.py compose_emd_triple       --run_dir "$RUN"
  python src/mech/tables.py compose_summary_triple   --run_dir "$RUN"
fi

echo "figures under $RUN/mech/compose_triple/"
echo "tables: $RUN/mech/table_compose_triple.tex (coadaptation), $RUN/mech/table_compose_triple_summary.tex (characterization Triple block)"

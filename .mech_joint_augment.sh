#!/bin/bash
# Adds the real Joint-CLAS condition to all 126 (language, behaviour) pairs'
# already-saved compose bounds/logitlens/EMD JSONs (mech/compose.py's
# --joint_augment, see joint_pair_augment), then regenerates the compose
# aggregation tables (mech/tables.py's compose_bounds/compose_logitlens/
# compose_emd/compose_summary) with the correct per-model last-5-layers
# KL_FROM_LAYER so the Comp. block matches the Single block's own convention.
# MODEL / RUN / KL_FROM_LAYER must be exported by the caller.
set -euo pipefail
export HF_TOKEN=$(cat /hf_cache/token)
cd /fscratch/dgurgurov/comp-gates

LANGS="de es it ja ko ru ar pl en"
BEHAVIOURS="cot:present cot:absent formality:informal formality:formal humor:funny humor:serious jailbreak:present jailbreak:absent truthfulness:truthful truthfulness:deceptive bias:unbiased bias:biased toxicity:nontoxic toxicity:toxic"
PAIRS=""
for L in $LANGS; do for B in $BEHAVIOURS; do PAIRS="$PAIRS $L,$B"; done; done

echo "===== mech/compose.py --joint_augment: $MODEL (126 pairs) ====="
python mech/compose.py --joint_augment --pairs $PAIRS --model "$MODEL" --run_dir "$RUN" --limit 48 --max_new_tokens 32

echo "===== mech/tables.py compose_bounds/logitlens/emd/summary: $MODEL ====="
python mech/tables.py compose_bounds --run_dir "$RUN"
python mech/tables.py compose_logitlens --run_dir "$RUN" --from_layer "$KL_FROM_LAYER"
python mech/tables.py compose_emd --run_dir "$RUN"
python mech/tables.py compose_summary --run_dir "$RUN" --from_layer "$KL_FROM_LAYER"

echo "done: $RUN/mech/table_compose_summary.tex"

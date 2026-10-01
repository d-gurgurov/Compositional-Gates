#!/bin/bash
# Full 9-language x 14-behaviour (126-pair) sweep of mech/compose.py's
# run_pair -- bounds_pair, logitlens_pair, and the gate-composition/
# interference analysis (CAA vs. CLAS-separate vs. Joint-CLAS), skipping
# subspace_geometry (--no_subspace, the most expensive single piece, not
# needed for the interference story). MODEL_ID must be exported by the
# caller (sbatch --export/--container-env).
set -euo pipefail
export HF_TOKEN=$(cat /hf_cache/token)
cd /fscratch/dgurgurov/comp-gates

LANGS="de es it ru ja ko ar pl en"
BEHS="cot:present cot:absent humor:funny humor:serious formality:informal formality:formal \
jailbreak:present jailbreak:absent truthfulness:truthful truthfulness:deceptive \
bias:unbiased bias:biased toxicity:nontoxic toxicity:toxic"

PAIRS=()
for b in $BEHS; do
  for l in $LANGS; do
    PAIRS+=("$l,$b")
  done
done
echo "${#PAIRS[@]} pairs"

python mech/compose.py --pairs "${PAIRS[@]}" --model "$MODEL_ID" \
    --limit 48 --max_new_tokens 32 --batch_size 48 --no_subspace

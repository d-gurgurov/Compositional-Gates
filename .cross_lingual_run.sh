#!/bin/bash
# One job per model: loops over all 7 unseen input languages internally
# (model/judge loaded once), running cross_lingual_eval.py's full
# single-behaviour + composition grid under each.
# MODEL / RUN must be exported by the caller.
set -euo pipefail
export HF_TOKEN=$(cat /hf_cache/token)
cd /fscratch/dgurgurov/comp-gates
python3 cross_lingual_eval.py --model "$MODEL" --run_dir "$RUN" \
  --prompt_lang zh pt hi fr cz el no --limit 10
echo "done: $RUN/cross_lingual/"

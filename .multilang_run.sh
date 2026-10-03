#!/bin/bash
# Second cross-lingual input-language setting: refit the 9 trained languages'
# directions with the 7 unseen input languages folded into the diff-of-means
# negative pool, then re-run the composition eval reusing the existing
# trained gates unchanged. MODEL / RUN must be exported by the caller.
set -euo pipefail
export HF_TOKEN=$(cat /hf_cache/token)
cd /fscratch/dgurgurov/comp-gates

echo "===== directions_multilang.py: $MODEL ====="
python3 directions_multilang.py --model "$MODEL" --run_dir "$RUN" \
  --langs de,ja,ru,ko,es,it,ar,pl,en

echo "===== cross_lingual_eval_multilang.py: $MODEL ====="
python3 cross_lingual_eval_multilang.py --model "$MODEL" --run_dir "$RUN" \
  --prompt_lang zh pt hi fr cz el no --limit 10

echo "done: $RUN/cross_lingual_multilang/"

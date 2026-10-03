#!/bin/bash
set -euo pipefail
export HF_TOKEN=$(cat /hf_cache/token)
cd /fscratch/dgurgurov/comp-gates
python3 -c "
from huggingface_hub import HfApi
api = HfApi()
files = api.list_repo_files('DGurgurov/CLaS-Bench', repo_type='dataset')
dirs = sorted(set(f.split('/')[0] for f in files if '/' in f))
print('TOP_DIRS:', dirs)
"

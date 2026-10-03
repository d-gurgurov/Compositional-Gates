#!/bin/bash
set -euo pipefail
cd /fscratch/dgurgurov/comp-gates
python3 - <<'EOF'
import torch, glob

MODELS = ["llama-3.1-8b-instruct", "llama-3.2-3b-instruct", "qwen2.5-3b-instruct",
          "qwen2.5-7b-instruct", "qwen2.5-14b-instruct", "gemma-2-2b-it",
          "gemma-2-9b-it", "mistral-7b-instruct-v0.3", "aya-expanse-8b"]

for m in MODELS:
    sfiles = [f for f in glob.glob(f"runs/{m}/sensing/sensing_*.pt") if "lr_sweep" not in f]
    jfiles = glob.glob(f"runs/{m}/compose/*/sensing/joint_*.pt")
    if not sfiles or not jfiles:
        print(f"{m}: missing files (single={len(sfiles)}, joint={len(jfiles)})")
        continue
    sd = torch.load(sfiles[0], map_location="cpu", weights_only=False)
    n_layers, hidden = sd["state_dict"]["w"].shape
    single_params = sd["state_dict"]["w"].numel() + sd["state_dict"]["b"].numel()

    jd = torch.load(jfiles[0], map_location="cpu", weights_only=False)
    keys = list(jd.keys())
    joint_params = sum(jd[k]["state_dict"]["w"].numel() + jd[k]["state_dict"]["b"].numel() for k in keys)
    print(f"RESULT {m}: single={single_params} joint={joint_params} n_attrs={len(keys)} n_layers={n_layers} hidden={hidden}")
EOF

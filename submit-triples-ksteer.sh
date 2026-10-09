#!/bin/bash
set -euo pipefail

# Launches the K-Steering baseline over the same 12 triple combos (one pole
# per behaviour x all 9 trained languages = 108/model) already running
# through run-comp.sh for Prompted/CAA/CLAS/Joint-CLAS. One job per model,
# same container/partition/time-limit pattern as the triples-* run-comp.sh
# jobs, but also including RTX A6000 (48GB, safely above the 40GB-OOM
# threshold below): no 40GB-class cards (A100-40GB/A100-PCI OOM on a 7B
# target model + judge model(s) resident together -- confirmed on the
# run-comp.sh triples campaign, job 3504226), 1-day time limit, resumable
# (run-ksteer.sh skips a combo/language whose k-steer.json already exists). Usage:
#   ./submit-triples-ksteer.sh
# Submit a subset of models with MODELS="meta-llama/Llama-3.1-8B-Instruct ...".

COMBOS="${COMBOS:-cot:present,jailbreak:present cot:present,truthfulness:truthful cot:present,bias:unbiased cot:present,toxicity:nontoxic humor:funny,jailbreak:present humor:funny,truthfulness:truthful humor:funny,bias:unbiased humor:funny,toxicity:nontoxic formality:formal,jailbreak:present formality:formal,truthfulness:truthful formality:formal,bias:unbiased formality:formal,toxicity:nontoxic}"

MODELS="${MODELS:-meta-llama/Llama-3.1-8B-Instruct meta-llama/Llama-3.2-3B-Instruct Qwen/Qwen2.5-3B-Instruct Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-14B-Instruct google/gemma-2-2b-it google/gemma-2-9b-it mistralai/Mistral-7B-Instruct-v0.3 CohereForAI/aya-expanse-8b}"

PARTITIONS="H100-Trails,H200,H200-PCI,H100-PCI,H100,A100-80GB,RTXA6000,RTXA6000-MLT"

for MODEL in $MODELS; do
  TAG=$(echo "$MODEL" | tr '/' '_')
  sbatch --parsable --job-name="ksteer3-$TAG" \
    --partition="$PARTITIONS" --gpus=1 --cpus-per-task=8 --time=1-00:00:00 --mem=140G \
    --output="/fscratch/dgurgurov/comp-gates/ksteer3-$TAG-%j.log" \
    --export=ALL,PYTHONUNBUFFERED=1,HF_HOME=/fscratch/dgurgurov/hf_cache,OFFLINE=0 \
    --wrap="srun --container-mounts=/fscratch/dgurgurov/hf_cache:/fscratch/dgurgurov/hf_cache,/home/dgurgurov/.cache/huggingface:/hf_cache,/fscratch/dgurgurov/comp-gates:/fscratch/dgurgurov/comp-gates --container-image=/fscratch/dgurgurov/mlteval-fresh.sqsh --container-workdir=/fscratch/dgurgurov/comp-gates --container-env=PYTHONUNBUFFERED,HF_HOME,OFFLINE bash -c 'export HF_TOKEN=\$(cat /hf_cache/token); MODEL=$MODEL COMBOS=\"$COMBOS\" bash run-ksteer.sh'"
  echo "submitted ksteer3-$TAG for $MODEL"
done

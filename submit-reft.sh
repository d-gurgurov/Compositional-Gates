#!/bin/bash
# One sbatch job per (model, ReFT kind, combination): submit-reft.sh <model> [combo ...]
set -euo pipefail
MODEL=$1; shift
COMBOS=("$@")
[ ${#COMBOS[@]} -gt 0 ] || COMBOS=(
  de,cot:present ja,humor:funny de,bias:biased de,jailbreak:present
  ru,formality:formal es,humor:serious ko,truthfulness:truthful ar,toxicity:nontoxic
  it,cot:absent pl,bias:unbiased en,formality:informal ja,jailbreak:absent
  de,cot:present,bias:unbiased es,cot:present,truthfulness:truthful
  ar,formality:formal,truthfulness:truthful ko,humor:funny,bias:unbiased
  ja,humor:funny,truthfulness:truthful ru,formality:formal,toxicity:nontoxic
)
SHORT=$(echo "$MODEL" | sed -E 's|.*Llama-3\.([12]).*|llama3\1|')
CDIR=/fscratch/dgurgurov/comp-gates
export HF_HOME=/fscratch/dgurgurov/hf_cache MODEL
for KIND in loreft direft direft_init; do
  for C in "${COMBOS[@]}"; do
    N=reft-$KIND-$SHORT-$(echo "$C" | tr ',:' '--')
    KIND=$KIND sbatch --parsable --job-name="$N" \
      --partition=H200,H200-PCI,H100-PCI,H100,A100-80GB,A100-40GB,A100-PCI,L40S,RTXA6000 \
      --exclude=serv-3310 --gpus=1 --mem=128G --time=04:00:00 \
      --output="$CDIR/logs/$N-%j.out" --export=ALL,KIND=$KIND \
      --wrap="srun --container-image=/fscratch/dgurgurov/mlteval-fresh.sqsh --container-mounts=/ds:/ds:ro,$HF_HOME:$HF_HOME,$CDIR:$CDIR --container-workdir=$CDIR --container-env=PYTHONUNBUFFERED,HF_HOME,MODEL,KIND bash run-reft.sh $C"
  done
done

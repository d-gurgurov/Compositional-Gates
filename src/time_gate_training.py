"""Wall-clock time of single-attribute vs. joint gate training."""
import argparse
import json
import time

import torch

from attributes import attrs_slug, parse_attrs, steer_items
from sensing import train as train_single
from sensing_joint import train as train_joint
from steering import CLAS
from utils import load_model, load_pt, n_layers, parse_layers, set_seed

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--run_dir", required=True)
p.add_argument("--lang", required=True)
p.add_argument("--behaviour", required=True)
p.add_argument("--gold_dir", default="runs/gold/qwen3-30b-a3b-instruct-2507")
a = p.parse_args()

STEPS, N_TRAIN, N_VAL = 32, 60, 20

set_seed(0)
t0 = time.perf_counter()
model, tok = load_model(a.model)
print(f"model load: {time.perf_counter() - t0:.1f}s", flush=True)
layers = parse_layers("all", n_layers(model))

# ---- single attribute (the trained language alone) ----
attrs = parse_attrs(a.lang)
slug = attrs_slug(attrs)
D = load_pt(f"{a.run_dir}/directions/directions_{slug}.pt")["directions"]
clas = CLAS(D, layers).to(model.device)
tr, va = steer_items(attrs, N_TRAIN, N_VAL)

torch.cuda.synchronize()
t0 = time.perf_counter()
train_single(model, tok, clas, layers, tr, va, steps=STEPS, accum=len(tr))
torch.cuda.synchronize()
single_s = time.perf_counter() - t0
print(f"RESULT {a.run_dir} single ({a.lang}): {single_s:.2f}s total, {single_s/STEPS:.3f}s/step", flush=True)

pair_attrs = parse_attrs(f"{a.lang},{a.behaviour}")
clas_by_key = {}
for at in pair_attrs:
    D = load_pt(f"{a.run_dir}/directions/directions_{at.slug}.pt")["directions"]
    clas_by_key[at.key] = CLAS(D, layers).to(model.device)

behav_slug = parse_attrs(a.behaviour)[0].slug
gold_path = f"{a.gold_dir}/joint_{behav_slug}_{a.lang}.jsonl"
pairs = [(json.loads(l)["prompt"], json.loads(l)["completion"]) for l in open(gold_path) if l.strip()]
tr2, va2 = pairs[:N_TRAIN], pairs[N_TRAIN:N_TRAIN + N_VAL]

torch.cuda.synchronize()
t0 = time.perf_counter()
train_joint(model, tok, clas_by_key, layers, tr2, va2, steps=STEPS, accum=len(tr2))
torch.cuda.synchronize()
joint_s = time.perf_counter() - t0
print(f"RESULT {a.run_dir} joint ({a.lang}+{a.behaviour}): {joint_s:.2f}s total, {joint_s/STEPS:.3f}s/step", flush=True)

print(f"RESULT {a.run_dir} ratio joint/single: {joint_s/single_s:.2f}", flush=True)

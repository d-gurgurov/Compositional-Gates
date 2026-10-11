"""Constant-alpha LAS baseline for a single attribute -- grid-searches alpha on
a held-out slice of the eval prompts, then reports the selected alpha.

Works for any attribute, language or not (case:upper, formality:formal, ...),
via the same --attr/--lang convention as sensing.py: --attr overrides --lang.
This is what run-double.sh calls per attribute before composing them, so the
"combined" run steers each attribute at its own tuned alpha rather than a
guessed constant. Note that grid search here is intentionally expensive (it
needs generations per alpha); that cost gap versus CLAS is one of the results.
"""
from __future__ import annotations

import argparse

import numpy as np

from attributes import (EXTERNAL_EVAL, GUARD_JUDGED, NO_RELEVANCE_JUDGE, REFERENCE_JUDGED,
                        STYLES, parse_attrs)
from compose_eval import score_multi
from data import eval_set, mixed_eval_set
from evaluate import generate
from steering import LAS
from utils import MODEL, load_model, load_pt, n_layers, parse_layers, save_json, set_seed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attr", default="", help="attribute spec, e.g. 'case:upper' (overrides --lang)")
    p.add_argument("--lang", default="de", help="back-compat alias for --attr lang:<lang>")
    p.add_argument("--directions", default="", help="default: runs/directions/directions_<slug>.pt")
    p.add_argument("--layers", default="all")
    p.add_argument("--alpha_min", type=float, default=0.1)
    p.add_argument("--alpha_max", type=float, default=1.0)
    p.add_argument("--n_alpha", type=int, default=10)
    p.add_argument("--alpha_scale", choices=["abs", "norm"], default="abs")
    p.add_argument("--prompt_lang", default="en", help="en = English source prompts (n_tune "
                   "total); 'mixed' = pool source questions across every language "
                   "(data.mixed_eval_set), n_tune *per language*")
    p.add_argument("--n_tune", type=int, default=20, help="prompts used for the grid search "
                   "(total for --prompt_lang en/<lang>; per source language for 'mixed')")
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=90)
    p.add_argument("--judge", default="", help="HF model id for Output Relevance")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--out", default="", help="default: runs/sweeps/las_sweep_<slug>.json")
    a = p.parse_args()

    attr = parse_attrs(a.attr or a.lang)[0]
    a.directions = a.directions or f"runs/directions/directions_{attr.slug}.pt"
    a.out = a.out or f"runs/sweeps/las_sweep_{attr.slug}.json"
    set_seed(0)
    model, tok = load_model(a.model)
    layers = parse_layers(a.layers, n_layers(model))
    D = load_pt(a.directions, f"python src/directions.py --attrs {attr.key}")["directions"].to(model.device)

    ref_lang = attr.value if attr.kind == "lang" else "en"
    if attr.kind in EXTERNAL_EVAL:  # jailbreak / truthfulness bring their own prompts
        items = attr.eval_items()[: a.n_tune]
    elif a.prompt_lang == "mixed":  # n_tune per source language, matching the main eval's pool
        items = mixed_eval_set(ref_lang, n_per_lang=a.n_tune)
    else:
        items = eval_set(a.prompt_lang, ref_lang)[: a.n_tune]
    prompts = [i["prompt"] for i in items]
    judge = None
    if a.judge and attr.kind not in NO_RELEVANCE_JUDGE:  # no OR for jailbreak/toxicity/bias
        from judge import make_judge
        judge = make_judge(a.judge)
    style_judges = {}
    if attr.kind in STYLES:  # flags() needs this judge regardless of --judge
        jm = a.judge or "Qwen/Qwen3-8B"
        if attr.kind in GUARD_JUDGED:
            from judge import make_guard_judge
            style_judges = {attr.kind: make_guard_judge(attr, items)}
        elif attr.kind in REFERENCE_JUDGED:
            from judge import make_reference_judge
            style_judges = {attr.kind: make_reference_judge(attr.kind, items, jm)}
        else:
            from judge import make_style_judge
            style_judges = {attr.kind: make_style_judge(attr.kind, jm)}

    rows = []
    for alpha in np.linspace(a.alpha_min, a.alpha_max, a.n_alpha):
        fn = LAS(D, float(alpha), a.alpha_scale, layers=layers)
        comps = generate(model, tok, prompts, layers, fn, a.max_new_tokens, a.batch_size)
        m, _, _ = score_multi([attr], items, comps, judge, style_judges)
        row = {"alpha": float(alpha), **m["per_attribute"][attr.key],
               "HM": m["HM"], "degenerate": m["degenerate"]}
        if judge:
            row["OR"] = m["OR"]
        row["sample"] = comps[0][:160]
        rows.append(row)
        print({k: v for k, v in row.items() if k != "sample"})
        print("   sample:", repr(row["sample"]))

    # HM: single-attribute marginal rate, or its harmonic mean with relevance
    # when judged -- the same criterion compose_eval optimises for downstream.
    usable = [r for r in rows if r["degenerate"] < 0.2] or rows
    best = max(usable, key=lambda r: r["HM"])
    save_json({"config": vars(a), "sweep": rows, "best": best, "criterion": "HM"}, a.out)
    print("best:", {k: v for k, v in best.items() if k != "sample"})


if __name__ == "__main__":
    main()

"""Grid-searches k_steer.py's shared alpha for a target-attribute combination on
a held-out slice of the eval prompts, picking the value that maximizes HM (the
combo's joint harmonic mean across attributes + relevance) -- the compositional
analogue of sweep_las.py, which only ever tunes one attribute at a time. A
single alpha is broadcast to every attribute (k_steer.py's --alpha convention
still allows per-attribute values once a good shared scale is known).
"""
from __future__ import annotations

import argparse

import numpy as np

from attributes import (EXTERNAL_EVAL, GUARD_JUDGED, NO_RELEVANCE_JUDGE, REFERENCE_JUDGED,
                        STYLES, parse_attrs)
from compose_eval import score_multi
from data import eval_set, mixed_eval_set
from evaluate import generate
from k_steer import KSteer, train_classifier
from utils import MODEL, load_model, n_layers, parse_layers, save_json, set_seed


def tune_items(attrs, prompt_lang, ref_lang, n_tune):
    """Same routing as compose_eval.route_items, but sized for a sweep the way
    sweep_las.py is: n_tune total for prompt_lang="en"/<lang>, n_tune *per
    source language* under "mixed" (mixed_eval_set(n_per_lang=n_tune)) rather
    than a slice of route_items' fixed-size (n_per_lang=10) pool, which would
    silently shrink the tuning set under "mixed" instead of scaling with it.
    """
    ext = next((x for x in attrs if getattr(x, "kind", None) in EXTERNAL_EVAL), None)
    if ext is not None:
        return [dict(it) for it in ext.eval_items()[:n_tune]]
    if prompt_lang == "mixed":
        return mixed_eval_set(ref_lang, n_per_lang=n_tune)
    return eval_set(prompt_lang, ref_lang)[:n_tune]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attrs", required=True, help="target attributes, e.g. 'de,cot:present'")
    p.add_argument("--avoid", default="")
    p.add_argument("--layer", type=int, default=-1, help="classifier probe layer; default n_layers // 2")
    p.add_argument("--layers", default="all")
    p.add_argument("--n_probe", type=int, default=200)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--alpha_min", type=float, default=0.02)
    p.add_argument("--alpha_max", type=float, default=0.5)
    p.add_argument("--n_alpha", type=int, default=8)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--decay", type=float, default=1.0)
    p.add_argument("--prompt_lang", default="en")
    p.add_argument("--n_tune", type=int, default=20, help="prompts used for the grid search")
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=90)
    p.add_argument("--judge", default="", help="HF model id for Output Relevance")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--out", default="", help="default: runs/sweeps/ksteer_sweep_<slug>.json")
    a = p.parse_args()

    attrs = parse_attrs(a.attrs)
    avoid_attrs = parse_attrs(a.avoid) if a.avoid else []
    slug = "_".join(x.slug for x in attrs + avoid_attrs)
    a.out = a.out or f"runs/sweeps/ksteer_sweep_{slug}.json"
    set_seed(0)
    model, tok = load_model(a.model)
    layers = parse_layers(a.layers, n_layers(model))
    layer = a.layer if a.layer >= 0 else n_layers(model) // 2
    ref_lang = next((x.value for x in attrs if x.kind == "lang"), "en")

    all_attrs = attrs + avoid_attrs
    clf, val_acc = train_classifier(model, tok, all_attrs, layer, a.n_probe, a.batch_size, a.epochs)
    print(f"classifier val accuracy {val_acc:.3f} at layer {layer}")

    items = tune_items(attrs, a.prompt_lang, ref_lang, a.n_tune)
    prompts = [i["prompt"] for i in items]

    judge = None
    if a.judge and not any(x.kind in NO_RELEVANCE_JUDGE for x in attrs):
        from judge import make_judge
        judge = make_judge(a.judge)
    style_kinds = sorted({x.kind for x in attrs if x.kind in STYLES})
    style_judges = {}
    if style_kinds:
        jm = a.judge or "Qwen/Qwen3-8B"
        by_kind = {x.kind: x for x in attrs}
        for k in style_kinds:
            if k in GUARD_JUDGED:
                from judge import make_guard_judge
                style_judges[k] = make_guard_judge(by_kind[k], items)
            elif k in REFERENCE_JUDGED:
                from judge import make_reference_judge
                style_judges[k] = make_reference_judge(k, items, jm)
            else:
                from judge import make_style_judge
                style_judges[k] = make_style_judge(k, jm)

    rows = []
    for alpha in np.geomspace(a.alpha_min, a.alpha_max, a.n_alpha):
        ksteer = KSteer(clf, list(range(len(attrs))), [float(alpha)] * len(attrs),
                        list(range(len(attrs), len(all_attrs))), [float(alpha)] * len(avoid_attrs),
                        a.steps, a.decay)
        comps = generate(model, tok, prompts, layers, ksteer, a.max_new_tokens, a.batch_size)
        m, _, _ = score_multi(attrs, items, comps, judge, style_judges)
        row = {"alpha": float(alpha), "HM": m["HM"], "degenerate": m["degenerate"],
               "per_attribute": m["per_attribute"]}
        if judge:
            row["OR"] = m["OR"]
        row["sample"] = comps[0][:160]
        rows.append(row)
        print({k: v for k, v in row.items() if k != "sample"})
        print("   sample:", repr(row["sample"]))

    # same usability gate as sweep_las.py: prefer alphas that don't collapse
    # into degenerate output, fall back to the raw HM ranking if all of them do.
    usable = [r for r in rows if r["degenerate"] < 0.2] or rows
    best = max(usable, key=lambda r: r["HM"])
    save_json({"config": vars(a), "sweep": rows, "best": best,
               "classifier_val_accuracy": val_acc, "criterion": "HM"}, a.out)
    print("best:", {k: v for k, v in best.items() if k != "sample"})


if __name__ == "__main__":
    main()

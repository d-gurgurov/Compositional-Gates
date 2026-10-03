"""Input-language generalization check: do the trained gates/vectors (single
style-behaviour CLAS and the jointly-trained composition gates) still work
when the user's own prompt is phrased in a language they never saw during
training -- as opposed to --lang/the "respond in <language>" attribute,
which is the OUTPUT language and already has its own held-out langs.

Only the 3 CLaS-Bench-backed style behaviours (cot, formality, humor) can be
tested this way -- jailbreak/truthfulness/bias/toxicity (EXTERNAL_EVAL) pull
from their own fixed English-only corpora and ignore --prompt_lang entirely,
so they're skipped here rather than wastefully re-run per language with an
identical result each time.

One model, one job: loads the model and the judge(s) once, then loops over
every unseen input language given, running every single-behaviour and
(trained-language, style-behaviour) composition pair under each, reusing
compose_eval.py's own building blocks so results are directly comparable to
the English-input numbers everywhere else.

    python cross_lingual_eval.py --model meta-llama/Llama-3.1-8B-Instruct \
        --run_dir runs/llama-3.1-8b-instruct --prompt_lang zh pt hi fr cs el no --limit 10
"""
from __future__ import annotations

import argparse
import json
import os

from attributes import STYLES, attrs_slug, parse_attrs
from compose_eval import build_compose, build_joint_compose, prompted_items, route_items, score_multi
from evaluate import generate
from utils import MODEL, load_model, n_layers, parse_layers, save_json, set_seed

STYLE_KINDS = ("cot", "formality", "humor")
TRAINED_LANGS = ["de", "es", "it", "ja", "ko", "ru", "ar", "pl", "en"]


def style_poles():
    out = []
    for kind in STYLE_KINDS:
        for value in STYLES[kind]["values"]:
            out.append(f"{kind}:{value}")
    return out


def swept_alpha(run_dir, slug):
    path = f"{run_dir}/single/sweeps/las_sweep_{slug}.json"
    return json.load(open(path))["best"]["alpha"]


def run_one(model, tok, layers, attrs, method, prompt_lang, ref_lang, run_dir,
           judge, style_judges, limit, max_new_tokens, batch_size, out_path):
    if os.path.exists(out_path):
        print(f"  skip (exists): {out_path}")
        return

    alphas = [swept_alpha(run_dir, a.slug) for a in attrs] if method == "las" else None
    dir_dir, sens_dir = f"{run_dir}/directions", f"{run_dir}/sensing"

    if method == "jointclas":
        behav = next(a for a in attrs if a.kind != "lang")
        lang = next(a for a in attrs if a.kind == "lang")
        joint_sensing = f"{run_dir}/compose/{behav.slug}/sensing/joint_{lang.value}.pt"
        comp = build_joint_compose(attrs, layers, model.device, dir_dir, joint_sensing)
    else:
        comp = build_compose(attrs, "none" if method == "prompt" else method, layers,
                             model.device, alphas, "abs", dir_dir, sens_dir)

    items = prompted_items(attrs, prompt_lang, ref_lang) if method == "prompt" \
        else route_items(attrs, prompt_lang, ref_lang)
    if limit:
        items = items[:limit]

    comps = generate(model, tok, [it["prompt"] for it in items], layers, comp,
                     max_new_tokens, batch_size)
    metrics, joint_flags, rel = score_multi(attrs, items, comps, judge, style_judges)
    print(f"  {method} {attrs_slug(attrs)} [{prompt_lang}]: {metrics}")
    save_json({"config": {"attrs": [a.key for a in attrs], "method": method,
                          "prompt_lang": prompt_lang, "ref_lang": ref_lang, "limit": limit},
              "metrics": metrics,
              "outputs": [{**it, "completion": c, "joint_ok": bool(f)}
                         for it, c, f in zip(items, comps, joint_flags)]}, out_path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--prompt_lang", required=True, nargs="+", help="unseen input language(s), e.g. zh pt hi fr cs el no")
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=90)
    p.add_argument("--judge", default="Qwen/Qwen3-8B")
    p.add_argument("--layers", default="all")
    p.add_argument("--out_dir", default="")
    a = p.parse_args()

    set_seed(0)
    model, tok = load_model(a.model)
    layers = parse_layers(a.layers, n_layers(model))

    from judge import make_judge, make_style_judge
    judge = make_judge(a.judge)
    style_judges = {k: make_style_judge(k, a.judge) for k in STYLE_KINDS}

    poles = style_poles()

    for prompt_lang in a.prompt_lang:
        out_dir = a.out_dir or f"{a.run_dir}/cross_lingual/{prompt_lang}"
        print(f"===== prompt_lang={prompt_lang}: single-behaviour ({len(poles)} poles) =====")
        for pole in poles:
            attrs = parse_attrs(pole)
            slug = attrs[0].slug
            for method in ("prompt", "las", "clas"):
                out = f"{out_dir}/single/{slug}/{method}.json"
                run_one(model, tok, layers, attrs, method, prompt_lang, "en", a.run_dir,
                       judge, style_judges, a.limit, a.max_new_tokens, a.batch_size, out)

        print(f"===== prompt_lang={prompt_lang}: composition ({len(TRAINED_LANGS)} langs x {len(poles)} poles) =====")
        for lang in TRAINED_LANGS:
            for pole in poles:
                attrs = parse_attrs(f"{lang},{pole}")
                slug = attrs_slug(attrs)
                for method in ("prompt", "las", "jointclas"):
                    out = f"{out_dir}/compose/{slug}/{method}.json"
                    try:
                        run_one(model, tok, layers, attrs, method, prompt_lang, lang, a.run_dir,
                               judge, style_judges, a.limit, a.max_new_tokens, a.batch_size, out)
                    except (FileNotFoundError, SystemExit) as e:
                        print(f"  skip {slug} {method}: {e}")

        print(f"done: {out_dir}/")


if __name__ == "__main__":
    main()

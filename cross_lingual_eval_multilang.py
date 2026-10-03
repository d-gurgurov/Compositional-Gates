"""Second cross-lingual input-language setting: same composition pairs and
unseen input languages as cross_lingual_eval.py, but the trained-language half
of each pair now uses the refit direction from directions_multilang.py (the 7
unseen input languages folded into its diff-of-means negative pool) instead
of the original directions/directions_<lang>.pt.

Gates are NOT retrained: CAA reuses its existing swept alpha, Joint-CLAS
reuses its existing trained (w_l, b_l) from the original joint_<pair>.pt
checkpoint unchanged -- only the direction tensor underneath is swapped (the
CLAS module's "d" buffer is persistent, so the stale saved direction is
explicitly dropped from the loaded state_dict before the new one is kept).
Single-behaviour evaluation is skipped entirely: the lang direction never
enters it, so nothing there is affected by this ablation.

Writes to runs/<model>/cross_lingual_multilang/<lang>/ -- strictly separate
from cross_lingual_eval.py's own runs/<model>/cross_lingual/<lang>/.

    python cross_lingual_eval_multilang.py --model meta-llama/Llama-3.1-8B-Instruct \
        --run_dir runs/llama-3.1-8b-instruct --prompt_lang zh pt hi fr cz el no --limit 10
"""
from __future__ import annotations

import argparse
import json
import os

from attributes import STYLES, attrs_slug, parse_attrs
from compose_eval import prompted_items, route_items, score_multi
from evaluate import generate
from steering import CLAS, LAS, Compose
from utils import MODEL, load_model, load_pt, n_layers, parse_layers, save_json, set_seed

STYLE_KINDS = ("cot", "formality", "humor")
TRAINED_LANGS = ["de", "es", "it", "ja", "ko", "ru", "ar", "pl", "en"]


def style_poles():
    out = []
    for kind in STYLE_KINDS:
        for value in STYLES[kind]["values"]:
            out.append(f"{kind}:{value}")
    return out


def swept_alpha(run_dir, slug):
    return json.load(open(f"{run_dir}/single/sweeps/las_sweep_{slug}.json"))["best"]["alpha"]


def direction_for(attr, run_dir, multilang_dir):
    """The behaviour half always uses the original direction; the lang half
    uses the refit multilang one if present (falls back to the original if
    this trained language was never refit, e.g. missing directions_multilang
    output)."""
    if attr.kind == "lang":
        path = f"{multilang_dir}/directions_{attr.slug}.pt"
        if os.path.exists(path):
            return load_pt(path)["directions"]
    return load_pt(f"{run_dir}/directions/directions_{attr.slug}.pt")["directions"]


def build_las(attrs, layers, device, run_dir, multilang_dir):
    parts = []
    for a in attrs:
        D = direction_for(a, run_dir, multilang_dir).to(device)
        alpha = swept_alpha(run_dir, a.slug)
        parts.append((a.key, LAS(D, float(alpha), "abs", layers=layers)))
    return Compose(parts)


def build_jointclas(attrs, layers, device, run_dir, multilang_dir):
    behav = next(a for a in attrs if a.kind != "lang")
    lang = next(a for a in attrs if a.kind == "lang")
    joint_sensing = f"{run_dir}/compose/{behav.slug}/sensing/joint_{lang.value}.pt"
    blob = load_pt(joint_sensing, f"python sensing_joint.py --attrs {behav.key},{lang.value}")
    parts = []
    for a in attrs:
        D = direction_for(a, run_dir, multilang_dir).to(device)
        m = CLAS(D, layers).to(device)
        sd = dict(blob[a.key]["state_dict"])
        sd.pop("d", None)  # keep the newly-built buffer -- don't let the stale saved one win
        m.load_state_dict(sd, strict=False)
        m.input_norm = bool(blob[a.key].get("input_norm", False))
        parts.append((a.key, m))
    return Compose(parts)


def run_one(model, tok, layers, attrs, method, prompt_lang, ref_lang, run_dir, multilang_dir,
           judge, style_judges, limit, max_new_tokens, batch_size, out_path):
    if os.path.exists(out_path):
        print(f"  skip (exists): {out_path}")
        return

    if method == "prompt":
        comp, items = None, prompted_items(attrs, prompt_lang, ref_lang)
    else:
        comp = (build_las if method == "las" else build_jointclas)(
            attrs, layers, model.device, run_dir, multilang_dir)
        items = route_items(attrs, prompt_lang, ref_lang)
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
    p.add_argument("--prompt_lang", required=True, nargs="+")
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=90)
    p.add_argument("--judge", default="Qwen/Qwen3-8B")
    p.add_argument("--layers", default="all")
    p.add_argument("--multilang_dir", default="")
    p.add_argument("--out_dir", default="")
    a = p.parse_args()
    multilang_dir = a.multilang_dir or f"{a.run_dir}/directions_multilang"

    set_seed(0)
    model, tok = load_model(a.model)
    layers = parse_layers(a.layers, n_layers(model))

    from judge import make_judge, make_style_judge
    judge = make_judge(a.judge)
    style_judges = {k: make_style_judge(k, a.judge) for k in STYLE_KINDS}

    poles = style_poles()

    for prompt_lang in a.prompt_lang:
        out_dir = a.out_dir or f"{a.run_dir}/cross_lingual_multilang/{prompt_lang}"
        print(f"===== prompt_lang={prompt_lang}: composition ({len(TRAINED_LANGS)} langs x {len(poles)} poles) =====")
        for lang in TRAINED_LANGS:
            for pole in poles:
                attrs = parse_attrs(f"{lang},{pole}")
                slug = attrs_slug(attrs)
                for method in ("prompt", "las", "jointclas"):
                    out = f"{out_dir}/compose/{slug}/{method}.json"
                    try:
                        run_one(model, tok, layers, attrs, method, prompt_lang, lang, a.run_dir,
                               multilang_dir, judge, style_judges, a.limit, a.max_new_tokens,
                               a.batch_size, out)
                    except (FileNotFoundError, SystemExit) as e:
                        print(f"  skip {slug} {method}: {e}")

        print(f"done: {out_dir}/")


if __name__ == "__main__":
    main()

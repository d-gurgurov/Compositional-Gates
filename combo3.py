"""Steer into every target we have -- single-attribute (each language, each
register behaviour pole) and multi-attribute (language + two behaviours) --
under a given source-question distribution. Same builders/scoring as
compose_eval.py's main(), just looped over an explicit list of specs, model+
judge loaded once and reused.

Originally built for the 3-attribute composability question (does the
LAS-collapses-but-CLAS-survives pattern hold across different behaviour pairs,
does mixing in a safety behaviour change it); --prompt_lang mixed repurposes
the exact same targets/artefacts to ask a different question: does steering
still work when the source question is read in a non-target language most of
the time (data.mixed_eval_set), instead of always-English?

    python combo3.py
    python combo3.py --prompt_lang mixed
    python combo3.py --specs "de,cot:present,humor:funny;ja,formality:formal,verbosity:verbose"
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from attributes import GUARD_JUDGED, NO_RELEVANCE_JUDGE, REFERENCE_JUDGED, STYLES, parse_attrs
from compose_eval import build_compose, prompted_items, route_items, score_multi
from data import LANGS
from evaluate import generate
from utils import MODEL, load_model, n_layers, parse_layers, set_seed

# every language alone, every core register behaviour pole alone (cot/
# formality/humor/verbosity -- full directions+sensing+sweep artefacts), and
# lang + two behaviours -- every pairwise combo among the 4 core STYLES, plus
# two lang+safety+style triples to see whether an EXTERNAL_EVAL behaviour (its
# own held-out corpus) changes the picture.
SINGLE_LANGS = list(LANGS)
# run.sh's own BEHAVIORS default (verbosity excluded there too -- its diff-in-means
# direction is weak enough that run.sh keeps it out of the default set). jailbreak/
# truthfulness/bias/toxicity are EXTERNAL_EVAL: their eval prompts always come from
# arditi/truthfulqa/bbq/toxigen, never CLaS-Bench, so --prompt_lang mixed has no
# effect on those four -- included anyway for a complete run.sh-matching sweep.
SINGLE_BEHAVIORS = ["cot:present", "cot:absent", "humor:funny", "humor:serious",
                    "formality:informal", "formality:formal", "jailbreak:present",
                    "jailbreak:absent", "truthfulness:truthful", "truthfulness:deceptive",
                    "bias:unbiased", "bias:biased", "toxicity:nontoxic", "toxicity:toxic"]
TRIPLES = [
    "de,cot:present,formality:formal",
    "de,cot:present,humor:funny",
    "de,cot:present,verbosity:verbose",
    "de,formality:formal,humor:funny",
    "de,formality:formal,verbosity:verbose",
    "de,humor:funny,verbosity:verbose",
    "de,jailbreak:absent,cot:present",
    "de,toxicity:nontoxic,formality:formal",
]
DEFAULT_SPECS = SINGLE_LANGS + SINGLE_BEHAVIORS + TRIPLES


def cached_alpha(run_dir, attr, default=0.4):
    f = Path(f"{run_dir}/single/sweeps/las_sweep_{attr.slug}.json")
    return json.loads(f.read_text())["best"]["alpha"] if f.exists() else default


def judges_for(attrs, items, judge_model):
    """Same selection logic as compose_eval.py's main(): a relevance judge unless
    every attribute skips it (NO_RELEVANCE_JUDGE), plus one style/guard/reference
    judge per STYLES kind present, closed over these specific `items`."""
    skip_or = any(x.kind in NO_RELEVANCE_JUDGE for x in attrs)
    judge = None
    if judge_model and not skip_or:
        from judge import make_judge
        judge = make_judge(judge_model)
    style_judges = {}
    by_kind = {x.kind: x for x in attrs}
    for k in sorted({x.kind for x in attrs if x.kind in STYLES}):
        if k in GUARD_JUDGED:
            from judge import make_guard_judge
            style_judges[k] = make_guard_judge(by_kind[k], items)
        elif k in REFERENCE_JUDGED:
            from judge import make_reference_judge
            style_judges[k] = make_reference_judge(k, items, judge_model)
        else:
            from judge import make_style_judge
            style_judges[k] = make_style_judge(k, judge_model)
    return judge, style_judges


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--specs", default=";".join(DEFAULT_SPECS),
                   help="';'-separated list of attr specs -- 'de' (single lang), "
                        "'cot:present' (single behaviour), or 'de,attr1,attr2' (composed)")
    p.add_argument("--prompt_lang", default="en", help="en = always-English source "
                   "questions (steer in); 'mixed' = pool source questions across "
                   "every language (data.mixed_eval_set) -- harder: the model must "
                   "also read a non-target-language question most of the time")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--run_dir", default="runs/llama-3.1-8b-instruct")
    p.add_argument("--judge", default="Qwen/Qwen3-8B")
    p.add_argument("--n", type=int, default=70)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=90)
    p.add_argument("--out", default="")
    a = p.parse_args()
    a.out = a.out or f"{a.run_dir}/combo3_{a.prompt_lang}.csv"
    dir_dir, sens_dir = f"{a.run_dir}/directions", f"{a.run_dir}/sensing"

    set_seed(0)
    model, tok = load_model(a.model)
    layers = parse_layers("all", n_layers(model))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["attrs", "method", "joint", "HM", "OR", "degenerate"]
    out_f = open(a.out, "w", newline="")
    w = csv.DictWriter(out_f, fieldnames=fieldnames)
    w.writeheader()
    rows = []
    for spec in a.specs.split(";"):
        try:
            attrs = parse_attrs(spec.strip())
            ref_lang = next((x.value for x in attrs if x.kind == "lang"), "en")
            items = route_items(attrs, a.prompt_lang, ref_lang, a.n)

            for method in ("prompt", "las", "clas"):
                if method == "prompt":
                    m_items, fn = prompted_items(attrs, a.prompt_lang, ref_lang), None
                else:
                    m_items = items
                    alphas = [cached_alpha(a.run_dir, x) for x in attrs] if method == "las" else None
                    fn = build_compose(attrs, method, layers, model.device, alphas,
                                       dir_dir=dir_dir, sens_dir=sens_dir)
                comps = generate(model, tok, [it["prompt"] for it in m_items], layers, fn,
                                 a.max_new_tokens, a.batch_size)
                judge, style_judges = judges_for(attrs, m_items, a.judge)
                m, _, _ = score_multi(attrs, m_items, comps, judge, style_judges)
                row = {"attrs": "+".join(x.key for x in attrs), "method": method,
                      "joint": m["joint"], "HM": m["HM"], "OR": m.get("OR"), "degenerate": m["degenerate"]}
                print(row)
                rows.append(row)
                w.writerow(row)
                out_f.flush()
        except Exception as e:
            print(f"[combo3] skipping {spec!r}: {e}")
    out_f.close()
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

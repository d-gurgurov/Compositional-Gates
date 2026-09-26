"""Does prompting's edge over steering shrink (or reverse) as more simultaneous
constraints stack onto one generation? Ladder: de -> +cot:present ->
+formality:formal -> +humor:funny -> +verbosity:verbose -- all FLORES/CLaS-Bench
-scored (no EXTERNAL_EVAL attribute mixed in), so `joint`/HM stay comparable
across every N instead of silently switching eval corpus partway up the ladder.

Compares prompt (one combined natural-language instruction) vs las (independently
-swept constant alphas, Compose-summed) vs clas (independently-trained gates,
Compose-summed) at each N. Reuses compose_eval.py's builders/scoring and
evaluate.py's generate -- same artefacts as run.sh/run-comp.sh, no retraining.

    python composability.py
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from attributes import STYLES, parse_attrs
from compose_eval import build_compose, prompted_items, route_items, score_multi
from evaluate import generate
from utils import MODEL, load_model, n_layers, parse_layers, set_seed

LADDER = ["de", "cot:present", "formality:formal", "humor:funny", "verbosity:verbose"]


def cached_alpha(run_dir, attr, default=0.4):
    f = Path(f"{run_dir}/single/sweeps/las_sweep_{attr.slug}.json")
    return json.loads(f.read_text())["best"]["alpha"] if f.exists() else default


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL)
    p.add_argument("--run_dir", default="runs/llama-3.1-8b-instruct")
    p.add_argument("--judge", default="Qwen/Qwen3-8B")
    p.add_argument("--n", type=int, default=70)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=90)
    p.add_argument("--out", default="")
    a = p.parse_args()
    a.out = a.out or f"{a.run_dir}/composability.csv"
    dir_dir, sens_dir = f"{a.run_dir}/directions", f"{a.run_dir}/sensing"

    set_seed(0)
    model, tok = load_model(a.model)
    layers = parse_layers("all", n_layers(model))
    ladder = parse_attrs(",".join(LADDER))

    from judge import make_judge, make_style_judge
    judge = make_judge(a.judge)
    style_judges = {x.kind: make_style_judge(x.kind, a.judge) for x in ladder if x.kind in STYLES}

    rows = []
    for n_attrs in range(1, len(ladder) + 1):
        attrs = ladder[:n_attrs]
        ref_lang = next((x.value for x in attrs if x.kind == "lang"), "en")
        items = route_items(attrs, "en", ref_lang, a.n)

        for method in ("prompt", "las", "clas"):
            if method == "prompt":
                m_items, fn = prompted_items(attrs, "en", ref_lang), None
            else:
                m_items = items
                alphas = [cached_alpha(a.run_dir, x) for x in attrs] if method == "las" else None
                fn = build_compose(attrs, method, layers, model.device, alphas,
                                   dir_dir=dir_dir, sens_dir=sens_dir)
            comps = generate(model, tok, [it["prompt"] for it in m_items], layers, fn,
                             a.max_new_tokens, a.batch_size)
            m, _, _ = score_multi(attrs, m_items, comps, judge, style_judges)
            row = {"N": n_attrs, "attrs": "+".join(x.key for x in attrs), "method": method,
                  "joint": m["joint"], "HM": m["HM"], "OR": m.get("OR"), "degenerate": m["degenerate"]}
            print(row)
            rows.append(row)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

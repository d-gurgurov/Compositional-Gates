"""Judge validation: does the small judge (Qwen3-8B, used everywhere in this
campaign) agree with a bigger judge, on the exact same already-generated
completions? Re-scores every canonical main-campaign eval file (single-
attribute: prompt/las/clas per behaviour; composition: prompt/las/clas/
jointclas per (language, behaviour) pair) for the given model(s) with a
bigger judge model, via compose_eval.py's own score_multi -- same pipeline,
same attrs, same completions, only the judge model differs. No generation,
no subject model loaded.

Writes one cache file per (model, big_judge) pair: for every eval file,
the old (small-judge, already saved) aggregate metrics + per-item joint_ok
flags, and the new (big-judge) aggregate metrics + per-item joint_ok flags.
judge_agreement.py then turns a set of these caches into agreement numbers.

    python src/judge_validation.py --model meta-llama/Llama-3.1-8B-Instruct \
        --run_dir runs/llama-3.1-8b-instruct --judge Qwen/Qwen3-30B-A3B-Instruct-2507
"""
from __future__ import annotations

import argparse
import glob
import json
import os

from attributes import GUARD_JUDGED, NO_RELEVANCE_JUDGE, REFERENCE_JUDGED, STYLES, parse_attrs
from compose_eval import score_multi
from utils import save_json

SINGLE_METHODS = ("prompt", "las", "clas")
COMPOSE_METHODS = ("prompt", "las", "clas", "jointclas")
SINGLE_SLUGS = ("cot_present", "cot_absent", "formality_formal", "formality_informal",
               "humor_funny", "humor_serious", "jailbreak_present", "jailbreak_absent",
               "truthfulness_truthful", "truthfulness_deceptive", "bias_unbiased",
               "bias_biased", "toxicity_nontoxic", "toxicity_toxic")
TRAINED_LANGS = ("de", "es", "it", "ja", "ko", "ru", "ar", "pl", "en")


def build_judges(attrs, items, judge_model):
    """Mirrors compose_eval.py main()'s own judge-selection branching --
    see cross_lingual_eval.py's identical copy for the full rationale."""
    from judge import make_judge, make_style_judge
    skip_or = any(x.kind in NO_RELEVANCE_JUDGE for x in attrs)
    judge = None if skip_or else make_judge(judge_model)
    style_kinds = sorted({x.kind for x in attrs if x.kind in STYLES})
    by_kind = {x.kind: x for x in attrs}
    style_judges = {}
    for k in style_kinds:
        if k in GUARD_JUDGED:
            from judge import make_guard_judge
            style_judges[k] = make_guard_judge(by_kind[k], items)
        elif k in REFERENCE_JUDGED:
            from judge import make_reference_judge
            style_judges[k] = make_reference_judge(k, items, judge_model)
        else:
            style_judges[k] = make_style_judge(k, judge_model)
    return judge, style_judges


def rejudge(path, judge_model):
    d = json.load(open(path))
    attrs = parse_attrs(d["config"]["attrs"])
    items = d["outputs"]
    comps = [it["completion"] for it in items]
    judge, style_judges = build_judges(attrs, items, judge_model)
    metrics, joint_flags, rel = score_multi(attrs, items, comps, judge, style_judges)
    old_flags = [bool(it["joint_ok"]) for it in items]
    return {
        "attrs": d["config"]["attrs"], "method": d["config"]["method"],
        "old_metrics": d["metrics"], "new_metrics": metrics,
        "old_joint_flags": old_flags, "new_joint_flags": list(joint_flags),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--judge", required=True)
    p.add_argument("--out", default="")
    a = p.parse_args()
    judge_slug = a.judge.split("/")[-1].lower()
    out_path = a.out or f"{a.run_dir}/judge_validation/{judge_slug}.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    results = {}
    print(f"===== single-attribute ({len(SINGLE_SLUGS)} slugs) =====")
    for slug in SINGLE_SLUGS:
        for method in SINGLE_METHODS:
            path = f"{a.run_dir}/single/eval_behaviors/{slug}/{method}.json"
            if not os.path.exists(path):
                print(f"  skip (missing): {path}")
                continue
            try:
                r = rejudge(path, a.judge)
            except (FileNotFoundError, SystemExit) as e:
                print(f"  skip {path}: {e}")
                continue
            results[path] = r
            print(f"  {slug}/{method}: old_HM={r['old_metrics'].get('HM'):.3f} "
                 f"new_HM={r['new_metrics'].get('HM'):.3f}")

    print(f"===== composition ({len(SINGLE_SLUGS)} behaviours x {len(TRAINED_LANGS)} langs) =====")
    for slug in SINGLE_SLUGS:
        for lang in TRAINED_LANGS:
            for method in COMPOSE_METHODS:
                path = f"{a.run_dir}/compose/{slug}/eval/{lang}/{method}.json"
                if not os.path.exists(path):
                    continue
                try:
                    r = rejudge(path, a.judge)
                except (FileNotFoundError, SystemExit) as e:
                    print(f"  skip {path}: {e}")
                    continue
                results[path] = r
        print(f"  {slug}: done")

    save_json({"judge": a.judge, "run_dir": a.run_dir, "results": results}, out_path)
    print(f"wrote {out_path} ({len(results)} eval files re-judged)")


if __name__ == "__main__":
    main()

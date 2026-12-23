"""Re-score saved completions with a larger judge to measure agreement with the default judge."""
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
    """Mirrors compose_eval.py main()'s own judge-selection branching."""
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

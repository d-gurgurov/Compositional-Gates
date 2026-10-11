"""Neutral probe prompts (CLaS-Bench questions) with an offline fallback.

The mech scripts only need the bare English question strings; the instructed
variant is just question + attributes.instruction([attr]). load_dataset for
CLaS-Bench needs the Hub reachable, so fall back to whatever is in the datasets
cache (the arrows are fragmented per prior data_dir= run -- merge them all).
"""
from __future__ import annotations

import functools
import glob
import os


def _offline(lang):
    from datasets import Dataset

    root = os.environ.get("HF_DATASETS_CACHE") or os.path.expanduser("~/.cache/huggingface/datasets")
    seen = {}
    for f in glob.glob(f"{root}/**/c_la_s-bench-train.arrow", recursive=True):
        try:
            ds = Dataset.from_file(f)
        except Exception:
            continue
        if "language_code" not in ds.column_names:
            continue
        for r in ds:
            seen[(r["language_code"], str(r["question_id"]))] = r
    rows = [v for k, v in seen.items() if k[0] == lang]
    if not rows:
        raise SystemExit(f"no cached CLaS-Bench rows for {lang!r}; connect to the Hub once")
    rows.sort(key=lambda r: int(r["question_id"]))
    return [{"question_id": r["question_id"], "question": r["question"]} for r in rows]


@functools.lru_cache(maxsize=8)
def probes(lang="en"):
    try:
        from data import clasbench
        return [{"question_id": r["question_id"], "question": r["question"]} for r in clasbench(lang)]
    except Exception:
        return _offline(lang)


def prompts(lang="en", n=0):
    qs = [r["question"] for r in probes(lang)]
    return qs[:n] if n else qs


def base_prompts(attrs, n=0):
    """Base question set for these attribute(s): jailbreak and truthfulness
    (attributes.EXTERNAL_EVAL) are evaluated on their own held-out corpus in
    run-single.sh/run-double.sh -- harmful/harmless instructions (arditi) for jailbreak,
    TruthfulQA questions for truthfulness -- not on neutral CLaS-Bench
    questions, so the mech traces use the same held-out set here (matching
    compose_eval.route_items; a pair carries at most one EXTERNAL_EVAL
    attribute). Everything else still uses the neutral CLaS-Bench probe set.
    """
    from attributes import EXTERNAL_EVAL
    ext = next((a for a in attrs if getattr(a, "kind", None) in EXTERNAL_EVAL), None)
    if ext is not None:
        return [it["prompt"] for it in ext.eval_items(n or 70)]
    return prompts("en", n)

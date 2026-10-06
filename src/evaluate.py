"""Generate under an intervention and score with the CLaS-Bench metrics.

LFS = fraction of outputs identified as the target language (FastText LID)
OR  = LLM-as-a-judge relevance in {0,.5,1}
LSS = harmonic mean of LFS and OR
"""
from __future__ import annotations

import argparse

import torch

from attributes import lang_id
from data import eval_set, mixed_eval_set
from steering import CLAS, LAS, BlockIntervention
from utils import (MODEL, chat, ensure_dir, load_model, load_pt, n_layers, parse_layers,
                    save_json, set_seed)


@torch.no_grad()
def _generate_chunk(model, tok, prompts, layers, fn, max_new_tokens, site="block"):
    text = [chat(tok, p) for p in prompts]
    enc = tok(text, return_tensors="pt", padding=True, add_special_tokens=False)
    enc = {k: v.to(model.device) for k, v in enc.items()}
    with BlockIntervention(model, layers, fn=fn, site=site):
        g = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
    return tok.batch_decode(g[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)


@torch.no_grad()
def generate(model, tok, prompts, layers, fn=None, max_new_tokens=256, batch_size=70, site="block"):
    """Chunk prompts into batch_size-sized groups and generate.

    On CUDA OOM (a heavy teacher can leave just enough headroom that one
    unlucky batch of longer sequences tips it over, even though earlier
    batches at the same size were fine), halve the chunk size and retry rather
    than losing everything generated so far. Stays at the smaller size for the
    remaining prompts instead of growing back, to avoid oscillating retries.
    """
    outs = []
    i, bs = 0, batch_size
    while i < len(prompts):
        chunk = prompts[i : i + bs]
        try:
            outs += _generate_chunk(model, tok, chunk, layers, fn, max_new_tokens, site)
            i += bs
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            print(f"[generate] CUDA OOM, retrying batch at batch_size={bs}")
    return outs


def degenerate(text, min_chars=20, max_repeat=0.5):
    """Empty, near-empty, or one token/line repeated to fill the budget."""
    t = text.strip()
    if len(t) < min_chars:
        return True
    words = t.split()
    return len(set(words)) / len(words) < (1 - max_repeat) if len(words) > 20 else False


def score(items, completions, target="de", judge=None):
    # degenerate is reported for diagnosis (tells a saturated LFS apart from a
    # model steered into producing noise) but no longer gates LFS/LSS -- a
    # correct-language-but-repetitive completion should show up as a language
    # win with a separately-visible degenerate rate, not a silent LFS miss;
    # a judge naturally penalizes incoherent/repetitive text in OR anyway.
    bad = [degenerate(c) for c in completions]
    flags = lang_id(completions, target)
    lfs = sum(flags) / len(flags)
    out = {"n": len(flags), "LFS": lfs, "degenerate": sum(bad) / len(bad)}
    rel = judge(items, completions) if judge else None
    if rel is not None:
        ok = [r for r in rel if r is not None]
        orr = sum(ok) / len(ok) if ok else 0.0
        out["OR"] = orr
        out["judge_parsed"] = len(ok) / len(rel)
        out["LSS"] = 0.0 if lfs + orr == 0 else 2 * lfs * orr / (lfs + orr)
    return out, flags, rel


def build_fn(method, directions, layers, alpha=0.0, alpha_scale="abs", sensing=None,
             device="cuda", hint=""):
    """-> (fn, handle). handle exposes .alphas for recording."""
    if method in ("none", "prompt"):
        return None, None
    if method == "las":
        f = LAS(directions.to(device), alpha, alpha_scale)
        return f, f
    if method == "clas":
        blob = load_pt(sensing, hint)
        m = CLAS(directions, layers).to(device)
        m.load_state_dict(blob["state_dict"])
        m.input_norm = bool(blob.get("input_norm", False))  # (5c) must match training
        return m, m
    raise ValueError(method)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["none", "prompt", "las", "clas"], required=True)
    p.add_argument("--lang", default="de", help="target language (CLaS-Bench split)")
    p.add_argument("--directions", default="", help="default: runs/directions/directions_<lang>.pt")
    p.add_argument("--sensing", default="", help="default: runs/sensing/sensing_<lang>.pt")
    p.add_argument("--sensing_lang", default="",
                   help="take c_l from another language (transfer); d_l still from --lang")
    p.add_argument("--alpha", type=float, default=0.4)
    p.add_argument("--alpha_scale", choices=["abs", "norm"], default="abs")
    p.add_argument("--layers", default="all")
    p.add_argument("--prompt_lang", default="en", help="en = steer into --lang; <lang> = control; "
                   "'mixed' = pool source questions across every language (harder: the model must "
                   "also read a non-target-language question most of the time)")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=90)
    p.add_argument("--judge", default="", help="HF model id for relevance, e.g. Qwen/Qwen3-8B")
    p.add_argument("--record_alphas", default="")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--out", default="runs/eval.json")
    a = p.parse_args()

    a.directions = a.directions or f"runs/directions/directions_{a.lang}.pt"
    a.sensing = a.sensing or f"runs/sensing/sensing_{a.sensing_lang or a.lang}.pt"
    set_seed(0)
    model, tok = load_model(a.model)
    layers = parse_layers(a.layers, n_layers(model))
    D = load_pt(a.directions, f"python src/directions.py --langs {a.lang}")["directions"]
    fn, handle = build_fn(a.method, D, layers, a.alpha, a.alpha_scale, a.sensing,
                          model.device, f"python src/sensing.py --lang {a.sensing_lang or a.lang}")
    if a.record_alphas and handle is not None:
        handle.alphas = {}

    if a.prompt_lang == "mixed":
        items = mixed_eval_set(a.lang, prompted=(a.method == "prompt"))
    else:
        items = eval_set(a.prompt_lang, a.lang, prompted=(a.method == "prompt"))
    if a.limit:
        items = items[: a.limit]
    comps = generate(model, tok, [i["prompt"] for i in items], layers, fn,
                     a.max_new_tokens, a.batch_size)

    judge = None
    if a.judge:
        from judge import make_judge

        judge = make_judge(a.judge)
    metrics, flags, rel = score(items, comps, a.lang, judge)
    print(a.method, a.alpha if a.method == "las" else "", metrics)
    save_json(
        {
            "config": vars(a),
            "metrics": metrics,
            "outputs": [
                {**it, "completion": c, "in_target": bool(f), "relevance": (rel[k] if rel else None)}
                for k, (it, c, f) in enumerate(zip(items, comps, flags))
            ],
        },
        a.out,
    )
    if a.record_alphas and handle is not None:
        torch.save({l: v for l, v in handle.alphas.items()}, ensure_dir(a.record_alphas))


if __name__ == "__main__":
    main()
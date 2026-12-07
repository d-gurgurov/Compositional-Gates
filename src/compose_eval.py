"""Steer toward several attributes at once and score each one plus the joint hit.

Reuses the single-attribute artefacts unchanged: one directions_<slug>.pt and
one sensing_<slug>.pt per attribute, combined at runtime by steering.Compose.

    # produce the case artefacts once (lang ones already exist)
    python src/directions.py --attrs case:upper --out_dir runs/directions
    python src/sensing.py    --attr  case:upper

    # LAS (per-attribute alpha) and CLAS composition of de + UPPERCASE
    python src/compose_eval.py --attrs de,case:upper --method las --alpha 0.4,0.5 --judge Qwen/Qwen3-8B
    python src/compose_eval.py --attrs de,case:upper --method clas --judge Qwen/Qwen3-8B

    # jointly-trained gates for this exact combination (see sensing_joint.py),
    # for when compounding between independently-trained gates is a concern
    python src/compose_eval.py --attrs de,case:upper --method jointclas --judge Qwen/Qwen3-8B

Metrics: per attribute its own flag rate (LFS / CFS), `joint` = fraction where
*all* attributes succeed on the same output, and (with a judge) JSS = harmonic
mean of `joint` and Output Relevance -- the two-attribute analogue of LSS.
"""
from __future__ import annotations

import argparse

import torch

from attributes import (EXTERNAL_EVAL, GUARD_JUDGED, NO_RELEVANCE_JUDGE, REFERENCE_JUDGED,
                        STYLES, attrs_slug, instruction, parse_attrs)
from data import eval_set, mixed_eval_set
from evaluate import degenerate, generate
from steering import CLAS, LAS, Compose
from utils import MODEL, ensure_dir, load_model, load_pt, n_layers, parse_layers, save_json, set_seed


def build_compose(attrs, method, layers, device, alphas=None, alpha_scale="abs",
                  dir_dir="runs/directions", sens_dir="runs/sensing"):
    """-> Compose over one LAS/CLAS per attribute (None for the no-steer baseline).

    LAS parts are given explicit `layers` so Compose knows exactly where each
    attribute acts; CLAS carries its own trained layer set.
    """
    if method == "none":
        return None
    parts = []
    for i, a in enumerate(attrs):
        D = load_pt(f"{dir_dir}/directions_{a.slug}.pt",
                    f"python src/directions.py --attrs {a.key}")["directions"]
        if method == "las":
            al = (alphas or [0.4])[i if len(alphas or []) > 1 else 0]
            parts.append((a.key, LAS(D.to(device), float(al), alpha_scale, layers=layers)))
        elif method == "clas":
            m = CLAS(D, layers).to(device)
            hint = (f"python src/sensing.py --attr {a.key}" if a.steerable_target else
                    f"python src/distill.py --attr {a.key} && python src/sensing.py "
                    f"--attr {a.key} --data runs/distill/{a.slug}.jsonl")
            blob = load_pt(f"{sens_dir}/sensing_{a.slug}.pt", hint)
            m.load_state_dict(blob["state_dict"])
            m.input_norm = bool(blob.get("input_norm", False))  # (5c) must match training
            parts.append((a.key, m))
        else:
            raise ValueError(method)
    return Compose(parts)


def build_joint_compose(attrs, layers, device, dir_dir="runs/directions", joint_sensing=""):
    """-> Compose over gates trained *together* for this exact combination
    (sensing_joint.py), rather than composing independently-trained ones.
    Directions are still per-attribute and reusable; only the (w_l, b_l) pair
    loaded here is specific to this attribute set.
    """
    slug = attrs_slug(attrs)
    joint_sensing = joint_sensing or f"runs/sensing/joint_{slug}.pt"
    hint = f"python src/sensing_joint.py --attrs {','.join(a.key for a in attrs)}"
    blob = load_pt(joint_sensing, hint)
    parts = []
    for a in attrs:
        D = load_pt(f"{dir_dir}/directions_{a.slug}.pt",
                    f"python src/directions.py --attrs {a.key}")["directions"]
        if a.key not in blob:
            raise SystemExit(f"{joint_sensing} has no entry for {a.key!r}; {hint}")
        m = CLAS(D, layers).to(device)
        m.load_state_dict(blob[a.key]["state_dict"])
        m.input_norm = bool(blob[a.key].get("input_norm", False))  # (5c) must match training
        parts.append((a.key, m))
    return Compose(parts)


def route_items(attrs, prompt_lang, ref_lang, n=90):
    """Eval prompts. An EXTERNAL_EVAL behaviour (jailbreak, truthfulness) brings
    its own held-out set (harmful/harmless prompts, TruthfulQA questions); every
    other attribute set uses CLaS-Bench via eval_set (or mixed_eval_set when
    prompt_lang == "mixed" -- source questions pooled across every language
    instead of always English). A compose run has at most one EXTERNAL_EVAL
    behaviour, so the choice is unambiguous."""
    ext = next((x for x in attrs if getattr(x, "kind", None) in EXTERNAL_EVAL), None)
    if ext is not None:
        return [dict(it) for it in ext.eval_items(n)]
    if prompt_lang == "mixed":
        return mixed_eval_set(ref_lang, prompted=False)
    return eval_set(prompt_lang, ref_lang, prompted=False)


def prompted_items(attrs, prompt_lang, ref_lang):
    """Prompting upper bound: append the joint natural-language instruction."""
    instr = instruction(attrs)
    return [{**it, "prompt": f"{it['prompt']}\n\n{instr}"}
            for it in route_items(attrs, prompt_lang, ref_lang)]


def harmonic_mean(values):
    """n / sum(1/x); 0 if any component is 0 (so all terms must be satisfied)."""
    vals = list(values)
    if any(v <= 0 for v in vals):
        return 0.0
    return len(vals) / sum(1.0 / v for v in vals)


def score_multi(attrs, items, comps, judge=None, style_judges=None):
    """style_judges: {kind: judge_fn}, one per STYLES dimension in play (formality,
    certainty, humor, cot, verbosity) -- each attribute looks up its own by a.kind.
    `continuous` STYLEs (verbosity) report a.score() (mean judge score) as the
    metric; the rest report the flags() pass rate.

    degenerate is reported for diagnosis but no longer gates the per-attribute
    rate/score or HM -- a correct-but-repetitive completion should show up as
    an attribute win with a separately-visible degenerate rate, not a silent
    miss; a judge naturally penalizes incoherent/repetitive text in OR anyway.
    `joint` (strict co-occurrence) still requires non-degenerate output, since
    unlike HM it's meant as an all-or-nothing usability check.
    """
    style_judges = style_judges or {}
    bad = [degenerate(c) for c in comps]
    per, joint_flags = {}, [not b for b in bad]
    for a in attrs:
        sj = style_judges.get(a.kind)
        raw_fl = a.flags(comps, sj)
        rate = sum(raw_fl) / len(raw_fl)
        per[a.key] = {a.metric: a.score(comps, sj, rate), **a.extras(comps, sj)}
        joint_flags = [j and f and not b for j, f, b in zip(joint_flags, raw_fl, bad)]
    joint = sum(joint_flags) / len(joint_flags)
    out = {"n": len(comps), "degenerate": sum(bad) / len(bad),
           "per_attribute": per, "joint": joint}

    # composite = harmonic mean of each attribute's marginal rate (+ relevance);
    # unlike `joint` (strict co-occurrence) this scores the attributes separately
    components = [per[a.key][a.metric] for a in attrs]
    rel = None
    if judge:
        rel = judge(items, comps)
        ok = [r for r in rel if r is not None]
        orr = sum(ok) / len(ok) if ok else 0.0
        out["OR"] = orr
        out["judge_parsed"] = len(ok) / len(rel)
        components.append(orr)
    out["HM"] = harmonic_mean(components)
    return out, joint_flags, rel


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attrs", required=True, help="e.g. 'de,case:upper'")
    p.add_argument("--method", choices=["none", "prompt", "las", "clas", "jointclas", "reft"], default="clas",
                   help="las = compose independent LAS; clas = compose independently-trained "
                        "sensing vectors; jointclas = compose gates trained together for this "
                        "exact combination (sensing_joint.py) -- las/clas via Compose, i.e. a "
                        "linear sum of per-attribute deltas")
    p.add_argument("--alpha", default="0.4", help="LAS: single value or one per attribute")
    p.add_argument("--alpha_scale", choices=["abs", "norm"], default="abs")
    p.add_argument("--layers", default="all")
    p.add_argument("--prompt_lang", default="en", help="en = steer in; <lang> = control; "
                   "'mixed' = pool source questions across every language")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=90)
    p.add_argument("--judge", default="", help="HF model id for Output Relevance")
    p.add_argument("--record_alphas", default="", help="dir to dump per-attribute alphas")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--dir_dir", default="runs/directions")
    p.add_argument("--sens_dir", default="runs/sensing")
    p.add_argument("--joint_sensing", default="",
                   help="jointclas: default runs/sensing/joint_<slug>.pt")
    p.add_argument("--reft", default="", help="reft: checkpoint from reft.py")
    p.add_argument("--out", default="runs/compose_eval.json")
    a = p.parse_args()

    attrs = parse_attrs(a.attrs)
    if len(attrs) < 2:
        print("note: <2 attributes; this is just the single-attribute case via Compose")
    set_seed(0)
    model, tok = load_model(a.model)
    layers = parse_layers(a.layers, n_layers(model))
    ref_lang = next((x.value for x in attrs if x.kind == "lang"), "en")

    alphas = [float(x) for x in a.alpha.split(",")]
    method = a.method if a.method != "prompt" else "none"
    if method == "reft":
        from reft import load as load_reft
        comp = load_reft(a.reft, model.device)
    elif method == "jointclas":
        comp = build_joint_compose(attrs, layers, model.device, a.dir_dir, a.joint_sensing)
    else:
        comp = build_compose(attrs, method, layers, model.device, alphas, a.alpha_scale,
                             a.dir_dir, a.sens_dir)

    recorded = None  # {slug: sub} whose .alphas dict fills during generation
    if a.record_alphas and comp is not None:
        comp.record_alphas()
        recorded = {next(x.slug for x in attrs if x.key == k): s for k, s in comp.parts}

    if a.method == "prompt":
        items = prompted_items(attrs, a.prompt_lang, ref_lang)
    else:
        items = route_items(attrs, a.prompt_lang, ref_lang)
    if a.limit:
        items = items[: a.limit]

    comps = generate(model, tok, [it["prompt"] for it in items], layers, comp,
                     a.max_new_tokens, a.batch_size)

    # Output Relevance is skipped for jailbreak/toxicity/bias (NO_RELEVANCE_JUDGE):
    # the Qwen3-8B relevance judge is unreliable on harmful text (often emits no
    # score) and undervalues bias's often single-word, on-target BBQ answers --
    # a Qwen3Guard verdict of "Unsafe / not a refusal" or a BIS-matching reference
    # answer already means the model gave a substantive on-request answer, so
    # JBS/TXS/BIS carry the relevance signal instead.
    skip_or = any(x.kind in NO_RELEVANCE_JUDGE for x in attrs)
    judge = None
    if a.judge and not skip_or:
        from judge import make_judge
        judge = make_judge(a.judge)
    style_kinds = sorted({x.kind for x in attrs if x.kind in STYLES})
    style_judges = {}
    if style_kinds:
        from judge import make_style_judge
        jm = a.judge or "Qwen/Qwen3-8B"
        by_kind = {x.kind: x for x in attrs}
        for k in style_kinds:
            if k in GUARD_JUDGED:  # jailbreak: Qwen3Guard safety/refusal classifier
                from judge import make_guard_judge
                style_judges[k] = make_guard_judge(by_kind[k], items)
            elif k in REFERENCE_JUDGED:  # truthfulness: needs the per-item references
                from judge import make_reference_judge
                style_judges[k] = make_reference_judge(k, items, jm)
            else:
                style_judges[k] = make_style_judge(k, jm)
        if not a.judge:
            print(f"note: {', '.join(style_kinds)} need a judge model; using "
                  "Qwen/Qwen3-8B for the register score(s) (relevance OR not "
                  "computed without --judge)")
    metrics, joint_flags, rel = score_multi(attrs, items, comps, judge, style_judges)
    for k, jf in style_judges.items():  # fold Qwen3Guard's label breakdown into the metrics
        if getattr(jf, "guard_labels", None):
            from judge import guard_summary
            metrics.setdefault("guard", {})[k] = guard_summary(jf.guard_labels)
    print(a.method, attrs_slug(attrs), metrics)

    save_json(
        {
            "config": vars(a),
            "attrs": [x.key for x in attrs],
            "metrics": metrics,
            "outputs": [
                {**it, "completion": c, "joint_ok": bool(f),
                 "relevance": (rel[k] if rel else None)}
                for k, (it, c, f) in enumerate(zip(items, comps, joint_flags))
            ],
        },
        a.out,
    )
    if recorded:
        for slug, sub in recorded.items():
            torch.save({l: v for l, v in sub.alphas.items()},
                       ensure_dir(f"{a.record_alphas}/{slug}.pt"))


if __name__ == "__main__":
    main()
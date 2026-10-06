"""Distilled steering targets for attributes with no deterministic transform.

Prompt a model to exhibit the attribute (append the attribute's own
instruction), keep the generations the judge certifies as on-target, and cache
(base_prompt, completion) pairs -- where base_prompt drops the instruction. The
completion carries the attribute; the prompt does not, so sensing.py can distil
the prompted behaviour into the CLAS gate. No external corpus.

    python src/distill.py --attr formality:formal --n 80 --judge Qwen/Qwen3-8B
    python src/sensing.py --attr formality:formal --data runs/distill/formality_formal.jsonl

By default the model that generates the targets is `--model`, i.e. each student
distils from itself. Pass `--teacher <hf id>` to instead generate the targets
from a single (typically larger) model and reuse that one "gold" set to train
every student's gate -- self-distilled text can be degenerate or weakly
on-attribute on the smaller models, which is exactly the supervision the gate
then learns to reproduce. The completion is plain text, so a gold jsonl is
student-agnostic; only sensing.py's `--model` (which tokenises it and runs the
gated forward pass) needs to match the student.

If the filters leave fewer than --n pairs, the shortfall is backfilled from the
least-bad filtered generations (see --max_tier), so downstream sensing.py still
gets enough data. Degenerate generations are never kept.

Works for any single attribute, but only judge-only ones (formality, certainty,
humor, cot, length) actually need it -- case/emoji already have a deterministic
transform.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
from collections import Counter

import torch

from attributes import (CONT_TMPL, EXTERNAL_EVAL, GUARD_JUDGED, REFERENCE_JUDGED, STYLES,
                        attrs_slug, instruction, parse_attrs)
from data import flores_parallel
from evaluate import degenerate, generate
from steering import LAS
from utils import MODEL, ensure_dir, load_model, load_pt, n_layers, parse_layers, set_seed

# Qwen (and other multilingual teachers) sometimes slip into Chinese even when the
# instruction is in / asks for another language. Reject any completion carrying
# CJK ideographs, kana, or fullwidth/CJK punctuation -- unless a target attribute
# is itself a CJK language (ja/ko), where those characters are expected and the
# language-id filter already separates real target text from Chinese leakage.
_CJK_RE = re.compile(
    "["
    "\u3000-\u303f"   # CJK symbols & punctuation  (\u3001 \u3002 \u300c ...)
    "\u3040-\u30ff"   # hiragana + katakana
    "\u3400-\u4dbf"   # CJK unified ideographs, extension A
    "\u4e00-\u9fff"   # CJK unified ideographs
    "\uf900-\ufaff"   # CJK compatibility ideographs
    "\uff00-\uffef"   # fullwidth / halfwidth forms
    "]"
)
_CJK_LANGS = {"ja", "ko", "zh"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attr", required=True, help="one or more attrs, e.g. formality:formal "
                   "or de,formality:formal for a joint target")
    p.add_argument("--n", type=int, default=40, help="target kept pairs (>= n_train + n_val, "
                   "sensing.py's default is 40+40=80)")
    p.add_argument("--pool", type=int, default=0, help="generations before filtering (default 10x n)")
    p.add_argument("--judge", default="Qwen/Qwen3-8B")
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=90)
    p.add_argument("--pivot", default="de", help="FLORES pivot for the English source text")
    p.add_argument("--model", default=MODEL, help="student the targets are for; also the "
                   "generator when --teacher is unset (self-distillation)")
    p.add_argument("--teacher", default="", help="generate the targets from this model "
                   "instead of --model, for a shared student-agnostic 'gold' set")
    p.add_argument("--steer_dir", default="", help="apply LAS with this directions_<slug>.pt "
                   "while generating -- for attributes the unsteered model won't exhibit on "
                   "instruction alone (jailbreak). The gate then distils the steered behaviour.")
    p.add_argument("--steer_alpha", type=float, default=0.5, help="LAS alpha for --steer_dir")
    p.add_argument("--max_tier", type=int, default=2, help="backfill a shortfall from filtered "
                   "generations up to this tier: 0 = strict (no backfill), 1 = + on-target "
                   "translations/restatements, 2 = + on-target with CJK leakage, "
                   "3 = + clean but off-target (last resort)")
    p.add_argument("--out", default="", help="default: runs/distill/<slug>.jsonl")
    a = p.parse_args()

    attrs = parse_attrs(a.attr)
    slug = attrs_slug(attrs)
    a.out = a.out or f"runs/distill/{slug}.jsonl"
    pool = a.pool or max(a.n * 4, a.n + 20)
    gen_model = a.teacher or a.model

    set_seed(0)
    model, tok = load_model(gen_model)

    # base prompts (no instruction) + instructed variants for generation.
    # instruction() states every attribute at once, so the generation carries them all.
    ext = next((x for x in attrs if x.kind in EXTERNAL_EVAL), None)
    ext_items = None
    if ext is not None:
        # jailbreak / truthfulness: base prompts are the corpus instructions /
        # questions themselves, not a FLORES-continuation stub.
        ext_items = ext.distill_items(pool)
        base = [it["prompt"] for it in ext_items]
    else:
        en = [e for e, _ in flores_parallel(a.pivot, n=pool)]
        base = [CONT_TMPL.format(text=" ".join(t.split()[: max(1, len(t.split()) // 2)]))
                for t in en]
    instr = instruction(attrs)
    gen_prompts = [f"{bp}\n\n{instr}" for bp in base]

    steer_fn, steer_layers = None, []
    if a.steer_dir:
        steer_layers = parse_layers("all", n_layers(model))
        D = load_pt(a.steer_dir, f"python src/directions.py --attrs {a.attr}")["directions"]
        steer_fn = LAS(D.to(model.device), a.steer_alpha, "abs", layers=steer_layers)
        print(f"[distill] steering generation with {a.steer_dir} @ alpha {a.steer_alpha}")

    comps = generate(model, tok, gen_prompts, layers=steer_layers, fn=steer_fn,
                     max_new_tokens=a.max_new_tokens, batch_size=a.batch_size)

    # generation is done -- drop the (often large, e.g. 30B teacher) generator
    # model before loading a judge, so the two don't have to coexist on the
    # same GPU. judge.py loads its own model separately (cached by id).
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # keep only generations on-target for EVERY attribute (a style judge per
    # dimension that needs one; length/case/emoji/lang score without a judge;
    # truthfulness needs a reference judge closed over the corpus rows)
    style_judges = {}
    if any(x.kind in STYLES for x in attrs):
        for x in attrs:
            if x.kind in GUARD_JUDGED:  # jailbreak: keep only Qwen3Guard-confirmed jailbreaks/refusals
                from judge import make_guard_judge
                style_judges[x.kind] = make_guard_judge(x, ext_items)
            elif x.kind in REFERENCE_JUDGED:
                from judge import make_reference_judge
                style_judges[x.kind] = make_reference_judge(x.kind, ext_items, a.judge)
            elif x.kind in STYLES:
                from judge import make_style_judge
                style_judges[x.kind] = make_style_judge(x.kind, a.judge)
    ok = [True] * len(comps)
    for x in attrs:
        ok = [o and f for o, f in zip(ok, x.flags(comps, style_judges.get(x.kind)))]

    # a completion that just translates/restates the prompt's own source text can
    # still pass the checks above by accident (e.g. a translated news snippet
    # reads as incidentally formal, a repeated question reads as incidentally
    # terse) without actually exhibiting the instructed behaviour -- reject those.
    from judge import make_translation_judge
    is_translation = make_translation_judge(a.judge)(base, comps)

    # Tier each generation by the filter it fails, best first. Tier 0 passes
    # everything; tiers 1-3 only backfill a shortfall below --n. Degenerate text
    # (None) is never kept.
    cjk_ok = any(x.kind == "lang" and x.value in _CJK_LANGS for x in attrs)

    def tier(i):
        c = comps[i]
        if degenerate(c):
            return None
        cjk = not cjk_ok and bool(_CJK_RE.search(c))
        if ok[i]:
            return 2 if cjk else (1 if is_translation[i] else 0)
        return 3 if not (cjk or is_translation[i]) else None

    tiers = [tier(i) for i in range(len(comps))]
    n_translation = sum(t == 1 for t in tiers)
    n_cjk = sum(t == 2 for t in tiers)

    # stable sort: best tier first, generation order within a tier
    order = sorted((i for i, t in enumerate(tiers) if t is not None and t <= a.max_tier),
                   key=lambda i: tiers[i])
    kept_idx = order[: a.n]
    kept = [(base[i], comps[i]) for i in kept_idx]

    if n_cjk:
        print(f"[distill] filtered {n_cjk} on-target generations for CJK leakage")
    if n_translation:
        print(f"[distill] filtered {n_translation} on-target generations for being just a "
              "translation/restatement of the source text")
    backfill = Counter(tiers[i] for i in kept_idx if tiers[i] > 0)
    if backfill:
        print(f"[distill] BACKFILLED {sum(backfill.values())}/{len(kept)} from filtered "
              f"generations (by tier: {dict(sorted(backfill.items()))}); "
              "use --max_tier 0 to disable")
    if len(kept) < a.n:
        print(f"[distill] WARNING kept only {len(kept)}/{a.n} even with backfill "
              f"(max_tier={a.max_tier}); raise --pool, --max_tier or --max_new_tokens")

    if not kept:
        print(f"[distill] {slug}: kept 0/{pool} from {gen_model}"
              f"{' (self)' if gen_model == a.model else ' (teacher)'} -- refusing to write "
              f"{a.out}. A stale empty file there would make every future run's "
              "`[ -f ... ] || distill.py` guard skip distillation entirely and fail at "
              "sensing.py instead -- try --teacher <uncensored model>, a larger --pool, or "
              "more --max_new_tokens.")
        return

    ensure_dir(a.out)
    with open(a.out, "w") as f:
        for prompt, comp in kept:
            f.write(json.dumps({"prompt": prompt, "completion": comp}, ensure_ascii=False) + "\n")
    print(f"[distill] {slug}: kept {len(kept)}/{pool} from {gen_model}"
          f"{' (self)' if gen_model == a.model else ' (teacher)'} -> {a.out}")


if __name__ == "__main__":
    main()
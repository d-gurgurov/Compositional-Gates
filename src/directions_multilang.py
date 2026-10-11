"""Second cross-lingual setting: refit the 'lang' (output-language) steering
directions with the 7 unseen input languages from cross_lingual_eval.py
(zh/pt/hi/fr/cz/el/no) folded into the diff-of-means negative pool, instead
of contrasting each trained language only against the other 8 trained ones
(data.py's probe_set(style="multi"), the real campaign's default -- see
run-single.sh/run-double.sh's PROBE_STYLE). Behaviour (cot/formality/humor)
directions are untouched -- this ablation only touches the lang half.

Every output is written under directions_multilang/, never touching the
original directions/ directory, so this is a strictly additive artifact next
to the main campaign's.

    python src/directions_multilang.py --model meta-llama/Llama-3.1-8B-Instruct \
        --langs de,ja,ru,ko,es,it,ar,pl,en --run_dir runs/llama-3.1-8b-instruct
"""
from __future__ import annotations

import argparse

import torch

from data import LANGS, TASK_TMPL, flores_parallel
from directions import collect, mean_diff, auc
from pathlib import Path

from utils import load_model, n_layers, parse_layers, save_json, set_seed

# display names for the 7 unseen input languages (cross_lingual_eval.py),
# used only to word the negative-pool prompts -- kept separate from data.py's
# LANGS so this ablation never touches the shared dict other code iterates.
NEW_LANG_NAMES = {
    "zh": "Chinese", "pt": "Portuguese", "hi": "Hindi", "fr": "French",
    "cz": "Czech", "el": "Greek", "no": "Norwegian",
}


def lang_name(code):
    return LANGS[code][1] if code in LANGS else NEW_LANG_NAMES[code]


def probe_set_wide(lang, other_langs, n=200, **kw):
    """Like data.py's probe_set(style="multi"), but the negative pool is
    round-robin over `other_langs` (trained + new unseen codes), not just
    "every other LANGS entry"."""
    pairs = flores_parallel(lang, n=n, **kw)
    name = lang_name(lang)
    pos = [TASK_TMPL.format(text=en, lang=name) for en, _ in pairs]
    neg = [TASK_TMPL.format(text=en, lang=lang_name(other_langs[i % len(other_langs)]))
           for i, (en, _) in enumerate(pairs)]
    return pos + neg, [1] * len(pos) + [0] * len(neg)


def extract_multilang(model, tok, langs, new_langs, layers, n_probe, batch_size):
    out = {}
    for lang in langs:
        other = [l for l in langs if l != lang] + list(new_langs)
        prompts, labels = probe_set_wide(lang, other, n=n_probe)
        pos = [p for p, y in zip(prompts, labels) if y == 1]
        neg = [p for p, y in zip(prompts, labels) if y == 0]
        pos_acts = collect(model, tok, pos, layers, batch_size, True)
        neg_acts = collect(model, tok, neg, layers, batch_size, True)
        y = torch.tensor([1] * len(pos) + [0] * len(neg))
        D = torch.zeros(n_layers(model), neg_acts[layers[0]].shape[-1])
        aucs = {}
        for l in layers:
            a = torch.cat([pos_acts[l], neg_acts[l]], 0)
            D[l] = mean_diff(a, y)
            aucs[l] = auc(a @ D[l], y)
        out[lang] = (D, aucs)
        print(f"{lang}: peak probe AUC {max(aucs.values()):.3f} at layer "
              f"{max(aucs, key=aucs.get)} (negatives: {len(langs) - 1} trained + {len(new_langs)} new)")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--langs", required=True, help="trained languages to refit, comma-separated")
    p.add_argument("--new_langs", default="zh,pt,hi,fr,cz,el,no")
    p.add_argument("--model", required=True)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--n_probe", type=int, default=200)
    p.add_argument("--layers", default="all")
    p.add_argument("--batch_size", type=int, default=90)
    a = p.parse_args()

    langs = a.langs.split(",")
    new_langs = a.new_langs.split(",")
    out_dir = f"{a.run_dir}/directions_multilang"
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    set_seed(0)
    model, tok = load_model(a.model)
    layers = parse_layers(a.layers, n_layers(model))

    dirs = extract_multilang(model, tok, langs, new_langs, layers, a.n_probe, a.batch_size)
    for lang, (D, aucs) in dirs.items():
        out = f"{out_dir}/directions_{lang}.pt"
        torch.save({"directions": D, "layers": layers, "style": "multi+new_input_langs", "lang": lang}, out)
        save_json({str(l): v for l, v in aucs.items()}, out.replace(".pt", "_auc.json"))
        print(f"  wrote {out}")


if __name__ == "__main__":
    main()

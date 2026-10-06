"""Per-block steering directions d_l from last-token residual activations.

Default probe is difference-in-means (unit-norm, oriented so that h.d correlates
positively with the German label). Swap in an RFM probe here if you want to match
Hsu et al. exactly -- the rest of the pipeline is agnostic to how d_l was obtained.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from attributes import parse_attrs
from data import probe_set
from steering import BlockIntervention
from utils import chat, load_model, n_layers, parse_layers, save_json, set_seed, MODEL


@torch.no_grad()
def collect(model, tok, prompts, layers, batch_size=70, as_chat=True, fn=None, site="block"):
    """-> {layer: (N, k) float32 tensor of last-token activations}.

    fn, if given, is a BlockIntervention rewrite applied at the same time as the
    capture -- the cached activation is still the *pre-fn* residual at that block
    (see BlockIntervention._hook), so this captures the intervened trajectory,
    layer by layer, in one forward pass.
    """
    out: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        text = [chat(tok, p) for p in batch] if as_chat else batch
        enc = tok(text, return_tensors="pt", padding=True, add_special_tokens=not as_chat)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with BlockIntervention(model, layers, fn=fn, capture=True, site=site) as hooks:
            model(**enc)
        for l, v in hooks.stacked().items():
            out[l].append(v)
    return {l: torch.cat(v, 0) for l, v in out.items()}


def mean_diff(acts: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    d = acts[labels == 1].mean(0) - acts[labels == 0].mean(0)
    return d / d.norm()


def auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Rank-based ROC-AUC; a quick sanity check on separability per layer."""
    order = scores.argsort()
    ranks = torch.empty_like(order, dtype=torch.float)
    ranks[order] = torch.arange(1, len(scores) + 1, dtype=torch.float)
    n1, n0 = int((labels == 1).sum()), int((labels == 0).sum())
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def extract(model, tok, prompts, labels, layers, batch_size=70, as_chat=True):
    acts = collect(model, tok, prompts, layers, batch_size, as_chat)
    y = torch.tensor(labels)
    D = torch.zeros(n_layers(model), acts[layers[0]].shape[-1])
    aucs = {}
    for l in layers:
        D[l] = mean_diff(acts[l], y)
        aucs[l] = auc(acts[l] @ D[l], y)
    return D, aucs


def extract_multi(model, tok, langs, layers, n_probe=200, style="template", batch_size=70):
    """Directions for several languages; the English negatives are shared.

    probe_set draws the same English sentences in the same order for every
    target language, so the y=0 activations are identical and only need one
    forward pass for style="template" -- style="multi" negatives differ per
    language (pooled across the *other* languages), so they never match and
    this naturally recomputes them every time instead.
    """
    as_chat = style in ("template", "multi")
    neg_acts, neg_key, out = None, None, {}
    for lang in langs:
        prompts, labels = probe_set(lang, n=n_probe, style=style)
        pos = [p for p, y in zip(prompts, labels) if y == 1]
        neg = [p for p, y in zip(prompts, labels) if y == 0]
        # only reuse if the negative pool really is identical; a language whose
        # FLORES config resolves to a different repo can shift the sentence order
        if neg_acts is None or neg != neg_key:
            neg_acts, neg_key = collect(model, tok, neg, layers, batch_size, as_chat), neg
        pos_acts = collect(model, tok, pos, layers, batch_size, as_chat)
        y = torch.tensor([1] * len(pos) + [0] * len(neg))
        D = torch.zeros(n_layers(model), neg_acts[layers[0]].shape[-1])
        aucs = {}
        for l in layers:
            a = torch.cat([pos_acts[l], neg_acts[l]], 0)
            D[l] = mean_diff(a, y)
            aucs[l] = auc(a @ D[l], y)
        out[lang] = (D, aucs)
        print(f"{lang}: peak probe AUC {max(aucs.values()):.3f} at layer "
              f"{max(aucs, key=aucs.get)}")
    return out


def extract_attr(model, tok, attr, layers, n_probe=200, batch_size=70, natural_dir=""):
    """One direction for any attribute via its own pos/neg probe contrast.

    lang goes through the same template probe as extract_multi (identical
    directions_<lang>.pt), so this path also serves non-lang attributes such
    as case:upper without a special case here.

    natural_dir: read the contrast from teacher-distilled exhibited text
    (attr.natural_probe) instead of the instructed contrast (attr.probe) --
    plain text either way, not chat-formatted (as_chat=False), since exhibited
    text isn't a user instruction.
    """
    if natural_dir:
        pos, neg = attr.natural_probe(natural_dir, n=n_probe)
        as_chat = False
    else:
        pos, neg = attr.probe(n=n_probe)
        as_chat = attr.probe_as_chat
    prompts, labels = pos + neg, [1] * len(pos) + [0] * len(neg)
    return extract(model, tok, prompts, labels, layers, batch_size, as_chat=as_chat)


def cross_similarity(dirs, layers):
    """Per-layer cosine similarity between the direction of each language pair."""
    langs = list(dirs)
    rows = []
    for l in layers:
        for i, a in enumerate(langs):
            for b in langs[i + 1 :]:
                da, db = dirs[a][0][l], dirs[b][0][l]
                rows.append({"layer": l, "a": a, "b": b,
                             "cos": float(torch.dot(da, db) / (da.norm() * db.norm()))})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--langs", default="de,ja,ru,ko,es")
    p.add_argument("--attrs", default="",
                   help="e.g. 'case:upper' or 'de,case:upper'; one file per attribute. "
                        "Uses the generic per-attribute probe (no shared negatives).")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--out_dir", default="runs")
    p.add_argument("--n_probe", type=int, default=200)
    p.add_argument("--probe_style", choices=["template", "parallel", "multi"], default="template",
                   help="multi = negatives pooled across every OTHER language instead of "
                        "just English (data.probe_set)")
    p.add_argument("--layers", default="all")
    p.add_argument("--batch_size", type=int, default=90)
    p.add_argument("--natural_dir", default="",
                   help="for --attrs: read the probe contrast from teacher-distilled "
                        "exhibited text under this dir (distill.py's gold set) instead "
                        "of an instructed contrast -- see Attribute.natural_probe")
    a = p.parse_args()

    set_seed(0)
    model, tok = load_model(a.model)
    layers = parse_layers(a.layers, n_layers(model))

    if a.attrs:  # generic path: one direction file per attribute (any kind)
        Path(a.out_dir).mkdir(parents=True, exist_ok=True)
        attrs = parse_attrs(a.attrs)
        for attr in attrs:
            D, aucs = extract_attr(model, tok, attr, layers, a.n_probe, a.batch_size, a.natural_dir)
            torch.save({"directions": D, "layers": layers, "attr": attr.key},
                       f"{a.out_dir}/directions_{attr.slug}.pt")
            save_json({str(k): v for k, v in aucs.items()},
                      f"{a.out_dir}/directions_{attr.slug}_auc.json")
            print(f"{attr.key}: peak probe AUC {max(aucs.values()):.3f} at layer "
                  f"{max(aucs, key=aucs.get)}")
        return

    langs = [l.strip() for l in a.langs.split(",")]
    dirs = extract_multi(model, tok, langs, layers, a.n_probe, a.probe_style, a.batch_size)
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    for lang, (D, aucs) in dirs.items():
        torch.save({"directions": D, "layers": layers, "style": a.probe_style, "lang": lang},
                   f"{a.out_dir}/directions_{lang}.pt")
        save_json({str(k): v for k, v in aucs.items()}, f"{a.out_dir}/directions_{lang}_auc.json")

    if len(langs) > 1:  # do the language directions point anywhere near each other?
        sims = cross_similarity(dirs, layers)
        with open(f"{a.out_dir}/direction_similarity.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["layer", "a", "b", "cos"])
            w.writeheader()
            w.writerows(sims)
        mid = [s for s in sims if s["layer"] == layers[len(layers) // 2]]
        print("mid-layer cosine:", {f"{s['a']}-{s['b']}": round(s["cos"], 2) for s in mid})


if __name__ == "__main__":
    main()
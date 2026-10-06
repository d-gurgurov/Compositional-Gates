"""K-Steering baseline (Oozeer et al. 2025, "Beyond Linear Steering: Unified
Multi-Attribute Control for Language Models", EMNLP Findings): a single
non-linear multi-label classifier trained on residual activations, steered by
following its logit gradients at inference (Algorithm 1 in the paper), instead
of composing independent per-attribute vectors (steering.Compose). A single
attribute has no cross-attribute interference to resolve, so this baseline is
only meaningful for --attrs with >= 2 entries -- see compose_eval.py for the
single-attribute path (evaluate.py).

Classifier (paper Section 3): MLP d_model -> 256 -> 256 -> K, ReLU, one output
unit per attribute in the combo. The paper trains it on a single K-way dataset
where every example carries all K labels at once (TONEBANK/DEBATEMIX); this
repo's attributes have no such joint dataset, only each attribute's own pos/neg
probe contrast (attributes.py, the same one directions.py uses). Training is
therefore a masked multi-label BCE: an example only supervises its own
attribute's output unit, every other unit is masked out of its loss.

Steering (Algorithm 1, generalized): a_{k+1} = a_k + sum_i alpha_i * u_i(a_k)
(target) - sum_j alpha_j * u_j(a_k) (avoid), where u_i is attribute i's own
logit gradient at a_k, unit-normalized, decayed by decay^k over multiple steps.
The paper uses one flat, un-normalized alpha shared by every target/avoid
logit and calibrates it per attribute-combination with its own binary search;
a raw classifier gradient has an arbitrary, largely attribute-specific scale
that shrinks toward zero wherever the classifier is confident (most places,
once well trained), so a shared alpha applied to the combined raw gradient
mostly does nothing. Normalizing each attribute's gradient first makes alpha
mean the same thing it does for LAS -- a literal residual-stream magnitude --
so each attribute can reuse the alpha sweep_las.py already tuned for it
(--alpha, same single-value-or-one-per-attribute convention as
compose_eval.py's LAS --alpha) instead of a separate binary search. Applied
independently at every layer in --layers with the same classifier (paper
Section 6, "multi-layer K-Steering"), matching how LAS/CLAS already act across
every layer here rather than the paper's single-layer default. Needs a locally
re-enabled autograd graph, since generation runs under torch.no_grad().

    python src/k_steer.py --attrs de,humor:funny --alpha 0.5,0.25 --judge Qwen/Qwen3-8B --out runs/.../k-steer.json
"""
from __future__ import annotations

import argparse

import torch
from torch import nn

from attributes import GUARD_JUDGED, NO_RELEVANCE_JUDGE, REFERENCE_JUDGED, STYLES, attrs_slug, parse_attrs
from compose_eval import route_items, score_multi
from directions import collect
from evaluate import generate
from utils import MODEL, load_model, n_layers, parse_layers, save_json, set_seed


class KSteerClassifier(nn.Module):
    def __init__(self, d_model, n_attrs, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_attrs),
        )

    def forward(self, a):
        return self.net(a)


def train_classifier(model, tok, attrs, layer, n_probe=200, batch_size=70,
                     epochs=30, seed=0):
    """One MLP over the union of every attribute's own pos/neg probe contrast.

    Attribute i's activations fill column i of the label matrix with a binary
    0/1 and every other column with NaN, so its examples never contribute
    gradient to another attribute's unit. Reports held-out (last 20% per
    attribute) accuracy as a diagnostic only -- nothing is gated on it, matching
    the paper's "sufficient for high accuracy" rather than an early-stop target.
    """
    g = torch.Generator().manual_seed(seed)
    train_x, train_y, val_x, val_y = [], [], [], []
    for i, a in enumerate(attrs):
        pos, neg = a.probe(n=n_probe)
        prompts, labels = pos + neg, [1] * len(pos) + [0] * len(neg)
        perm = torch.randperm(len(prompts), generator=g).tolist()
        prompts = [prompts[j] for j in perm]
        labels = torch.tensor([labels[j] for j in perm], dtype=torch.float)
        acts = collect(model, tok, prompts, [layer], batch_size, a.probe_as_chat)[layer]
        y = torch.full((len(prompts), len(attrs)), float("nan"))
        y[:, i] = labels
        n_val = max(1, len(prompts) // 5)
        train_x.append(acts[n_val:]); train_y.append(y[n_val:])
        val_x.append(acts[:n_val]); val_y.append(y[:n_val])
    X, Y = torch.cat(train_x).to(model.device), torch.cat(train_y).to(model.device)
    Xv, Yv = torch.cat(val_x).to(model.device), torch.cat(val_y).to(model.device)

    clf = KSteerClassifier(X.shape[-1], len(attrs)).to(model.device)
    opt = torch.optim.Adam(clf.parameters())
    bce = nn.BCEWithLogitsLoss(reduction="none")
    for _ in range(epochs):
        for idx in torch.randperm(len(X), generator=g).split(32):
            mask = ~Y[idx].isnan()
            loss = (bce(clf(X[idx]), Y[idx].nan_to_num()) * mask).sum() / mask.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step()

    with torch.no_grad():
        mask = ~Yv.isnan()
        acc = (((clf(Xv) > 0).float() == Yv) & mask).sum() / mask.sum().clamp(min=1)
    return clf, float(acc)


class KSteer:
    """Algorithm 1 as a BlockIntervention fn(idx, h) -> steered h.

    target/avoid are output-unit indices into clf; target_alphas/avoid_alphas
    give each one's own weight (see module docstring) instead of Algorithm 1's
    single flat alpha.
    """

    def __init__(self, clf, target, target_alphas, avoid, avoid_alphas, steps=1, decay=1.0):
        self.clf, self.target, self.avoid = clf, target, avoid
        self.target_alphas = torch.tensor(target_alphas, dtype=torch.float)
        self.avoid_alphas = torch.tensor(avoid_alphas, dtype=torch.float)
        self.steps, self.decay = steps, decay

    def forward(self, idx, h):
        """Per-attribute steepest ascent/descent: each attribute's raw logit
        gradient is unit-normalized before being scaled by its own alpha, so
        alpha means the same physical residual-stream magnitude it does for
        LAS (h += alpha * unit_direction) -- a raw, un-normalized classifier
        gradient has an arbitrary scale that shrinks toward zero wherever the
        classifier is confident, which is most places once it's well trained,
        so a LAS-sized alpha applied to it directly barely moves the
        activation at all.
        """
        dtype, eps = h.dtype, 1e-6
        with torch.enable_grad():
            a = h.detach().float().requires_grad_(True)
            for k in range(self.steps):
                logits = self.clf(a)
                delta = torch.zeros_like(a)
                decay = self.decay ** k
                for i, w in zip(self.target, self.target_alphas.tolist()):
                    (g,) = torch.autograd.grad(logits[..., i].sum(), a, retain_graph=True)
                    delta = delta + w * decay * g / (g.norm(dim=-1, keepdim=True) + eps)
                for j, w in zip(self.avoid, self.avoid_alphas.tolist()):
                    (g,) = torch.autograd.grad(logits[..., j].sum(), a, retain_graph=True)
                    delta = delta - w * decay * g / (g.norm(dim=-1, keepdim=True) + eps)
                a = (a + delta).detach().requires_grad_(True)
        return a.detach().to(dtype)

    __call__ = forward


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attrs", required=True, help="target attributes, e.g. 'de,humor:funny'")
    p.add_argument("--avoid", default="", help="attributes to steer away from, same syntax")
    p.add_argument("--layer", type=int, default=-1, help="classifier probe layer; default n_layers // 2")
    p.add_argument("--layers", default="all", help="layers the intervention runs at")
    p.add_argument("--n_probe", type=int, default=200)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--alpha", default="0.5", help="target attributes' weight: single "
                   "value or one per --attrs, e.g. sweep_las.py's tuned per-attribute "
                   "alphas (same convention as compose_eval.py's LAS --alpha)")
    p.add_argument("--avoid_alpha", default="", help="--avoid weight(s), same convention; "
                   "default reuses --alpha's first value")
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--decay", type=float, default=1.0)
    p.add_argument("--prompt_lang", default="en")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=90)
    p.add_argument("--judge", default="", help="HF model id for Output Relevance")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--out", default="runs/k-steer.json")
    a = p.parse_args()

    attrs = parse_attrs(a.attrs)
    avoid_attrs = parse_attrs(a.avoid) if a.avoid else []
    if len(attrs) + len(avoid_attrs) < 2:
        print("note: <2 attributes; K-Steering is a compositional-only baseline")
    set_seed(0)
    model, tok = load_model(a.model)
    layers = parse_layers(a.layers, n_layers(model))
    layer = a.layer if a.layer >= 0 else n_layers(model) // 2
    ref_lang = next((x.value for x in attrs if x.kind == "lang"), "en")

    all_attrs = attrs + avoid_attrs
    clf, val_acc = train_classifier(model, tok, all_attrs, layer, a.n_probe, a.batch_size, a.epochs)
    print(f"classifier val accuracy {val_acc:.3f} at layer {layer}")
    alphas = [float(x) for x in a.alpha.split(",")]
    target_alphas = alphas if len(alphas) == len(attrs) else [alphas[0]] * len(attrs)
    av = [float(x) for x in a.avoid_alpha.split(",")] if a.avoid_alpha else [alphas[0]]
    avoid_alphas = av if len(av) == len(avoid_attrs) else [av[0]] * len(avoid_attrs)
    ksteer = KSteer(clf, list(range(len(attrs))), target_alphas,
                    list(range(len(attrs), len(all_attrs))), avoid_alphas, a.steps, a.decay)

    items = route_items(attrs, a.prompt_lang, ref_lang)
    if a.limit:
        items = items[: a.limit]
    comps = generate(model, tok, [it["prompt"] for it in items], layers, ksteer,
                     a.max_new_tokens, a.batch_size)

    skip_or = any(x.kind in NO_RELEVANCE_JUDGE for x in attrs)
    judge = None
    if a.judge and not skip_or:
        from judge import make_judge
        judge = make_judge(a.judge)
    style_kinds = sorted({x.kind for x in attrs if x.kind in STYLES})
    style_judges = {}
    if style_kinds:
        jm = a.judge or "Qwen/Qwen3-8B"
        by_kind = {x.kind: x for x in attrs}
        for k in style_kinds:
            if k in GUARD_JUDGED:
                from judge import make_guard_judge
                style_judges[k] = make_guard_judge(by_kind[k], items)
            elif k in REFERENCE_JUDGED:
                from judge import make_reference_judge
                style_judges[k] = make_reference_judge(k, items, jm)
            else:
                from judge import make_style_judge
                style_judges[k] = make_style_judge(k, jm)
        if not a.judge:
            print(f"note: {', '.join(style_kinds)} need a judge model; using "
                  "Qwen/Qwen3-8B for the register score(s) (relevance OR not "
                  "computed without --judge)")

    metrics, joint_flags, rel = score_multi(attrs, items, comps, judge, style_judges)
    for k, jf in style_judges.items():
        if getattr(jf, "guard_labels", None):
            from judge import guard_summary
            metrics.setdefault("guard", {})[k] = guard_summary(jf.guard_labels)
    metrics["classifier_val_accuracy"] = val_acc
    print("k-steer", attrs_slug(attrs), metrics)

    save_json(
        {
            "config": vars(a),
            "attrs": [x.key for x in attrs],
            "avoid": [x.key for x in avoid_attrs],
            "metrics": metrics,
            "outputs": [
                {**it, "completion": c, "joint_ok": bool(f),
                 "relevance": (rel[k] if rel else None)}
                for k, (it, c, f) in enumerate(zip(items, comps, joint_flags))
            ],
        },
        a.out,
    )


if __name__ == "__main__":
    main()

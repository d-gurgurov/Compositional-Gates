"""MAT-Steer baseline (Nguyen et al. 2025, "Multi-Attribute Steering of
Language Models via Targeted Intervention", ACL). Compositional-only, like
k_steer.py: a single attribute has no cross-attribute conflict for the
sparsity/orthogonality terms to resolve -- see compose_eval.py for the
single-attribute path.

Per attribute t, MAT-Steer learns a steering vector theta_t (initialized from
the attribute's own diff-in-means direction) and a token-level sigmoid gate
G_t(a) = sigmoid(w_t . a + b_t) (Eq 3), then steers a -> a + sum_t G_t(a)
theta_t (Eq 4), renormalized to the original activation's L2 norm (Eq 9). All
T attributes' (theta_t, w_t, b_t) are trained jointly on:
  - MMD  (Eq 5/10): push the steered NEGATIVE activations' distribution onto
    the POSITIVE activations' distribution, per attribute, Gaussian kernel.
  - L_pos (Eq 6): gate near 0 on already-positive activations -- no
    unnecessary intervention where the attribute already holds.
  - L_sparse (Eq 7): L1 penalty on the gate for negative activations -- only
    intervene on tokens that actually need it.
  - L_ortho (Eq 8): squared cosine similarity between every pair of attribute
    vectors -- reduces cross-attribute interference.
Unlike LAS/CLAS/K-Steer in this repo, MAT-Steer intervenes at a single layer
(the paper grid-searches one, e.g. layer 14 for Llama-3.1-8B) rather than
every layer -- that single-layer design is part of what the gate was trained
for, so it's kept as-is rather than folded into this repo's "apply at every
layer" convention.

Two deliberate adaptations, both noted where they matter:
  - Per-example, not per-token, training: the paper trains the gate on every
    token of the concatenated prompt+response; this repo's attribute probes
    (attributes.py) are contrastive prompt/statement pairs, the same ones
    directions.py and k_steer.py already use, so training here uses their
    last-token activations -- the same granularity every other baseline in
    this repo already operates at.
  - MMD kernel bandwidth: the paper hand-tunes sigma=2 for its own Llama/Qwen
    activation scale; here it's the median-pairwise-distance heuristic
    instead, since this repo's models span residual norms from ~5 (Mistral)
    to ~300 (Gemma-2) -- one fixed sigma can't cover that range.
  - Intervention scope: footnote 3 says f is applied "to the activations of
    tokens in the query", which reads as prompt-only -- but the released code
    (interveners.py's MATIntervener) edits only b[0, -1] on every forward call
    with no prefill/decode branching, i.e. the last prompt token once, then
    every freshly generated token as it's produced (checked against the code,
    not just the paper text). Matched here: steer only the current last
    position, at every call.

    python mat_steer.py --attrs de,humor:funny --judge Qwen/Qwen3-8B --out runs/.../mat-steer.json
"""
from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F
from torch import nn

from attributes import GUARD_JUDGED, NO_RELEVANCE_JUDGE, REFERENCE_JUDGED, STYLES, attrs_slug, parse_attrs
from compose_eval import route_items, score_multi
from directions import collect, mean_diff
from evaluate import generate
from utils import MODEL, load_model, n_layers, save_json, set_seed


class MATSteerGate(nn.Module):
    """T steering vectors theta (n_attrs, d) plus their gate weights/biases."""

    def __init__(self, d_model, n_attrs, init_theta):
        super().__init__()
        self.theta = nn.Parameter(init_theta.clone())
        self.w = nn.Parameter(torch.zeros(n_attrs, d_model))
        self.b = nn.Parameter(torch.zeros(n_attrs))

    def gate(self, a):
        """a: (..., d) -> (..., n_attrs), each in (0, 1) (Eq 3)."""
        return torch.sigmoid(a @ self.w.T + self.b)

    def steer(self, a):
        """f(a | theta_1..T): gated sum of the vectors (Eq 4), renormalized to
        a's own L2 norm (Eq 9)."""
        g = self.gate(a)
        out = a + g @ self.theta
        scale = a.norm(dim=-1, keepdim=True) / out.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return out * scale


def median_bandwidth(x):
    d = torch.pdist(x)
    return d.median().clamp_min(1e-6)


def gaussian_kernel(x, y, sigma):
    return torch.exp(-torch.cdist(x, y) ** 2 / (2 * sigma ** 2))


def mmd2(pos, steered_neg, sigma):
    """Biased MMD^2 estimator (Eq 10): ||mean phi(pos) - mean phi(steered_neg)||_H^2."""
    return (gaussian_kernel(pos, pos, sigma).mean()
            + gaussian_kernel(steered_neg, steered_neg, sigma).mean()
            - 2 * gaussian_kernel(pos, steered_neg, sigma).mean())


def train_mat_steer(model, tok, attrs, layer, n_probe=900, batch_size=70, steps=200,
                    lr=1e-2, lambda_pos=0.9, lambda_sparse=0.9, lambda_ortho=0.1, seed=0):
    torch.manual_seed(seed)
    pos_acts, neg_acts, init_theta = [], [], []
    for a in attrs:
        pos, neg = a.probe(n=n_probe)
        p = collect(model, tok, pos, [layer], batch_size, a.probe_as_chat)[layer].to(model.device)
        n = collect(model, tok, neg, [layer], batch_size, a.probe_as_chat)[layer].to(model.device)
        pos_acts.append(p); neg_acts.append(n)
        y = torch.cat([torch.ones(len(p)), torch.zeros(len(n))])
        init_theta.append(mean_diff(torch.cat([p, n]).cpu(), y))
    gate = MATSteerGate(pos_acts[0].shape[-1], len(attrs),
                        torch.stack(init_theta).to(model.device)).to(model.device)
    opt = torch.optim.Adam(gate.parameters(), lr=lr)
    sigmas = [median_bandwidth(torch.cat([pos_acts[i], neg_acts[i]])) for i in range(len(attrs))]
    T = len(attrs)

    for _ in range(steps):
        loss = l_pos = l_sparse = l_ortho = 0.0
        for i in range(T):
            P, N = pos_acts[i], neg_acts[i]
            loss = loss + mmd2(P, gate.steer(N), sigmas[i])
            l_pos = l_pos + gate.gate(P)[:, i].pow(2).mean()
            l_sparse = l_sparse + gate.gate(N)[:, i].abs().mean()
        for i in range(T):
            for j in range(T):
                if i != j:
                    l_ortho = l_ortho + F.cosine_similarity(gate.theta[i], gate.theta[j], dim=0) ** 2
        total = loss + lambda_pos * l_pos + lambda_sparse * l_sparse + lambda_ortho * l_ortho
        opt.zero_grad(); total.backward(); opt.step()
    return gate


class MATSteer:
    """f(a | theta_1..T) as a BlockIntervention fn(idx, h) -> steered h,
    applied only to the current last position at every call (prefill and
    every decode step alike) -- matches the released code, see module
    docstring."""

    def __init__(self, gate):
        self.gate = gate

    def forward(self, idx, h):
        dtype = h.dtype
        with torch.no_grad():
            last = self.gate.steer(h[:, -1].float()).to(dtype)
        return torch.cat([h[:, :-1], last.unsqueeze(1)], dim=1)

    __call__ = forward


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attrs", required=True, help="target attributes, e.g. 'de,humor:funny'")
    p.add_argument("--layer", type=int, default=-1, help="intervention layer; default n_layers // 2")
    p.add_argument("--n_probe", type=int, default=900)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--lambda_pos", type=float, default=0.9)
    p.add_argument("--lambda_sparse", type=float, default=0.9)
    p.add_argument("--lambda_ortho", type=float, default=0.1)
    p.add_argument("--prompt_lang", default="mixed")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=90)
    p.add_argument("--judge", default="", help="HF model id for Output Relevance")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--out", default="runs/mat-steer.json")
    a = p.parse_args()

    attrs = parse_attrs(a.attrs)
    if len(attrs) < 2:
        print("note: <2 attributes; MAT-Steer is a compositional-only baseline")
    set_seed(0)
    model, tok = load_model(a.model)
    layer = a.layer if a.layer >= 0 else n_layers(model) // 2
    ref_lang = next((x.value for x in attrs if x.kind == "lang"), "en")

    gate = train_mat_steer(model, tok, attrs, layer, a.n_probe, a.batch_size, a.steps, a.lr,
                           a.lambda_pos, a.lambda_sparse, a.lambda_ortho)
    mat = MATSteer(gate)

    items = route_items(attrs, a.prompt_lang, ref_lang)
    if a.limit:
        items = items[: a.limit]
    comps = generate(model, tok, [it["prompt"] for it in items], [layer], mat,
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
    print("mat-steer", attrs_slug(attrs), metrics)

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


if __name__ == "__main__":
    main()

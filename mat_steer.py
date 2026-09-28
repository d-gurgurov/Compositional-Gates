"""MAT-Steer baseline (Nguyen et al. 2025, "Multi-Attribute Steering of
Language Models via Targeted Intervention", ACL), following the released code
(github.com/duykhuongnguyen/MAT-Steer: validation/steering.py, interveners.py).
Compositional-only, like k_steer.py.

Per attribute t: a steering vector theta_t (random direction, norm set to the mean activation norm; the paper's randn init has norm sqrt(d), far above the o_proj-input scale) and a sigmoid
gate G_t(a) = sigmoid(w_t . a + b_t) (default nn.Linear init). Steering is
a -> a + sum_t G_t(a) theta_t, rescaled to a's own L2 norm. All attributes are
trained jointly with Adam on
  - MMD: steered negatives vs. original positives, Gaussian kernel, fixed sigma=2;
  - L_pos: squared gate on positive activations;
  - L_sparse: L1 gate on negative activations;
  - L_ortho: squared cosine between every pair of theta_t.
Released-code specifics kept here: activations are the input of the attention
o_proj (concatenated head outputs) at a single layer, the last token only;
balanced per-task minibatches of batch_size // (2 T) per class, one Adam step
per minibatch over `min_samples` examples per epoch; the gate losses average
over all T gate outputs; the edit is applied to the current last position at
every forward call (prefill and each decode step); multiplier 1.0.

Only the data differs: the paper trains on real responses labelled
correct/incorrect; here the positives/negatives are the attribute probes
(attributes.py) shared by every other baseline in this repo.

    python mat_steer.py --attrs de,humor:funny --judge Qwen/Qwen3-8B --out runs/.../mat-steer.json
"""
from __future__ import annotations

import argparse

import torch
from torch import nn

from attributes import GUARD_JUDGED, NO_RELEVANCE_JUDGE, REFERENCE_JUDGED, STYLES, attrs_slug, parse_attrs
from compose_eval import route_items, score_multi
from directions import collect
from evaluate import generate
from utils import MODEL, load_model, n_layers, save_json, set_seed

SITE = "o_proj_in"


class MATSteerGate(nn.Module):
    """T steering vectors theta (T, d) plus their T sigmoid gates."""

    def __init__(self, d_model, n_attrs, theta_norm):
        super().__init__()
        theta = torch.randn(n_attrs, d_model)
        self.theta = nn.Parameter(theta / theta.norm(dim=-1, keepdim=True) * theta_norm)
        self.gates = nn.Linear(d_model, n_attrs)

    def gate(self, a):
        return torch.sigmoid(self.gates(a))

    def steer(self, a):
        g = self.gate(a)
        out = a + g @ self.theta
        return out * (a.norm(dim=-1, keepdim=True) / (out.norm(dim=-1, keepdim=True) + 1e-8))


def gaussian_kernel(x, y, sigma):
    return torch.exp(-torch.cdist(x, y) ** 2 / (2 * sigma ** 2))


def mmd2(x, y, sigma):
    return gaussian_kernel(x, x, sigma).mean() + gaussian_kernel(y, y, sigma).mean() - 2 * gaussian_kernel(x, y, sigma).mean()


def median_bandwidth(x):
    return torch.pdist(x).median().clamp_min(1e-6)


def ortho_loss(theta):
    T = len(theta)
    loss = theta.new_zeros(())
    for i in range(T):
        for j in range(i + 1, T):
            loss = loss + (theta[i] @ theta[j] / (theta[i].norm() * theta[j].norm())) ** 2
    return loss


def train_mat_steer(model, tok, attrs, layer, n_probe=900, batch_size=90, train_batch_size=96,
                    epochs=100, lr=1e-3, sigma=2.0, lambda_mmd=1.0, lambda_pos=0.9,
                    lambda_sparse=0.9, lambda_ortho=0.1, seed=0):
    torch.manual_seed(seed)
    tasks = []
    for a in attrs:
        pos, neg = a.probe(n=n_probe)
        acts = [collect(model, tok, x, [layer], batch_size, a.probe_as_chat, site=SITE)[layer].to(model.device)
                for x in (pos, neg)]
        tasks.append(acts)
    T = len(attrs)
    theta_norm = torch.cat([torch.cat(t) for t in tasks]).norm(dim=-1).mean().item()
    gate = MATSteerGate(tasks[0][0].shape[-1], T, theta_norm).to(model.device)
    opt = torch.optim.Adam(gate.parameters(), lr=lr)
    min_samples = min(min(len(p), len(n)) for p, n in tasks)
    ebs = max(1, min(train_batch_size // (2 * T), min_samples))
    dev = model.device
    sigmas = [sigma if sigma > 0 else median_bandwidth(torch.cat([P, N])) for P, N in tasks]
    for t, (P, N) in enumerate(tasks):
        print(f"[mat-steer] attr {t}: |a| {torch.cat([P, N]).norm(dim=-1).mean():.1f} "
              f"pairwise within-pos {torch.pdist(P).median():.1f} within-neg {torch.pdist(N).median():.1f} "
              f"between {torch.cdist(P, N).median():.1f} sigma {float(sigmas[t]):.2f}")

    for epoch in range(epochs):
        total_epoch, steps = 0.0, 0
        for _ in range(0, min_samples, ebs):
            batch, is_pos, task_of = [], [], []
            for t, (P, N) in enumerate(tasks):
                batch += [P[torch.randperm(len(P), device=dev)[:ebs]], N[torch.randperm(len(N), device=dev)[:ebs]]]
                is_pos += [True] * ebs + [False] * ebs
                task_of += [t] * (2 * ebs)
            batch = torch.cat(batch)
            is_pos = torch.tensor(is_pos, device=dev)
            task_of = torch.tensor(task_of, device=dev)

            adjusted = gate.steer(batch)
            gates = gate.gate(batch)

            l_mmd = 0.0
            for t, (P, _) in enumerate(tasks):
                neg_adj = adjusted[(task_of == t) & ~is_pos]
                ref = P[torch.randperm(len(P), device=dev)[: len(neg_adj)]]
                l_mmd = l_mmd + mmd2(neg_adj, ref, sigmas[t])
            l_mmd = l_mmd / T
            l_sparse = gates[~is_pos].abs().mean()
            l_pos = gates[is_pos].pow(2).mean()
            loss = lambda_mmd * l_mmd + lambda_sparse * l_sparse + lambda_ortho * ortho_loss(gate.theta) + lambda_pos * l_pos
            opt.zero_grad(); loss.backward(); opt.step()
            total_epoch += loss.item(); steps += 1
        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"[mat-steer] epoch {epoch} loss {total_epoch / steps:.4f} mmd {l_mmd.item():.4f} "
                  f"gate(neg) {gates[~is_pos].mean().item():.3f} gate(pos) {gates[is_pos].mean().item():.3f} "
                  f"|theta| {gate.theta.norm(dim=-1).mean().item():.1f}")
    return gate


class MATSteer:
    """BlockIntervention fn(idx, h) -> h: steer only the current last position
    (o_proj input), at every call."""

    def __init__(self, gate):
        self.gate = gate

    def forward(self, idx, h):
        with torch.no_grad():
            last = self.gate.steer(h[:, -1].float()).to(h.dtype)
        return torch.cat([h[:, :-1], last.unsqueeze(1)], dim=1)

    __call__ = forward


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attrs", required=True, help="target attributes, e.g. 'de,humor:funny'")
    p.add_argument("--layer", type=int, default=-1, help="intervention layer; default 14/32 of the depth (14 for Llama-3.1-8B)")
    p.add_argument("--n_probe", type=int, default=900)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--sigma", type=float, default=2.0, help="MMD kernel bandwidth (paper: 2.0); 0 = median pairwise distance per attribute")
    p.add_argument("--lambda_mmd", type=float, default=1.0)
    p.add_argument("--train_batch_size", type=int, default=96)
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
    layer = a.layer if a.layer >= 0 else round(n_layers(model) * 14 / 32)
    ref_lang = next((x.value for x in attrs if x.kind == "lang"), "en")

    gate = train_mat_steer(model, tok, attrs, layer, a.n_probe, a.batch_size, a.train_batch_size,
                           a.epochs, a.lr, a.sigma, a.lambda_mmd, a.lambda_pos, a.lambda_sparse, a.lambda_ortho)
    mat = MATSteer(gate)

    items = route_items(attrs, a.prompt_lang, ref_lang)
    if a.limit:
        items = items[: a.limit]
    comps = generate(model, tok, [it["prompt"] for it in items], [layer], mat,
                     a.max_new_tokens, a.batch_size, site=SITE)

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

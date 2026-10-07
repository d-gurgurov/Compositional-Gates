"""MAT-Steer baseline (Nguyen et al. 2025, "Multi-Attribute Steering of Language Models via
Targeted Intervention", arXiv 2502.12446 v3). Compositional-only, like k_steer.py.

Per attribute t: a steering vector theta_t and a sigmoid gate G_t(a) = sigmoid(w_t . a + b_t).
The edit is f(a) = a + sum_t G_t(a) theta_t, rescaled to a's own L2 norm. All attributes are
trained jointly with Adam (v3 Section 3, Eqs. 3-7):
  - MMD summed over attributes: steered negatives vs. positives, Gaussian kernel, sigma = 2;
  - L_pos: sum of squared gates on positive activations;
  - L_sparse: sum of L1 gates on negative activations;
  - L_ortho: squared cosine between every pair of theta_t.
Training data: prompt-response pairs (x || y). Positives are teacher completions that exhibit both
attributes (runs/gold joint files), negatives are the base model's own completions to the same
prompts. Activations are the attention o_proj input at every token of x || y, at the middle layer of
the depth. Each batch holds 16 positive and 16 negative samples per attribute (v3 Appendix B).
At inference f is applied to every query (prompt) token; generated tokens are left untouched
(v3 footnote 3). Hyperparameters: lambda_pos = lambda_sparse = 0.8, lambda_ortho = 0.1
(generation tasks), sigma = 2, lr 1e-3, 100 epochs, theta initialised as randn(d).

Deviations from v3: 100 positives and 100 negatives per attribute (not 500), the teacher's
completions come from the campaign's gold set, and the attribute is contrasted on the same
prompts; the judge and the eval set are the campaign's.

    python src/mat_steer.py --attrs de,humor:funny --judge Qwen/Qwen3-8B --out runs/.../mat-steer.json
"""
from __future__ import annotations

import argparse

import torch
from torch import nn

from attributes import GUARD_JUDGED, NO_RELEVANCE_JUDGE, REFERENCE_JUDGED, STYLES, attrs_slug, parse_attrs
from compose_eval import route_items, score_multi
from judge_validation import build_judges
import json

from evaluate import generate
from steering import BlockIntervention, get_blocks
from utils import MODEL, chat, load_model, n_layers, save_json, set_seed

SITE = "o_proj_in"


class MATSteerGate(nn.Module):
    """T steering vectors theta (T, d) and their T sigmoid gates."""

    def __init__(self, d_model, n_attrs, theta_init, gate_bias=None):
        super().__init__()
        self.theta = nn.Parameter(theta_init)
        self.gates = nn.Linear(d_model, n_attrs)
        if gate_bias is not None:  # diagnostic only: open the gates at init (released code keeps nn.Linear's default)
            nn.init.constant_(self.gates.bias, gate_bias)

    def gate(self, a):
        return torch.sigmoid(self.gates(a))

    def steer(self, a):
        out = a + self.gate(a) @ self.theta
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


@torch.no_grad()
def last_token_acts(model, tok, texts, layer, batch_size):
    """(N, d) o_proj-input activations at the last token of each already-templated text."""
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i : i + batch_size], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with BlockIntervention(model, [layer], site=SITE, capture=True) as hooks:
            model(**enc)
        out.append(hooks.stacked()[layer])
    return torch.cat(out).to(model.device)


@torch.no_grad()
def all_token_acts(model, tok, texts, layer, batch_size):
    """(N_tokens, d) o_proj-input activations at every real (non-pad) token of each templated text."""
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i : i + batch_size], return_tensors="pt", padding=True, add_special_tokens=False)
        mask = enc["attention_mask"].bool()
        enc = {k: v.to(model.device) for k, v in enc.items()}
        store = {}
        blk = get_blocks(model)[layer].self_attn.o_proj
        def capture(_m, args):
            store["h"] = args[0].detach().float()  # observe only: returning a value here would replace the input
        h_ = blk.register_forward_pre_hook(capture)
        model(**enc)
        h_.remove()
        out.append(store["h"][mask.to(store["h"].device)])
    return torch.cat(out).to(model.device)


def probe_tasks(model, tok, attrs, layer, n_probe, batch_size):
    tasks = []
    for a in attrs:
        pos, neg = a.probe(n=n_probe)
        acts = [last_token_acts(model, tok, [chat(tok, x) if a.probe_as_chat else x for x in side], layer, batch_size)
                for side in (pos, neg)]
        tasks.append(acts)
    return tasks


def paired_tasks(model, tok, attrs, layer, gold_dir, batch_size, max_new_tokens, tokens="last"):
    """Paper-style data for a (language, behaviour) pair: positives are teacher
    completions that show both attributes (runs/gold joint files), negatives are
    the base model's own unsteered completions to the same prompts. Activations
    are taken at the last token of prompt + response."""
    lang = next(a for a in attrs if a.kind == "lang")
    behav = next(a for a in attrs if a.kind != "lang")
    rows = [json.loads(l) for l in open(f"{gold_dir}/joint_{behav.slug}_{lang.value}.jsonl")]
    prompts = [r["prompt"] for r in rows]
    pos_texts = [chat(tok, r["prompt"]) + r["completion"] for r in rows]
    base = generate(model, tok, prompts, [layer], None, max_new_tokens, batch_size)
    neg_texts = [chat(tok, p) + c for p, c in zip(prompts, base)]
    print(f"[mat-steer] paired data: {len(pos_texts)} positive (gold) / {len(neg_texts)} negative (base) per attribute")
    act_fn = all_token_acts if tokens == "all" else last_token_acts
    acts = [act_fn(model, tok, texts, layer, batch_size) for texts in (pos_texts, neg_texts)]
    return [acts for _ in attrs]


def train_mat_steer(tasks, per_class=16, epochs=100, lr=1e-3, sigma=2.0,
                    theta_init="randn", lambda_mmd=1.0, lambda_pos=0.8, lambda_sparse=0.8,
                    lambda_ortho=0.1, seed=0, reduce="sum", gate_bias=None):
    torch.manual_seed(seed)
    T, d = len(tasks), tasks[0][0].shape[-1]
    dev = tasks[0][0].device
    if theta_init == "randn":
        theta0 = torch.randn(T, d, device=dev)
    else:  # diffmean: diagnostic only
        theta0 = torch.stack([P.mean(0) - N.mean(0) for P, N in tasks])
    gate = MATSteerGate(d, T, theta0, gate_bias).to(dev)
    opt = torch.optim.Adam(gate.parameters(), lr=lr)
    min_samples = min(min(len(p), len(n)) for p, n in tasks)
    ebs = max(1, min(per_class, min_samples))  # v3: 16 positive and 16 negative samples per attribute per batch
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
            agg = torch.sum if reduce == "sum" else torch.mean  # MMD is summed over attributes (v3 Eq. 3)
            l_sparse = agg(gates[~is_pos].abs())
            l_pos = agg(gates[is_pos].pow(2))
            loss = lambda_mmd * l_mmd + lambda_sparse * l_sparse + lambda_ortho * ortho_loss(gate.theta) + lambda_pos * l_pos
            opt.zero_grad(); loss.backward(); opt.step()
            total_epoch += loss.item(); steps += 1
        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"[mat-steer] epoch {epoch} loss {total_epoch / steps:.4f} mmd {l_mmd.item():.4f} "
                  f"gate(neg) {gates[~is_pos].mean().item():.3f} gate(pos) {gates[is_pos].mean().item():.3f} "
                  f"|theta| {gate.theta.norm(dim=-1).mean().item():.1f}")
    return gate


class MATSteer:
    """BlockIntervention fn(idx, h) -> h on the o_proj input. infer="last" is the
    released code: edit the current last position on every forward call (prefill
    and each decode step). infer="prompt" is the paper's footnote 3: edit every
    query token during prefill only, leaving generated tokens untouched."""

    def __init__(self, gate, infer="last"):
        self.gate, self.infer = gate, infer

    def forward(self, idx, h):
        with torch.no_grad():
            if self.infer == "prompt":
                if h.shape[1] == 1:
                    return h
                return self.gate.steer(h.float()).to(h.dtype)
            last = self.gate.steer(h[:, -1].float()).to(h.dtype)
            return torch.cat([h[:, :-1], last.unsqueeze(1)], dim=1)

    __call__ = forward


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attrs", required=True, help="target attributes, e.g. 'de,humor:funny'")
    p.add_argument("--layer", type=int, default=-1, help="intervention layer; default the middle layer, n_layers // 2")
    p.add_argument("--n_probe", type=int, default=900)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--sigma", type=float, default=2.0, help="MMD kernel bandwidth (released code: 2.0); 0 = median pairwise distance per attribute")
    p.add_argument("--theta_init", default="randn", choices=["randn", "diffmean"])
    p.add_argument("--data", default="paired", choices=["probe", "paired"],
                   help="probe: instruction probes (attributes.py); paired: gold teacher completions vs base completions")
    p.add_argument("--gold_dir", default="runs/gold/qwen3-30b-a3b-instruct-2507")
    p.add_argument("--gate_bias_init", type=float, default=None, help="diagnostic: initial gate bias (default: nn.Linear init)")
    p.add_argument("--reduce", default="sum", choices=["mean", "sum"],
                   help="gate losses L_pos/L_sparse: sum over the minibatch (v3 Eqs. 4-5) or mean")
    p.add_argument("--infer", default="prompt", choices=["last", "prompt"],
                   help="edit position at inference: prompt = v3 footnote (every query token at prefill, generated tokens untouched); last = released code")
    p.add_argument("--tokens", default="all", choices=["last", "all"],
                   help="paired data only: all = every token of x||y (v3); last = last token")
    p.add_argument("--lambda_mmd", type=float, default=1.0)
    p.add_argument("--per_class", type=int, default=16, help="positive and negative samples per attribute per batch (v3)")
    p.add_argument("--lambda_grid", default="0.6,0.8,1.0",
                   help="lambda_pos = lambda_sparse candidates, searched per pair on the tuning slice (v3 ties them; v3 grid is 0..1 step 0.1)")
    p.add_argument("--ortho_grid", default="0.1,0.5",
                   help="lambda_ortho candidates, searched per pair (v3 grid is 0..1 step 0.1)")
    p.add_argument("--n_tune", type=int, default=4, help="questions per source language for the lambda search")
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
    layer = a.layer if a.layer >= 0 else n_layers(model) // 2  # middle layer
    ref_lang = next((x.value for x in attrs if x.kind == "lang"), "en")

    if a.data == "paired":
        tasks = paired_tasks(model, tok, attrs, layer, a.gold_dir, a.batch_size, a.max_new_tokens, a.tokens)
    else:
        tasks = probe_tasks(model, tok, attrs, layer, a.n_probe, a.batch_size)

    items = route_items(attrs, a.prompt_lang, ref_lang)
    if a.limit:
        items = items[: a.limit]
    seen, tune = {}, []
    for it in items:  # tuning slice: the first n_tune questions of each source language (campaign convention)
        lang = it.get("src_lang", "")
        if seen.get(lang, 0) < a.n_tune:
            tune.append(it)
            seen[lang] = seen.get(lang, 0) + 1

    grid = [(float(lp), float(lo)) for lp in a.lambda_grid.split(",") for lo in a.ortho_grid.split(",")]
    search, best = [], None
    for lam, lo in grid:
        gate = train_mat_steer(tasks, a.per_class, a.epochs, a.lr, a.sigma, a.theta_init, a.lambda_mmd,
                               lam, lam, lo, reduce=a.reduce, gate_bias=a.gate_bias_init)
        comps = generate(model, tok, [it["prompt"] for it in tune], [layer], MATSteer(gate, a.infer),
                         a.max_new_tokens, a.batch_size, site=SITE)
        m, _, _ = score_multi(attrs, tune, comps, *build_judges(attrs, tune, a.judge or "Qwen/Qwen3-8B"))
        search.append({"lambda": lam, "lambda_ortho": lo, "HM": m["HM"]})
        print(f"[mat-steer] lambda {lam} ortho {lo}: tuning HM {m['HM']:.3f}", flush=True)
        if best is None or m["HM"] > best[0]:
            best = (m["HM"], lam, lo, gate)
    _, lam, lo, gate = best
    print(f"[mat-steer] chosen lambda_pos = lambda_sparse = {lam}, lambda_ortho = {lo}")
    mat = MATSteer(gate, a.infer)
    comps = generate(model, tok, [it["prompt"] for it in items], [layer], mat,
                     a.max_new_tokens, a.batch_size, site=SITE)

    judge, style_judges = build_judges(attrs, items, a.judge or "Qwen/Qwen3-8B")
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
            "chosen": {"lambda_pos": lam, "lambda_sparse": lam, "lambda_ortho": lo},
            "search": search,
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

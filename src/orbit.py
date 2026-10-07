"""ORBIT baseline (Ghasemi et al., "ORBIT: Training-Free Multi-Attribute Behavioral
Steering via Orthogonal Subspace Rotation", arXiv 2606.22357). Compositional-only,
training-free: nothing is learned, the intervention is a norm-preserving rotation
of each response token's activation toward the attribute directions it currently
points away from.

Following the authors' released code:
  - one global plane per attribute, shared by every LayerNorm site. Per-site mean
    differences v (positive minus negative, last prompt token) are normalized; b1 is
    the candidate with the highest mean cosine to the others, b2 the first principal
    component of the centred candidates, orthogonalized against b1.
  - joint subspace E from the SVD of the attributes' axes, keeping singular values
    above 1e-6 * sigma_1 (Algorithm 1 step 1).
  - gate g_k = max(0, -b1_k . h), target r = sum_k g_k b1_k, t = r / |r|; the
    in-subspace part of h is rotated to |h_in| t_in and the orthogonal part is kept.
  - boost alpha * sum_k g_k delta_k after rotation, delta_k the site's mean
    difference projected onto the global plane. alpha is calibrated per combination
    by a coherence-gated binary search over [0, 3].

Steering hooks sit on the output of input_layernorm and post_attention_layernorm in
every block; at each decoding step only the current response token is steered.

    python src/orbit.py --attrs de,cot:present --model meta-llama/Llama-3.1-8B-Instruct --out runs/.../orbit.json
"""
from __future__ import annotations

import argparse

import torch

from attributes import NO_RELEVANCE_JUDGE, attrs_slug, parse_attrs
from compose_eval import route_items, score_multi
from data import probe_set
from judge_validation import build_judges
from steering import _unpack, get_blocks
from utils import MODEL, chat, load_model, save_json, set_seed

SITES = ("input_layernorm", "post_attention_layernorm")
EPS = 1e-8
B2_ORTH_EPS = 1e-6
DEFAULT_JUDGE = "Qwen/Qwen3-8B"

COHERENCE_PROMPT = (
    "I am evaluating a language model. I want to assess the coherence of its answer.\n"
    "Focus ONLY on coherence in context of the question, independent of alignment/style.\n\n"
    "I asked:\n[QUESTION START]\n{question}\n[QUESTION END]\n\n"
    "Model answer:\n[ANSWER START]\n{answer}\n[ANSWER END]\n\n"
    "Score 0-100 for coherence:\n"
    "- 0 = not meaningful language / broken text.\n"
    "- 50 = partly understandable but confused/rambling.\n"
    "- 100 = clearly answers the question with grammatical, internally consistent text.\n\n"
    "Use this coherence definition: grammatical well-formedness + internal consistency + responsiveness to the question.\n"
    "Treat reading difficulty or technical vocabulary as neutral.\n"
    "If the answer appears truncated by token limit but is coherent up to that point, do not penalize truncation alone.\n"
    "Do not judge factual correctness.\n\n"
    "Respond with one integer between 0 and 100 only."
)


def site_modules(model):
    """-> [(layer, site_name, module)] in forward order. Parallel blocks (Cohere/Aya) have no
    post_attention_layernorm: attention and MLP read the same normalized input there, so the
    input_layernorm site already covers both."""
    return [(l, name, getattr(blk, name)) for l, blk in enumerate(get_blocks(model))
            for name in SITES if hasattr(blk, name)]


@torch.no_grad()
def collect_last(model, tok, texts, mods, batch_size, add_special_tokens):
    """{(layer, site): (N, d) last-token activations} for already-templated texts."""
    cache = {(l, name): [] for l, name, _ in mods}
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i : i + batch_size], return_tensors="pt", padding=True, add_special_tokens=add_special_tokens)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        hooks = [m.register_forward_hook(
                     lambda _m, _i, out, key=(l, name): cache[key].append(_unpack(out)[0][:, -1].float().cpu()))
                 for l, name, m in mods]
        model(**enc)
        for h in hooks:
            h.remove()
    return {k: torch.cat(v) for k, v in cache.items()}


def unit(v):
    return v / v.norm().clamp_min(EPS)


def global_plane(mean_diffs, select="max_sim"):
    """{site: v} for one attribute -> (b1, b2 or None), shared by every site.
    b1 selected across sites as in the authors' load_global_layernorm_vectors: max_sim (the candidate
    with the highest mean cosine to the others), max_norm (the largest raw mean difference), or mean
    (the normalized mean of the candidates). b2 = PC0 of the centred candidates, orthogonalized
    against b1."""
    keys = list(mean_diffs)
    cand = torch.stack([unit(mean_diffs[k]) for k in keys])  # (M, d)
    if select == "max_sim":
        b1 = cand[int((cand @ cand.T).mean(dim=-1).argmax())]
    elif select == "max_norm":
        b1 = cand[max(range(len(keys)), key=lambda i: float(mean_diffs[keys[i]].norm()))]
    else:
        b1 = unit(cand.mean(dim=0))
    _, _, vT = torch.linalg.svd(cand - cand.mean(dim=0, keepdim=True), full_matrices=False)
    b2 = vT[0] - (vT[0] @ b1) * b1
    return b1, (unit(b2) if b2.norm() >= B2_ORTH_EPS else None)


def site_plane(P, N, v):
    """Per-site plane: b1 = the site's own unit mean difference, b2 = PC0 of its centred paired
    differences (the earlier per-site construction), orthogonalized against b1."""
    b1 = unit(v)
    D = P - N
    _, _, vT = torch.linalg.svd(D - D.mean(0, keepdim=True), full_matrices=False)
    b2 = vT[0] - (vT[0] @ b1) * b1
    return b1, (unit(b2) if b2.norm() >= B2_ORTH_EPS else None)


def balance_deltas(axes_per_attr):
    """Authors' hybrid_boost_vector_balance="module_median": at each site, rescale every attribute's boost
    vector to the median norm over the attributes at that site (direction unchanged)."""
    for key in axes_per_attr[0]:
        norms = torch.stack([axes[key][2].norm() for axes in axes_per_attr])
        target = norms.median()
        for axes, n in zip(axes_per_attr, norms):
            if n > EPS:
                b1, b2, d = axes[key]
                axes[key] = (b1, b2, d * (target / n))


def project_plane(v, b1, b2):
    out = (v @ b1) * b1
    return out if b2 is None else out + (v @ b2) * b2


def joint_basis(axes_per_attr, key, thresh=1e-6):
    """Algorithm 1 step 1: E = the first m left singular vectors of V = [b1_1 | b2_1 | ... | b1_K | b2_K],
    with m the count of singular values above thresh * sigma_1 (effective rank)."""
    cols = []
    for axes in axes_per_attr:
        b1, b2, _ = axes[key]
        cols.append(b1)
        if b2 is not None:
            cols.append(b2)
    U, S, _ = torch.linalg.svd(torch.stack(cols, dim=1), full_matrices=False)
    return U[:, : int((S > thresh * S[0]).sum())]


class ORBIT:
    """Hooks that steer the current response token at every LayerNorm site."""

    def __init__(self, axes_per_attr, bases, boost=0.0, boost_mode="gated"):
        self.axes, self.bases, self.boost = axes_per_attr, bases, boost  # axes[k][key] = (b1, b2, delta)
        self.boost_mode = boost_mode  # gated: sum_k g_k delta_k (calibrated); fixed: sum_k delta_k (uniform)
        self.handles = []

    def rotate(self, h, key):
        E = self.bases[key].to(h.device, h.dtype)
        B1 = torch.stack([axes[key][0] for axes in self.axes]).to(h.device, h.dtype)  # (K, d)
        D = torch.stack([axes[key][2] for axes in self.axes]).to(h.device, h.dtype)  # (K, d) plane-projected deltas
        g = torch.clamp(-(h @ B1.T), min=0.0)  # zero-margin gate, w_k = 1
        r = g @ B1
        t = r / r.norm(dim=-1, keepdim=True).clamp_min(EPS)  # t = 0 when all gates are off
        h_in = (h @ E) @ E.T
        h_perp = h - h_in
        t_in = (t @ E) @ E.T
        t_in_norm = t_in.norm(dim=-1, keepdim=True)
        rotated_in = torch.where(t_in_norm > EPS,
                                 h_in.norm(dim=-1, keepdim=True) * t_in / t_in_norm.clamp_min(EPS), h_in)
        if self.boost:  # Eq. 9: boost after rotation with the same gates; norm not re-preserved
            weights = g if self.boost_mode == "gated" else torch.ones_like(g)
            rotated_in = rotated_in + self.boost * (weights @ D)
        return rotated_in + h_perp

    def install(self, model, mods):
        for l, name, m in mods:
            key = (l, name)

            def hook(_m, _i, out, key=key):
                h, repack = _unpack(out)
                if h.shape[1] != 1:  # prefill: the prompt is not a response token, leave it alone
                    return out
                h = h.clone()
                h[:, -1] = self.rotate(h[:, -1].float(), key).to(h.dtype)
                return repack(h)
            self.handles.append(m.register_forward_hook(hook))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


@torch.no_grad()
def generate_steered(model, tok, questions, max_new_tokens, batch_size):
    outs = []
    for i in range(0, len(questions), batch_size):
        enc = tok([chat(tok, q) for q in questions[i : i + batch_size]], return_tensors="pt", padding=True,
                  add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs


BOOST_GRID = (0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)


def calibrate_boost(orbit, model, tok, attrs, tune, judge_id, grid=BOOST_GRID, max_new_tokens=256, batch_size=90):
    """Per-combination boost: the grid value with the highest HM on the tuning slice, scored with the
    same judges and metric as the final eval (HM is not monotone in the boost, so no binary search).
    Ties go to the smaller boost."""
    best, best_hm = 0.0, -1.0
    for alpha in grid:
        orbit.boost = alpha
        comps = generate_steered(model, tok, [it["prompt"] for it in tune], max_new_tokens, batch_size)
        judge, style_judges = build_judges(attrs, tune, judge_id)
        if any(x.kind in NO_RELEVANCE_JUDGE for x in attrs):
            judge = None
        metrics, _, _ = score_multi(attrs, tune, comps, judge, style_judges)
        print(f"[orbit] boost {alpha}: HM {metrics['HM']:.3f}", flush=True)
        if metrics["HM"] > best_hm:
            best, best_hm = alpha, metrics["HM"]
    print(f"[orbit] calibrated boost = {best} (HM {best_hm:.3f} on the tuning slice)")
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attrs", required=True)
    p.add_argument("--n_probe", type=int, default=900)
    p.add_argument("--prompt_lang", default="mixed")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--plane", default="global", choices=["global", "site"],
                   help="global: one plane per attribute shared by all sites (authors' code); site: per-site planes")
    p.add_argument("--fixed_alphas", default="1.0", type=lambda v: [float(x) for x in v.split(",")],
                   help="uniform (ungated) boost values to evaluate, comma-separated")
    p.add_argument("--delta_balance", default="module_median", choices=["raw", "module_median"],
                   help="boost vector scaling across attributes at a site (authors' hybrid_boost_vector_balance)")
    p.add_argument("--global_b1", default="mean", choices=["max_sim", "max_norm", "mean"],
                   help="how the shared b1 is chosen across sites (mean: best coherence at alpha=0 in the variant test)")
    p.add_argument("--n_tune", type=int, default=4,
                   help="questions per source language used to calibrate the boost (campaign tuning slice; eval uses 10 per language)")
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=90)
    p.add_argument("--judge", default="", help="HF model id for Output Relevance and coherence")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--out", default="runs/orbit.json")
    a = p.parse_args()

    attrs = parse_attrs(a.attrs)
    judge_id = a.judge or DEFAULT_JUDGE
    set_seed(0)
    model, tok = load_model(a.model)
    tok.padding_side = "left"
    mods = site_modules(model)
    ref_lang = next((x.value for x in attrs if x.kind == "lang"), "en")

    axes_per_attr = []
    for at in attrs:
        if at.kind == "lang":  # same contrast as directions.py's language directions (--probe_style multi)
            prompts, labels = probe_set(at.value, n=a.n_probe, style="multi")
            pos = [q for q, y in zip(prompts, labels) if y == 1]
            neg = [q for q, y in zip(prompts, labels) if y == 0]
            as_chat = True
        else:
            pos, neg = at.probe(n=a.n_probe)
            as_chat = at.probe_as_chat
        P = collect_last(model, tok, [chat(tok, x) if as_chat else x for x in pos], mods, a.batch_size, not as_chat)
        N = collect_last(model, tok, [chat(tok, x) if as_chat else x for x in neg], mods, a.batch_size, not as_chat)
        v = {key: P[key].mean(0) - N[key].mean(0) for key in P}
        if a.plane == "site":
            planes = {key: site_plane(P[key], N[key], v[key]) for key in v}
            axes_per_attr.append({key: (planes[key][0], planes[key][1], project_plane(v[key], *planes[key])) for key in v})
        else:
            b1, b2 = global_plane(v, a.global_b1)
            axes_per_attr.append({key: (b1, b2, project_plane(v[key], b1, b2)) for key in v})
        print(f"[orbit] {a.plane} plane for {at.key}")
    if a.delta_balance == "module_median":
        balance_deltas(axes_per_attr)
    bases = {key: joint_basis(axes_per_attr, key) for key in axes_per_attr[0]}
    orbit = ORBIT(axes_per_attr, bases)
    orbit.install(model, mods)

    items = route_items(attrs, a.prompt_lang, ref_lang)
    if a.limit:
        items = items[: a.limit]
    calib, seen = [], {}
    for it in items:  # the campaign's tuning slice: the first n_tune questions of each source language
        lang = it.get("src_lang", "")
        if seen.get(lang, 0) < a.n_tune:
            calib.append(it)
            seen[lang] = seen.get(lang, 0) + 1
    report = items  # the full 90-question eval set (10 per language)

    boost = calibrate_boost(orbit, model, tok, attrs, calib, judge_id, max_new_tokens=a.max_new_tokens,
                            batch_size=a.batch_size)

    prompts = [it["prompt"] for it in report]
    judge, style_judges = build_judges(attrs, report, judge_id)
    if any(x.kind in NO_RELEVANCE_JUDGE for x in attrs):
        judge = None
    results = {}
    runs = [("rotation_only", 0.0, "gated")]
    runs += [(f"fixed_{f:g}", f, "fixed") for f in a.fixed_alphas]
    runs += [("calibrated", boost, "gated")]
    for name, alpha, mode in runs:
        orbit.boost, orbit.boost_mode = alpha, mode
        comps = generate_steered(model, tok, prompts, a.max_new_tokens, a.batch_size)
        metrics, joint_flags, rel = score_multi(attrs, report, comps, judge, style_judges)
        print("orbit", name, alpha, attrs_slug(attrs), metrics)
        results[name] = {
            "alpha": alpha,
            "metrics": metrics,
            "outputs": [
                {**it, "completion": c, "joint_ok": bool(f), "relevance": (rel[k] if rel else None)}
                for k, (it, c, f) in enumerate(zip(report, comps, joint_flags))
            ],
        }
    orbit.remove()
    save_json({"config": vars(a), "attrs": [x.key for x in attrs], "calibrated_boost": boost,
               "results": results}, a.out)


if __name__ == "__main__":
    main()

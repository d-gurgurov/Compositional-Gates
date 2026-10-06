"""Record h.d_l, ||h_l|| and the gate a_l at *every* token position -- prompt
tokens (one masked forward) and generated tokens (one greedy generation) -- under
a steering function. Uses steering._record via LAS/CLAS.delta, so no full-h is
ever stored.
"""
from __future__ import annotations

import numpy as np
import torch

from steering import LAS, BlockIntervention, _record
from utils import chat

_KS = ("proj", "norm", "alpha")


@torch.no_grad()
def gen_fixed(model, tok, prompts, layers, fn, mnt, bs, return_ids=False):
    """Greedy generation of *exactly* mnt tokens (min=max), so every condition
    yields the same number of generated positions -- EOS timing must not make
    the recorded arrays ragged across conditions.

    return_ids=True also returns the full (prompt+generated) token ids per
    prompt -- e.g. for labeling a per-position plot with the actual tokens,
    which differ by condition since steering changes what greedy decoding
    picks at each generated step (the prompt ids themselves don't)."""
    all_ids = [] if return_ids else None
    for i in range(0, len(prompts), bs):
        text = [chat(tok, p) for p in prompts[i:i + bs]]
        enc = tok(text, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with BlockIntervention(model, layers, fn=fn):
            out = model.generate(**enc, max_new_tokens=mnt, min_new_tokens=mnt,
                                 do_sample=False, pad_token_id=tok.pad_token_id)
        if return_ids:
            all_ids.append(out)
    if return_ids:
        return torch.cat(all_ids, 0)


def rec_fn(sub, active=None):
    """BlockIntervention fn that records via sub.delta at every hooked layer but
    only adds the steer at `active` (None = all, set() = none)."""
    act = None if active is None else set(active)

    def fn(i, h):
        d = sub.delta(i, h)  # side effect: steering._record into sub.alphas
        return h + d if (act is None or i in act) else h

    return fn


def zero_probe(directions, device):
    p = LAS(directions.to(device), 0.0)
    return p


@torch.no_grad()
def _prompt(model, tok, prompts, layers, fn, subs, bs):
    acc = [{l: {k: [] for k in _KS} for l in layers} for _ in subs]
    for i in range(0, len(prompts), bs):
        text = [chat(tok, p) for p in prompts[i:i + bs]]
        enc = tok(text, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        m = enc["attention_mask"].bool().cpu()
        for s in subs:
            s.alphas = {}
        with BlockIntervention(model, layers, fn=fn):
            model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        for si, s in enumerate(subs):
            for l in layers:
                c = s.alphas[l][0]
                for k in _KS:
                    acc[si][l][k].append(c[k].float()[m])
    for s in subs:
        s.alphas = None
    return [{l: {k: torch.cat(v) for k, v in acc[si][l].items()} for l in layers}
            for si in range(len(subs))]


def _gen(model, tok, prompts, layers, fn, subs, mnt, bs):
    for s in subs:
        s.alphas = {}
    gen_fixed(model, tok, prompts, layers, fn, mnt, bs)
    out = []
    for s in subs:
        rows = {}
        for l in layers:
            g = [c for c in s.alphas.get(l, []) if c["proj"].shape[-1] == 1]
            rows[l] = {k: torch.cat([c[k].float().reshape(-1) for c in g]) if g else torch.zeros(0)
                       for k in _KS}
        out.append(rows)
    for s in subs:
        s.alphas = None
    return out


@torch.no_grad()
def gen_positions(model, tok, prompts, layers, fn, subs, mnt, bs):
    """Like _gen but keeps the (prompt, generated-index) grid instead of collapsing
    it: per sub, {layer: {k: (N, mnt) tensor} | None} plus generated ids (N, mnt).

    Left padding -> generated position k is column k for every prompt in the batch.
    Column 0 is the last prefill position (predicts gen token 0); columns 1..mnt-1
    are the single decode-step positions.
    """
    acc = [{l: [] for l in layers} for _ in subs]
    gids = []
    for i in range(0, len(prompts), bs):
        text = [chat(tok, p) for p in prompts[i:i + bs]]
        enc = tok(text, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        for s in subs:
            s.alphas = {}
        with BlockIntervention(model, layers, fn=fn):
            out = model.generate(**enc, max_new_tokens=mnt, min_new_tokens=mnt,
                                 do_sample=False, pad_token_id=tok.pad_token_id)
        gids.append(out[:, -mnt:].cpu())
        for si, s in enumerate(subs):
            for l in layers:
                ch = s.alphas.get(l, [])
                if not ch:
                    continue
                b = ch[0]["proj"].shape[0]
                acc[si][l].append({k: torch.cat(
                    [ch[0][k][:, -1:].float()] + [c[k].float().reshape(b, -1) for c in ch[1:]],
                    dim=1).cpu() for k in _KS})
    for s in subs:
        s.alphas = None
    outs = []
    for si in range(len(subs)):
        rows = {}
        for l in layers:
            rows[l] = ({k: torch.cat([d[k] for d in acc[si][l]], 0) for k in _KS}
                       if acc[si][l] else None)
        outs.append(rows)
    return outs, torch.cat(gids, 0)


def _summ(rows):
    return {l: (None if v["proj"].numel() == 0 else {
        "proj": float(v["proj"].mean()),
        "proj_p5": float(np.percentile(v["proj"], 5)),
        "proj_p95": float(np.percentile(v["proj"], 95)),
        "norm": float(v["norm"].mean()),
        "alpha": float(v["alpha"].mean()),
        "alpha_p5": float(np.percentile(v["alpha"], 5)),
        "alpha_p95": float(np.percentile(v["alpha"], 95)),
    }) for l, v in rows.items()}


def trace(model, tok, prompts, layers, sub, active=None, mnt=32, bs=48):
    """-> {"prompt": {layer: stats|None}, "gen": {layer: stats|None}} for one sub."""
    fn = rec_fn(sub, active)
    p = _prompt(model, tok, prompts, layers, fn, [sub], bs)[0]
    g = _gen(model, tok, prompts, layers, fn, [sub], mnt, bs)[0]
    return {"prompt": _summ(p), "gen": _summ(g)}


def trace_joint(model, tok, prompts, layers, fn, subs, mnt=32, bs=48):
    """fn drives several subs at once (e.g. steering.Compose). -> [per-sub {phase: ...}]."""
    ps = _prompt(model, tok, prompts, layers, fn, subs, bs)
    gs = _gen(model, tok, prompts, layers, fn, subs, mnt, bs)
    return [{"prompt": _summ(p), "gen": _summ(g)} for p, g in zip(ps, gs)]


class _ProjRecorder:
    """Passive stand-in for a Compose part: trace_ksteer's own fn populates
    .alphas directly (via steering._record), not through a .delta method."""

    def __init__(self):
        self.alphas = None


def trace_ksteer(model, tok, prompts, layers, ksteer, dirs, mnt=32, bs=48):
    """K-Steer analogue of trace_joint. K-Steer applies one combined gradient
    step, not a sum of independent per-attribute deltas, so there is no
    literal per-attribute gate the way Compose(CLAS_A, CLAS_B) has one. The
    comparable quantity is the projection of that one combined delta onto each
    attribute's own (unit) direction in `dirs` -- "how much of d_key did this
    step inject", read the same way as CLAS's a_l. -> [per-key {phase: ...}],
    in `dirs`' key order (matches trace_joint's [per-sub ...] shape).
    """
    keys = list(dirs)
    recs = {k: _ProjRecorder() for k in keys}

    def fn(i, h):
        new_h = ksteer.forward(i, h)
        delta = (new_h - h).float()
        for k, rec in recs.items():
            if rec.alphas is None:
                continue
            d = dirs[k][i].to(h.device).float()
            _record(rec.alphas, i, (delta * d).sum(-1), h, d)
        return new_h

    subs = [recs[k] for k in keys]
    ps = _prompt(model, tok, prompts, layers, fn, subs, bs)
    gs = _gen(model, tok, prompts, layers, fn, subs, mnt, bs)
    return [{"prompt": _summ(p), "gen": _summ(g)} for p, g in zip(ps, gs)]

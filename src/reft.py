"""ReFT baselines (Wu et al., 2024) for one attribute combination, trained on the
same data, layers and positions as Joint-CLAS (sensing_joint.py).

    loreft:      h + R^T (W h + b - R h),  R with orthonormal rows, learned
    direft:      h + W2^T (W1 h + b),       W1, W2 learned from scratch
    direft_init: direft with W2 initialised to the steering directions and
                 (W1, b) to the single-attribute gates -- Joint-CLAS with
                 learned instead of fixed directions

Rank = number of attributes, every layer, every position.

    python src/reft.py --attrs de,cot:present --kind loreft --lr 1e-3 --out x.pt
    python src/compose_eval.py --attrs de,cot:present --method reft --reft x.pt
"""
from __future__ import annotations

import argparse
import copy
import json

import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import orthogonal

from attributes import attrs_slug, parse_attrs, steer_items
from sensing import encode
from sensing_joint import loss_on
from utils import MODEL, ensure_dir, load_model, load_pt, n_layers, parse_layers, save_json, set_seed

KINDS = ("loreft", "direft", "direft_init")


class ReFT(nn.Module):
    def __init__(self, kind, layers, dim, rank, input_norm=False):
        super().__init__()
        self.kind, self.layers, self.input_norm = kind, list(layers), input_norm
        self.pos = {l: i for i, l in enumerate(self.layers)}
        L = len(self.layers)
        src = [nn.Linear(dim, rank) for _ in range(L)]
        self.W = nn.Parameter(torch.stack([m.weight.data for m in src]))
        self.b = nn.Parameter(torch.stack([m.bias.data for m in src]))
        if kind == "loreft":
            self.rot = nn.ModuleList(orthogonal(nn.Linear(dim, rank, bias=False)) for _ in range(L))
        else:
            self.proj = nn.Parameter(torch.linalg.qr(torch.randn(L, dim, rank)).Q.transpose(1, 2))
        self.R_fixed = None

    def freeze(self):
        if self.kind == "loreft":
            self.R_fixed = torch.stack([m.weight.detach() for m in self.rot])
        return self

    def _R(self, i):
        if self.kind != "loreft":
            return self.proj[i]
        return self.R_fixed[i] if self.R_fixed is not None else self.rot[i].weight

    def delta(self, idx, h):
        i = self.pos[idx]
        x = h.float()
        xin = x / (x.norm(dim=-1, keepdim=True) + 1e-6) if self.input_norm else x
        R = self._R(i)
        s = xin @ self.W[i].T + self.b[i]
        if self.kind == "loreft":
            s = s - x @ R.T
        return (s @ R).to(h.dtype)

    def __call__(self, idx, h):
        return h + self.delta(idx, h) if idx in self.pos else h

    def param_groups(self, lr, lr_b):
        rest = [p for n, p in self.named_parameters() if n != "b"]
        return [{"params": rest, "lr": lr}, {"params": [self.b], "lr": lr_b}]


def warm_start(m, attrs, dir_dir, sens_dir):
    norms = set()
    with torch.no_grad():
        for k, a in enumerate(attrs):
            D = load_pt(f"{dir_dir}/directions_{a.slug}.pt", "")["directions"].float()
            g = load_pt(f"{sens_dir}/sensing_{a.slug}.pt", "")
            m.proj[:, k] = D[m.layers].to(m.proj.device)
            m.W[:, k] = g["state_dict"]["w"].to(m.W.device)
            m.b[:, k] = g["state_dict"]["b"].to(m.b.device)
            norms.add(bool(g.get("input_norm", False)))
        if len(norms) > 1:
            raise SystemExit("single-attribute gates disagree on input_norm")
        m.input_norm = norms.pop()


def load(path, device):
    blob = torch.load(path, map_location="cpu")
    m = ReFT(blob["kind"], blob["layers"], blob["dim"], blob["rank"], blob["input_norm"])
    m.load_state_dict(blob["state_dict"])
    return m.to(device).freeze()


def train(model, tok, m, layers, tr, va, steps, accum, lr, lr_b):
    opt = torch.optim.AdamW(m.param_groups(lr, lr_b))
    dev = model.device
    tr = [encode(tok, p, c, dev) for p, c in tr]
    va = [encode(tok, p, c, dev) for p, c in va]

    def val():
        with torch.no_grad():
            return float(torch.stack([loss_on(model, m, layers, *x) for x in va]).mean())

    best = val()
    state, hist = copy.deepcopy(m.state_dict()), [{"step": 0, "val": best}]
    for step in range(1, steps + 1):
        opt.zero_grad()
        tot = 0.0
        for i in range(accum):
            l = loss_on(model, m, layers, *tr[(step * accum + i) % len(tr)]) / accum
            l.backward()
            tot += float(l)
        opt.step()
        v = val()
        hist.append({"step": step, "train": tot, "val": v})
        print(f"step {step}: train {tot:.4f} val {v:.4f}")
        if v < best:
            best, state = v, copy.deepcopy(m.state_dict())
    m.load_state_dict(state)
    return hist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attrs", required=True)
    p.add_argument("--kind", choices=KINDS, required=True)
    p.add_argument("--dir_dir", default="runs/directions")
    p.add_argument("--sens_dir", default="runs/sensing")
    p.add_argument("--data", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--layers", default="all")
    p.add_argument("--n_train", type=int, default=60)
    p.add_argument("--n_val", type=int, default=20)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr_b", type=float, default=0.0, help="0 = same as --lr")
    a = p.parse_args()

    attrs = parse_attrs(a.attrs)
    set_seed(0)
    model, tok = load_model(a.model)
    layers = parse_layers(a.layers, n_layers(model))
    m = ReFT(a.kind, layers, model.config.hidden_size, len(attrs)).to(model.device)
    if a.kind == "direft_init":
        warm_start(m, attrs, a.dir_dir, a.sens_dir)

    if a.data:
        rows = [json.loads(l) for l in open(a.data) if l.strip()]
        pairs = [(r["prompt"], r["completion"]) for r in rows]
        if len(pairs) < a.n_train + a.n_val:
            raise SystemExit(f"{a.data}: {len(pairs)} pairs < {a.n_train + a.n_val}")
        tr, va = pairs[: a.n_train], pairs[a.n_train : a.n_train + a.n_val]
    else:
        tr, va = steer_items(attrs, a.n_train, a.n_val)

    hist = train(model, tok, m, layers, tr, va, a.steps, a.n_train, a.lr, a.lr_b or a.lr)
    torch.save({"kind": a.kind, "layers": layers, "dim": model.config.hidden_size,
                "rank": len(attrs), "input_norm": m.input_norm, "lr": a.lr,
                "state_dict": m.state_dict()}, ensure_dir(a.out))
    save_json(hist, a.out.replace(".pt", "_history.json"))
    print(f"[reft] {a.kind} {attrs_slug(attrs)} -> {a.out}")


if __name__ == "__main__":
    main()

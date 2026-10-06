"""Jointly-trained sensing vectors for one specific attribute combination.

sensing.py trains each attribute's gate (w_l, b_l) alone. When several gates
are then composed at inference (compose_eval.py --method clas, via
steering.Compose), each one reads a residual it never saw during training --
shifted by the OTHER attributes' deltas from earlier layers, since Compose
always applies every attribute's delta from the same original h at a given
layer, but that h already carries every earlier layer's compounded effect from
every attribute. This script instead builds one CLAS per attribute and trains
them *together*, with Compose active during training, so every gate learns to
read the residual as it actually looks once the whole combination is steering
at once.

Directions stay per-attribute and reusable (unchanged from directions.py);
only the trained (w_l, b_l) pair becomes specific to this combination -- gates
jointly trained for de+humor:funny are not guaranteed to compose well with a
third attribute, or with humor:funny alone. For freely composable gates (the
default), use sensing.py + compose_eval.py --method clas instead; this is the
accuracy-over-reuse alternative, for when compounding is confirmed to hurt.

    python src/sensing_joint.py --attrs de,humor:funny
    python src/compose_eval.py --attrs de,humor:funny --method jointclas --judge Qwen/Qwen3-8B
"""
from __future__ import annotations

import argparse
import copy

import torch
import torch.nn.functional as F

from attributes import attrs_slug, parse_attrs, steer_items
from sensing import encode
from steering import CLAS, BlockIntervention, Compose
from utils import MODEL, ensure_dir, load_model, load_pt, n_layers, parse_layers, save_json, set_seed


def loss_on(model, comp, layers, ids, labels):
    with BlockIntervention(model, layers, fn=comp):
        logits = model(input_ids=ids).logits
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]).float(), labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )


def train(model, tok, clas_by_key, layers, train_items, val_items, steps=16, accum=20,
          lr_w=3e-3, lr_b=1e-1):
    comp = Compose(list(clas_by_key.items()))
    opt = torch.optim.AdamW([g for m in clas_by_key.values() for g in m.param_groups(lr_w, lr_b)])
    dev = model.device
    train_enc = [encode(tok, p, c, dev) for p, c in train_items]
    val_enc = [encode(tok, p, c, dev) for p, c in val_items]

    def val_loss():
        with torch.no_grad():
            return float(torch.stack([loss_on(model, comp, layers, *b) for b in val_enc]).mean())

    def snapshot():
        return {k: copy.deepcopy(m.state_dict()) for k, m in clas_by_key.items()}

    best, best_state, history = val_loss(), snapshot(), []
    history.append({"step": 0, "val": best})
    for step in range(1, steps + 1):
        opt.zero_grad()
        tot = 0.0
        for i in range(accum):
            ids, labels = train_enc[(step * accum + i) % len(train_enc)]
            l = loss_on(model, comp, layers, ids, labels) / accum
            l.backward()
            tot += float(l)
        opt.step()
        v = val_loss()
        history.append({"step": step, "train": tot, "val": v})
        print(f"step {step}: train {tot:.4f} val {v:.4f}")
        if v < best:
            best, best_state = v, snapshot()
    for k, m in clas_by_key.items():
        m.load_state_dict(best_state[k])
    return history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attrs", required=True, help="e.g. de,humor:funny -- every attribute in "
                   "the combination, trained together (>= 2)")
    p.add_argument("--dir_dir", default="runs/directions")
    p.add_argument("--data", default="", help="jsonl of {prompt, completion} carrying every "
                   "attribute at once (distill.py --attr <same spec>); required if any "
                   "attribute has no deterministic transform (e.g. formality)")
    p.add_argument("--out", default="", help="default: runs/sensing/joint_<slug>.pt")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--layers", default="all")
    p.add_argument("--n_train", type=int, default=20)
    p.add_argument("--n_val", type=int, default=10)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--accum", type=int, default=0,
                   help="gradient accumulation; 0 = n_train (one full pass per step)")
    p.add_argument("--lr_w", type=float, default=1e-3)
    p.add_argument("--lr_b", type=float, default=1e-1)
    p.add_argument("--input_norm", action="store_true",
                   help="(5c) gate reads h/||h|| instead of raw h; stored in the .pt")
    p.add_argument("--init_single", action="store_true",
                   help="warm-start each gate from its single-attribute sensing_<slug>.pt "
                        "(from --sens_dir) instead of zeros; input_norm is then taken from "
                        "that .pt")
    p.add_argument("--sens_dir", default="runs/sensing",
                   help="where --init_single reads the single-attribute gates")
    p.add_argument("--init_random", action="store_true",
                   help="ablation: cold-start each gate from small random noise instead of "
                        "zeros (the default when --init_single is absent) or the warm-start -- "
                        "w ~ N(0, 1/sqrt(d)) (matching a plain Linear layer's default init "
                        "scale), b = 0. Mutually exclusive with --init_single.")
    p.add_argument("--grad_ckpt", action="store_true")
    a = p.parse_args()
    if a.init_single and a.init_random:
        raise SystemExit("--init_single and --init_random are mutually exclusive")

    attrs = parse_attrs(a.attrs)
    if len(attrs) < 2:
        raise SystemExit("sensing_joint.py needs >= 2 attributes; for one, use sensing.py")
    slug = attrs_slug(attrs)
    a.out = ensure_dir(a.out or f"runs/sensing/joint_{slug}.pt")

    set_seed(0)
    model, tok = load_model(a.model)
    if a.grad_ckpt:  # needed so grads reach c_0 through the first checkpointed block
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    layers = parse_layers(a.layers, n_layers(model))

    clas_by_key = {}
    for attr in attrs:
        D = load_pt(f"{a.dir_dir}/directions_{attr.slug}.pt",
                    f"python src/directions.py --attrs {attr.key}")["directions"]
        m = CLAS(D, layers).to(model.device)
        m.input_norm = a.input_norm  # (5c)
        if a.init_single:  # warm-start from the single-attribute gate
            hint = f"python src/sensing.py --attr {attr.key}"
            blob = load_pt(f"{a.sens_dir}/sensing_{attr.slug}.pt", hint)
            m.load_state_dict(blob["state_dict"])
            m.input_norm = bool(blob.get("input_norm", False))
        elif a.init_random:  # ablation: small random noise instead of the zero default
            with torch.no_grad():
                m.w.normal_(mean=0.0, std=m.w.shape[-1] ** -0.5)
                m.b.zero_()
        clas_by_key[attr.key] = m

    if a.data:
        import json
        pairs = [(json.loads(l)["prompt"], json.loads(l)["completion"])
                 for l in open(a.data) if l.strip()]
        if len(pairs) < a.n_train + a.n_val:
            raise SystemExit(f"{a.data} has {len(pairs)} pairs < n_train+n_val="
                             f"{a.n_train + a.n_val}; distill with a larger --n")
        tr, va = pairs[: a.n_train], pairs[a.n_train : a.n_train + a.n_val]
    else:  # raises if any attribute has no deterministic transform -- pass --data instead
        tr, va = steer_items(attrs, a.n_train, a.n_val)

    hist = train(model, tok, clas_by_key, layers, tr, va, steps=a.steps,
                 accum=a.accum or a.n_train, lr_w=a.lr_w, lr_b=a.lr_b)

    torch.save({attr.key: {"state_dict": clas_by_key[attr.key].state_dict(), "layers": layers,
                           "input_norm": a.input_norm, "lr_w": a.lr_w}
                for attr in attrs}, a.out)
    save_json(hist, a.out.replace(".pt", "_history.json"))
    print(f"[sensing_joint] {slug} -> {a.out}")


if __name__ == "__main__":
    main()

"""Sequentially-trained sensing vectors: fix attribute A's gate first, then
train attribute B's gate with A already steering.

sensing_joint.py trains both gates *together* against the same joint loss --
every optimizer step updates both (w_A,b_A) and (w_B,b_B) at once. That can let
one attribute's gate win out over the other's when the joint objective is
easier to satisfy by leaning on one of them (exactly the failure mode
gate_coupling.py documents happening at *inference* time between two
independently-trained gates -- joint training doesn't prevent an analogous
thing from happening during *training*).

This script instead trains order-dependently: attribute A's gate is loaded
already-trained (an ordinary sensing.py artifact, or trained fresh here if A
has a deterministic transform) and then FROZEN -- its parameters never move
again. Attribute B's gate is trained from scratch with A's frozen CLAS active
in every forward pass (steering.Compose over [A_frozen, B_trainable]), against
the same joint completion target sensing_joint.py uses (carries both
attributes). So B's gate is optimized to do the best it can *given* A's
already-settled intervention, rather than the two negotiating a compromise
simultaneously -- A's quality is never traded away for B's.

The output is saved in the exact same {attr_key: {state_dict, layers}} format
sensing_joint.py produces, so it's a drop-in for compose_eval.py's existing
--method jointclas --joint_sensing <this file> -- no changes needed there.

    python src/sensing_sequential.py --attrs de,humor:funny
    python src/compose_eval.py --attrs de,humor:funny --method jointclas \\
        --joint_sensing runs/sensing/sequential_de+humor_funny.pt --judge Qwen/Qwen3-8B
"""
from __future__ import annotations

import argparse
import copy

import torch

from attributes import attrs_slug, parse_attrs, steer_items
from sensing import encode, train as train_single
from sensing_joint import loss_on
from steering import CLAS, Compose
from utils import MODEL, ensure_dir, load_model, load_pt, n_layers, parse_layers, save_json, set_seed


def train_second(model, tok, clas_A, key_A, clas_B, key_B, layers, train_items, val_items,
                 steps=16, accum=20, lr_w=3e-3, lr_b=1e-1):
    """Only clas_B's parameters are in the optimizer; clas_A fires every forward
    pass (via Compose) but is excluded from param_groups, so it never moves."""
    comp = Compose([(key_A, clas_A), (key_B, clas_B)])
    opt = torch.optim.AdamW(clas_B.param_groups(lr_w, lr_b))
    dev = model.device
    train_enc = [encode(tok, p, c, dev) for p, c in train_items]
    val_enc = [encode(tok, p, c, dev) for p, c in val_items]

    def val_loss():
        with torch.no_grad():
            return float(torch.stack([loss_on(model, comp, layers, *b) for b in val_enc]).mean())

    best, best_state, history = val_loss(), copy.deepcopy(clas_B.state_dict()), []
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
        print(f"[B={key_B}] step {step}: train {tot:.4f} val {v:.4f}")
        if v < best:
            best, best_state = v, copy.deepcopy(clas_B.state_dict())
    clas_B.load_state_dict(best_state)
    return history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attrs", required=True, help="exactly two, ORDER MATTERS: "
                   "'de,humor:funny' fixes de's gate first, then trains humor:funny's "
                   "gate with de already steering")
    p.add_argument("--dir_dir", default="runs/directions")
    p.add_argument("--sens_dir", default="runs/sensing", help="where the first attribute's "
                   "already-trained standalone gate (sensing_<slug>.pt) is loaded from")
    p.add_argument("--retrain_first", action="store_true", help="retrain the first attribute's "
                   "gate from scratch (needs a deterministic transform: lang/case/emoji) instead "
                   "of loading --sens_dir/sensing_<slug>.pt")
    p.add_argument("--data", default="", help="jsonl of {prompt, completion} carrying BOTH "
                   "attributes at once (distill.py --attr <same pair>); required for the second "
                   "stage if either attribute has no deterministic transform")
    p.add_argument("--out", default="", help="default: runs/sensing/sequential_<slug>.pt")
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
                   help="(5c) gate reads h/||h|| instead of raw h; stored in the .pt. "
                        "Ignored for a loaded first gate -- that keeps whatever it was trained with")
    p.add_argument("--grad_ckpt", action="store_true")
    a = p.parse_args()

    attrs = parse_attrs(a.attrs)
    if len(attrs) != 2:
        raise SystemExit("sensing_sequential.py needs exactly 2 attributes (order matters); "
                         "for >2, chain it (train de+humor, then treat that pair as 'A' against a third)")
    A, B = attrs
    slug = attrs_slug(attrs)
    a.out = ensure_dir(a.out or f"runs/sensing/sequential_{slug}.pt")

    set_seed(0)
    model, tok = load_model(a.model)
    if a.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    layers = parse_layers(a.layers, n_layers(model))

    D_A = load_pt(f"{a.dir_dir}/directions_{A.slug}.pt", f"python src/directions.py --attrs {A.key}")["directions"]
    clas_A = CLAS(D_A, layers).to(model.device)
    if a.retrain_first:
        if not A.steerable_target:
            raise SystemExit(f"--retrain_first needs a deterministic transform; {A.key} has none "
                             f"-- omit --retrain_first and load an existing sensing_{A.slug}.pt instead")
        clas_A.input_norm = a.input_norm  # (5c)
        tr_A, va_A = steer_items([A], a.n_train, a.n_val)
        print(f"[A={A.key}] training from scratch")
        train_single(model, tok, clas_A, layers, tr_A, va_A, steps=a.steps,
                    accum=a.accum or a.n_train, lr_w=a.lr_w, lr_b=a.lr_b)
        lr_w_A = a.lr_w
    else:
        hint = f"python src/sensing.py --attr {A.key}"
        blob_A = load_pt(f"{a.sens_dir}/sensing_{A.slug}.pt", hint)
        clas_A.load_state_dict(blob_A["state_dict"])
        clas_A.input_norm = bool(blob_A.get("input_norm", False))  # (5c) match how it was trained
        lr_w_A = blob_A.get("lr_w")
        print(f"[A={A.key}] loaded pre-trained gate from {a.sens_dir}/sensing_{A.slug}.pt")
    clas_A.w.requires_grad_(False)
    clas_A.b.requires_grad_(False)

    D_B = load_pt(f"{a.dir_dir}/directions_{B.slug}.pt", f"python src/directions.py --attrs {B.key}")["directions"]
    clas_B = CLAS(D_B, layers).to(model.device)
    clas_B.input_norm = a.input_norm  # (5c)

    if a.data:
        import json
        pairs = [(json.loads(l)["prompt"], json.loads(l)["completion"])
                 for l in open(a.data) if l.strip()]
        if len(pairs) < a.n_train + a.n_val:
            raise SystemExit(f"{a.data} has {len(pairs)} pairs < n_train+n_val="
                             f"{a.n_train + a.n_val}; distill with a larger --n")
        tr, va = pairs[: a.n_train], pairs[a.n_train : a.n_train + a.n_val]
    else:  # raises if either attribute has no deterministic transform -- pass --data instead
        tr, va = steer_items(attrs, a.n_train, a.n_val)

    print(f"[B={B.key}] training with {A.key}'s gate frozen and active")
    hist = train_second(model, tok, clas_A, A.key, clas_B, B.key, layers, tr, va, steps=a.steps,
                        accum=a.accum or a.n_train, lr_w=a.lr_w, lr_b=a.lr_b)

    torch.save({A.key: {"state_dict": clas_A.state_dict(), "layers": layers,
                        "input_norm": clas_A.input_norm, "lr_w": lr_w_A},
               B.key: {"state_dict": clas_B.state_dict(), "layers": layers,
                       "input_norm": clas_B.input_norm, "lr_w": a.lr_w}}, a.out)
    save_json(hist, a.out.replace(".pt", "_history.json"))
    print(f"[sensing_sequential] {slug} ({A.key} -> {B.key}) -> {a.out}")


if __name__ == "__main__":
    main()

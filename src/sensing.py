"""Fit the sensing vectors c_l by next-token loss on prompt-completion pairs.

Model is frozen; only {c_l} are trained (L*(k+1) params). Loss is computed on the
completion tokens only. Optimiser settings follow Hsu et al. Appendix F: AdamW,
early stop on validation loss (bias lr 1e-1 for Llama). Weight lr departs from
their 3e-3: an lr_w sweep (1e-3/3e-3/5e-3/1e-2) found 3e-3 already past the
knee for this recipe -- 5e-3 and 1e-2 collapse LFS/HM sharply and raise the
degenerate rate across every language/behaviour tested, so 1e-3 is the default.

Budget is quadrupled relative to the paper: 16 update steps over 40 train / 40
val prompt-completion pairs, against their 8 steps over 10/10 (an earlier pass
used 20/20; bumped further after finding val loss bottoming out around step
4-10 and rising for the rest of training on 20/20 -- a train/val gap consistent
with overfitting a training set that small, and a val set too small to make the
early-stopping checkpoint choice very reliable either). Accumulation defaults
to n_train, so one step is still one full pass over the training set. Pass
--steps 8 --n_train 10 --n_val 10 to reproduce the paper exactly.
"""
from __future__ import annotations

import argparse
import copy

import torch
import torch.nn.functional as F

from attributes import attrs_slug, parse_attrs, steer_items
from steering import CLAS, BlockIntervention
from utils import (MODEL, ensure_dir, eot_token_id, load_model, load_pt, n_layers,
                    parse_layers, save_json, set_seed)


def encode(tok, prompt: str, completion: str, device):
    p = tok.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True
    )
    c = tok(completion, add_special_tokens=False)["input_ids"] + [eot_token_id(tok)]
    ids = torch.tensor([p + c], device=device)
    labels = torch.tensor([[-100] * len(p) + c], device=device)
    return ids, labels


def loss_on(model, clas, layers, ids, labels, anchor=0.0, anchor_target=0.0, var_reg=0.0):
    """CE on the completion tokens, + (5a) an optional anchor pulling the gate
    output a_l toward `anchor_target` (0 = conservativeness; a LAS alpha = "be
    LAS by default, deviate only where CE pays for it"). anchor=0 -> plain CE.
    var_reg (>0) subtracts the gate's variance across the sequence, countering
    the anchor's tendency to collapse a_l to a single constant value regardless
    of context -- the whole point of a per-token gate is that it shouldn't."""
    trace = bool(anchor) or bool(var_reg)
    if trace:
        clas.trace_gate, clas.gate_vals = True, []
    with BlockIntervention(model, layers, fn=clas):
        logits = model(input_ids=ids).logits
    ce = F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]).float(), labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    if not trace:
        return ce
    a = torch.stack([g.float() for g in clas.gate_vals])  # (L, B, T)
    clas.trace_gate, clas.gate_vals = False, []
    loss = ce
    if anchor:
        loss = loss + anchor * ((a - anchor_target) ** 2).mean()
    if var_reg and a.shape[-1] > 1:
        loss = loss - var_reg * a.var(dim=-1, unbiased=False).mean()
    return loss


def train(model, tok, clas, layers, train_items, val_items, steps=16, accum=20,
          lr_w=3e-3, lr_b=1e-1, anchor=0.0, anchor_target=0.0, neg_w=0.5, anchor_final=None,
          var_reg=0.0):
    """anchor_final, if set, linearly decays the anchor weight from `anchor` (step 1)
    to `anchor_final` (step `steps`): imitate LAS early for stability, then relax
    the penalty so the gate is free to deviate wherever CE rewards it."""
    opt = torch.optim.AdamW(clas.param_groups(lr_w, lr_b))
    dev = model.device
    # items are (prompt, completion) or (prompt, completion, is_neg). Negatives (5b)
    # are English-continuation pairs where the correct gate output is ~0.
    def _enc(it):
        p, c = it[0], it[1]
        return encode(tok, p, c, dev), (len(it) > 2 and it[2])
    train_enc = [_enc(it) for it in train_items]
    val_enc = [encode(tok, p, c, dev) for p, c, *_ in val_items]

    def val_loss():  # plain CE, so checkpoint selection stays comparable across runs
        with torch.no_grad():
            return float(torch.stack([loss_on(model, clas, layers, *b) for b in val_enc]).mean())

    best, best_state, history = val_loss(), copy.deepcopy(clas.state_dict()), []
    history.append({"step": 0, "val": best})
    for step in range(1, steps + 1):
        if anchor_final is None or steps == 1:
            cur_anchor = anchor
        else:
            cur_anchor = anchor + (anchor_final - anchor) * (step - 1) / (steps - 1)
        opt.zero_grad()
        tot = 0.0
        for i in range(accum):
            (ids, labels), is_neg = train_enc[(step * accum + i) % len(train_enc)]
            if is_neg:
                l = loss_on(model, clas, layers, ids, labels, neg_w, 0.0) / accum
            else:
                l = loss_on(model, clas, layers, ids, labels, cur_anchor, anchor_target, var_reg) / accum
            l.backward()
            tot += float(l)
        opt.step()
        v = val_loss()
        history.append({"step": step, "train": tot, "val": v})
        print(f"step {step}: train {tot:.4f} val {v:.4f}")
        if v < best:
            best, best_state = v, copy.deepcopy(clas.state_dict())
    clas.load_state_dict(best_state)
    return history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attr", default="", help="attribute spec, e.g. 'case:upper' (overrides --lang)")
    p.add_argument("--lang", default="de", help="back-compat alias for --attr lang:<lang>")
    p.add_argument("--directions", default="", help="default: runs/directions/directions_<slug>.pt")
    p.add_argument("--data", default="", help="jsonl of {prompt, completion} from distill.py; "
                   "required for judge-only attributes (formality) that lack a transform")
    p.add_argument("--out", default="", help="default: runs/sensing/sensing_<slug>.pt")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--layers", default="all")
    p.add_argument("--n_train", type=int, default=20)
    p.add_argument("--n_val", type=int, default=10)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--accum", type=int, default=0,
                   help="gradient accumulation; 0 = n_train (one full pass per step)")
    p.add_argument("--lr_w", type=float, default=1e-3)
    p.add_argument("--lr_b", type=float, default=1e-1)
    p.add_argument("--anchor", type=float, default=0.0,
                   help="(5a) weight of the gate-magnitude anchor; 0 = plain CE")
    p.add_argument("--anchor_final", type=float, default=None,
                   help="if set, linearly decay the anchor weight from --anchor (step 1) "
                        "to this value (last step) instead of holding it constant")
    p.add_argument("--var_reg", type=float, default=0.0,
                   help="weight rewarding variance of the gate output across the sequence "
                        "(subtracted from the loss); counters the anchor collapsing a_l to "
                        "one constant value regardless of context. 0 = off")
    p.add_argument("--anchor_target", type=float, default=0.0,
                   help="(5a) value a_l is pulled toward (0 = conservativeness, "
                        "or the calibrated LAS alpha for this attribute)")
    p.add_argument("--neg_frac", type=float, default=0.0,
                   help="(5b) add round(neg_frac * n_train) English-continuation "
                        "negatives whose target gate is 0")
    p.add_argument("--neg_w", type=float, default=0.5,
                   help="(5b) anchor-to-0 weight applied on the negatives")
    p.add_argument("--input_norm", action="store_true",
                   help="(5c) gate reads h/||h|| instead of raw h; stored in the .pt "
                        "so evaluate.py matches it")
    p.add_argument("--grad_ckpt", action="store_true")
    a = p.parse_args()

    attrs = parse_attrs(a.attr or a.lang)
    slug = attrs_slug(attrs)  # 'de' for one attribute, 'de+case_upper' for a joint set
    a.directions = a.directions or f"runs/directions/directions_{slug}.pt"
    a.out = ensure_dir(a.out or f"runs/sensing/sensing_{slug}.pt")
    set_seed(0)
    model, tok = load_model(a.model)
    if a.grad_ckpt:  # needed so grads reach c_0 through the first checkpointed block
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    layers = parse_layers(a.layers, n_layers(model))
    keys = ",".join(x.key for x in attrs)
    D = load_pt(a.directions, f"python src/directions.py --attrs {keys}")["directions"]
    clas = CLAS(D, layers).to(model.device)
    clas.input_norm = a.input_norm  # (5c)

    # one sensing vector, trained on the target carrying *all* the attributes at
    # once (steer_items composes their transforms), so a single gated direction
    # drives every behaviour; for a single attribute this is the reusable artefact.
    # Distilled data (distill.py) supplies targets for attributes with no transform.
    if a.data:
        import json
        pairs = [(json.loads(l)["prompt"], json.loads(l)["completion"])
                 for l in open(a.data) if l.strip()]
        if len(pairs) < a.n_train + a.n_val:
            raise SystemExit(f"{a.data} has {len(pairs)} pairs < n_train+n_val="
                             f"{a.n_train + a.n_val}; distill with a larger --n")
        tr, va = pairs[: a.n_train], pairs[a.n_train : a.n_train + a.n_val]
    else:
        tr, va = steer_items(attrs, a.n_train, a.n_val)

    if a.neg_frac > 0:  # (5b) English-continuation negatives, target gate 0
        from attributes import CONT_TMPL
        from data import flores_parallel
        n_neg = max(1, round(a.neg_frac * a.n_train))
        negs = []
        for en, _ in flores_parallel("de", n=n_neg, seed=2):  # seed 2: disjoint from steer_items (seed 1)
            w = en.split(); k = max(1, len(w) // 2)
            negs.append((CONT_TMPL.format(text=" ".join(w[:k])), " ".join(w[k:]), True))
        tr = [(p, c) for p, c in tr] + negs
        print(f"[sensing] 5b: +{len(negs)} negatives (neg_w={a.neg_w})")

    hist = train(model, tok, clas, layers, tr, va, steps=a.steps,
                 accum=a.accum or len(tr), lr_w=a.lr_w, lr_b=a.lr_b,
                 anchor=a.anchor, anchor_target=a.anchor_target, neg_w=a.neg_w,
                 anchor_final=a.anchor_final, var_reg=a.var_reg)
    torch.save({"state_dict": clas.state_dict(), "layers": layers,
                "input_norm": a.input_norm, "lr_w": a.lr_w,
                "anchor": a.anchor, "anchor_target": a.anchor_target}, a.out)
    save_json(hist, a.out.replace(".pt", "_history.json"))


if __name__ == "__main__":
    main()
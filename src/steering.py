"""Block-level activation interventions for HF decoder LMs: capture, LAS, CLAS."""
from __future__ import annotations

import torch
from torch import nn

_BLOCK_PATHS = ("model.layers", "transformer.h", "model.decoder.layers")


def get_blocks(model) -> nn.ModuleList:
    for path in _BLOCK_PATHS:
        obj = model
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            return obj
        except AttributeError:
            continue
    raise ValueError("could not locate transformer blocks on this model")


def _unpack(out):
    """Blocks return either a tensor or a tuple whose first element is hidden."""
    if isinstance(out, tuple):
        return out[0], lambda h: (h,) + out[1:]
    return out, lambda h: h


class BlockIntervention:
    """Context manager rewriting / recording the residual output of blocks."""

    def __init__(self, model, layers, fn=None, capture=False, site="block"):
        self.blocks = get_blocks(model)
        self.site = site
        self.layers = list(layers)
        self.fn, self.capture = fn, capture
        self.cache: dict[int, list[torch.Tensor]] = {l: [] for l in self.layers}
        self._handles: list = []

    def _hook(self, idx):
        def hook(_module, _inp, out):
            h, repack = _unpack(out)
            if self.capture:  # last-token activation (assumes left padding)
                self.cache[idx].append(h[:, -1].detach().float().cpu())
            return out if self.fn is None else repack(self.fn(idx, h))

        return hook

    def _pre_hook(self, idx):
        def hook(_module, args):
            h = args[0]
            if self.capture:
                self.cache[idx].append(h[:, -1].detach().float().cpu())
            return args if self.fn is None else (self.fn(idx, h),) + args[1:]

        return hook

    def __enter__(self):
        for i in self.layers:
            if self.site == "o_proj_in":
                self._handles.append(self.blocks[i].self_attn.o_proj.register_forward_pre_hook(self._pre_hook(i)))
            else:
                self._handles.append(self.blocks[i].register_forward_hook(self._hook(i)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []

    def stacked(self) -> dict[int, torch.Tensor]:
        return {l: torch.cat(v, 0) for l, v in self.cache.items() if v}


def _record(store, idx, a, h, d):
    """Save alpha plus the two things needed to interpret it."""
    store.setdefault(idx, []).append(
        {
            "alpha": a.detach().float().cpu(),
            "proj": (h.detach().float() @ d.detach().float()).cpu(),
            "norm": h.detach().float().norm(dim=-1).cpu(),
        }
    )


class LAS:
    """Baseline linear activation steering: h <- h + alpha * s(h) * d_l."""

    def __init__(self, directions: torch.Tensor, alpha: float, scale: str = "abs", layers=None):
        self.d, self.alpha, self.scale = directions, alpha, scale
        self.active = None if layers is None else set(layers)
        self.alphas: dict[int, list] | None = None

    def delta(self, idx, h):
        d = self.d[idx].to(h.device, h.dtype)
        a = torch.full(h.shape[:-1], self.alpha, device=h.device, dtype=h.dtype)
        if self.scale == "norm":
            a = a * h.norm(dim=-1)
        if self.alphas is not None:
            _record(self.alphas, idx, a, h, d)
        return a.unsqueeze(-1) * d

    def forward(self, idx, h):
        return h + self.delta(idx, h)

    __call__ = forward


class CLAS(nn.Module):
    """Contextual LAS: h <- h + (c_l . [h 1]) d_l, with c_l = [w_l, b_l], init 0."""

    def __init__(self, directions: torch.Tensor, layers):
        super().__init__()
        self.layers = list(layers)
        self.pos = {l: i for i, l in enumerate(self.layers)}
        self.register_buffer("d", directions.float())
        self.w = nn.Parameter(torch.zeros(len(self.layers), directions.shape[-1]))
        self.b = nn.Parameter(torch.zeros(len(self.layers)))
        self.alphas: dict[int, list] | None = None
        self.trace_gate = False        # sensing.py sets this to collect live a_l
        self.gate_vals: list = []      #   for a magnitude-anchor penalty (grad kept)
        self.input_norm = False        # (5c) gate on h/||h|| instead of raw h, so w_l
        #                                is scale-free across layers and model families

    def delta(self, idx, h):
        i = self.pos[idx]
        hh = h.float()
        if self.input_norm:
            hh = hh / (hh.norm(dim=-1, keepdim=True) + 1e-6)
        a = hh @ self.w[i] + self.b[i]  # (B, T)
        if self.trace_gate:
            self.gate_vals.append(a)
        if self.alphas is not None:
            _record(self.alphas, idx, a, h, self.d[idx].to(h.device))
        return (a.unsqueeze(-1) * self.d[idx].to(a.device)).to(h.dtype)

    def forward(self, idx, h):
        return h + self.delta(idx, h)


    def param_groups(self, lr_w=3e-3, lr_b=1e-1):
        """Paper uses a much larger lr for the bias term (1e-1 for Llama)."""
        return [{"params": [self.w], "lr": lr_w}, {"params": [self.b], "lr": lr_b}]


class Compose:
    """Steer several attributes at once by summing their per-block deltas."""

    def __init__(self, parts):
        self.parts = list(parts)
        self._layers = {
            k: set(getattr(s, "active", None) or getattr(s, "layers", []) or [])
            for k, s in self.parts
        }

    def forward(self, idx, h):
        out = h
        for k, s in self.parts:
            L = self._layers[k]
            if not L or idx in L:  # empty set == act on every hooked layer
                out = out + s.delta(idx, h)
        return out

    __call__ = forward

    @property
    def layers(self):
        """Union of the parts' layers, so BlockIntervention hooks them all."""
        u: set[int] = set()
        for L in self._layers.values():
            u |= L
        return sorted(u)

    def record_alphas(self):
        """Turn on per-part alpha recording; returns {key: sub} to read after."""
        for _, s in self.parts:
            s.alphas = {}
        return dict(self.parts)
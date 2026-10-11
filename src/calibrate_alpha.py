"""Median residual-stream norm ||h|| of a model, to hand-pick its scale-dependent
hyperparameters in run-single.sh / run-double.sh (LAS alpha grid, CLAS anchor target,
LR_B, sensing lr_w grid).

LAS alpha is an absolute magnitude added along a unit-norm direction at every
layer, so how hard it pushes depends on ||h||. This prints the median (over
layers and prompts) last-prompt-token residual norm.

    python src/calibrate_alpha.py --model google/gemma-2-9b-it
"""
from __future__ import annotations

import argparse
import torch

from utils import MODEL, chat, load_model

PROMPTS = [
    "Explain how photosynthesis works.", "Give me three tips for learning a new language.",
    "What is the capital of Australia and why was it chosen?", "Write a short poem about autumn.",
    "How do I reverse a linked list?", "Summarise the causes of the French Revolution.",
    "What are the health benefits of regular exercise?", "Describe how a bill becomes law.",
    "Why is the sky blue?", "Suggest a name for a small coffee shop.",
    "How does compound interest work?", "Explain the difference between TCP and UDP.",
    "What should I pack for a week of hiking?", "Tell me about the history of the printing press.",
    "How can I improve my sleep?", "What is machine learning?",
]


@torch.no_grad()
def median_norms(name: str):
    model, tok = load_model(name)
    enc = tok([chat(tok, p) for p in PROMPTS], return_tensors="pt", padding=True,
              add_special_tokens=False).to(model.device)
    hs = model(**enc, output_hidden_states=True).hidden_states
    # hs[0] = embeddings, hs[l+1] = output of block l; the last one is post-final-norm.
    per_layer = torch.stack([h[:, -1].float().norm(dim=-1).median() for h in hs[1:-1]])
    return per_layer.cpu()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL)
    a = p.parse_args()
    n = median_norms(a.model)
    q = lambda f: float(n.quantile(f))
    print(f"{a.model}: layers={len(n)} median ||h|| = {q(.5):.1f} "
          f"(p10 {q(.1):.1f}, p90 {q(.9):.1f}, first {n[0]:.1f}, last {n[-1]:.1f})")


if __name__ == "__main__":
    main()

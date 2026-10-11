"""Small shared helpers."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "meta-llama/Llama-3.1-8B-Instruct"


def model_slug(name: str) -> str:
    """HF id -> filesystem-safe stem, for namespacing runs/ by model."""
    return name.rstrip("/").split("/")[-1].lower()


def run_dir_for(model: str) -> str:
    """Default runs/ directory of a model (what run-single.sh / run-double.sh write to)."""
    return f"runs/{model_slug(model)}"


def eot_token_id(tok):
    """End-of-turn token id for training targets, across chat templates.

    Llama-3 ends an assistant turn with <|eot_id|>, a token distinct from
    eos_token_id; Gemma uses <end_of_turn>, Qwen uses <|im_end|>, Phi-3 uses <|end|>. On a
    tokenizer that doesn't define one of these, convert_tokens_to_ids returns
    unk_token_id rather than None, so that must be checked for explicitly
    before falling back to eos_token_id.
    """
    for cand in ("<|eot_id|>", "<end_of_turn>", "<|im_end|>", "<|end|>"):
        tid = tok.convert_tokens_to_ids(cand)
        if tid is not None and tid != tok.unk_token_id:
            return tid
    eid = tok.eos_token_id
    return eid[0] if isinstance(eid, (list, tuple)) else eid


def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_model(name: str = MODEL, dtype=torch.bfloat16, device_map="auto",
               attn_implementation=None):
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"  # required: we read/steer the last position
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if attn_implementation is None and "gemma-2" in name.lower():
        # Gemma-2 soft-caps attention logits, which sdpa silently ignores.
        attn_implementation = "eager"
    kw = {"attn_implementation": attn_implementation} if attn_implementation else {}
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, device_map=device_map, **kw)
    model.eval().requires_grad_(False)
    return model, tok


def n_layers(model) -> int:
    return model.config.num_hidden_layers


def parse_layers(spec: str, total: int) -> list[int]:
    """'all' | '0:16' | '5,7,9'"""
    if spec == "all":
        return list(range(total))
    if ":" in spec:
        a, b = spec.split(":")
        return list(range(int(a or 0), int(b or total)))
    return [int(x) for x in spec.split(",")]


def chat(tok, prompt: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False
    )


def load_pt(path, hint=""):
    """torch.load with an actionable message when the artifact is not there yet.

    A bare FileNotFoundError does not say which upstream stage failed, and after
    a path change it does not say whether the file is missing or the script is
    stale. Both show up as the same traceback otherwise.
    """
    p = Path(path)
    if not p.exists():
        msg = f"missing: {p}"
        if p.parent.exists():
            have = sorted(x.name for x in p.parent.glob("*.pt"))
            msg += f"\n  {p.parent}/ contains: {have or '(no .pt files)'}"
        else:
            msg += f"\n  {p.parent}/ does not exist"
        if hint:
            msg += f"\n  produce it with: {hint}"
        raise SystemExit(msg)
    return torch.load(p)


def ensure_dir(path):
    """Parent directory for a file path; returns the path for chaining."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2))


def load_json(path):
    return json.loads(Path(path).read_text())
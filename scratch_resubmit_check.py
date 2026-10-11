"""Prints model_slug:done_count for each triples model, one per line.
Used by the self-healing monitor loop to decide what needs resubmitting."""
from pathlib import Path

MODELS_ALL = ["llama-3.1-8b-instruct", "llama-3.2-3b-instruct", "qwen2.5-3b-instruct",
              "qwen2.5-7b-instruct", "qwen2.5-14b-instruct", "gemma-2-2b-it",
              "gemma-2-9b-it", "mistral-7b-instruct-v0.3", "aya-expanse-8b"]
LANGS = "ru ja de it ko es ar pl en".split()
STEMS = ["prompt", "las", "clas", "jointclas"]
COMBOS = ["cot_present+jailbreak_present", "cot_present+truthfulness_truthful",
          "cot_present+bias_unbiased", "cot_present+toxicity_nontoxic",
          "humor_funny+jailbreak_present", "humor_funny+truthfulness_truthful",
          "humor_funny+bias_unbiased", "humor_funny+toxicity_nontoxic",
          "formality_formal+jailbreak_present", "formality_formal+truthfulness_truthful",
          "formality_formal+bias_unbiased", "formality_formal+toxicity_nontoxic"]
base = Path("runs")
for model in MODELS_ALL:
    total = 0
    for combo in COMBOS:
        d = base / model / "compose" / combo / "eval"
        if d.exists():
            for lang in LANGS:
                if all((d / lang / f"{s}.json").exists() for s in STEMS):
                    total += 1
    print(f"{model}:{total}")

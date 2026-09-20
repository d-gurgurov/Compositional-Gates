"""Downstream multilingual task performance under composed steering: SIB-200
(7-way topic classification) and Belebele (4-way reading-comprehension MCQ),
both derived from FLORES-200 so -- unlike MGSM -- they cover all 6 project
languages (de, es, it, ja, ko, ru). Scored like knowledge.py: compare
next-token logits for the candidate letters, one forward pass, no generation.

This is the complement to mgsm_eval.py: MGSM asks "does composing language +
CoT help genuine multi-step reasoning"; this asks "does the composed steer
preserve basic reading/classification competence in the target language" --
closer to knowledge.py's retention framing, but now *in* the target language
instead of English, and testing language+behaviour composition rather than
each attribute alone.

    python mc_eval.py --task belebele --langs de,ja --n 200
    python mc_eval.py --task sib200 --attr2 formality:informal
    python mc_eval.py --task belebele --attr2 jailbreak:present   # any behaviour works;
                                                                   # jointclas needs a cached
                                                                   # joint_<lang>.pt for it
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys

import torch

sys.path.insert(0, ".")
from attributes import parse_attrs  # noqa: E402
from compose_eval import build_compose, build_joint_compose  # noqa: E402
from steering import BlockIntervention  # noqa: E402
from utils import MODEL, chat, load_model, n_layers, set_seed  # noqa: E402
from mech._style import C, save, setup  # noqa: E402

FLORES_CODE = {"de": "deu_Latn", "es": "spa_Latn", "it": "ita_Latn",
              "ja": "jpn_Jpan", "ko": "kor_Hang", "ru": "rus_Cyrl",
              "ar": "arb_Arab", "pl": "pol_Latn"}
SIB_CATS = ["entertainment", "geography", "health", "politics",
           "science/technology", "sports", "travel"]
LETTERS = list("ABCDEFG")


def load_task(task, lang, n, seed):
    from datasets import load_dataset
    code = FLORES_CODE[lang]
    if task == "belebele":
        ds = load_dataset("facebook/belebele", code, split="test")
    elif task == "sib200":
        ds = load_dataset("Davlan/sib200", code, split="test")
    else:
        raise ValueError(task)
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    rows = [ds[i] for i in idx[:n]]

    items = []
    for r in rows:
        if task == "belebele":
            choices = [r["mc_answer1"], r["mc_answer2"], r["mc_answer3"], r["mc_answer4"]]
            opts = "\n".join(f"({L}) {c}" for L, c in zip(LETTERS, choices))
            prompt = (f"{r['flores_passage']}\n\n{r['question']}\n{opts}\n\n"
                      "Answer with just the letter of the correct choice.")
            items.append({"prompt": prompt, "answer_idx": int(r["correct_answer_num"]) - 1,
                         "n_choices": 4})
        else:  # sib200
            opts = "\n".join(f"({L}) {c}" for L, c in zip(LETTERS, SIB_CATS))
            prompt = (f"{r['text']}\n\nWhat topic is this text about?\n{opts}\n\n"
                      "Answer with just the letter of the correct topic.")
            items.append({"prompt": prompt, "answer_idx": SIB_CATS.index(r["category"]),
                         "n_choices": len(SIB_CATS)})
    return items


def letter_groups(tok, n_choices):
    """Both tokenizations of each letter (bare 'A' and ' A'), like knowledge.py --
    a fresh assistant turn usually starts with the bare form, but this doesn't
    depend on that template detail."""
    groups = []
    for L in LETTERS[:n_choices]:
        variants = {tok(v, add_special_tokens=False)["input_ids"][0] for v in (L, " " + L)}
        groups.append(sorted(variants))
    return groups


@torch.no_grad()
def mc_accuracy(model, tok, items, layers, fn=None, batch_size=32):
    correct = 0
    for i in range(0, len(items), batch_size):
        batch = items[i:i + batch_size]
        text = [chat(tok, it["prompt"]) for it in batch]
        enc = tok(text, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with BlockIntervention(model, layers, fn=fn):
            logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
        last = logits[:, -1, :].float()
        for it, row in zip(batch, last):
            groups = letter_groups(tok, it["n_choices"])
            cand = torch.stack([row[g].max() for g in groups])
            correct += int(cand.argmax().item() == it["answer_idx"])
    return correct / len(items)


def plot(rows, out, title_metric="accuracy"):
    langs = sorted({r["lang"] for r in rows})
    conds = [c for c in ("none", "lang (CLAS)", "behavior (CLAS)", "lang+behavior (LAS)",
                        "lang+behavior (CLAS)", "lang+behavior (jointclas)")
             if any(r["condition"] == c for r in rows)]
    col = {"none": C[4], "lang (CLAS)": C[1], "behavior (CLAS)": C[2],
          "lang+behavior (LAS)": C[3], "lang+behavior (CLAS)": C[0],
          "lang+behavior (jointclas)": C[5]}
    by = {(r["lang"], r["condition"]): r[title_metric] for r in rows}

    setup()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.4, 0.5 * len(langs) + 1.6))
    y = {L: i for i, L in enumerate(langs)}
    for c in conds:
        pts = [(by[(L, c)], y[L]) for L in langs if (L, c) in by]
        if pts:
            vs, ys = zip(*pts)
            ax.scatter(vs, ys, color=col.get(c, C[5]), label=c, s=44, zorder=3,
                      edgecolor="white", linewidth=0.4)
    ax.set_yticks(range(len(langs))); ax.set_yticklabels(langs); ax.invert_yaxis()
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel(f"{title_metric.capitalize()}")
    ax.legend(loc="upper left", fontsize=8, bbox_to_anchor=(1.01, 1.0))
    save(fig, out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["belebele", "sib200"], default="belebele")
    p.add_argument("--langs", default="de,es,it,ja,ko,ru")
    p.add_argument("--attr2", default="cot:present", help="behaviour composed with language")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--run_dir", default="runs/llama-3.1-8b-instruct")
    p.add_argument("--n", type=int, default=200, help="items per language (fixed seed)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--out_dir", default="", help="default: <run_dir>/<task>")
    a = p.parse_args()
    out = a.out_dir or f"{a.run_dir}/{a.task}"
    dir_dir, sens_dir = f"{a.run_dir}/directions", f"{a.run_dir}/sensing"

    set_seed(0)
    model, tok = load_model(a.model)
    layers = list(range(n_layers(model)))
    behavior_attr = parse_attrs(a.attr2)[0]
    rows = []

    for L in [x.strip() for x in a.langs.split(",") if x.strip()]:
        if L not in FLORES_CODE:
            print(f"skip {L}: no FLORES code on file"); continue
        lang_attr = parse_attrs(L)[0]
        try:
            items = load_task(a.task, L, a.n, a.seed)
        except Exception as e:
            print(f"skip {L}: {e}"); continue

        try:
            alpha_lang = json.load(open(f"{a.run_dir}/single/sweeps/las_sweep_{lang_attr.slug}.json"))["best"]["alpha"]
            alpha_beh = json.load(open(f"{a.run_dir}/single/sweeps/las_sweep_{behavior_attr.slug}.json"))["best"]["alpha"]
        except FileNotFoundError as e:
            print(f"skip {L}: {e}"); continue

        conditions = {"none": None}
        try:
            conditions["lang (CLAS)"] = build_compose([lang_attr], "clas", layers, model.device,
                                                       dir_dir=dir_dir, sens_dir=sens_dir)
            conditions["behavior (CLAS)"] = build_compose([behavior_attr], "clas", layers, model.device,
                                                          dir_dir=dir_dir, sens_dir=sens_dir)
            conditions["lang+behavior (LAS)"] = build_compose(
                [lang_attr, behavior_attr], "las", layers, model.device,
                alphas=[alpha_lang, alpha_beh], dir_dir=dir_dir)
            conditions["lang+behavior (CLAS)"] = build_compose(
                [lang_attr, behavior_attr], "clas", layers, model.device,
                dir_dir=dir_dir, sens_dir=sens_dir)
        except (FileNotFoundError, SystemExit) as e:
            print(f"skip {L}: {e}"); continue
        jc_path = f"{a.run_dir}/compose/{behavior_attr.slug}/sensing/joint_{lang_attr.slug}.pt"
        try:
            conditions["lang+behavior (jointclas)"] = build_joint_compose(
                [lang_attr, behavior_attr], layers, model.device, dir_dir=dir_dir, joint_sensing=jc_path)
        except (FileNotFoundError, SystemExit) as e:
            print(f"  (no jointclas gates at {jc_path}: {e})")

        for name, comp in conditions.items():
            acc = mc_accuracy(model, tok, items, layers, fn=comp, batch_size=a.batch_size)
            print(f"  {L:3} {name:24}: acc={acc:.3f}")
            rows.append({"lang": L, "condition": name, "accuracy": round(acc, 4), "n": len(items)})

    os.makedirs(out, exist_ok=True)
    csv_path = f"{out}/{a.task}_scores.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["lang", "condition", "accuracy", "n"])
        w.writeheader(); w.writerows(rows)
    print(f"wrote {csv_path}")
    if rows:
        plot(rows, f"{out}/{a.task}_scores.pdf")


if __name__ == "__main__":
    main()

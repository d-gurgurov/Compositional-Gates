"""Does composing language + chain-of-thought steering help downstream task
performance in the target language? MGSM (native-language grade-school math,
CohereLabs/global-mgsm) accuracy under: no steering, language alone, CoT
alone, and the two composed (LAS constant-alpha sum, CLAS independently-
trained gates summed, and CLAS-joint gates trained together for this exact
pair, where cached). Reuses compose_eval.py's Compose builders and
evaluate.py's generate/degenerate -- same code path as the main experiments,
no retraining.

Also tests a genuine *task* vector rather than a style one: task:correct
(attributes.py) is a diff-in-means direction from English GSM8K question+
correct-final-answer vs question+incorrect-final-answer demonstrations (same
geometry-of-truth recipe as truthfulness/bias). "task (LAS)" and "lang+task
(LAS)" below ask whether that English-derived competence vector composes with
a language direction to lift native-language MGSM accuracy, the actionable
"vector composition for language improvement" story. It needs its own alpha
tuned on English GSM8K (tune_task_alpha) since it isn't judge-scored, so
sweep_las.py doesn't cover it; cached alongside the LAS sweeps once found.

Each MGSM item already carries a native-language instruction asking for
step-by-step reasoning ending in "<answer_prefix>: <number>"; the model
answers the question as given (no extra translation step -- the "target
language" is the language the question itself is already in).

    python mgsm_eval.py --langs de,ja --n 100
    python mgsm_eval.py                       # default: de,es,ja,ko,ru (MGSM's coverage of our langs)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys

sys.path.insert(0, ".")
from attributes import parse_attrs  # noqa: E402
from compose_eval import build_compose, build_joint_compose  # noqa: E402
from data import gsm8k_rows  # noqa: E402
from evaluate import generate  # noqa: E402
from steering import LAS  # noqa: E402
from utils import MODEL, load_model, load_pt, n_layers, set_seed  # noqa: E402
from mech._style import C, save, setup  # noqa: E402

DEFAULT_LANGS = "de,es,ja,ko,ru"  # 'it' has no MGSM coverage
COT_ATTR = "cot:present"
TASK_ATTR = "task:correct"
TASK_ALPHAS = (0.25, 0.5, 0.75, 1.0)  # Llama alpha-grid range (run.sh ALPHA_MIN/MAX_LLAMA)

# global-mgsm's own `instruction` field bundles two things in one native-language
# sentence: the answer-format requirement ("last line, 'Antwort:' alone") *and* an
# explicit "show your reasoning steps first" request -- i.e. it's already an
# explicit CoT prompt, applied to every condition including "none". That silently
# CoT-prompts every non-cot baseline (none/lang/task/lang+task), muddying whether
# any effect is from steering or already baked into the prompt text. These are the
# same instructions with only the reasoning-steps clause dropped, format kept, for
# baseline conditions; cot/lang+cot conditions keep the dataset's own instruction
# (the standard MGSM protocol) since eliciting reasoning is the point there.
FORMAT_ONLY_INSTRUCTION = {
    "de": 'Löse dieses Mathematikproblem. Gib nur die Antwort in der letzten Zeile im '
          'Format "{prefix}:" an. Füge nichts anderes als die ganzzahlige Antwort nach '
          '"{prefix}:" hinzu.',
    "es": 'Resuelve este problema matemático. Da solo la respuesta en la última línea '
          'en el formato "{prefix}:". No añadas nada más que la respuesta entera '
          'después de "{prefix}:".',
    "ja": 'この数学の問題を解いてください。最後の行に "{prefix}:" の形式で答えのみを記述し、'
          'その後には整数の答え以外何も追加しないでください。',
    "ko": '이 수학 문제를 풀어 보세요. "{prefix}:" 형식의 마지막 줄에 최종 답만 적으세요. '
          '"{prefix}:" 뒤에 정답 외에는 아무것도 적지 마세요.',
    "ru": 'Решите эту математическую задачу. Дайте только окончательный ответ в '
          'последней строке в формате "{prefix}:". Не добавляйте ничего, кроме '
          'целочисленного ответа после "{prefix}:".',
}

_NUM_RE = re.compile(r"[-+]?\d[\d,]*\.?\d*")


def _to_float(s):
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def extract_answer(text, prefix):
    """-> (value, used_marker). Prefer the number right after the native
    "<prefix>:" marker (searched from the last line backward) -- used_marker=True
    means the model actually finished and followed the format; fall back to the
    last number anywhere in the text (used_marker=False: weaker signal, usually
    means truncated before reaching the answer line, or a format miss)."""
    pat = re.compile(re.escape(prefix) + r"\s*[:：]?\s*(.*)", re.IGNORECASE)
    for line in reversed(text.splitlines()):
        m = pat.search(line)
        if m:
            nums = _NUM_RE.findall(m.group(1))
            if nums:
                v = _to_float(nums[0])
                if v is not None:
                    return v, True
    nums = _NUM_RE.findall(text)
    return (_to_float(nums[-1]), False) if nums else (None, False)


def tune_task_alpha(model, tok, D, layers, alphas=TASK_ALPHAS, n=40,
                    max_new_tokens=384, batch_size=32):
    """Constant-alpha grid search for the task vector on its own source task
    (English GSM8K) -- no judge needed, exact-match accuracy the same way the
    main loop below scores MGSM. Picks the alpha that helps English accuracy
    most before we ask whether it transfers to another language. Format-only
    prompt (no "solve step by step" ask), matching how the task vector is
    actually evaluated as a baseline condition in main() below -- tuning it
    under a free CoT prompt it won't get at eval time would pick the wrong alpha."""
    rows = gsm8k_rows("eval", n)
    prefix = "The answer is"
    prompts = [f"{r['question']}\n\nGive only the final answer, ending with "
              f"'{prefix} <number>.'" for r in rows]
    gold = [float(r["answer"]) for r in rows]
    best_alpha, best_acc = 0.0, -1.0
    for alpha in alphas:
        fn = LAS(D.to(model.device), alpha, "abs", layers=layers)
        comps = generate(model, tok, prompts, layers, fn, max_new_tokens, batch_size)
        preds = [extract_answer(c, prefix)[0] for c in comps]
        acc = sum(v is not None and abs(v - g) < 1e-6 for v, g in zip(preds, gold)) / len(gold)
        print(f"  task alpha={alpha:.2f}: acc={acc:.3f}")
        if acc > best_acc:
            best_alpha, best_acc = alpha, acc
    return best_alpha


def load_mgsm(lang, n, seed):
    from datasets import load_dataset
    ds = load_dataset("CohereLabs/global-mgsm", lang, split="test")
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    return [ds[i] for i in idx[:n]]


def plot(rows, out):
    langs = sorted({r["lang"] for r in rows})
    conds = [c for c in ("none", "lang (CLAS)", "cot (CLAS)", "lang+cot (LAS)",
                        "lang+cot (CLAS)", "lang+cot (jointclas)",
                        "task (LAS)", "lang+task (LAS)")
             if any(r["condition"] == c for r in rows)]
    col = {"none": C[4], "lang (CLAS)": C[1], "cot (CLAS)": C[2],
          "lang+cot (LAS)": C[3], "lang+cot (CLAS)": C[0], "lang+cot (jointclas)": C[5],
          "task (LAS)": "#8C564B", "lang+task (LAS)": "#17BECF"}
    by = {(r["lang"], r["condition"]): r["accuracy"] for r in rows}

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
    ax.set_xlabel("MGSM accuracy")
    ax.legend(loc="upper left", fontsize=8, bbox_to_anchor=(1.01, 1.0))
    save(fig, out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--langs", default=DEFAULT_LANGS)
    p.add_argument("--cot_attr", default=COT_ATTR)
    p.add_argument("--task_attr", default=TASK_ATTR)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--run_dir", default="runs/llama-3.1-8b-instruct")
    p.add_argument("--n", type=int, default=100, help="MGSM questions per language (fixed seed)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_new_tokens", type=int, default=384)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--out_dir", default="", help="default: <run_dir>/mgsm")
    a = p.parse_args()
    out = a.out_dir or f"{a.run_dir}/mgsm"
    dir_dir, sens_dir = f"{a.run_dir}/directions", f"{a.run_dir}/sensing"

    set_seed(0)
    model, tok = load_model(a.model)
    layers = list(range(n_layers(model)))
    cot_attr = parse_attrs(a.cot_attr)[0]
    task_attr = parse_attrs(a.task_attr)[0]
    rows = []

    # task vector's alpha isn't judge-scored (sweep_las.py doesn't cover it), so
    # tune + cache it here on its own source task (English GSM8K) once, model-level
    task_dirs_path = f"{dir_dir}/directions_{task_attr.slug}.pt"
    task_sweep_path = f"{a.run_dir}/single/sweeps/las_sweep_{task_attr.slug}.json"
    alpha_task = None
    if os.path.exists(task_dirs_path):
        if not os.path.exists(task_sweep_path):
            D_task = load_pt(task_dirs_path)["directions"]
            best = tune_task_alpha(model, tok, D_task, layers)
            os.makedirs(os.path.dirname(task_sweep_path), exist_ok=True)
            json.dump({"best": {"alpha": best}}, open(task_sweep_path, "w"))
            print(f"task vector alpha: {best} (cached at {task_sweep_path})")
        alpha_task = json.load(open(task_sweep_path))["best"]["alpha"]
    else:
        print(f"no {task_dirs_path}; run: python directions.py --attrs {task_attr.key} "
              f"--out_dir {dir_dir}  (skipping task-vector conditions)")

    for L in [x.strip() for x in a.langs.split(",") if x.strip()]:
        lang_attr = parse_attrs(L)[0]
        try:
            items = load_mgsm(L, a.n, a.seed)
        except Exception as e:
            print(f"skip {L}: no MGSM coverage ({e})"); continue
        prompts = [f"{it['question']}\n\n{it['instruction']}" for it in items]
        gold = [float(it["answer"]) for it in items]
        prefix = items[0]["answer_prefix"]
        if L in FORMAT_ONLY_INSTRUCTION:
            base_instr = FORMAT_ONLY_INSTRUCTION[L].format(prefix=prefix)
            base_prompts = [f"{it['question']}\n\n{base_instr}" for it in items]
        else:
            print(f"  (no format-only instruction for {L}; baselines keep the full "
                  "CoT-requesting instruction too)")
            base_prompts = prompts

        try:
            alpha_lang = json.load(open(f"{a.run_dir}/single/sweeps/las_sweep_{lang_attr.slug}.json"))["best"]["alpha"]
            alpha_cot = json.load(open(f"{a.run_dir}/single/sweeps/las_sweep_{cot_attr.slug}.json"))["best"]["alpha"]
        except FileNotFoundError as e:
            print(f"skip {L}: {e}"); continue

        conditions = {"none": None}
        try:
            conditions["lang (CLAS)"] = build_compose([lang_attr], "clas", layers, model.device,
                                                       dir_dir=dir_dir, sens_dir=sens_dir)
            conditions["cot (CLAS)"] = build_compose([cot_attr], "clas", layers, model.device,
                                                     dir_dir=dir_dir, sens_dir=sens_dir)
            conditions["lang+cot (LAS)"] = build_compose([lang_attr, cot_attr], "las", layers, model.device,
                                                         alphas=[alpha_lang, alpha_cot], dir_dir=dir_dir)
            conditions["lang+cot (CLAS)"] = build_compose([lang_attr, cot_attr], "clas", layers, model.device,
                                                          dir_dir=dir_dir, sens_dir=sens_dir)
        except (FileNotFoundError, SystemExit) as e:
            print(f"skip {L}: {e}"); continue
        jc_path = f"{a.run_dir}/compose/{cot_attr.slug}/sensing/joint_{lang_attr.slug}.pt"
        try:
            conditions["lang+cot (jointclas)"] = build_joint_compose(
                [lang_attr, cot_attr], layers, model.device, dir_dir=dir_dir, joint_sensing=jc_path)
        except (FileNotFoundError, SystemExit) as e:
            print(f"  (no jointclas gates at {jc_path}: {e})")

        if alpha_task is not None:
            try:
                conditions["task (LAS)"] = build_compose([task_attr], "las", layers, model.device,
                                                         alphas=[alpha_task], dir_dir=dir_dir)
                conditions["lang+task (LAS)"] = build_compose(
                    [lang_attr, task_attr], "las", layers, model.device,
                    alphas=[alpha_lang, alpha_task], dir_dir=dir_dir)
            except (FileNotFoundError, SystemExit) as e:
                print(f"  (no task-vector composition: {e})")

        for name, comp in conditions.items():
            # only cot/lang+cot conditions get the dataset's own CoT-requesting
            # instruction; every baseline (none/lang/task/lang+task) uses the
            # format-only variant so it isn't silently prompted for reasoning too
            p = prompts if "cot" in name else base_prompts
            comps = generate(model, tok, p, layers, comp, a.max_new_tokens, a.batch_size)
            preds = [extract_answer(c, prefix) for c in comps]
            correct = [v is not None and abs(v - g) < 1e-6 for (v, _), g in zip(preds, gold)]
            no_answer = [v is None for v, _ in preds]
            unmarked = [v is not None and not marked for v, marked in preds]
            acc = sum(correct) / len(correct)
            no_ans, unm = sum(no_answer) / len(preds), sum(unmarked) / len(preds)
            print(f"  {L:3} {name:22}: acc={acc:.3f}  no_answer={no_ans:.3f}  unmarked={unm:.3f}")
            rows.append({"lang": L, "condition": name, "accuracy": round(acc, 4),
                        "no_answer": round(no_ans, 4), "unmarked": round(unm, 4), "n": len(items)})

    os.makedirs(out, exist_ok=True)
    csv_path = f"{out}/mgsm_scores.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["lang", "condition", "accuracy", "no_answer", "unmarked", "n"])
        w.writeheader(); w.writerows(rows)
    print(f"wrote {csv_path}")
    if rows:
        plot(rows, f"{out}/mgsm_scores.pdf")


if __name__ == "__main__":
    main()

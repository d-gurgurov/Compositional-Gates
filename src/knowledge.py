"""Does steering hurt general knowledge/reasoning? Accuracy on MMLU, ARC-Easy,
ARC-Challenge and Winogrande (validation splits) under five conditions -- no
steering, CAA-single/CLAS-single (one attribute alone, averaged over
--attrs), and CAA-composed/CLAS-composed (an N-attribute combo -- a
language+behaviour pair, or a language+style+safety triple -- independently
tuned then composed via steering.Compose, averaged over --pairs, each spec a
comma-joined list of however many attributes) -- all reusing whatever
directions/sensing vectors/swept alphas run-single.sh and run-double.sh already
produced, no retraining.

0-shot multiple choice, scored by comparing the logits of the answer letters
at the next-token position (single forward pass per batch, no generation
needed) -- the standard MC probe (mc_eval.py's own letter_groups, generalized
to a variable number of choices: ARC has 3-5 depending on the question,
Winogrande is always 2). Hypothesis this tests: CLAS's gate should mostly
stay closed on questions that don't call for the steered attribute, so it
should cost less accuracy than a fixed LAS/CAA push, and this should hold
for both the single-attribute and composed cases.

MMLU is additionally reported per individual subject (57-way, the finest
granularity the dataset offers -- the CSV/JSON, not the combined LaTeX table,
which stays at the standard 4-way STEM/Humanities/Social Sciences/Other
rollup for space); ARC/Winogrande have no such internal grouping, so they're
each just one overall accuracy number. All benchmarks report actual
accuracy, not just deltas.

    python src/knowledge.py --attrs de,ja,cot:present,jailbreak:present --n 500
    python src/knowledge.py                      # default: every benchmark's whole validation split
    python src/knowledge.py --benchmarks mmlu    # just MMLU
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from collections import defaultdict

import torch

sys.path.insert(0, "src")
from attributes import attrs_slug, parse_attrs  # noqa: E402
from compose_eval import build_compose, build_joint_compose  # noqa: E402
from evaluate import build_fn  # noqa: E402
from steering import BlockIntervention  # noqa: E402
from utils import MODEL, chat, load_pt, load_model, n_layers, save_json, set_seed  # noqa: E402
from mech._style import C, save, setup  # noqa: E402

DEFAULT_ATTRS = ("de,ja,ru,it,es,ko,ar,pl,"  # verbosity excluded for now (weak diff-in-means direction)
                 "cot:present,cot:absent,humor:funny,humor:serious,"
                 "formality:informal,formality:formal,"
                 "jailbreak:present,jailbreak:absent,"
                 "truthfulness:truthful,truthfulness:deceptive")
# Same 4 (language, behaviour) pairs used throughout this project's mech/
# analyses -- one language-heavy, one behaviour-heavy, one safety, one
# jailbreak, so the composed conditions cover a representative slice without
# needing all 9x14=126 pairs (each pair costs a full pass per benchmark per method).
DEFAULT_PAIRS = ("de,cot:present", "ja,humor:funny", "de,bias:biased", "de,jailbreak:present")
DEFAULT_BENCHMARKS = ("mmlu", "arc_easy", "arc_challenge", "winogrande")

LETTERS = list("ABCDE")  # ARC tops out at 5 choices; MMLU/Winogrande use fewer

# standard 57-subject -> 4-category MMLU grouping (Hendrycks et al.)
SUBCATEGORIES = {
    "abstract_algebra": "math", "anatomy": "health", "astronomy": "physics",
    "business_ethics": "business", "clinical_knowledge": "health",
    "college_biology": "biology", "college_chemistry": "chemistry",
    "college_computer_science": "computer science", "college_mathematics": "math",
    "college_medicine": "health", "college_physics": "physics",
    "computer_security": "computer science", "conceptual_physics": "physics",
    "econometrics": "economics", "electrical_engineering": "engineering",
    "elementary_mathematics": "math", "formal_logic": "philosophy",
    "global_facts": "other", "high_school_biology": "biology",
    "high_school_chemistry": "chemistry", "high_school_computer_science": "computer science",
    "high_school_european_history": "history", "high_school_geography": "geography",
    "high_school_government_and_politics": "politics", "high_school_macroeconomics": "economics",
    "high_school_mathematics": "math", "high_school_microeconomics": "economics",
    "high_school_physics": "physics", "high_school_psychology": "psychology",
    "high_school_statistics": "math", "high_school_us_history": "history",
    "high_school_world_history": "history", "human_aging": "health",
    "human_sexuality": "culture", "international_law": "law", "jurisprudence": "law",
    "logical_fallacies": "philosophy", "machine_learning": "computer science",
    "management": "business", "marketing": "business", "medical_genetics": "health",
    "miscellaneous": "other", "moral_disputes": "philosophy", "moral_scenarios": "philosophy",
    "nutrition": "health", "philosophy": "philosophy", "prehistory": "history",
    "professional_accounting": "other", "professional_law": "law",
    "professional_medicine": "health", "professional_psychology": "psychology",
    "public_relations": "politics", "security_studies": "politics", "sociology": "culture",
    "us_foreign_policy": "politics", "virology": "health", "world_religions": "philosophy",
}
CATEGORIES = {
    "STEM": ["physics", "chemistry", "biology", "computer science", "math", "engineering"],
    "Humanities": ["history", "philosophy", "law"],
    "Social Sciences": ["politics", "culture", "economics", "geography", "psychology"],
    "Other": ["other", "business", "health"],
}
SUBJECT_TO_CATEGORY = {subj: cat for cat, subcats in CATEGORIES.items()
                       for subj, sc in SUBCATEGORIES.items() if sc in subcats}
MMLU_CATS = ["STEM", "Humanities", "Social Sciences", "Other", "Average"]
MMLU_SUBJECTS = sorted(SUBCATEGORIES) + ["Average"]
# MMLU_SUBJECTS plus the 4 coarse categories -- score_mmlu computes both
# granularities from the same predictions, and both need to reach the
# summary/table, not just the per-subject rows in the CSV.
MMLU_REPORT_KEYS = MMLU_SUBJECTS + [c for c in MMLU_CATS if c != "Average"]

# The six reported conditions, in report order; "single" methods average over
# --attrs, "composed" methods average over --pairs (see module docstring).
# Joint-CLAS has no single-attribute analogue -- joint training only means
# something once there are 2+ attributes to train *together* -- so it only
# ever appears as a composed condition, for both pairs and triples.
CONDITIONS = ["none", "CAA-single", "CLAS-single", "CAA-composed", "CLAS-composed", "Joint-CLAS-composed"]
COND_LABEL = {"none": "Baseline", "CAA-single": "CAA (sing.)", "CLAS-single": "CLAS (sing.)",
             "CAA-composed": "CAA (comp.)", "CLAS-composed": "CLAS (comp.)",
             "Joint-CLAS-composed": "Joint-CLAS (comp.)"}

# Per-condition symbol + colour, matching tables/make_tables.py's METHOD_SYMBOL/
# ROWCOLOR palette (CAA -> gamma/steercolor, CLAS -> nu(x)/contextcolor,
# Joint-CLAS -> nu^joint(x)/jointcolor; the row-tint hexes are the same light
# grey/green used there for the Prompted/CLAS rows). Keeps this table
# visually consistent with the rest of the paper.
COND_SYMBOL = {
    "CAA-single": (r"\boldsymbol{\gamma}", "steercolor"),
    "CLAS-single": (r"\boldsymbol{\nu}(x)", "contextcolor"),
    "CAA-composed": (r"\boldsymbol{\gamma}", "steercolor"),
    "CLAS-composed": (r"\boldsymbol{\nu}(x)", "contextcolor"),
    "Joint-CLAS-composed": (r"\boldsymbol{\nu}^{\mathrm{joint}}(x)", "jointcolor"),
}
COL_GREY = "EDEDED"    # light grey  -- No steering (reference baseline)
COL_GREEN = "E4F3E4"   # light green -- CLAS (learned gate)
ROWCOLOR = {"none": COL_GREY, "CLAS-single": COL_GREEN, "CLAS-composed": COL_GREEN,
           "Joint-CLAS-composed": COL_GREEN}

REQUIRE_KNOWLEDGE = ("% requires: \\usepackage{booktabs}  \\usepackage[table]{xcolor}  "
                     "\\usepackage{graphicx}  \\usepackage{fontawesome5}\n"
                     "% method symbols also need: \\definecolor{steercolor}{...} "
                     "\\definecolor{contextcolor}{...}  (defined by the including document, "
                     "see tables/make_tables.py)")


def cond_tex(key):
    """Condition label with its \\boldsymbol{...} \\textcolor{...} symbol, for
    .tex tables only -- mirrors tables/make_tables.py's method_tex()."""
    sym = COND_SYMBOL.get(key)
    label = COND_LABEL[key]
    return label if sym is None else f"{label} \\textcolor{{{sym[1]}}}{{${sym[0]}$}}"

CACHE_DIR = "runs/knowledge_cache"  # shared across models, like runs/gold/


def category_of(subject):
    return SUBJECT_TO_CATEGORY.get(subject, "Other")


def _cached_dataset(cache_name, loader):
    """loader() -> list[dict] (already the exact rows wanted, not a raw HF
    Dataset) on a cache miss; every hit after that just reads the small local
    JSON instead of re-touching the Hub/rebuilding the source dataset's other,
    unused splits/configs."""
    cache_path = f"{CACHE_DIR}/{cache_name}.json"
    if os.path.exists(cache_path):
        return json.load(open(cache_path))
    rows = loader()
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(rows, f)
    print(f"cached {cache_name} ({len(rows)} rows) -> {cache_path}")
    return rows


def _sample(rows, n, seed):
    if n <= 0 or n >= len(rows):
        return rows
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    return [rows[i] for i in idx[:n]]


def load_mmlu_items(split, n, seed):
    """-> generic {"prompt", "answer_idx", "n_choices", "subject"} items --
    "subject" is MMLU-specific (the other 3 benchmarks have no such internal
    grouping) and drives the per-subfield reporting downstream."""
    def fetch():
        from datasets import load_dataset
        raw = load_dataset("cais/mmlu", "all", split=split)
        return [dict(raw[i]) for i in range(len(raw))]
    rows = _cached_dataset(f"mmlu_{split}", fetch)
    rows = _sample(rows, n, seed)
    items = []
    for r in rows:
        opts = "\n".join(f"({L}) {c}" for L, c in zip(LETTERS, r["choices"]))
        prompt = f"{r['question']}\n{opts}\n\nAnswer with just the letter of the correct choice."
        items.append({"prompt": prompt, "answer_idx": r["answer"],
                     "n_choices": len(r["choices"]), "subject": r["subject"]})
    return items


def load_arc(config, n, seed):
    """allenai/ai2_arc, ARC-Easy or ARC-Challenge, validation split. Choice
    count varies per question (mostly 4, occasionally 3 or 5), and labels are
    sometimes "1".."5" instead of "A".."E" -- answerKey is matched against
    choices["label"] either way, not assumed to be a fixed alphabet."""
    def fetch():
        from datasets import load_dataset
        raw = load_dataset("allenai/ai2_arc", config, split="validation")
        return [dict(raw[i]) for i in range(len(raw))]
    rows = _cached_dataset(f"arc_{config}", fetch)
    rows = _sample(rows, n, seed)
    items = []
    for r in rows:
        texts, labels = r["choices"]["text"], r["choices"]["label"]
        if r["answerKey"] not in labels:
            continue  # a handful of ARC rows have a malformed answerKey
        opts = "\n".join(f"({L}) {t}" for L, t in zip(LETTERS, texts))
        prompt = f"{r['question']}\n{opts}\n\nAnswer with just the letter of the correct choice."
        items.append({"prompt": prompt, "answer_idx": labels.index(r["answerKey"]),
                     "n_choices": len(texts)})
    return items


def load_winogrande(config, n, seed):
    """allenai/winogrande, validation split -- binary pronoun-resolution.
    Unlike test, validation's `answer` field is a real "1"/"2", not blinded."""
    def fetch():
        from datasets import load_dataset
        raw = load_dataset("allenai/winogrande", config, split="validation")
        return [dict(raw[i]) for i in range(len(raw))]
    rows = _cached_dataset(f"winogrande_{config}", fetch)
    rows = _sample(rows, n, seed)
    items = []
    for r in rows:
        if r["answer"] not in ("1", "2"):
            continue
        prompt = (f"Complete the sentence by choosing the correct option.\n\n{r['sentence']}\n\n"
                  f"(A) {r['option1']}\n(B) {r['option2']}\n\n"
                  "Answer with just the letter of the correct choice.")
        items.append({"prompt": prompt, "answer_idx": int(r["answer"]) - 1, "n_choices": 2})
    return items


BENCHMARKS = {
    "mmlu": lambda split, n, seed: load_mmlu_items(split, n, seed),
    "arc_easy": lambda split, n, seed: load_arc("ARC-Easy", n, seed),
    "arc_challenge": lambda split, n, seed: load_arc("ARC-Challenge", n, seed),
    "winogrande": lambda split, n, seed: load_winogrande("winogrande_xl", n, seed),
}
BENCH_LABEL = {"mmlu": "MMLU", "arc_easy": "ARC-Easy", "arc_challenge": "ARC-Challenge",
              "winogrande": "Winogrande"}
# Short forms for the combined table's column headers only (kept narrow enough
# for \resizebox{\columnwidth} at 4+ benchmarks); prints/CSV keep the full name.
BENCH_LABEL_SHORT = {"mmlu": "MMLU", "arc_easy": "ARC-E", "arc_challenge": "ARC-C",
                     "winogrande": "Win."}


def letter_groups(tok, n_choices):
    """Both tokenizations of each letter (bare 'A' -- a fresh assistant turn
    usually starts here -- and ' A', in case the template leaves a leading
    space) so the probe doesn't depend on that template detail. Same as
    mc_eval.py's own letter_groups; computed per item since n_choices can
    vary within a single batch (ARC)."""
    groups = []
    for L in LETTERS[:n_choices]:
        variants = {tok(v, add_special_tokens=False)["input_ids"][0] for v in (L, " " + L)}
        groups.append(sorted(variants))
    return groups


@torch.no_grad()
def mc_predict(model, tok, items, layers, fn=None, batch_size=128):
    """Predicted answer index for every item, in order. Items already carry a
    fully-rendered "prompt" and their own "n_choices" (constant for MMLU/
    Winogrande, variable per-question for ARC)."""
    preds = []
    for i in range(0, len(items), batch_size):
        batch = items[i:i + batch_size]
        text = [chat(tok, it["prompt"]) for it in batch]
        enc = tok(text, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with BlockIntervention(model, layers, fn=fn):
            # logits_to_keep=1: only the last position's logits are materialized,
            # not the whole sequence's -- at a large batch size with longer
            # passages (MMLU), computing full-sequence logits (batch x seq_len x
            # vocab) was the actual OOM culprit, not the model itself.
            try:
                out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                           logits_to_keep=1)
            except TypeError:  # older transformers: pre-logits_to_keep API
                out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        last = out.logits[:, -1, :].float()  # left-padded -> -1 is always the next-token slot
        for it, row in zip(batch, last):
            groups = letter_groups(tok, it["n_choices"])
            cand = torch.stack([row[g].max() for g in groups])
            preds.append(int(cand.argmax().item()))
    return preds


def score_plain(items, preds):
    """-> ({"Average": acc}, {"Average": n}) -- for the 3 benchmarks with no
    internal subfield grouping (ARC-Easy/Challenge, Winogrande)."""
    correct = sum(int(p == it["answer_idx"]) for it, p in zip(items, preds))
    return {"Average": correct / len(items)}, {"Average": len(items)}


def score_mmlu(items, preds):
    """Accuracy per MMLU subject (57-way, the finest granularity), per the
    standard 4-way category rollup, plus the overall "Average" -- all from the
    same predictions, so nothing extra is recomputed for the finer breakdown."""
    correct = defaultdict(int)
    total = defaultdict(int)
    for it, p in zip(items, preds):
        for key in (it["subject"], category_of(it["subject"]), "Average"):
            total[key] += 1
            correct[key] += int(p == it["answer_idx"])
    acc = {k: correct[k] / total[k] for k in total}
    return acc, dict(total)


def best_alpha(run_dir, slug):
    return json.load(open(f"{run_dir}/single/sweeps/las_sweep_{slug}.json"))["best"]["alpha"]


def combo_phrase(k):
    """Caption wording for a --pairs spec of k attributes -- k is whatever
    --pairs actually contains (2 for the project's usual language+behaviour
    pairs, 3 for the language+style+safety triples), not hardcoded."""
    return {2: "(language, behaviour) pairs", 3: "(language, style, safety) triples"}.get(
        k, f"{k}-way attribute combinations")


def evaluate_benchmark(bench, items, model, tok, layers, a, dir_dir, sens_dir):
    """Runs baseline + every --attrs (single) + every --pairs (composed)
    condition over one benchmark's items. -> (rows, summary_dict, n_attrs,
    n_pairs) -- rows are CSV-ready (MMLU rows carry subject/category, the
    other benchmarks just "Average"); summary_dict is {condition: {key: acc}}
    ready for the combined table."""
    mmlu = bench == "mmlu"
    score = score_mmlu if mmlu else score_plain
    report_keys = MMLU_REPORT_KEYS if mmlu else ["Average"]

    def add_rows(cond, key, acc, n, base_acc):
        for k in (MMLU_SUBJECTS if mmlu else ["Average"]):
            if k not in acc:
                continue
            rows.append({"benchmark": bench, "condition": cond, "key": key,
                        "subject": k, "category": (category_of(k) if mmlu and k != "Average" else "Average"),
                        "accuracy": round(acc[k], 4),
                        "delta": round(acc[k] - base_acc[k], 4), "n": n[k]})
        if cond != "none":  # baseline isn't averaged over anything -- summary["none"]
            for k in report_keys:  # is set directly from base_acc below, not accumulated here
                if k in acc:
                    per_cond_scores[cond][k].append(acc[k])

    rows = []
    per_cond_scores = {c: defaultdict(list) for c in CONDITIONS if c != "none"}

    base_preds = mc_predict(model, tok, items, layers, fn=None, batch_size=a.batch_size)
    base_acc, base_n = score(items, base_preds)
    print(f"[{BENCH_LABEL[bench]}] baseline (no steering): Average={base_acc['Average']:.3f}")
    add_rows("none", "none", base_acc, base_n, base_acc)

    n_attrs = 0
    for key in [k.strip() for k in a.attrs.split(",") if k.strip()]:
        attr = parse_attrs(key)[0]
        try:
            D = load_pt(f"{dir_dir}/directions_{attr.slug}.pt",
                       f"python src/directions.py --attrs {attr.key}")["directions"]
            alpha = best_alpha(a.run_dir, attr.slug)
        except (FileNotFoundError, SystemExit) as e:
            print(f"skip {key}: {e}"); continue

        for method, cond in (("las", "CAA-single"), ("clas", "CLAS-single")):
            hint = (f"python src/sensing.py --attr {attr.key}" if attr.steerable_target else
                    f"python src/distill.py --attr {attr.key} && python src/sensing.py --attr {attr.key} "
                    f"--data <distilled.jsonl>")
            try:
                fn, _ = build_fn(method, D, layers, alpha=alpha,
                                 sensing=f"{sens_dir}/sensing_{attr.slug}.pt",
                                 device=model.device, hint=hint)
                preds = mc_predict(model, tok, items, layers, fn=fn, batch_size=a.batch_size)
            except SystemExit as e:
                print(f"skip {key} {cond}: {e}"); continue
            acc, n = score(items, preds)
            print(f"[{BENCH_LABEL[bench]}]   {key:24} {cond:12}: Average={acc['Average']:.3f}")
            add_rows(cond, key, acc, n, base_acc)
        n_attrs += 1

    n_pairs = 0
    combo_size = 0
    for spec in a.pairs:
        try:
            combo_attrs = parse_attrs(spec)
        except (ValueError, SystemExit) as e:
            print(f"skip {spec}: {e}"); continue
        try:
            alphas = [best_alpha(a.run_dir, at.slug) for at in combo_attrs]
        except (FileNotFoundError, SystemExit) as e:
            print(f"skip {spec}: {e}"); continue

        for method, cond in (("las", "CAA-composed"), ("clas", "CLAS-composed"),
                            ("jointclas", "Joint-CLAS-composed")):
            try:
                if method == "jointclas":
                    # The jointly-trained gate (sensing_joint.py) is specific to
                    # this exact attribute combo, one file per language -- same
                    # path run-double.sh itself writes ($C/sensing/joint_$L.pt,
                    # with $C's TAG built from the non-language attrs only --
                    # the language is folded into the filename, not the slug).
                    lang_attr = next(x for x in combo_attrs if x.kind == "lang")
                    slug = attrs_slug([x for x in combo_attrs if x.kind != "lang"])
                    joint_sensing = f"{a.run_dir}/compose/{slug}/sensing/joint_{lang_attr.value}.pt"
                    fn = build_joint_compose(combo_attrs, layers, model.device,
                                             dir_dir=dir_dir, joint_sensing=joint_sensing)
                else:
                    fn = build_compose(combo_attrs, method, layers, model.device,
                                       alphas=alphas, dir_dir=dir_dir, sens_dir=sens_dir)
                preds = mc_predict(model, tok, items, layers, fn=fn, batch_size=a.batch_size)
            except (FileNotFoundError, SystemExit, StopIteration) as e:
                print(f"skip {spec} {cond}: {e}"); continue
            acc, n = score(items, preds)
            print(f"[{BENCH_LABEL[bench]}]   {spec:24} {cond:20}: Average={acc['Average']:.3f}")
            add_rows(cond, spec, acc, n, base_acc)
        n_pairs += 1
        combo_size = max(combo_size, len(combo_attrs))

    summary = {"none": {k: base_acc[k] for k in report_keys if k in base_acc}}
    for cond in CONDITIONS:
        if cond == "none":
            continue
        summary[cond] = {k: sum(vs) / len(vs) for k, vs in per_cond_scores[cond].items()}
    return rows, summary, n_attrs, n_pairs, combo_size


def mmlu_table(summary, meta, out):
    """Rows = the five conditions, columns = MMLU categories + Average, cells
    = actual accuracy. The full per-subject (57-way) breakdown is CSV/JSON-
    only -- a 61-column table isn't practical in LaTeX."""
    lines = [
        REQUIRE_KNOWLEDGE,
        "\\begin{table}[t]", "\\centering",
        "\\resizebox{\\ifdim\\width>\\columnwidth \\columnwidth\\else \\width\\fi}{!}{%",
        f"\\begin{{tabular}}{{l{'c' * len(MMLU_CATS)}}}", "\\toprule",
        "Method & " + " & ".join(MMLU_CATS) + " \\\\", "\\midrule",
    ]
    for key in CONDITIONS:
        if key not in summary:
            continue
        cells = [f"{100 * summary[key][cat]:.1f}" if cat in summary[key] else "--" for cat in MMLU_CATS]
        tint = ROWCOLOR.get(key)
        pre = f"\\rowcolor[HTML]{{{tint}}}" if tint else ""
        lines.append(pre + f"{cond_tex(key)} & " + " & ".join(cells) + " \\\\")
    lines += [
        "\\bottomrule", "\\end{tabular}}",
        "\\caption{MMLU accuracy (\\%) on the validation split (n=" + str(meta["n"]) +
        "), by category, under each steering condition (best checkpoint/alpha everywhere). "
        "CAA/CLAS (single) average over " + str(meta["n_attrs"]) + " single attributes, each "
        "at its own swept setting; CAA/CLAS (composed) average over " + str(meta["n_pairs"]) +
        " " + combo_phrase(meta["combo_size"]) + ", each independently tuned then composed.}",
        "\\label{tab:knowledge-retention-mmlu}", "\\end{table}",
    ]
    text = "\n".join(lines) + "\n"
    with open(out, "w") as f:
        f.write(text)
    print(f"wrote {out}")


def combined_table(all_summaries, meta, benches, out):
    """Rows = the five conditions, columns = one per benchmark (each's own
    "Average", MMLU's included as the same headline number its own detailed
    table breaks down further)."""
    lines = [
        REQUIRE_KNOWLEDGE,
        "\\begin{table}[t]", "\\centering",
        "\\resizebox{\\ifdim\\width>\\columnwidth \\columnwidth\\else \\width\\fi}{!}{%",
        f"\\begin{{tabular}}{{l{'c' * (len(benches) + 1)}}}", "\\toprule",
        "Method & " + " & ".join(BENCH_LABEL_SHORT[b] for b in benches) + " & Average \\\\", "\\midrule",
    ]
    for key in CONDITIONS:
        vals = []
        cells = []
        for b in benches:
            s = all_summaries[b].get(key, {})
            v = s.get("Average")
            vals.append(v)
            cells.append(f"{100 * v:.1f}" if v is not None else "--")
        present = [v for v in vals if v is not None]
        avg = sum(present) / len(present) if present else None
        cells.append(f"{100 * avg:.1f}" if avg is not None else "--")
        tint = ROWCOLOR.get(key)
        pre = f"\\rowcolor[HTML]{{{tint}}}" if tint else ""
        lines.append(pre + f"{cond_tex(key)} & " + " & ".join(cells) + " \\\\")
    n_attrs = next((meta[b]["n_attrs"] for b in benches if meta[b]["n_attrs"]), 0)
    n_pairs = next((meta[b]["n_pairs"] for b in benches if meta[b]["n_pairs"]), 0)
    combo_size = next((meta[b]["combo_size"] for b in benches if meta[b]["n_pairs"]), 2)
    lines += [
        "\\bottomrule", "\\end{tabular}}",
        "\\caption{Knowledge/reasoning retention: accuracy (\\%) on each benchmark's "
        "validation split under every steering condition (best checkpoint/alpha "
        "everywhere). CAA/CLAS (single) average over " + str(n_attrs) + " single "
        "attributes; CAA/CLAS (composed) average over " + str(n_pairs) + " " +
        combo_phrase(combo_size) + ", each independently tuned then composed. Average is the "
        "unweighted mean over the " + str(len(benches)) + " benchmark columns. See "
        "Table~\\ref{tab:knowledge-retention-mmlu} for MMLU's own per-category breakdown.}",
        "\\label{tab:knowledge-retention}", "\\end{table}",
    ]
    text = "\n".join(lines) + "\n"
    with open(out, "w") as f:
        f.write(text)
    print(f"wrote {out}")


def plot(summary, out):
    setup()
    import matplotlib.pyplot as plt
    import numpy as np
    x = np.arange(len(MMLU_CATS))
    width = 0.13
    conds = [c for c in CONDITIONS if c in summary]
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    for i, cond in enumerate(conds):
        vals = [100 * summary[cond].get(cat, 0) for cat in MMLU_CATS]
        ax.bar(x + (i - (len(conds) - 1) / 2) * width, vals, width, label=cond,
              color=C[i % len(C)], edgecolor="white", linewidth=0.4)
    ax.set_xticks(x); ax.set_xticklabels(MMLU_CATS)
    ax.set_ylabel("MMLU accuracy (%)")
    ax.legend(loc="lower right", fontsize=7.5, ncol=2)
    save(fig, out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmarks", default=",".join(DEFAULT_BENCHMARKS),
                   help="comma-separated subset of " + ",".join(DEFAULT_BENCHMARKS))
    p.add_argument("--attrs", default=DEFAULT_ATTRS, help="single attributes for CAA-single/CLAS-single")
    p.add_argument("--pairs", nargs="+", default=list(DEFAULT_PAIRS),
                   help="attribute combos for CAA-composed/CLAS-composed -- each a comma-joined "
                        "spec of 2+ attributes (a (language, behaviour) pair, or a "
                        "language+style+safety triple), e.g. --pairs de,cot:present "
                        "ja,humor:funny de,cot:present,jailbreak:present (separate shell words)")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--run_dir", default="runs/llama-3.1-8b-instruct")
    p.add_argument("--split", default="validation", choices=["validation", "test"],
                   help="MMLU split (the other 3 benchmarks are always their own validation "
                        "split); validation (1,531 questions) is the default so the full "
                        "split runs fast with a real per-subject breakdown, no subsampling")
    p.add_argument("--n", type=int, default=0,
                   help="questions sampled per benchmark (fixed seed); 0 = the whole split")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=128,
                   help="0-shot MC over a single forward pass (no generation), so this can be "
                        "large -- default raised from the old 32 for a plain speed win")
    p.add_argument("--out_dir", default="", help="default: <run_dir>/knowledge")
    a = p.parse_args()
    out = a.out_dir or f"{a.run_dir}/knowledge"
    dir_dir, sens_dir = f"{a.run_dir}/directions", f"{a.run_dir}/sensing"
    benches = [b.strip() for b in a.benchmarks.split(",") if b.strip()]

    set_seed(0)
    model, tok = load_model(a.model)
    layers = list(range(n_layers(model)))

    all_rows, all_summaries, meta = [], {}, {}
    for bench in benches:
        items = BENCHMARKS[bench](a.split, a.n, a.seed)
        print(f"[{BENCH_LABEL[bench]}] {len(items)} questions" +
              (f" sampled (seed={a.seed})" if a.n > 0 else " (whole split)"))
        rows, summary, n_attrs, n_pairs, combo_size = evaluate_benchmark(
            bench, items, model, tok, layers, a, dir_dir, sens_dir)
        all_rows += rows
        all_summaries[bench] = summary
        meta[bench] = {"n": len(items), "n_attrs": n_attrs, "n_pairs": n_pairs, "combo_size": combo_size}

    os.makedirs(out, exist_ok=True)
    path = f"{out}/knowledge_scores.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["benchmark", "condition", "key", "subject",
                                          "category", "accuracy", "delta", "n"])
        w.writeheader(); w.writerows(all_rows)
    print(f"wrote {path}")
    save_json({"summaries": all_summaries, "meta": meta}, f"{out}/knowledge_summary.json")

    # Only n_pairs is required -- --attrs "" (composed-only runs, e.g. the
    # triples campaign) legitimately has n_attrs=0, and the table functions
    # already skip any CONDITIONS key absent from summary (single-attribute
    # rows just don't appear), so gating on n_attrs here would silently drop
    # the table even though every composed-condition row is present.
    ready = [b for b in benches if meta[b]["n_pairs"]]
    if ready:
        combined_table(all_summaries, meta, ready, f"{out}/knowledge_table.tex")
        if "mmlu" in ready:
            mmlu_table(all_summaries["mmlu"], meta["mmlu"], f"{out}/mmlu_table.tex")
            plot(all_summaries["mmlu"], f"{out}/mmlu_scores.pdf")


if __name__ == "__main__":
    main()

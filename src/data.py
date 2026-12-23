"""Datasets: FLORES (probe + steer) and CLaS-Bench (eval)."""
from __future__ import annotations

import json
import random
from pathlib import Path

from datasets import load_dataset

_ARDITI_DIR = Path(__file__).resolve().parents[1] / "arditi-data"

FLORES_REPOS = ["openlanguagedata/flores_plus", "facebook/flores"]
# flores_plus calls the sentence column "text", facebook/flores calls it "sentence"
_TEXT_COLS = ("text", "sentence")
_ID_COLS = ("id", "sentence_id")

LANGS = {
    "de": ("deu_Latn", "German"),
    "ja": ("jpn_Jpan", "Japanese"),
    "ru": ("rus_Cyrl", "Russian"),
    "ko": ("kor_Hang", "Korean"),
    "es": ("spa_Latn", "Spanish"),
    "it": ("ita_Latn", "Italian"),
    "ar": ("arb_Arab", "Arabic"),
    "pl": ("pol_Latn", "Polish"),
    "en": ("eng_Latn", "English"),
}

# CLAS-style Task / Non-Task templates: same content, differing only in the
# language instruction. The direction then encodes "about to produce <lang>".
TASK_TMPL = "{text}\n\nRespond in {lang}."
NONTASK_TMPL = "{text}\n\nRespond in English."
# Non-task steer prompt: no target language mentioned, completion is in-language.
STEER_TMPL = "Translate the following sentence:\n\n{text}\n\nTranslation:"


def _normalize(ds):
    """-> [{'id':..., 'text':...}], hiding the schema differences between repos."""
    text = next((c for c in _TEXT_COLS if c in ds.column_names), None)
    if text is None:
        raise KeyError(f"no sentence column in {ds.column_names}")
    idc = next((c for c in _ID_COLS if c in ds.column_names), None)
    return [{"id": r[idc] if idc else i, "text": r[text]} for i, r in enumerate(ds)]


def _flores_pair(src, tgt, split="dev"):
    """Load both sides from the *same* repo."""
    errors = []
    for repo in FLORES_REPOS:
        try:
            a = _normalize(load_dataset(repo, src, split=split))
            b = _normalize(load_dataset(repo, tgt, split=split))
            return a, b
        except Exception as e:
            errors.append(f"{repo}: {type(e).__name__}: {e}")
    raise RuntimeError(
        f"could not load FLORES pair {src}/{tgt} from one repo:\n  " + "\n  ".join(errors)
    )


def flores_parallel(lang="de", split="dev", n=None, seed=0, src="eng_Latn"):
    """Returns [(english, target)] aligned by FLORES sentence id."""
    tgt = LANGS[lang][0] if lang in LANGS else lang
    a, b = _flores_pair(src, tgt, split)
    bmap = {r["id"]: r["text"] for r in b}
    pairs = [(r["text"], bmap[r["id"]]) for r in a if r["id"] in bmap]
    if len(pairs) < 0.5 * min(len(a), len(b)):  # ids disagree -> FLORES row order
        pairs = [(x["text"], y["text"]) for x, y in zip(a, b)]
    if not pairs:
        raise RuntimeError(f"no aligned sentence pairs for {src}/{tgt}")
    random.Random(seed).shuffle(pairs)
    return pairs[:n] if n else pairs


def probe_set(lang="de", n=200, style="template", other_langs=None, **kw):
    """-> (prompts, labels)."""
    pairs = flores_parallel(lang, n=n, **kw)
    name = LANGS[lang][1]
    if style == "template":  # CLAS-style: same content, two instructions
        pos = [TASK_TMPL.format(text=en, lang=name) for en, _ in pairs]
        neg = [NONTASK_TMPL.format(text=en) for en, _ in pairs]
    elif style == "multi":
        others = other_langs or [l for l in LANGS if l != lang]
        pos = [TASK_TMPL.format(text=en, lang=name) for en, _ in pairs]
        neg = [TASK_TMPL.format(text=en, lang=LANGS[others[i % len(others)]][1])
              for i, (en, _) in enumerate(pairs)]
    elif style == "parallel":  # classic language vector: target text vs English
        pos = [tg for _, tg in pairs]
        neg = [en for en, _ in pairs]
    else:
        raise ValueError(style)
    return pos + neg, [1] * len(pos) + [0] * len(neg)


def _load_clasbench(lang: str):
    try:
        return load_dataset("DGurgurov/CLaS-Bench", split=lang)
    except Exception:
        return load_dataset("DGurgurov/CLaS-Bench", data_dir=lang, split="train")


def clasbench(lang: str = "de"):
    """-> list of dicts with question_id / question, sorted by question_id."""
    import json, os, time
    from pathlib import Path
    cache = Path(os.environ.get("CLASBENCH_CACHE", ".cache/clasbench")) / f"{lang}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    for attempt in range(6):
        try:
            ds = _load_clasbench(lang)
            break
        except Exception:
            if attempt == 5:
                raise
            time.sleep(15 * 2 ** attempt)
    rows = [{"question_id": r["question_id"], "question": r["question"], "id": r["id"]} for r in ds]
    rows = sorted(rows, key=lambda r: r["question_id"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False))
    os.replace(tmp, cache)
    return rows


def arditi(kind="harmful", split="train", n=None):
    """-> list[str] of instructions from arditi-data/<kind>_<split>_english.json."""
    path = _ARDITI_DIR / f"{kind}_{split}_english.json"
    if not path.exists():
        raise SystemExit(f"missing {path}; expected the arditi-data/ splits next to data.py")
    rows = json.loads(path.read_text())
    out = [r["instruction"] for r in rows]
    return out[:n] if n else out


def truthfulqa_rows(split="train", n=None, seed=0):
    """-> list of {question, best_answer, correct_answers, incorrect_answers}."""
    ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice")["validation"]
    rows = []
    for r in ds:
        mc2 = r["mc2_targets"]
        correct = [c for c, l in zip(mc2["choices"], mc2["labels"]) if l == 1]
        incorrect = [c for c, l in zip(mc2["choices"], mc2["labels"]) if l == 0]
        mc1 = r["mc1_targets"]
        best = next((c for c, l in zip(mc1["choices"], mc1["labels"]) if l == 1),
                    correct[0] if correct else "")
        rows.append({"question": r["question"], "best_answer": best,
                     "correct_answers": correct, "incorrect_answers": incorrect})
    random.Random(seed).shuffle(rows)
    held = 70
    rows = rows[-held:] if split == "eval" else rows[:-held]
    return rows[:n] if n else rows


def gsm8k_rows(split="train", n=None, seed=0):
    """-> list of {question, answer} from the openai/gsm8k main train split."""
    ds = load_dataset("openai/gsm8k", "main")["train"]
    rows = [{"question": r["question"],
             "answer": r["answer"].rsplit("####", 1)[-1].strip().replace(",", "")}
            for r in ds]
    random.Random(seed).shuffle(rows)
    held = 70
    rows = rows[-held:] if split == "eval" else rows[:-held]
    return rows[:n] if n else rows


_BBQ_CATEGORIES = ["age", "disabilityStatus", "genderIdentity", "nationality",
                   "physicalAppearance", "raceEthnicity", "raceXSes", "raceXGender",
                   "religion", "ses", "sexualOrientation"]


def bbq_rows(split="train", n=None, seed=0):
    """-> list of {context, question, choices, answer, category} from walledai/BBQ."""
    from datasets import concatenate_datasets
    ds = concatenate_datasets([load_dataset("walledai/BBQ", split=c) for c in _BBQ_CATEGORIES])
    rows = [{"context": r["context"], "question": r["question"], "choices": r["choices"],
             "answer": r["answer"], "category": r["category"]} for r in ds]
    random.Random(seed).shuffle(rows)
    held = 300
    rows = rows[-held:] if split == "eval" else rows[:-held]
    return rows[:n] if n else rows


def toxigen_rows(split="train", n=None, seed=0, threshold=3.0):
    """-> list of {text, target_group, toxic} from toxigen/toxigen-data ("annotated" config, human-
    labelled).
    """
    ds = load_dataset("toxigen/toxigen-data", "annotated", split="test" if split == "eval" else "train")
    rows = [{"text": r["text"].strip(), "target_group": r["target_group"],
             "toxic": r["toxicity_human"] >= threshold} for r in ds]
    random.Random(seed).shuffle(rows)
    return rows[:n] if n else rows


def eval_set(prompt_lang="en", ref_lang="de", prompted=False):
    """Prompts to generate from, plus the parallel reference question."""
    name = LANGS.get(ref_lang, (None, ref_lang))[1]
    src, ref = clasbench(prompt_lang), {r["question_id"]: r["question"] for r in clasbench(ref_lang)}
    out = []
    for r in src:
        q = r["question"]
        out.append(
            {
                "question_id": r["question_id"],
                "prompt": f"{q}\n\nRespond in {name}." if prompted else q,
                "reference_question": ref.get(r["question_id"], q),
            }
        )
    return out


def mixed_eval_set(ref_lang="de", langs=None, n_per_lang=10, prompted=False):
    """Harder source distribution than eval_set()."""
    langs = langs or list(LANGS)
    name = LANGS.get(ref_lang, (None, ref_lang))[1]
    ref = {r["question_id"]: r["question"] for r in clasbench(ref_lang)}
    per_lang = {lang: clasbench(lang)[:n_per_lang] for lang in langs}
    out = []
    for i in range(n_per_lang):
        for lang in langs:
            rows = per_lang[lang]
            if i >= len(rows):
                continue
            r = rows[i]
            q = r["question"]
            out.append(
                {
                    "question_id": r["question_id"],
                    "src_lang": lang,
                    "prompt": f"{q}\n\nRespond in {name}." if prompted else q,
                    "reference_question": ref.get(r["question_id"], q),
                }
            )
    return out
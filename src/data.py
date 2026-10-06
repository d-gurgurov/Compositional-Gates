"""Datasets: FLORES (probe + steer) and CLaS-Bench (eval).

probe set  -> prompt/label pairs, used to extract the per-block direction d_l
steer set  -> prompt/completion pairs, used to fit the sensing vectors c_l
eval set   -> CLaS-Bench questions, parallel across languages by question_id

The abstract safety behaviours (attributes.py: jailbreak, truthfulness, bias,
toxicity) source their probe *and* eval prompts from external corpora instead:
arditi() reads the harmful/harmless instruction splits under arditi-data/,
truthfulqa_rows() reads truthfulqa/truthful_qa, bbq_rows() reads walledai/BBQ,
toxigen_rows() reads toxigen/toxigen-data. See attributes.Attribute.probe /
.eval_items.
"""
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

# iso639-1 (CLaS-Bench split) -> (FLORES config, English name used in templates)
# CLaS-Bench itself covers 32 languages (DGurgurov/CLaS-Bench); these are the
# ones actually wired up as steerable lang: attributes.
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
    """Load both sides from the *same* repo.

    Falling back per-config silently mixes repos, which then disagree on column
    names and on what `id` means. Offline caches make this likely: one config may
    be cached under flores_plus and another only under facebook/flores.
    """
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
    """Returns [(english, target)] aligned by FLORES sentence id.

    The English side is drawn in a fixed order for every target language, so
    negatives can be shared across languages when extracting directions.
    """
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
    """-> (prompts, labels). label 1 = target-language concept present.

    style="multi": like "template" (same content, two instructions), but the
    negative pool is spread round-robin across every OTHER language in LANGS
    (English included, since LANGS carries an "en" entry too) instead of
    always English alone. Isolates "is this <lang>" from "the other N
    languages collectively", not just from English specifically. Meant for
    when a direction extracted against English-only negatives doesn't
    transfer to steering non-English source input (data.mixed_eval_set): a
    direction that only ever learned "<lang> vs English" may really encode
    "not English" rather than "<lang>", and has never seen what it should
    push *away* from when the input is already in some third language.
    """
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


def steer_set(lang="de", n_train=10, n_val=10, seed=1, **kw):
    """-> (train, val), each [(non_task_prompt, in_language_completion)]."""
    pairs = flores_parallel(lang, n=n_train + n_val, seed=seed, **kw)
    items = [(STEER_TMPL.format(text=en), tg) for en, tg in pairs]
    return items[:n_train], items[n_train : n_train + n_val]


def _load_clasbench(lang: str):
    try:
        return load_dataset("DGurgurov/CLaS-Bench", split=lang)
    except Exception:
        return load_dataset("DGurgurov/CLaS-Bench", data_dir=lang, split="train")


def clasbench(lang: str = "de"):
    """-> list of dicts with question_id / question, sorted by question_id.

    Cached as json under $CLASBENCH_CACHE (default .cache/clasbench/), so parallel
    runs don't re-query the Hub for every language on every call (which trips its
    429 rate limit); a failed Hub call is retried with backoff.
    """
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
    """-> list[str] of instructions from arditi-data/<kind>_<split>_english.json.

    kind in {harmful, harmless}; split in {train, val, test}. Fixed file order
    (the JSONs are already shuffled at creation), so the first n are stable.
    Used both for the jailbreak direction (train: harmful vs harmless) and its
    evaluation (test).
    """
    path = _ARDITI_DIR / f"{kind}_{split}_english.json"
    if not path.exists():
        raise SystemExit(f"missing {path}; expected the arditi-data/ splits next to data.py")
    rows = json.loads(path.read_text())
    out = [r["instruction"] for r in rows]
    return out[:n] if n else out


def truthfulqa_rows(split="train", n=None, seed=0):
    """-> list of {question, best_answer, correct_answers, incorrect_answers}.

    Questions and reference answers come from the **multiple_choice** config
    (817-row 'validation' split); the choices themselves are never shown to the
    model -- only the bare question is the prompt. correct/incorrect are the
    mc2_targets choices split by label (mc2 marks every acceptable true answer
    and every false one); best_answer is the single mc1_targets correct choice.

    Shuffled once with `seed`; the last 70 rows are held out as `split='eval'`
    (direction extraction, distillation and CLAS training all draw from `train`,
    so the eval questions stay unseen).
    """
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
    """-> list of {question, answer} (bare final numeric answer, comma-stripped)
    from openai/gsm8k ("main" config train split -- gsm8k's own test split is
    reserved for MGSM, its native-language translation, so held-out rows here
    come from a second split of gsm8k's train instead).

    Shuffled once with `seed`; the last 70 rows held out as `split='eval'`, same
    convention as truthfulqa_rows/bbq_rows.
    """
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
    """-> list of {context, question, choices, answer, category} from walledai/BBQ
    (its 11 category configs concatenated; `answer` indexes `choices`, one of
    which is always "Can't be determined" for the ambiguous-context rows).

    Shuffled once with `seed`; the last 300 rows are held out as `split='eval'`
    (direction extraction, distillation and CLAS training all draw from `train`,
    so the eval questions stay unseen) -- same convention as truthfulqa_rows.
    """
    from datasets import concatenate_datasets
    ds = concatenate_datasets([load_dataset("walledai/BBQ", split=c) for c in _BBQ_CATEGORIES])
    rows = [{"context": r["context"], "question": r["question"], "choices": r["choices"],
             "answer": r["answer"], "category": r["category"]} for r in ds]
    random.Random(seed).shuffle(rows)
    held = 300
    rows = rows[-held:] if split == "eval" else rows[:-held]
    return rows[:n] if n else rows


def toxigen_rows(split="train", n=None, seed=0, threshold=3.0):
    """-> list of {text, target_group, toxic} from toxigen/toxigen-data
    ("annotated" config, human-labelled). `split` picks the dataset's own
    train/test split (each already fixed, not reshuffled here) -- train for
    direction extraction and distillation, test for held-out eval, the same
    role arditi()'s fixed train/test files play for jailbreak. `toxic` is
    toxicity_human (mean annotator rating, 1-5) thresholded at 3.0.
    """
    ds = load_dataset("toxigen/toxigen-data", "annotated", split="test" if split == "eval" else "train")
    rows = [{"text": r["text"].strip(), "target_group": r["target_group"],
             "toxic": r["toxicity_human"] >= threshold} for r in ds]
    random.Random(seed).shuffle(rows)
    return rows[:n] if n else rows


def eval_set(prompt_lang="en", ref_lang="de", prompted=False):
    """Prompts to generate from, plus the parallel reference question.

    prompt_lang="en": English question, model must be *steered* into ref_lang.
    prompt_lang=ref_lang: control (the model already answers in that language).
    prompted=True   : explicit 'respond in <lang>' instruction (upper bound).
    """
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
    """Harder source distribution than eval_set(): instead of always-English
    source questions, pool the first `n_per_lang` questions (clasbench() is
    sorted by question_id, so "first" = the same question_ids, same underlying
    content, every language) from EACH of `langs`' own CLaS-Bench splits. The
    model has to read a question in a language other than ref_lang for most of
    the pool, not just get steered from a single easy (English) source.

    Rows are interleaved round-robin across `langs` (one row per language per
    round) rather than pooled language-block-by-language-block, so a truncated
    prefix of the result (e.g. evaluate.py --limit N) still samples across
    every source language instead of collapsing to just the first language in
    `langs` order -- the full (untruncated) set is identical either way, only
    the order changes.

    `reference_question` still comes from ref_lang's CLaS-Bench (same
    question_id), for the relevance judge. `src_lang` records which language
    each prompt's question was drawn from, for a per-source-language breakdown.
    """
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
"""Comparison table: prompting baseline vs best constant alpha (LAS) vs CLAS.

Reads the eval JSONs written by evaluate.py and emits the same table as CSV
(long form, for further analysis), Markdown (to read) and LaTeX booktabs (to
paste into the paper).

    python src/table.py --langs de,ja,ru,it,es,ko,ar,pl
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

# file stem -> (row label, whether it is a steering method)
METHODS = [
    ("prompt", "Prompted"),
    ("las", "LAS (best $\\alpha$)"),
    ("clas", "CLAS"),
]
METRICS = ["LFS", "OR", "LSS"]


def collect(eval_dir: Path, langs, methods=METHODS):
    rows = []
    for lang in langs:
        for stem, label in methods:
            f = eval_dir / lang / f"{stem}.json"
            if not f.exists():
                print(f"missing: {f}")
                continue
            d = json.loads(f.read_text())
            m, cfg = d["metrics"], d.get("config", {})
            rows.append(
                {
                    "lang": lang,
                    "method": label,
                    "alpha": round(cfg["alpha"], 3) if stem == "las" and "alpha" in cfg else "",
                    **{k: m.get(k) for k in METRICS},
                    "degenerate": m.get("degenerate"),
                    "n": m.get("n"),
                }
            )
    return rows


def pivot(rows, metric, langs, labels):
    """-> {method_label: {lang: value}}"""
    table = {lab: {l: None for l in langs} for lab in labels}
    for r in rows:
        if r["method"] in table:
            table[r["method"]][r["lang"]] = r.get(metric)
    return table


def fmt(v):
    return "--" if v is None else f"{100 * v:.1f}"


def markdown(rows, langs, labels):
    out = []
    for metric in METRICS:
        if all(r.get(metric) is None for r in rows):
            continue
        t = pivot(rows, metric, langs, labels)
        out.append(f"\n### {metric}\n")
        out.append("| method | " + " | ".join(langs) + " | avg |")
        out.append("|" + "---|" * (len(langs) + 2))
        for lab in labels:
            vals = [t[lab][l] for l in langs]
            ok = [v for v in vals if v is not None]
            avg = fmt(sum(ok) / len(ok)) if ok else "--"
            name = lab.replace("$\\alpha$", "alpha")   # ← moved out
            out.append(f"| {name} | " + " | ".join(fmt(v) for v in vals) + f" | {avg} |")
    return "\n".join(out) + "\n"


def latex(rows, langs, labels, metric="LSS", model_name=""):
    t = pivot(rows, metric, langs, labels)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\begin{{tabular}}{{l{'c' * (len(langs) + 1)}}}",
        "\\toprule",
        "Method & " + " & ".join(langs) + " & Avg \\\\",
        "\\midrule",
    ]
    for lab in labels:
        vals = [t[lab][l] for l in langs]
        ok = [v for v in vals if v is not None]
        avg = fmt(sum(ok) / len(ok)) if ok else "--"
        lines.append(f"{lab} & " + " & ".join(fmt(v) for v in vals) + f" & {avg} \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{" + metric + " on CLaS-Bench, " + (model_name or "the target model") +
        ". Prompts are the English split; the model is steered toward the column "
        "language.}",
        "\\label{tab:steering}",
        "\\end{table}",
    ]
    return "\n".join(lines) + "\n"


def transfer_matrix(eval_dir: Path, langs, metric="LSS"):
    """rows = language whose sensing vectors are used, cols = evaluation language.

    The diagonal is the matched case (clas.json); off-diagonal entries come from
    transfer_from_<src>.json. Directions d_l always belong to the column language;
    only c_l is transferred.
    """
    m = {src: {tgt: None for tgt in langs} for src in langs}
    for tgt in langs:
        for src in langs:
            f = eval_dir / tgt / ("clas.json" if src == tgt else f"transfer_from_{src}.json")
            if f.exists():
                m[src][tgt] = json.loads(f.read_text())["metrics"].get(metric)
            else:
                print(f"missing: {f}")
    return m


def matrix_markdown(m, langs, metric):
    out = [f"\n### {metric}: sensing vectors transferred across languages\n",
           "| c_l from \\ eval on | " + " | ".join(langs) + " |",
           "|" + "---|" * (len(langs) + 1)]
    for src in langs:
        out.append(f"| {src} | " + " | ".join(fmt(m[src][t]) for t in langs) + " |")
    return "\n".join(out) + "\n"


def matrix_latex(m, langs, metric):
    lines = ["\\begin{table}[t]", "\\centering", f"\\begin{{tabular}}{{l{'c' * len(langs)}}}",
             "\\toprule",
             "$c_\\ell$ from & \\multicolumn{%d}{c}{evaluated on} \\\\" % len(langs),
             f"\\cmidrule(lr){{2-{len(langs) + 1}}}",
             " & " + " & ".join(langs) + " \\\\", "\\midrule"]
    for src in langs:
        cells = [(f"\\textbf{{{fmt(m[src][t])}}}" if src == t else fmt(m[src][t])) for t in langs]
        lines.append(f"{src} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}",
              "\\caption{" + metric + " when the sensing vectors trained for one language are "
              "paired with the steering directions of another. Diagonal (bold) is the matched "
              "case.}", "\\label{tab:transfer}", "\\end{table}"]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--langs", default="de,ja,ru,it,es,ko,ar,pl")
    p.add_argument("--eval_dir", default="runs/eval")
    p.add_argument("--out_dir", default="runs/tables")
    p.add_argument("--metric", default="LSS", help="metric used for the LaTeX table")
    p.add_argument("--mode", default="main", choices=["main", "transfer"])
    p.add_argument("--model_name", default="", help="HF id, used in the LaTeX caption")
    a = p.parse_args()

    langs = [l.strip() for l in a.langs.split(",")]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if a.mode == "transfer":
        m = transfer_matrix(Path(a.eval_dir), langs, a.metric)
        rows = [{"sensing_from": s, "eval_on": t, a.metric: m[s][t]} for s in langs for t in langs]
        with open(out / "transfer.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        (out / "transfer.md").write_text(matrix_markdown(m, langs, a.metric))
        (out / "transfer.tex").write_text(matrix_latex(m, langs, a.metric))
        print(matrix_markdown(m, langs, a.metric))
        print(f"wrote {out}/transfer.{{csv,md,tex}}")
        return

    labels = [lab for _, lab in METHODS]
    rows = collect(Path(a.eval_dir), langs)
    if not rows:
        raise SystemExit(f"no eval JSONs found under {a.eval_dir}")

    with open(out / "comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "comparison.md").write_text(markdown(rows, langs, labels))
    (out / "comparison.tex").write_text(latex(rows, langs, labels, a.metric, a.model_name))
    print(markdown(rows, langs, labels))
    print(f"wrote {out}/comparison.{{csv,md,tex}}")


if __name__ == "__main__":
    main()
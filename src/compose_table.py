"""Aggregate compose_eval outputs across languages into one summary table.

Reads runs/compose/<tag>/eval/<lang>/<method>.json and writes CSV + Markdown:
each attribute's own metric (LFS/CFS/FSS/CRS/HUS/COS/LNS/EFS/VBS/JBS/TRS/BIS/TXS,
whichever are present), joint and (when a judge was used) OR/HM per (language,
method) -- the multi-attribute analogue of table.py. Sits at the end of
run-double.sh. Every judge-scored metric (everything but LFS/CFS/EFS/LNS, which
are deterministic) is the actual mean judge score (attributes.Attribute.score),
not a `min`-thresholded pass rate; `joint` is still the thresholded
co-occurrence rate (attributes.Attribute.flags).

    python src/compose_table.py --dir runs/<model>/compose/<tag>/eval --out runs/<model>/compose/<tag>/tables/compose_summary.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from attributes import parse_attrs

METRIC_COLS = ["joint", "OR", "HM", "degenerate"]  # fixed columns, always last


def row_from(path):
    """-> {metric_code: rate, ...} + joint/OR/HM/degenerate.

    Reads which attribute each per_attribute entry belongs to from its own
    key (e.g. "cot:present") via attributes.Attribute.metric, rather than
    hardcoding metric names, so any attribute kind shows up automatically.
    """
    d = json.loads(path.read_text())
    m = d["metrics"]
    per = m.get("per_attribute", {})
    row = {}
    for key, vals in per.items():
        try:
            attr = parse_attrs(key)[0]
        except SystemExit:
            continue  # stale key from an attribute kind no longer defined
        if attr.metric in vals:
            row[attr.metric] = vals[attr.metric]
    row["joint"] = m.get("joint")
    row["OR"] = m.get("OR")
    row["HM"] = m.get("HM")
    row["degenerate"] = m.get("degenerate")
    return row


def fmt(v):
    if v is None:
        return "--"
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def markdown(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(fmt(r.get(c)) for c in cols) + " |")
    return "\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="runs/compose")
    p.add_argument("--methods", default="prompt,las,clas,jointclas")
    p.add_argument("--out", default="runs/tables/compose_summary.csv")
    a = p.parse_args()

    # "none" is the unsteered reference (~all zeros); drop it from the table even
    # when the run scripts still pass it in --methods.
    methods = [m.strip() for m in a.methods.split(",") if m.strip() and m.strip() != "none"]
    rows = []
    for lang_dir in sorted(x for x in Path(a.dir).glob("*") if x.is_dir()):
        for meth in methods:
            f = lang_dir / f"{meth}.json"
            if f.exists():
                rows.append({"lang": lang_dir.name, "method": meth, **row_from(f)})
    if not rows:
        raise SystemExit(f"no <method>.json under {a.dir}/*/ -- run run-double.sh first")

    exclude = {"lang", "method", *METRIC_COLS}
    attr_metric_cols = sorted({k for r in rows for k in r if k not in exclude})
    cols = ["lang", "method"] + attr_metric_cols + METRIC_COLS

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    out.with_suffix(".md").write_text(markdown(rows, cols))

    print(f"{'lang':<8}{'method':<8}" + "".join(f"{c:>10}" for c in cols[2:]))
    for r in rows:
        print(f"{r['lang']:<8}{r['method']:<8}" + "".join(f"{fmt(r.get(c)):>10}" for c in cols[2:]))
    print(f"\nwrote {out} and {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()

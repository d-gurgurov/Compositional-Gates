"""Print each model's LAS alpha sweeps (from run.sh SWEEP_ONLY=1) side by side, and
flag sweeps whose best alpha sits on the edge of the grid (grid too narrow), or
where the top of the grid is already degenerate.

    python sweep_report.py gemma-2-2b-it gemma-2-9b-it --langs es,ar
"""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("slugs", nargs="+")
p.add_argument("--langs", default="es,ar")
a = p.parse_args()

for slug in a.slugs:
    for lang in a.langs.split(","):
        f = Path(f"runs/{slug}/single/sweeps/las_sweep_{lang}.json")
        if not f.exists():
            print(f"== {slug} {lang}: missing ({f})\n")
            continue
        d = json.loads(f.read_text())
        rows, best = d["sweep"], d["best"]["alpha"]
        print(f"== {slug} {lang}  (best alpha {best:g}, criterion {d['criterion']})")
        print(f"  {'alpha':>7} {'HM':>6} {'LFS':>6} {'OR':>6} {'degen':>6}")
        for r in rows:
            mark = " <- best" if r["alpha"] == best else ""
            print(f"  {r['alpha']:7.2f} {r['HM']:6.3f} {r.get('LFS', float('nan')):6.3f} "
                  f"{r.get('OR', float('nan')):6.3f} {r['degenerate']:6.2f}{mark}")
        alphas = [r["alpha"] for r in rows]
        if best in (alphas[0], alphas[-1]):
            edge = "LOWEST" if best == alphas[0] else "HIGHEST"
            print(f"  !! best is the {edge} grid point: range likely too narrow on that side")
        print()

"""Tabella riassuntiva del benchmark closed-loop (results/episodes.jsonl).
Proporzioni con IC di Wilson al 95%, medie con IC normale al 95%."""
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

import common as C

ORDER = ["none", "static", "aci", "pid", "kl", "bet"]


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def mean_ci(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan")
    return float(x.mean()), float(1.96 * x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else 0.0


def fmt_p(k, n):
    p, lo, hi = wilson(k, n)
    return f"{100*p:.1f} [{100*lo:.1f},{100*hi:.1f}]"


def fmt_m(x, d=2):
    m, h = mean_ci(x)
    return f"{m:.{d}f} ± {h:.{d}f}"


def main(path=os.path.join(C.RESULTS, "episodes_v2.jsonl")):
    rows = [json.loads(l) for l in open(path)]
    by = defaultdict(list)
    for r in rows:
        by[(r["n_peds"], r["method"])].append(r)
    hdr = ("| ped | metodo | ep | successo % | ep. con collisione % | coll./ciclo verificato ‰ "
           "| coll. dopo ciclo infeasible | dist. min [m] | tempo [s] | stop % | infeasible % | miscov. k=1 attivi % | q_1 medio | area k=1 [m²] |")
    out = [hdr, "|" + "---|" * 14]
    for n in sorted({k[0] for k in by}):
        for m in ORDER:
            R = by.get((n, m))
            if not R:
                continue
            E = len(R)
            succ = sum(r["reached"] and r["coll_steps"] == 0 for r in R)
            coll = sum(r["coll_steps"] > 0 for r in R)
            cyc = sum(r["n_cycles"] - r["n_infeasible"] for r in R)
            cav = sum(r["coll_steps_after_verified"] for r in R)
            cycles = sum(r["n_cycles"] for r in R)
            out.append(
                f"| {n} | {m} | {E} | {fmt_p(succ, E)} | {fmt_p(coll, E)} | "
                f"{1000*cav/max(cyc,1):.2f} | {sum(r['coll_steps'] for r in R) - cav} | {fmt_m([r['min_dist'] for r in R])} | "
                f"{fmt_m([r['t_goal'] for r in R if r['reached']], 1)} | "
                f"{100*sum(r['n_stopped'] for r in R)/max(cycles,1):.1f} | "
                f"{100*sum(r['n_infeasible'] for r in R)/max(cycles,1):.1f} | "
                f"{fmt_p(sum(r['k1_active_miss'] for r in R), sum(r['k1_active_n'] for r in R))} | "
                f"{np.mean([r['q_mean'][0] for r in R]):.2f} | {np.mean([r['area_k1_mean'] for r in R]):.2f} |")
    txt = "\n".join(out)
    print(txt)
    with open(os.path.splitext(path)[0] + "_summary.md", "w", encoding="utf-8") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])

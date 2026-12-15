"""Confronto split uniforme (v6) vs split 'front' (v7) di alpha/delta sugli offset (rev. 2026-11-11).

Uso: python compare_split.py [v6.jsonl] [v7.jsonl]
Stampa per (pedoni, metodo): area vietata k=1 e k=N (insieme vero), miscoverage k=1
sui pedoni attivi, cicli infeasible per mille, collisioni dopo cicli verificati,
episodi con almeno una collisione, goal raggiunto.
"""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = sys.argv[1:3] or [os.path.join(HERE, "results", "episodes_v6_forbidden_area.jsonl"),
                          os.path.join(HERE, "results", "episodes_v7_front_split.jsonl")]
METHODS = ["none", "static", "aci", "pid", "kl", "bet"]


def load(p):
    D = collections.defaultdict(list)
    for line in open(p):
        e = json.loads(line)
        D[(e["n_peds"], e["method"])].append(e)
    return D


def summ(E):
    f = lambda key: np.nanmean([e.get(key, np.nan) for e in E])
    n_cyc = sum(e["n_cycles"] for e in E)
    k1n = sum(e["k1_active_n"] for e in E)
    return dict(
        a1=f("forb_mink_k1_mean"), aN=f("forb_mink_kN_mean"),
        miss=100 * sum(e["k1_active_miss"] for e in E) / max(k1n, 1),
        infeas=1000 * sum(e["n_infeasible"] for e in E) / max(n_cyc, 1),
        coll_ver=sum(e["coll_steps_after_verified"] for e in E),
        ep_coll=100 * np.mean([e["coll_steps"] > 0 for e in E]),
        reached=100 * np.mean([e["reached"] for e in E]))


def main():
    A, B = load(FILES[0]), load(FILES[1])
    print("| pedoni | metodo | area k=1 uni→front | area k=6 uni→front | miss k=1 % | infeas ‰ | coll. dopo verif. | ep. con coll. % | goal % |")
    print("|---|---|---|---|---|---|---|---|---|")
    for n in sorted({k[0] for k in B}):
        for m in METHODS:
            if (n, m) not in B:
                continue
            a, b = summ(A[(n, m)]), summ(B[(n, m)])
            print(f"| {n} | {m} | {a['a1']:.2f}→{b['a1']:.2f} | {a['aN']:.1f}→{b['aN']:.1f} | "
                  f"{a['miss']:.2f}→{b['miss']:.2f} | {a['infeas']:.1f}→{b['infeas']:.1f} | "
                  f"{a['coll_ver']}→{b['coll_ver']} | {a['ep_coll']:.0f}→{b['ep_coll']:.0f} | "
                  f"{a['reached']:.0f}→{b['reached']:.0f} |")


if __name__ == "__main__":
    main()

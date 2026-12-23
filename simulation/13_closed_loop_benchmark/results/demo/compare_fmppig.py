"""Prova 4 sulla tabella completa (rev. 2026-12-22): fmppig (MPPI f05 + W_IDLE 1, W_TERM 4) contro fmppi (f05)
e freach (senza MPPI), per metodo: t_goal appaiato (stessi scena, densita', seed) con IC95 bootstrap, contatti,
ripieghi, miss vicini. Usa le cache *_reduced.json (lanciare prima analyze_fmppi.py con FTAG=fmppig).
Uso: python compare_fmppig.py  -> stampa e scrive compare_fmppig.txt"""
import json, os
import numpy as np
D = os.path.dirname(os.path.abspath(__file__))
METHODS = ("none", "static", "aci", "pid", "kl", "bet", "mstatic", "mxbet", "xbet", "mfbet")
C = {t: json.load(open(os.path.join(D, f"{t}_reduced.json"))) for t in ("fmppig", "fmppi", "freach")}
rng = np.random.default_rng(0)


def eps(tag, cond, m):
    return {(e["scene"], e["n_peds"], e["seed"]): e for e in C[tag][f"{tag}_{cond}"] if e["method"] == m}


def ci(d):
    b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return np.percentile(b, [2.5, 97.5])


out = []
for cond in ("norm", "stress_nonreact"):
    out.append(f"\n=== {cond}: differenza appaiata di t_goal [s] (IC95), contatti / 1000 cicli, ripieghi %, miss vicini %")
    out.append(f"  {'metodo':8s} {'g - f05':>22s} {'g - reach':>22s} {'c/1000 reach/f05/g':>22s} {'ripi% reach/f05/g':>20s} {'vic% reach/f05/g':>20s}")
    for m in METHODS:
        G, F, R = eps("fmppig", cond, m), eps("fmppi", cond, m), eps("freach", cond, m)
        cols = []
        for B in (F, R):
            d = np.array([G[k]["t_goal"] - B[k]["t_goal"] for k in G if k in B and G[k]["reached"] and B[k]["reached"]])
            lo, hi = ci(d)
            cols.append(f"{d.mean():+6.2f} [{lo:+5.1f},{hi:+5.1f}]")
        def agg(E, f):
            L = list(E.values()); nc = sum(e["n_cycles"] for e in L)
            return f(L, nc)
        cr = [agg(E, lambda L, nc: 1000 * sum(e["coll_steps"] for e in L) / nc) for E in (R, F, G)]
        fb = [agg(E, lambda L, nc: 100 * sum(e["n_fallback"] for e in L) / nc) for E in (R, F, G)]
        def near(E):
            g = np.sum([e["g"] for e in E.values()], axis=0)
            return 100 * g[1, 1] / max(g[1, 0], 1)
        mn = [near(E) for E in (R, F, G)]
        out.append(f"  {m:8s} {cols[0]:>22s} {cols[1]:>22s} {'/'.join(f'{x:.1f}' for x in cr):>22s} "
                   f"{'/'.join(f'{x:.2f}' for x in fb):>20s} {'/'.join(f'{x:.2f}' for x in mn):>20s}")
txt = "\n".join(out)
print(txt)
open(os.path.join(D, "compare_fmppig.txt"), "w").write(txt + "\n")

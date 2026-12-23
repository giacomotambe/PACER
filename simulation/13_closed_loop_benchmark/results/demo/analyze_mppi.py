"""Prova MPPI + MPC (rev. 2026-12-22): confronto base / warm / track sul metodo mxbet, stesse metriche di
analyze_freach.py. Uso: python analyze_mppi.py [TAGP]  -> stampa e scrive <TAGP>_summary.txt"""
import json, os, sys
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
D = os.path.dirname(os.path.abspath(__file__))
SC = ("crossing", "sidewalk", "open")
TAGP = sys.argv[1] if len(sys.argv) > 1 else "mppi"
VAR = tuple(os.environ.get("VARS", "base warm track filter").split())
REF = os.environ.get("REF", "base")   # variante di riferimento del confronto appaiato


def reduce(e):
    g = [[0, 0], [0, 0]]
    for s in e.pop("score_log", None) or []:
        if s[0] != 1 or not s[4] or s[3] < 0:
            continue
        k = int(s[-1]); g[k][0] += 1; g[k][1] += int(s[2] > s[3])
    e["g"] = g
    for k in [k for k, v in e.items() if isinstance(v, list) and k not in ("g", "coll_events")]:
        e.pop(k)
    return e


def load(tag):
    L = []
    for S in SC:
        p = os.path.join(R, f"episodes_{tag}_{S}.jsonl")
        if os.path.exists(p):
            with open(p) as f:
                L += [reduce(json.loads(l)) for l in f]
    return L


def stats(L):
    nc = sum(e["n_cycles"] for e in L); tg = [e["t_goal"] for e in L if e.get("reached")]
    ev = [x for e in L for x in (e.get("coll_events") or []) if x["v_robot"] > 0.05]
    g = np.sum([e["g"] for e in L], axis=0)
    return dict(n=len(L), goal=100 * len(tg) / len(L), t=float(np.mean(tg)) if tg else float("nan"),
                stop=100 * sum(e["n_stopped"] for e in L) / nc,
                epc=sum(e["coll_steps"] > 0 for e in L),
                epm=sum(any(x["v_robot"] > 0.05 for x in (e.get("coll_events") or [])) for e in L),
                nmov=len(ev), coll_rate=1000 * sum(e["coll_steps"] for e in L) / nc,
                infeas=100 * sum(e["n_infeasible"] for e in L) / nc,
                fallback=100 * sum(e["n_fallback"] + e["n_evasive"] for e in L) / nc,
                miss_near=100 * g[1, 1] / max(g[1, 0], 1),
                p5=float(np.percentile([e["min_dist"] for e in L], 5)),
                intr=100 * sum(e.get("soc_intrusion_cyc", 0) for e in L) / nc,
                solve=1000 * sum(e["solve_s"] for e in L) / nc,
                solve_max=1000 * max(e["solve_max_s"] for e in L),
                late=100 * sum(e.get("n_deadline", 0) for e in L) / nc,
                mppi=1000 * sum(e.get("mppi_s", 0.0) for e in L) / nc,
                mppi_max=1000 * max(e.get("mppi_max_s", 0.0) for e in L),
                mppi_hard=100 * sum(e.get("mppi_hard", 0) for e in L) / nc,
                best=100 * sum(e.get("mppi_best_used", 0) for e in L) / nc,
                pstop=100 * sum(e.get("mppi_stop", 0) for e in L) / nc,
                f_dir=100 * sum(e.get("filt_direct", 0) for e in L) / nc,
                f_grid=100 * sum(e.get("filt_grid", 0) for e in L) / nc,
                nmpc=1000 * sum(e["solve_s"] - e.get("mppi_s", 0.0) for e in L) / nc,
                it=sum(e.get("nmpc_iter", 0) for e in L) / nc,
                cvx=100 * sum(e.get("nmpc_convex", 0) for e in L) / nc)


H = (f"  {'var':6s} {'n':>3s} {'goal%':>5s} {'t_goal':>6s} {'fermo%':>6s} {'epCont':>6s} {'epMoto':>6s} {'c/1000':>6s} "
     f"{'inf%':>5s} {'ripi%':>5s} {'vic%':>5s} {'p5':>5s} {'intr%':>5s} {'solve':>5s} {'smax':>5s} {'late%':>5s} "
     f"{'mppi':>5s} {'mmax':>5s} {'mHard%':>6s} {'best%':>5s} {'pStop%':>6s} {'nmpc':>5s} {'iter':>5s} {'cvx%':>5s}")


def row(v, r):
    return (f"  {v:6s} {r['n']:3d} {r['goal']:5.0f} {r['t']:6.1f} {r['stop']:6.1f} {r['epc']:6d} {r['epm']:6d} "
            f"{r['coll_rate']:6.2f} {r['infeas']:5.2f} {r['fallback']:5.2f} {r['miss_near']:5.2f} {r['p5']:5.2f} "
            f"{r['intr']:5.1f} {r['solve']:5.1f} {r['solve_max']:5.0f} {r['late']:5.2f} {r['mppi']:5.1f} "
            f"{r['mppi_max']:5.1f} {r['mppi_hard']:6.2f} {r['best']:5.1f} {r['pstop']:6.1f} {r['nmpc']:5.1f} {r['it']:5.1f} "
            f"{r['cvx']:5.1f}")


out = []
for cond, suf in (("normali (reattivi)", "norm"), ("stress (non reattivi, ERRATIC 0.05)", "stress_nonreact")):
    data = {v: load(f"{TAGP}_{v}_{suf}") for v in VAR}
    for scope in ("tutte",) + SC:
        out.append(f"\n=== {cond} / {scope}"); out.append(H)
        for v in VAR:
            Lv = [e for e in data[v] if scope == "tutte" or e["scene"] == scope]
            if Lv:
                out.append(row(v, stats(Lv)))
    # confronto appaiato del tempo al goal (stessi seed, entrambi arrivati)
    base = {(e["scene"], e["n_peds"], e["seed"]): e for e in data[REF]}
    for v in [v for v in VAR if v != REF]:
        d = [e["t_goal"] - base[k]["t_goal"] for e in data[v]
             for k in [(e["scene"], e["n_peds"], e["seed"])]
             if k in base and e.get("reached") and base[k].get("reached")]
        if d:
            d = np.array(d)
            out.append(f"  {v} - {REF}, t_goal appaiato: media {d.mean():+.2f} s, mediana {np.median(d):+.2f} s, "
                       f"meglio {np.sum(d < -0.4)}, peggio {np.sum(d > 0.4)} su {len(d)}")
txt = "\n".join(out)
print(txt)
open(os.path.join(D, f"{TAGP}_summary{os.environ.get('SUFFIX', '')}.txt"), "w").write(txt + "\n")

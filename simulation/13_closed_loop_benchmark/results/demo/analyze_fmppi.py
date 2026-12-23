"""Run finali con insieme attivo reach + scadenza 0.25 s (rev. 2026-12-21, copia di analyze_final.py). Run finali del paper ANCORA (rev. 2026-12-07): tabella principale, miss per gruppo, ablazione strato di
movimento, tempi. Uso: python analyze_final.py  -> stampa e scrive final_summary.json"""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SC = ("crossing", "sidewalk", "open")
METHODS = ("none", "static", "aci", "pid", "kl", "bet", "mstatic", "mxbet", "xbet", "mfbet")

FTAG = os.environ.get("FTAG", "fmppi")      # rev. 2026-12-22: FTAG=fmppig per la variante g05 (prova 4)
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{FTAG}_reduced.json")
_C = json.load(open(CACHE)) if os.path.exists(CACHE) else {}

def reduce(e):
    """score_log (enorme) -> conteggi per gruppo [n, miss] a k=1, pedoni attivi."""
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
    if tag not in _C:
        L = []
        for S in SC:
            p = os.path.join(R, f"episodes_{tag}_{S}.jsonl")
            if os.path.exists(p):
                with open(p) as f:
                    for l in f:
                        L.append(reduce(json.loads(l)))
        _C[tag] = L
        json.dump(_C, open(CACHE, "w"))
    return _C[tag]

def stats(L):
    nc = sum(e["n_cycles"] for e in L); tg = [e["t_goal"] for e in L if e.get("reached")]
    ev = [x for e in L for x in (e.get("coll_events") or []) if x["v_robot"] > 0.05]
    epm = sum(any(x["v_robot"] > 0.05 for x in (e.get("coll_events") or [])) for e in L)
    g = np.sum([e["g"] for e in L], axis=0)
    return dict(n=len(L), goal=100 * len(tg) / len(L), t=float(np.mean(tg)) if tg else float("nan"),
                stop=100 * sum(e["n_stopped"] for e in L) / nc,
                epc=sum(e["coll_steps"] > 0 for e in L), epm=epm, nmov=len(ev),
                vmax=max([x["v_robot"] for x in ev], default=0.0),
                fast=sum(x["v_robot"] > 0.5 for x in ev),
                coll_ver=sum(e["coll_steps_after_verified"] for e in L),
                coll_rate=1000 * sum(e["coll_steps"] for e in L) / nc,
                infeas=100 * sum(e["n_infeasible"] for e in L) / nc,
                fallback=100 * sum(e["n_fallback"] for e in L) / nc,
                miss=100 * sum(e["k1_active_miss"] for e in L) / max(sum(e["k1_active_n"] for e in L), 1),
                miss_near=100 * g[1, 1] / max(g[1, 0], 1), n_near=int(g[1, 0]),
                miss_far=100 * g[0, 1] / max(g[0, 0], 1), n_far=int(g[0, 0]),
                area=float(np.mean([e["area_k1_mean"] for e in L])),
                forb=float(np.mean([e["forb_mpc_k1_mean"] for e in L])),
                p5=float(np.percentile([e["min_dist"] for e in L], 5)),
                solve_mean=1000 * sum(e["solve_s"] for e in L) / nc,
                solve_max=1000 * max(e["solve_max_s"] for e in L),
                cal_mean=1000 * sum(e["cal_s"] for e in L) / nc,
                nact=sum(e.get("act_n_sum", 0) for e in L) / max(sum(e.get("act_cycles", 0) for e in L), 1),
                nact_max=max(e.get("act_n_max", 0) for e in L), late=100 * sum(e.get("n_deadline", 0) for e in L) / nc,
                safe_missed=sum(e.get("act_safe_missed", 0) for e in L))

out = {}
H = (f"  {'metodo':8s} {'n':>3s} {'goal%':>5s} {'t_goal':>6s} {'fermo%':>6s} {'epCont':>6s} {'epMoto':>6s} {'vmax':>5s} "
     f"{'c/1000':>6s} {'cVer':>4s} {'inf%':>5s} {'miss%':>6s} {'vic%':>5s} {'lon%':>5s} {'area':>5s} {'p5':>5s}")
def pr(m, r):
    print(f"  {m:8s} {r['n']:3d} {r['goal']:5.0f} {r['t']:6.1f} {r['stop']:6.1f} {r['epc']:6d} {r['epm']:6d} {r['vmax']:5.2f} "
          f"{r['coll_rate']:6.2f} {r['coll_ver']:4d} {r['infeas']:5.2f} {r['miss']:6.2f} {r['miss_near']:5.2f} {r['miss_far']:5.2f} "
          f"{r['area']:5.2f} {r['p5']:5.2f} {r['nact']:4.1f} {r['nact_max']:3d} {r['late']:6.2f} {r['safe_missed']:4d} {r['solve_mean']:5.1f}")
for cond, tag in (("norm", f"{FTAG}_norm"), ("stress", f"{FTAG}_stress_nonreact")):
    L = load(tag)
    for scope in ("all",) + SC + ("all20",):
        print(f"\n=== {cond} / {scope}"); print(H)
        for m in METHODS:
            Lm = [e for e in L if e["method"] == m and (scope == "all" or e["scene"] == scope or (scope == "all20" and e["n_peds"] == 20))]
            if Lm:
                r = stats(Lm); out[f"{cond}|{scope}|{m}"] = r; pr(m, r)
    for nt, lab in (("freach_nomotion_norm", "norm"), ("freach_nomotion_stress_nonreact", "stress")):
        if False:   # ablazione non rifatta con MPPI
            r = stats(load(nt)); out[f"{cond}|all|mxbet_nomotion"] = r
            print("  -- senza strato di movimento"); pr("mx-nomot", r)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{FTAG}_summary.json"), "w"), indent=1)

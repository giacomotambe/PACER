"""Confronto v44 (rev. 2026-11-20, §3s): mbet base / A (lontani alpha 0.1) / B (Sigma^g) / AB, normale.
Per variante e scena: goal, t_goal medio (appaiato con base), area k=1 media della regione di coverage,
area vietata MPC k=1 e k=N, miss k=1 sui vicini (d < 2.5) e sui lontani dallo score_log, contatti (totali e in moto),
cicli infeasible. Uso: python results/demo/compare_v44.py"""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
A1 = 0.1 / 6
for S in ("crossing", "sidewalk", "open"):
    E = {}
    for V in ("base", "A", "B", "AB", "ABq"):
        p = os.path.join(R, f"episodes_v44_{V}_{S}.jsonl")
        if not os.path.exists(p):
            continue
        E[V] = {}
        if os.path.getsize(p) == 0:
            del E[V]; continue
        for l in open(p):
            e = json.loads(l)
            mn = mf = nn = nf = 0
            for r in e.pop("score_log", None) or []:
                if r[0] == 1 and r[3] > 0:
                    m = r[2] > r[3]
                    if r[5] < 2.5: nn += 1; mn += m
                    else: nf += 1; mf += m
            e["_m"] = (mn, nn, mf, nf)
            E[V][(e["n_peds"], e["seed"])] = e
    if not E:
        continue
    print(f"\n=== {S} ===")
    print(f"  {'var':5s} {'n':>3s} {'goal':>5s} {'t_goal':>7s} {'dt vs base':>10s} {'area k1':>8s} {'vieta k1':>8s} "
          f"{'vieta kN':>8s} {'miss vic':>8s} {'miss lon':>8s} {'contatti':>8s} {'in moto':>7s} {'infeas%':>7s}")
    base = E.get("base", {})
    for V, D in E.items():
        L = list(D.values())
        f = lambda k: np.mean([e.get(k, np.nan) for e in L])
        dt = [D[k]["t_goal"] - base[k]["t_goal"] for k in D if k in base and D[k]["reached"] and base[k]["reached"]]
        mn, nn, mf, nf = np.sum([e["_m"] for e in L], 0)
        mov = sum(1 for e in L for c in e.get("coll_events", []) if c["v_robot"] > 0.05)
        inf = 100 * sum(e["n_infeasible"] for e in L) / max(1, sum(e["n_cycles"] for e in L))
        tg = np.mean([e["t_goal"] for e in L if e["reached"]])
        print(f"  {V:5s} {len(L):3d} {100 * np.mean([e['reached'] for e in L]):4.0f}% {tg:7.1f} "
              f"{(np.mean(dt) if dt else np.nan):+10.1f} {f('area_k1_mean'):8.3f} {f('forb_mpc_k1_mean'):8.3f} "
              f"{f('forb_mpc_kN_mean'):8.3f} {100 * mn / max(nn, 1):7.2f}% {100 * mf / max(nf, 1):7.2f}% "
              f"{sum(e['coll_steps'] for e in L):8d} {mov:7d} {inf:7.2f}")
print(f"\nalpha1 = {100 * A1:.2f}% (vicini, garanzia); lontani: alpha1 in base/B, 10% in A/AB")

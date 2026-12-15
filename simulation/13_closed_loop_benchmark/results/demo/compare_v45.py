"""Confronto v45 (rev. 2026-11-22, §3s): stress (ERRATIC 0.05, non reattivi, 20 persone), mbet e mfbet, base contro
A+B. Per scena e metodo: goal, t_goal (a coppie), area k=1, miss k=1 vicini/lontani, episodi con contatto in moto,
cicli di contatto in moto, contatti totali, infeasible. Uso: python results/demo/compare_v45.py"""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
tot = {}
for S in ("crossing", "sidewalk", "open"):
    E = {}
    for V in ("base", "AB", "ABq"):
        p = os.path.join(R, f"episodes_v45_{V}_{S}.jsonl")
        if not os.path.exists(p) or os.path.getsize(p) == 0:
            continue
        for l in open(p):
            e = json.loads(l)
            mn = nn = mf = nf = 0
            for r in e.pop("score_log", None) or []:
                if r[0] == 1 and r[3] > 0:
                    m = r[2] > r[3]
                    if r[5] < 2.5: nn += 1; mn += m
                    else: nf += 1; mf += m
            e["_m"] = (mn, nn, mf, nf)
            E.setdefault((V, e["method"]), {})[(e["n_peds"], e["seed"])] = e
    print(f"\n=== {S} ===")
    print(f"  {'metodo':6s} {'var':4s} {'goal':>5s} {'t_goal':>7s} {'dt':>6s} {'area k1':>8s} {'miss vic':>8s} {'miss lon':>8s} "
          f"{'ep moto':>7s} {'cic moto':>8s} {'contatti':>8s} {'infeas%':>7s}")
    for m in ("mbet", "mfbet"):
        b = E[("base", m)]
        for V in ("base", "AB", "ABq"):
            if (V, m) not in E:
                continue
            D = E[(V, m)]; L = list(D.values())
            dt = [D[k]["t_goal"] - b[k]["t_goal"] for k in D if k in b and D[k]["reached"] and b[k]["reached"]]
            mn, nn, mf, nf = np.sum([e["_m"] for e in L], 0)
            mov = [sum(1 for c in e.get("coll_events", []) if c["v_robot"] > 0.05) for e in L]
            inf = 100 * sum(e["n_infeasible"] for e in L) / sum(e["n_cycles"] for e in L)
            tg = np.mean([e["t_goal"] for e in L if e["reached"]])
            t = tot.setdefault((m, V), [0, 0]); t[0] += sum(x > 0 for x in mov); t[1] += len(L)
            print(f"  {m:6s} {V:4s} {100 * np.mean([e['reached'] for e in L]):4.0f}% {tg:7.1f} {np.mean(dt):+6.1f} "
                  f"{np.mean([e['area_k1_mean'] for e in L]):8.3f} {100 * mn / max(nn, 1):7.2f}% {100 * mf / max(nf, 1):7.2f}% "
                  f"{sum(x > 0 for x in mov):7d} {sum(mov):8d} {sum(e['coll_steps'] for e in L):8d} {inf:7.2f}")
print("\nepisodi con contatto in moto, totale 3 scene:")
for (m, V), (a, n) in tot.items():
    print(f"  {m:6s} {V:4s} {a}/{n}")

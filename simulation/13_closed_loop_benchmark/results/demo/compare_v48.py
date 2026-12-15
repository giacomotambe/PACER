"""Confronto v48 (rev. 2026-11-23, §3s): mfbet + A + ESTOP_AWAY, calibratore k >= 2 = none (mfbet) / static / aci.
Per parte (normale, stress), scena e variante: goal, t_goal e delta a coppie con none, miss vicini a k=1 e a k=2..6
(target alpha1 e 0.1), q medio vicini k=2..6, area vietata k=N, contatti, episodi e cicli con contatto in moto,
infeasible. Uso: python results/demo/compare_v48.py"""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for part in ("norm", "stress"):
    tot = {}
    print(f"\n################ {part} ################")
    for S in ("crossing", "sidewalk", "open"):
        E = {}
        for LC in ("none", "static", "aci", "mxbet_B", "mfbet_F", "mxbet_F"):
            # v49 (stessi seed, riferimento = v48 none)
            p = os.path.join(R, (f"episodes_v48_{part}_{LC}_{S}.jsonl" if LC in ("none", "static", "aci")
                                 else f"episodes_v49_{part}_{LC}_{S}.jsonl"))
            if not os.path.exists(p) or os.path.getsize(p) == 0:
                continue
            D = {}
            for l in open(p):
                e = json.loads(l)
                c = np.zeros((2, 2)); ql = []
                for r in e.pop("score_log", None) or []:
                    if r[3] > 0 and r[4] == 1 and r[5] < 2.5:
                        i = 0 if r[0] == 1 else 1
                        c[i, 0] += 1; c[i, 1] += r[2] > r[3]
                        if i: ql.append(r[3])
                e["_c"], e["_q"] = c, ql
                D[(e["n_peds"], e["seed"])] = e
            E[LC] = D
        if not E:
            continue
        print(f"\n=== {S} ===")
        print(f"  {'k>=2':6s} {'n':>3s} {'goal':>5s} {'t_goal':>7s} {'dt':>6s} {'miss vic k1':>11s} {'miss vic k2-6':>13s} "
              f"{'q vic k2-6':>10s} {'vieta kN':>8s} {'contatti':>8s} {'ep moto':>7s} {'cic moto':>8s} {'infeas%':>7s}")
        b = E.get("none", {})
        for LC, D in E.items():
            L = list(D.values())
            dt = [D[k]["t_goal"] - b[k]["t_goal"] for k in D if k in b and D[k]["reached"] and b[k]["reached"]]
            c = sum(e["_c"] for e in L); q = np.mean([v for e in L for v in e["_q"]])
            mov = [sum(1 for x in e.get("coll_events", []) if x["v_robot"] > 0.05) for e in L]
            t = tot.setdefault(LC, [0, 0, 0.0, 0]); t[0] += sum(x > 0 for x in mov); t[1] += len(L)
            inf = 100 * sum(e["n_infeasible"] for e in L) / sum(e["n_cycles"] for e in L)
            print(f"  {LC:7s} {len(L):3d} {100 * np.mean([e['reached'] for e in L]):4.0f}% "
                  f"{np.mean([e['t_goal'] for e in L if e['reached']]):7.1f} {(np.mean(dt) if dt else np.nan):+6.1f} "
                  f"{100 * c[0, 1] / max(c[0, 0], 1):10.2f}% {100 * c[1, 1] / max(c[1, 0], 1):12.2f}% {q:10.2f} "
                  f"{np.mean([e['forb_mpc_kN_mean'] for e in L]):8.2f} {sum(e['coll_steps'] for e in L):8d} "
                  f"{sum(x > 0 for x in mov):7d} {sum(mov):8d} {inf:7.2f}")
    print("\n  episodi con contatto in moto, 3 scene:", {k: f"{v[0]}/{v[1]}" for k, v in tot.items()})
print("\nalpha1 = 1.67% (vicini k=1, garanzia); target k>=2 = 10%")

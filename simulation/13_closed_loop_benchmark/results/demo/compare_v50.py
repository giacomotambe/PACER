"""Confronto v50 (rev. 2026-11-23, §3s): configurazione finale (static a k>=2, A, AWAY senza escape), calibratore
a k=1 = mfbet / mxbet delta/G (mxg) / mxbet delta intero ai vicini (mxf), D_cal shyB / shyF. Riferimento mfbet_B.
Per parte e scena: goal, t_goal e delta, q e miss vicini k=1 (alpha1 = 1.67%), miss vicini k=2..6, area vietata k=N,
contatti, episodi e cicli con contatto in moto, infeasible. Uso: python results/demo/compare_v50.py"""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
VS = ("mfbet_B", "mxg_B", "mxf_B", "mfbet_F", "mxg_F", "mxf_F")
for part in ("stress", "norm"):
    tot = {}
    print(f"\n################ {part} ################")
    for S in ("crossing", "sidewalk", "open"):
        E = {}
        for V in VS:
            p = os.path.join(R, f"episodes_v50_{part}_{V}_{S}.jsonl")
            if not os.path.exists(p) or os.path.getsize(p) == 0:
                continue
            D = {}
            for l in open(p):
                e = json.loads(l)
                c = np.zeros((2, 2)); q1 = []
                for r in e.pop("score_log", None) or []:
                    if r[3] > 0 and r[4] == 1 and r[5] < 2.5:
                        i = 0 if r[0] == 1 else 1
                        c[i, 0] += 1; c[i, 1] += r[2] > r[3]
                        if i == 0: q1.append(r[3])
                e["_c"], e["_q1"] = c, q1
                D[(e["n_peds"], e["seed"])] = e
            E[V] = D
        if not E:
            continue
        ref = E.get("mfbet_B")
        print(f"\n=== {S} ===")
        print(f"  {'k=1':8s} {'n':>3s} {'goal':>5s} {'t_goal':>7s} {'dt':>6s} {'q vic k1':>8s} {'miss vic k1':>11s} "
              f"{'miss vic k2-6':>13s} {'vieta kN':>8s} {'contatti':>8s} {'ep moto':>7s} {'cic moto':>8s} {'infeas%':>7s}")
        for V, D in E.items():
            L = list(D.values())
            c = sum(e["_c"] for e in L)
            tg = [e["t_goal"] for e in L if e.get("reached")]
            dt = ""
            if ref is not None:
                ks = [k for k in D if k in ref and D[k].get("reached") and ref[k].get("reached")]
                dt = f"{np.mean([D[k]['t_goal'] - ref[k]['t_goal'] for k in ks]):+6.1f}" if ks else ""
            mov = [sum(1 for x in e.get("coll_events", []) if x["v_robot"] > 0.05) for e in L]
            t = tot.setdefault(V, [0, 0]); t[0] += sum(m > 0 for m in mov); t[1] += len(L)
            inf = 100 * sum(e["n_infeasible"] for e in L) / sum(e["n_cycles"] for e in L)
            print(f"  {V:8s} {len(L):3d} {100*len(tg)/len(L):4.0f}% {np.mean(tg):7.1f} {dt:>6s} "
                  f"{np.mean([q for e in L for q in e['_q1']]):8.2f} {100*c[0,1]/max(c[0,0],1):10.2f}% "
                  f"{100*c[1,1]/max(c[1,0],1):12.2f}% {np.mean([e['forb_mpc_kN_mean'] for e in L]):8.2f} "
                  f"{sum(e['coll_steps'] for e in L):8d} {sum(m > 0 for m in mov):7d} {sum(mov):8d} {inf:7.2f}")
    print("\n  episodi con contatto in moto, 3 scene:", {k: f"{v[0]}/{v[1]}" for k, v in tot.items()})
print("\nalpha1 = 1.67% (vicini k=1, garanzia); target k>=2 = 10%")

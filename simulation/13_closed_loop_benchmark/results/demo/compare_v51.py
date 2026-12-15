"""Confronto v51 (rev. 2026-11-24, resoconto): metodi col controllore finale, stessi seed, tempi online.
Uso: python results/demo/compare_v51.py  -> stampa tabelle e scrive results/demo/v51_summary.json"""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ORDER = ["none", "static", "aci", "pid", "kl", "mstatic", "mbet", "mxbet"]
LABEL = {"mxbet": "nuovo standard"}
out = {}
for part in ("norm", "stress"):
    print(f"\n################ {part} ################")
    for S in ("crossing", "sidewalk", "open"):
        E = {}
        for grp in ("base", "std"):
            p = os.path.join(R, f"episodes_v51_{part}_{grp}_{S}.jsonl")
            if not os.path.exists(p) or os.path.getsize(p) == 0:
                continue
            for l in open(p):
                e = json.loads(l)
                c = np.zeros(2); ca = np.zeros(2)
                for r in e.pop("score_log", None) or []:
                    if r[0] == 1 and r[3] > 0 and r[4] == 1:
                        ca += (1, r[2] > r[3])
                        if r[5] < 2.5:
                            c += (1, r[2] > r[3])
                e["_c"], e["_ca"] = c, ca
                E.setdefault(e["method"], {})[(e["n_peds"], e["seed"])] = e
        if not E:
            continue
        ref = E.get("mxbet")
        print(f"\n=== {S} ===")
        print(f"  {'metodo':8s} {'n':>3s} {'goal':>5s} {'t_goal':>7s} {'dt':>6s} {'miss k1 vic':>11s} {'miss k1 att':>11s} "
              f"{'area k1':>7s} {'vieta kN':>8s} {'contatti':>8s} {'ep moto':>7s} {'infeas%':>7s} "
              f"{'pred ms':>7s} {'cal ms':>7s} {'mpc ms':>7s} {'mpc max':>7s}")
        for m in ORDER:
            if m not in E:
                continue
            D = E[m]; L = list(D.values())
            tg = [e["t_goal"] for e in L if e.get("reached")]
            dt = np.nan
            if ref is not None and m != "mxbet":
                ks = [k for k in D if k in ref and D[k].get("reached") and ref[k].get("reached")]
                dt = float(np.mean([D[k]["t_goal"] - ref[k]["t_goal"] for k in ks])) if ks else np.nan
            c = sum(e["_c"] for e in L); ca = sum(e["_ca"] for e in L)
            nc = sum(e["n_cycles"] for e in L)
            mov = sum(1 for e in L if any(x["v_robot"] > 0.05 for x in e.get("coll_events", [])))
            row = dict(n=len(L), goal=100 * len(tg) / len(L), t_goal=float(np.mean(tg)) if tg else np.nan, dt=dt,
                       miss_near=100 * c[1] / max(c[0], 1), miss_act=100 * ca[1] / max(ca[0], 1),
                       area_k1=float(np.mean([e["area_k1_mean"] for e in L])),
                       forb_kN=float(np.mean([e["forb_mpc_kN_mean"] for e in L])),
                       contacts=int(sum(e["coll_steps"] for e in L)), ep_moving=mov,
                       infeas=100 * sum(e["n_infeasible"] for e in L) / nc,
                       pred_ms=1e3 * sum(e.get("pred_s", np.nan) for e in L) / nc,
                       cal_ms=1e3 * sum(e.get("cal_s", np.nan) for e in L) / nc,
                       cal_max_ms=1e3 * max(e.get("cal_max_s", np.nan) for e in L),
                       mpc_ms=1e3 * sum(e["solve_s"] for e in L) / nc,
                       mpc_max_ms=1e3 * max(e["solve_max_s"] for e in L),
                       pred_max_ms=1e3 * max(e.get("pred_max_s", np.nan) for e in L),
                       peds_per_cycle=sum(e.get("pred_calls", 0) for e in L) / nc)
            out.setdefault(part, {}).setdefault(S, {})[m] = row
            print(f"  {LABEL.get(m, m)[:8]:8s} {row['n']:3d} {row['goal']:4.0f}% {row['t_goal']:7.1f} {row['dt']:+6.1f} "
                  f"{row['miss_near']:10.2f}% {row['miss_act']:10.2f}% {row['area_k1']:7.2f} {row['forb_kN']:8.2f} "
                  f"{row['contacts']:8d} {mov:7d} {row['infeas']:7.2f} {row['pred_ms']:7.1f} {row['cal_ms']:7.2f} "
                  f"{row['mpc_ms']:7.1f} {row['mpc_max_ms']:7.0f}")
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "v51_summary.json"), "w"), indent=1)
print("\nalpha1 = 1.67%; dt = differenza a coppie col nuovo standard (negativo = piu' veloce)")

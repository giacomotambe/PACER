"""Stress test v61 (rev. 2026-11-26): pedoni non reattivi con cambi d'obiettivo (ERRATIC 0.05), muri
corretti. Standard, solo occupazione, v60 + selettore. Uso: python perf_v61.py"""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CFG = [("standard", "v61stress_std"), ("solo occupazione", "v61stress_occ"), ("v60 + selettore", "v61stress_v60")]
out = {}
for S in ("crossing", "sidewalk", "open"):
    print(f"\n=== {S}, stress (non reattivi + ERRATIC 0.05)")
    print(f"  {'':17s} {'goal':>5s} {'t_goal':>6s} {'fermo%':>6s} {'ep cont':>7s} {'ep moto':>7s} {'v max':>5s} {'min d p5':>8s} "
          f"{'cop k1':>6s} {'infeas':>6s} {'stop sic':>8s} {'solve med':>9s} {'erratic':>7s}")
    for lab, t in CFG:
        p = os.path.join(R, f"episodes_{t}_nonreact_{S}.jsonl")
        if not os.path.exists(p):
            continue
        L = [e for e in map(json.loads, open(p)) if e["method"] == "mxbet"]
        nc = sum(e["n_cycles"] for e in L)
        tg = [e["t_goal"] for e in L if e.get("reached")]
        ev = [x for e in L for x in e.get("coll_events", []) if x["v_robot"] > 0.05]
        per = [1e3 * e["solve_s"] / e["n_cycles"] for e in L]
        row = dict(goal=100 * len(tg) / len(L), t=float(np.mean(tg)), stop=100 * sum(e["n_stopped"] for e in L) / nc,
                   ep_c=sum(e["coll_steps"] > 0 for e in L), ep_m=sum(e.get("coll_moving", 0) > 0 for e in L),
                   vmax=max([x["v_robot"] for x in ev], default=0.0),
                   p5=float(np.percentile([e["min_dist"] for e in L], 5)),
                   cov=1 - sum(e["k1_active_miss"] for e in L) / max(sum(e["k1_active_n"] for e in L), 1),
                   inf=sum(e["n_infeasible"] for e in L), es=sum(e.get("estop_events", 0) for e in L),
                   solve=float(np.median(per)), err=L[0].get("erratic"))
        out.setdefault(S, {})[lab] = row
        print(f"  {lab:17s} {row['goal']:4.0f}% {row['t']:6.1f} {row['stop']:6.1f} {row['ep_c']:7d} {row['ep_m']:7d} {row['vmax']:5.2f} "
              f"{row['p5']:8.2f} {row['cov']:6.3f} {row['inf']:6d} {row['es']:8d} {row['solve']:7.0f}ms {row['err']!s:>7s}")
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "perf_v61.json"), "w"), indent=1)

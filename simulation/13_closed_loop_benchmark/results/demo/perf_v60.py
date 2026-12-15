"""Prestazioni complete di v60 (rev. 2026-11-26) contro standard e v53: copertura k=1, area della
regione vietata, tempo al goal, tempo di calcolo MPC, cicli non ottimi, stop di sicurezza, contatti.
Uso: python perf_v60.py"""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CFG = {"norm": [("standard", "v51_norm_std"), ("occupazione v53", "v53_occ60_norm"), ("v60", "v60occAG_norm"),
                ("v60 + selettore", "v60lanesAG_norm")],
       "nonreact": [("standard", "v52_nonreact"), ("occupazione v53", "v53_occ60_nonreact"), ("v60", "v60occAG_nonreact"),
                    ("v60 + selettore", "v60lanesAG_nonreact")]}
out = {}
for mode, cfgs in CFG.items():
    for S in ("crossing", "sidewalk", "open"):
        print(f"\n=== {S}, {'reattivi' if mode == 'norm' else 'non reattivi'}")
        print(f"  {'':16s} {'cop k1':>6s} {'area k1':>7s} {'regione MPC':>11s} {'t_goal':>6s} {'fermo%':>6s} {'solve med':>9s} "
              f"{'solve max':>9s} {'non ott.%':>9s} {'infeas.':>7s} {'stop sic.':>9s} {'ep moto':>7s}")
        for lab, t in cfgs:
            p = os.path.join(R, f"episodes_{t}_{S}.jsonl")
            L = [e for e in map(json.loads, open(p)) if e["method"] == "mxbet"]
            nc = sum(e["n_cycles"] for e in L)
            cov = 1 - sum(e["k1_active_miss"] for e in L) / max(sum(e["k1_active_n"] for e in L), 1)
            row = dict(cov=cov, area=np.mean([e["area_k1_mean"] for e in L]), forb=np.mean([e["forb_mpc_k1_mean"] for e in L]),
                       t=np.mean([e["t_goal"] for e in L if e.get("reached")]), stop=100 * sum(e["n_stopped"] for e in L) / nc,
                       solve=1e3 * sum(e["solve_s"] for e in L) / nc, solve_max=1e3 * max(e["solve_max_s"] for e in L),
                       nonopt=100 * (1 - sum(e["n_optimal"] for e in L) / nc),
                       infeas=sum(e["n_infeasible"] for e in L), estop=sum(e.get("estop_events", 0) for e in L),
                       ep_m=sum(1 for e in L if e.get("coll_moving", 0) > 0))
            out.setdefault(f"{S}_{mode}", {})[lab] = row
            print(f"  {lab:16s} {row['cov']:6.3f} {row['area']:7.2f} {row['forb']:11.2f} {row['t']:6.1f} {row['stop']:6.1f} "
                  f"{row['solve']:7.0f}ms {row['solve_max']:7.0f}ms {row['nonopt']:8.1f}% {row['infeas']:7d} {row['estop']:9d} {row['ep_m']:7d}")
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "perf_v60.json"), "w"), indent=1)

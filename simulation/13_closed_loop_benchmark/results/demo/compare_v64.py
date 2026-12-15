"""v64 (rev. 2026-11-30): metodi del paper (none, aci, pid, mxbet) con lo standard e con la versione
candidata (solo occupazione + limite mirato), normali e stress. Uso: python compare_v64.py"""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
out = {}
for cond, tags in (("normali (reattivi)", ("v64std_norm", "v64new_norm")),
                   ("stress (non reattivi + ERRATIC)", ("v64stress_std_nonreact", "v64stress_new_nonreact"))):
    for S in ("crossing", "sidewalk", "open"):
        print(f"\n=== {cond}, {S}")
        print(f"  {'metodo':7s} {'versione':9s} {'n':>3s} {'t_goal':>6s} {'fermo%':>6s} {'ep cont':>7s} {'ep moto':>7s} "
              f"{'>0.5 m/s':>8s} {'verso p.':>8s} {'miss k1%':>8s} {'area k1':>7s} {'min d p5':>8s}")
        for m in ("none", "aci", "pid", "mxbet"):
            for lab, t in zip(("standard", "candidato"), tags):
                p = os.path.join(R, f"episodes_{t}_{S}.jsonl")
                if not os.path.exists(p):
                    continue
                L = [e for e in map(json.loads, open(p)) if e["method"] == m]
                if not L:
                    continue
                nc = sum(e["n_cycles"] for e in L); tg = [e["t_goal"] for e in L if e.get("reached")]
                ev = [x for e in L for x in e.get("coll_events", []) if x["v_robot"] > 0.05]
                row = dict(n=len(L), t=float(np.mean(tg)) if tg else float("nan"),
                           stop=100 * sum(e["n_stopped"] for e in L) / nc, epc=sum(e["coll_steps"] > 0 for e in L),
                           epm=sum(e.get("coll_moving", 0) > 0 for e in L), fast=sum(1 for x in ev if x["v_robot"] > 0.5),
                           tow=sum(1 for x in ev if x.get("close_robot", 0) > 0.05),
                           miss=100 * sum(e["k1_active_miss"] for e in L) / max(sum(e["k1_active_n"] for e in L), 1),
                           area=float(np.mean([e["area_k1_mean"] for e in L])),
                           p5=float(np.percentile([e["min_dist"] for e in L], 5)), goal=100 * len(tg) / len(L))
                out.setdefault(f"{cond}|{S}", {})[f"{m}|{lab}"] = row
                print(f"  {m:7s} {lab:9s} {row['n']:3d} {row['t']:6.1f} {row['stop']:6.1f} {row['epc']:7d} {row['epm']:7d} "
                      f"{row['fast']:8d} {row['tow']:8d} {row['miss']:8.2f} {row['area']:7.2f} {row['p5']:8.2f}"
                      + ("" if row["goal"] == 100 else f"  goal {row['goal']:.0f}%"))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "v64_summary.json"), "w"), indent=1)

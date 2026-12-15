"""v42 (ripiego irrisolvibile = violazione minima) contro v43 (= frenata massima), stress, stessi seed
(rev. 2026-11-20, nota §3s). Uso: python results/demo/compare_v42_v43.py"""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

def load(fn):
    out = {}
    p = os.path.join(R, fn)
    if os.path.exists(p):
        for l in open(p):
            e = json.loads(l); e.pop("score_log", None); out[(e["method"], e["seed"])] = e
    return out

for S in ("crossing", "sidewalk", "open"):
    a, b = load(f"episodes_v42_diag_{S}.jsonl"), load(f"episodes_v43_ib_{S}.jsonl")
    keys = sorted(set(a) & set(b))
    if not keys: continue
    print(f"\n=== {S} ({len(keys)} coppie) ===   v42 -> v43")
    for m in sorted({k[0] for k in keys}):
        K = [k for k in keys if k[0] == m]
        f = lambda D, fn: fn([D[k] for k in K])
        ep = lambda A: sum(e["coll_moving"] > 0 for e in A)
        cyc = lambda A: sum(e["coll_moving"] for e in A)
        tot = lambda A: sum(e["coll_steps"] for e in A)
        goal = lambda A: 100 * np.mean([e["reached"] for e in A])
        both = [k for k in K if a[k]["reached"] and b[k]["reached"]]
        dt = np.mean([b[k]["t_goal"] - a[k]["t_goal"] for k in both]) if both else np.nan
        inf = lambda A: 100 * sum(e["n_infeasible"] for e in A) / max(sum(e["n_cycles"] for e in A), 1)
        vs = [c["v_robot"] for k in K for c in b[k].get("coll_events", []) if c["v_robot"] > 0.05]
        print(f" {m:6s} episodi con contatto in moto {f(a, ep):2d} -> {f(b, ep):2d} | cicli {f(a, cyc):2d} -> {f(b, cyc):2d} | "
              f"contatti totali {f(a, tot)} -> {f(b, tot)} | goal {f(a, goal):.0f}% -> {f(b, goal):.0f}% | "
              f"t_goal a coppie {dt:+.1f} s | irrisolvibile {f(a, inf):.2f}% -> {f(b, inf):.2f}% | v_robot ai contatti v43 {np.round(vs, 2).tolist()}")

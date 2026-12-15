"""MPC v2 veloce (v20) contro MPC v2 originale (v19 soc0), stessi seed (rev. 2026-11-18, nota §3s).
Uso: python results/demo/speed_compare_v20.py [tag ...]   (default: v19_soc0 v20 v21)"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from safety_compare_v17 import load, f   # noqa: E402

TAGS = sys.argv[1:] or ["v19_soc0", "v20", "v21"]
for S in [s for s in ("crossing", "sidewalk", "open")
          if all(os.path.exists(os.path.join("results", f"episodes_{t}_{s}.jsonl")) for t in TAGS)]:
    Es = [load(f"episodes_{t}_{S}.jsonl") for t in TAGS]
    print(f"\n=== {S} === colonne: " + " | ".join(TAGS))
    for n in sorted({e["n_peds"] for e in Es[0]}):
        sel = [[e for e in E if e["n_peds"] == n] for E in Es]
        seeds = set.intersection(*[{e["seed"] for e in A} for A in sel])
        sel = [[e for e in A if e["seed"] in seeds] for A in sel]
        rows = []
        for A in sel:
            cyc = sum(e["n_cycles"] for e in A)
            rows.append([
                1e3 * sum(e["solve_s"] for e in A) / cyc,
                1e3 * max(e["solve_max_s"] for e in A),
                100 * sum(e["n_optimal"] for e in A) / cyc,
                100 * sum(e["n_fallback"] + e["n_evasive"] for e in A) / cyc,
                100 * sum(e["n_infeasible"] for e in A) / cyc,
                np.mean([e["estop_events"] if "estop_events" in e else 0 for e in A]) / (cyc * 0.4 / 60 / len(A)),
                sum(e["coll_steps"] for e in A), sum(e.get("coll_moving", 0) for e in A),
                np.mean([e["min_dist"] for e in A]),
                np.mean([e["reached"] for e in A]),
                np.mean([e["t_goal"] for e in A if e["reached"]] or [np.nan])])
        print(f"N={n:2d} ({len(seeds)} ep)")
        for i, (lab, fmt) in enumerate((("solve medio ms", "6.1f"), ("solve max ms", "6.0f"), ("ottimo %", "6.1f"),
                                        ("ripiego %", "6.1f"), ("infattibile %", "6.2f"), ("stop/min", "6.1f"),
                                        ("contatti", "6d"), ("  di cui in moto", "6d"),
                                        ("distanza minima media m", "6.2f"), ("goal", "6.2f"), ("t_goal s", "6.0f"))):
            print(f"   {lab:25s} " + " | ".join(f(r[i], fmt) for r in rows))

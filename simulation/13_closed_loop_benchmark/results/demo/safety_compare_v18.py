"""Confronto MPC v2 (rev. 2026-11-17, nota §3r), stessi seed:
none = v13/v14 senza stop (MPC v1, robot ideale); gcv0 = v17 governatore + stop cv (robot ideale);
v1acc = v18 MPC v1 + governatore + stop cv, robot ad accelerazione limitata;
v2 / v2cv05 = v18 MPC v2 + stop cv a_ped 0 / 0.5, robot ad accelerazione limitata.
Uso: python results/demo/safety_compare_v18.py"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from safety_compare_v17 import load, near_miss, f   # noqa: E402  (load in streaming)

VERS = ["none", "gcv0", "v1acc", "v2", "v2cv05"]


def files(S):
    base = "episodes_v13_mondrian_shy.jsonl" if S == "open" else f"episodes_v14_mondrian_{S}.jsonl"
    return [base, f"episodes_v17_gov_cv0_{S}.jsonl", f"episodes_v18_v1acc_gcv0_{S}.jsonl",
            f"episodes_v18_v2_cv0_{S}.jsonl", f"episodes_v18_v2_cv05_{S}.jsonl"]


for S in ("crossing", "sidewalk", "open"):
    Es = [load(fn) for fn in files(S)]
    print(f"\n=== {S} === colonne: " + " | ".join(VERS))
    for n in sorted({e["n_peds"] for e in Es[0]}):
        for m in ("static", "bet", "mbet"):
            sel = [[e for e in E if e["method"] == m and e["n_peds"] == n] for E in Es]
            seeds = set.intersection(*[{e["seed"] for e in A} for A in sel if A])
            sel = [[e for e in A if e["seed"] in seeds] for A in sel]
            row = {}
            for v, A in zip(VERS, sel):
                if not A:
                    continue
                cyc = sum(e["n_cycles"] for e in A)
                stop = None if v == "none" else np.mean([e.get("estop_events", 0) / (e["n_cycles"] * 0.4 / 60) for e in A])
                coll = sum(e["coll_steps"] for e in A)
                mov = sum(e.get("coll_moving", 0) for e in A) if v != "none" else None
                reach = np.mean([e["reached"] for e in A])
                tg = np.mean([e["t_goal"] for e in A if e["reached"]] or [np.nan])
                inf = 100 * sum(e["n_infeasible"] for e in A) / cyc
                fb = 100 * sum(e["n_fallback"] + e["n_evasive"] for e in A) / cyc
                sm = 1e3 * sum(e["solve_s"] for e in A) / cyc
                sx = 1e3 * max(e.get("solve_max_s", np.nan) for e in A)
                row[v] = (stop, coll, mov, reach, tg, inf, fb, sm, sx, near_miss(A, 6))
            print(f"{m:6s} N={n:2d} ({len(seeds)} ep)")
            for lab, i, fmt in (("stop/min", 0, "5.1f"), ("contatti", 1, "5d"), ("  di cui in moto", 2, "5d"),
                                ("goal", 3, "5.2f"), ("t_goal [s]", 4, "5.0f"), ("infattibili %", 5, "5.1f"),
                                ("ripieghi %", 6, "5.1f"), ("solve medio ms", 7, "5.0f"),
                                ("solve max ms", 8, "5.0f"), ("miss vicini k6 %", 9, "5.1f")):
                print(f"   {lab:17s} " + " | ".join(f(row[v][i], fmt) if v in row else "  ?  " for v in VERS))

"""Costo sociale on/off (run v19, rev. 2026-11-18, nota §3r): MPC v2 + stop cv a_ped 0, mbet.
Uso: python results/demo/social_compare_v19.py"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from safety_compare_v17 import load, f   # noqa: E402

for S in ("crossing", "sidewalk", "open"):
    Es = [load(f"episodes_v19_soc{s}_{S}.jsonl") for s in (0, 1)]
    print(f"\n=== {S} === colonne: sociale off | on")
    for n in sorted({e["n_peds"] for e in Es[0]}):
        sel = [[e for e in E if e["n_peds"] == n] for E in Es]
        seeds = set.intersection(*[{e["seed"] for e in A} for A in sel])
        sel = [[e for e in A if e["seed"] in seeds] for A in sel]
        rows = []
        for A in sel:
            cyc = sum(e["n_cycles"] for e in A)
            mov = sum(e["n_cycles"] - e["n_stopped"] for e in A)
            enc = sum(e["soc_encounters"] for e in A)
            rows.append([
                100 * sum(e["soc_intrusion_cyc"] for e in A) / max(mov, 1),
                100 * sum(e["soc_slow_sum"] for e in A) / max(sum(e["soc_slow_n"] for e in A), 1),
                100 * sum(e["soc_front_cyc"] for e in A) / max(mov, 1),
                100 * sum(e["soc_left_pass"] for e in A) / max(enc, 1),
                np.mean([e["min_dist"] for e in A]),
                np.mean([e["estop_events"] if "estop_events" in e else 0 for e in A]) / (cyc * 0.4 / 60 / len(A)),
                sum(e["coll_steps"] for e in A), sum(e.get("coll_moving", 0) for e in A),
                np.mean([e["reached"] for e in A]),
                np.mean([e["t_goal"] for e in A if e["reached"]] or [np.nan]),
                np.mean([e["path_len"] for e in A]), np.mean([e["turn_abs"] for e in A]),
                1e3 * sum(e["solve_s"] for e in A) / cyc])
        print(f"N={n:2d} ({len(seeds)} ep)")
        for i, (lab, fmt) in enumerate((("intrusioni <1.2m % cicli in moto", "6.1f"), ("rallentamento indotto %", "6.1f"),
                                        ("taglio davanti % cicli in moto", "6.1f"), ("passa a sinistra (destra ok) %", "6.1f"),
                                        ("distanza minima media m", "6.2f"), ("stop/min", "6.1f"), ("contatti", "6d"),
                                        ("  di cui in moto", "6d"), ("goal", "6.2f"), ("t_goal s", "6.0f"),
                                        ("lunghezza percorso m", "6.1f"), ("rotazione totale rad", "6.1f"),
                                        ("solve medio ms", "6.0f"))):
            print(f"   {lab:33s} " + " | ".join(f(r[i], fmt) for r in rows))

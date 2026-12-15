"""Confronto senza stop (v13/v14) / solo stop (v15) / stop + limite di velocita' (v16),
stessi seed (rev. 2026-11-16, nota §3q). Uso: python results/demo/safety_compare.py"""
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from estop_stats import load, near_miss, boot
V = {"crossing": ("episodes_v14_mondrian_crossing.jsonl", "episodes_v15_estop_crossing.jsonl", "episodes_v16_vlim_crossing.jsonl"),
     "sidewalk": ("episodes_v14_mondrian_sidewalk.jsonl", "episodes_v15_estop_sidewalk.jsonl", "episodes_v16_vlim_sidewalk.jsonl"),
     "open": ("episodes_v13_mondrian_shy.jsonl", "episodes_v15_estop_open.jsonl", "episodes_v16_vlim_open.jsonl")}

for S, fs in V.items():
    Es = [load(f) for f in fs]
    if not Es[2]:
        continue
    print(f"\n=== {S} === (colonne: senza stop | solo stop | stop + limite)")
    print(f"{'metodo':7s} {'N':>3s} | {'stop/min':>23s} | {'stop da miss':>11s} | {'contatti (in moto)':>22s} | {'t_goal [s]':>17s} | v media | miss vicini k1/k6 (v16)")
    for n in sorted({e["n_peds"] for e in Es[2]}):
        for m in ("static", "bet", "mbet"):
            sel = [[e for e in E if e["method"] == m and e["n_peds"] == n] for E in Es]
            if not sel[2]:
                continue
            seeds = {e["seed"] for e in sel[2]}
            sel = [[e for e in A if e["seed"] in seeds] for A in sel]
            rates = []
            for A in sel[1:]:
                mu, lo, hi = boot([e.get("estop_events", 0) / (e["n_cycles"] * 0.4 / 60) for e in A])
                rates.append(f"{mu:4.1f}[{lo:4.1f},{hi:4.1f}]")
            miss = "/".join(str(sum(e.get("estop_miss", 0) for e in A)) for A in sel[1:])
            coll = " | ".join(f"{sum(e['coll_steps'] for e in A)}({sum(e.get('coll_moving', 0) for e in A) if i else '-'})"
                              for i, A in enumerate(sel))
            tg = "/".join(f"{np.mean([e['t_goal'] for e in A if e['reached']] or [np.nan]):.0f}" for A in sel)
            goal = min(np.mean([e["reached"] for e in A]) for A in sel)
            vm = "/".join(f"{np.mean([e['path_len'] / max(e['n_cycles'] * 0.4, 1e-9) for e in A]):.2f}" for A in sel)
            print(f"{m:7s} {n:3d} | {rates[0]} {rates[1]} | {miss:>11s} | {coll:>22s} | {tg:>11s} g{goal:.2f} | {vm} |"
                  f" {near_miss(sel[2], 1):4.1f} / {near_miss(sel[2], 6):4.1f}%")

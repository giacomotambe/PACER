"""Tutti i metodi, controllore finale, sotto stress (run v37: persone non reattive + cambi improvvisi di
obiettivo; rev. 2026-11-20, nota §3s). Uso: python results/demo/methods_compare_v37_stress.py"""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ORDER = ["none", "static", "aci", "pid", "kl", "bet", "mstatic", "mbet", "fbet", "mfbet", "rbet", "mrbet"]


def load(fn):
    p = os.path.join(R, fn)
    out = []
    if os.path.exists(p):
        for l in open(p):
            e = json.loads(l); e.pop("score_log", None); e.pop("trace", None); out.append(e)
    return out


for S in ("crossing", "sidewalk", "open"):
    E = load(f"episodes_v37_stress_{S}.jsonl")
    if not E:
        continue
    meths = [m for m in ORDER if any(e["method"] == m for e in E)]
    print(f"\n=== {S} ===  colonne: " + " | ".join(f"{m:>7s}" for m in meths))
    for n in sorted({e["n_peds"] for e in E}):
        sel = {m: [e for e in E if e["method"] == m and e["n_peds"] == n] for m in meths}
        seeds = set.intersection(*[{e["seed"] for e in A} for A in sel.values() if A])
        sel = {m: sorted([e for e in A if e["seed"] in seeds], key=lambda e: e["seed"]) for m, A in sel.items()}
        ref = sel.get("mbet")
        print(f"N={n:2d} ({len(seeds)} ep)")
        rows = {
            "goal %": lambda A: 100 * np.mean([e["reached"] for e in A]),
            "t_goal s (solo arrivati)": lambda A: np.mean([e["t_goal"] for e in A if e["reached"]] or [np.nan]),
            "t_goal vs mbet, a coppie s": lambda A: (np.mean([a["t_goal"] - b["t_goal"] for a, b in zip(A, ref)
                                                             if a["reached"] and b["reached"]] or [np.nan]) if ref else np.nan),
            "contatti": lambda A: sum(e["coll_steps"] for e in A),
            "  di cui in moto": lambda A: sum(e.get("coll_moving", 0) for e in A),
            "episodi con contatto in moto": lambda A: sum(e.get("coll_moving", 0) > 0 for e in A),
            "distanza minima media m": lambda A: np.mean([e["min_dist"] for e in A]),
            "miss k=1 attive %": lambda A: 100 * sum(e["k1_active_miss"] for e in A) / max(sum(e["k1_active_n"] for e in A), 1),
            "area regione k=1 m2": lambda A: np.mean([e["area_k1_mean"] for e in A]),
            "fermo % cicli": lambda A: 100 * sum(e["n_stopped"] for e in A) / max(sum(e["n_cycles"] for e in A), 1),
            "ripiego %": lambda A: 100 * sum(e["n_fallback"] + e["n_evasive"] for e in A) / max(sum(e["n_cycles"] for e in A), 1),
        }
        for lab, fn in rows.items():
            print(f"   {lab:28s} " + " | ".join(f"{fn(sel[m]):7.2f}" if sel[m] else "      -" for m in meths))

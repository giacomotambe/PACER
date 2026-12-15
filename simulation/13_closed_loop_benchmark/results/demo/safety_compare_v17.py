"""Confronto di tutte le varianti di sicurezza (rev. 2026-11-17, nota §3q), stessi seed:
none = v13/v14 senza stop; rstop = v15 stop radiale; rlim = v16 stop + limite radiale;
gov = v17 solo governatore sulle predizioni; gcv0 / gcv05 = governatore + stop sulla
traiettoria con a_ped 0 / 0.5. Uso: python results/demo/safety_compare_v17.py"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import json
R = os.path.join(os.path.dirname(__file__), "..")
D_NEAR = 2.5


def load(fn):
    """Legge un episodio alla volta e tiene solo i conteggi del miss vicino al robot a k=6
    (gli score_log completi occupano diversi GB)."""
    p = os.path.join(R, fn)
    E = {}
    if not os.path.exists(p):
        return []
    for l in open(p):
        try:
            e = json.loads(l)
        except Exception:
            continue
        nm = nn = 0
        for r in e.pop("score_log", []):
            if r[0] == 6 and r[1] >= 0 and r[4] and r[3] > 0 and r[5] < D_NEAR:
                nn += 1; nm += int(r[2] > r[3])
        e.pop("trace", None)
        e["_nm6"], e["_nn6"] = nm, nn
        E[(e["method"], e["n_peds"], e["seed"])] = e
    return list(E.values())


def near_miss(A, k=6):
    n = sum(e["_nn6"] for e in A)
    return 100 * sum(e["_nm6"] for e in A) / n if n else float("nan")
VERS = ["none", "rstop", "rlim", "gov", "gcv0", "gcv05"]


def files(S):
    base = "episodes_v13_mondrian_shy.jsonl" if S == "open" else f"episodes_v14_mondrian_{S}.jsonl"
    return [base, f"episodes_v15_estop_{S}.jsonl", f"episodes_v16_vlim_{S}.jsonl",
            f"episodes_v17_gov_{S}.jsonl", f"episodes_v17_gov_cv0_{S}.jsonl", f"episodes_v17_gov_cv05_{S}.jsonl"]


def f(x, fmt):
    return "  -  " if x is None or (isinstance(x, float) and np.isnan(x)) else format(x, fmt)


if __name__ == "__main__":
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
                    stop = None if v in ("none", "gov") else np.mean([e.get("estop_events", 0) / (e["n_cycles"] * 0.4 / 60) for e in A])
                    smiss = None if v in ("none", "gov") else sum(e.get("estop_miss", 0) for e in A)
                    coll = sum(e["coll_steps"] for e in A)
                    mov = sum(e.get("coll_moving", 0) for e in A) if v != "none" else None
                    reach = np.mean([e["reached"] for e in A])
                    tg = np.mean([e["t_goal"] for e in A if e["reached"]] or [np.nan])
                    row[v] = (stop, smiss, coll, mov, reach, tg, near_miss(A, 6))
                print(f"{m:6s} N={n:2d} ({len(seeds)} ep)")
                for lab, i, fmt in (("stop/min", 0, "5.1f"), ("stop da miss", 1, "5d"), ("contatti", 2, "5d"),
                                    ("  di cui in moto", 3, "5d"), ("goal", 4, "5.2f"), ("t_goal [s]", 5, "5.0f"),
                                    ("miss vicini k6 %", 6, "5.1f")):
                    print(f"   {lab:17s} " + " | ".join(f(row[v][i], fmt) if v in row else "  ?  " for v in VERS))

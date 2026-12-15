"""ALPHA_LONG 0.05 / 0.1 / 0.2 (run v33_N6, v34_al1, v35_al2; rev. 2026-11-19, nota §3s).
Tempo al goal, contatti, stop, e copertura vicino al robot (persone a < D_NEAR): % di score oltre il
quantile per offset k (k=1: garanzia del Teorema 3, alpha_1 invariato; k>=2: ALPHA_LONG).
Uso: python results/demo/alpha_compare_v35.py"""
import json, os, sys
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(R, ".."))
import common as C                       # noqa: E402

TAGS = [("v33_N6", 0.05), ("v34_al1", 0.1), ("v35_al2", 0.2)]
if len(sys.argv) > 1 and sys.argv[1] == "cov":      # run con log degli score (run_cov_alpha.sh)
    TAGS = [("cov_al05", 0.05), ("cov_al1", 0.1), ("cov_al2", 0.2)]


def load(fn):
    out = []
    p = os.path.join(R, fn)
    if not os.path.exists(p):
        return out
    for l in open(p):
        e = json.loads(l)
        nm = np.zeros(7); nn = np.zeros(7)
        for r in e.pop("score_log", []):
            k = int(r[0])
            if r[1] >= 0 and r[4] and r[3] > 0 and r[5] < C.D_NEAR:
                nn[k] += 1; nm[k] += int(r[2] > r[3])
        e.pop("trace", None)
        e["_nm"], e["_nn"] = nm, nn
        out.append(e)
    return out


for S in ("crossing", "sidewalk", "open"):
    Es = [(t, a, load(f"episodes_{t}_{S}.jsonl")) for t, a in TAGS]
    Es = [x for x in Es if x[2]]
    if not Es:
        continue
    print(f"\n=== {S} === colonne: " + " | ".join(f"ALPHA_LONG {a}" for _, a, _ in Es))
    for n in sorted({e["n_peds"] for e in Es[0][2]}):
        sel = [[e for e in E if e["n_peds"] == n] for _, _, E in Es]
        seeds = set.intersection(*[{e["seed"] for e in A} for A in sel])
        sel = [sorted([e for e in A if e["seed"] in seeds], key=lambda e: e["seed"]) for A in sel]
        print(f"N={n:2d} ({len(seeds)} ep)")
        rows = {
            "t_goal s": [np.mean([e["t_goal"] for e in A if e["reached"]]) for A in sel],
            "  differenza a coppie s": [np.mean([b["t_goal"] - a["t_goal"] for a, b in zip(sel[0], A)]) for A in sel],
            "goal": [np.mean([e["reached"] for e in A]) for A in sel],
            "contatti": [sum(e["coll_steps"] for e in A) for A in sel],
            "  di cui in moto": [sum(e.get("coll_moving", 0) for e in A) for A in sel],
            "distanza minima media m": [np.mean([e["min_dist"] for e in A]) for A in sel],
        }
        rows["miss k=1 (persone attive) %"] = [100 * sum(e["k1_active_miss"] for e in A) / max(sum(e["k1_active_n"] for e in A), 1)
                                               for A in sel]
        for k in (2, 4, 6) if any(e["_nn"].sum() for A in sel for e in A) else ():
            rows[f"miss vicino al robot k={k} %"] = [100 * sum(e["_nm"][k] for e in A) / max(sum(e["_nn"][k] for e in A), 1)
                                                    for A in sel]
        for lab, vals in rows.items():
            print(f"   {lab:30s} " + " | ".join(f"{v:8.2f}" for v in vals))

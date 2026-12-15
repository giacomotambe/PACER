"""v55 (rev. 2026-11-25 sera): taratura del selettore per la folla, confrontata con standard (v51/v52),
solo occupazione (v53) e selettore originale (v54) sugli STESSI episodi (n_peds, seed) dello sweep.
Uso: python compare_v55.py"""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CFG = [("standard", {"norm": "v51_norm_std_{}", "nonreact": "v52_nonreact_{}"}),
       ("occupazione (v53)", {m: "v53_occ60_" + m + "_{}" for m in ("norm", "nonreact")}),
       ("selettore orig. (v54)", {m: "v54_strat_" + m + "_{}" for m in ("norm", "nonreact")}),
       ("veloce, non tarato", {m: "v55f_" + m + "_{}" for m in ("norm", "nonreact")}),
       ("B tau1.5 r0.9 act0.3", {m: "v55B_" + m + "_{}" for m in ("norm", "nonreact")}),
       ("D tau2.5 r1.2 act0.3", {m: "v55D_" + m + "_{}" for m in ("norm", "nonreact")}),
       ("C tau1.0 r0.9 act1.0", {m: "v55C_" + m + "_{}" for m in ("norm", "nonreact")}),
       ("D + sotto-goal 7.2 s", {m: "v55Dsub_" + m + "_{}" for m in ("norm", "nonreact")}),
       ("corsie fisse (v56)", {m: "v56lanes_" + m + "_{}" for m in ("norm", "nonreact")})]


def load(pat, S):
    p = os.path.join(R, "episodes_" + pat.format(S) + ".jsonl")
    if not os.path.exists(p):
        return None
    return {(e["n_peds"], e["seed"]): e for e in map(json.loads, open(p)) if e["method"] == "mxbet"}


out = {}
for S in ("sidewalk", "open"):
    for mode in ("norm", "nonreact"):
        keys = None
        for _, pats in CFG[3:]:
            d = load(pats[mode], S)
            if d:
                keys = set(d) if keys is None else keys & set(d)
        if not keys:
            continue
        print(f"\n=== {S}, pedoni {'reattivi' if mode == 'norm' else 'che ignorano il robot'} ({len(keys)} episodi comuni)")
        print(f"  {'configurazione':24s} {'goal':>5s} {'t_goal':>7s} {'fermo%':>6s} {'ep cont.fermo':>13s} {'ep moto':>7s} {'min d p5':>8s}")
        for lab, pats in CFG:
            d = load(pats[mode], S)
            if not d or not keys <= set(d):
                continue
            L = [d[k] for k in sorted(keys)]
            tg = [e["t_goal"] for e in L if e.get("reached")]
            row = dict(goal=100 * len(tg) / len(L), t_goal=float(np.mean(tg)) if tg else float("nan"),
                       stopped=100 * sum(e["n_stopped"] for e in L) / sum(e["n_cycles"] for e in L),
                       ep_c=sum(1 for e in L if e["coll_steps"] > 0), ep_m=sum(1 for e in L if e.get("coll_moving", 0) > 0),
                       p5=float(np.percentile([e["min_dist"] for e in L], 5)))
            out.setdefault(f"{S}_{mode}", {})[lab] = row
            print(f"  {lab:24s} {row['goal']:4.0f}% {row['t_goal']:7.1f} {row['stopped']:6.1f} {row['ep_c']:13d} {row['ep_m']:7d} {row['p5']:8.2f}")
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "v55_summary.json"), "w"), indent=1)

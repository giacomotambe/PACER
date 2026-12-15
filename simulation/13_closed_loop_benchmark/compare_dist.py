"""Mondrian per distanza dal robot in closed loop (rev. 2026-11-12, nota §3n).

Confronta static/bet (v11, D_cal robot) con mstatic/mbet raggruppati per distanza
dal robot < D_NEAR all'emissione (v12, D_cal robot, PACER_GROUP=dist). Stessi seed.
I gruppi della tabella si ricavano dalla colonna d_robot dello score_log (indice 5),
quindi valgono per tutti i metodi. Solo pedoni attivi, t_iss >= 0.
Uso: python compare_dist.py [v11.jsonl] [v12.jsonl]
"""
import collections
import json
import os
import sys

import numpy as np

import common as C

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = sys.argv[1:3] or [os.path.join(HERE, "results", "episodes_v11_mondrian_dcal_robot.jsonl"),
                          os.path.join(HERE, "results", "episodes_v12_mondrian_dist.jsonl")]


def main():
    D = collections.defaultdict(list)
    for f, tag in zip(FILES, ("", "_d")):
        for line in open(f):
            e = json.loads(line)
            m = e["method"]
            if (tag == "" and m in ("static", "bet")) or tag == "_d":
                D[(e["n_peds"], m + tag)].append(e)
    methods = ["static", "mstatic_d", "bet", "mbet_d"]
    print("| ped. | metodo | k=1 vicino / lontano % | k=3 vicino / lontano % | k=6 vicino / lontano % "
          "| area k=1 / k=6 [m²] | contatti | ep. con contatto % | infeasible ‰ | t goal [s] |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for n in sorted({n for n, _ in D}):
        for m in methods:
            E = D.get((n, m))
            if not E:
                continue
            R = np.array([r[:6] for e in E for r in e["score_log"] if r[1] >= 0 and r[4] and r[3] > 0], dtype=float)
            cells = []
            for k in (1, 3, 6):
                Rk = R[R[:, 0] == k]
                miss = Rk[:, 2] > Rk[:, 3]
                near = Rk[:, 5] < C.D_NEAR
                cells.append(f"{100 * miss[near].mean():.2f} (n={near.sum()}) / {100 * miss[~near].mean():.2f}")
            cyc = sum(e["n_cycles"] for e in E)
            tg = [e["t_goal"] for e in E if e["reached"]]
            print(f"| {n} | {m} | " + " | ".join(cells) +
                  f" | {np.mean([e['forb_mink_k1_mean'] for e in E]):.2f} / {np.mean([e['forb_mink_kN_mean'] for e in E]):.1f}"
                  f" | {sum(e['coll_steps'] for e in E)} | {100 * np.mean([e['coll_steps'] > 0 for e in E]):.0f}"
                  f" | {1000 * sum(e['n_infeasible'] for e in E) / max(cyc, 1):.1f} | {np.mean(tg):.1f} |")


if __name__ == "__main__":
    main()

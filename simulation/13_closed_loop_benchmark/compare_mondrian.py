"""Confronto marginale vs Mondrian per densita' locale (rev. 2026-11-12, run v10).

Uso: python compare_mondrian.py [file.jsonl]   (prodotto con PACER_SCORE_LOG=1)
Tabella 1, per (pedoni, metodo): miscoverage per score dei pedoni ATTIVI a k=1 e k=6,
complessiva e per gruppo (g0 = isolato, g1 = >=1 vicino entro 2 m nella finestra),
quantili medi per gruppo.
Tabella 2: area vietata k=1/k=6, contatti, episodi con contatto, infeasible, tempo al goal.
"""
import collections
import json
import os
import sys

import numpy as np

import common as C

HERE = os.path.dirname(os.path.abspath(__file__))
F = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results", "episodes_v10_mondrian.jsonl")
METHODS = ["static", "mstatic", "bet", "mbet"]
A1, A6 = C.ALPHA_TOT / C.N_MPC, C.ALPHA_LONG


def main():
    D = collections.defaultdict(list)
    for line in open(F):
        e = json.loads(line)
        D[(e["n_peds"], e["method"])].append(e)
    dens = sorted({n for n, _ in D})

    print(f"Miscoverage per score, pedoni attivi (nominale k=1 {100*A1:.2f}%, k=6 {100*A6:.0f}%)\n")
    print("| ped. | metodo | k=1 tutti | k=1 isolati | k=1 con vicini | k=6 tutti | k=6 isolati | k=6 con vicini "
          "| q1 isol. / con vicini | % attivi con vicini |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for n in dens:
        for m in METHODS:
            E = D.get((n, m))
            if not E:
                continue
            R = np.array([r for e in E for r in e["score_log"] if r[1] >= 0 and r[4] and r[3] > 0], dtype=float)
            cells = []
            for k in (1, 6):
                Rk = R[R[:, 0] == k]
                miss = Rk[:, 2] > Rk[:, 3]
                cells.append(f"{100 * miss.mean():.2f}%")
                for g in (0, 1):
                    mg = Rk[:, -1] == g
                    cells.append(f"{100 * miss[mg].mean():.2f}% (n={mg.sum()})")
            q0 = np.mean([e["q_g0_mean"][0] for e in E])
            q1 = np.mean([e["q_g1_mean"][0] for e in E])
            frac = sum(e["n_active_g1"] for e in E) / max(sum(e["n_active"] for e in E), 1)
            print(f"| {n} | {m} | " + " | ".join(cells) + f" | {q0:.2f} / {q1:.2f} | {100 * frac:.0f}% |")

    print("\n| ped. | metodo | area vietata k=1 [m²] | area k=6 [m²] | contatti | ep. con contatto % "
          "| infeasible ‰ | t goal [s] | goal % |")
    print("|---|---|---|---|---|---|---|---|---|")
    for n in dens:
        for m in METHODS:
            E = D.get((n, m))
            if not E:
                continue
            cyc = sum(e["n_cycles"] for e in E)
            tg = [e["t_goal"] for e in E if e["reached"]]
            print(f"| {n} | {m} | {np.mean([e['forb_mink_k1_mean'] for e in E]):.2f} | "
                  f"{np.mean([e['forb_mink_kN_mean'] for e in E]):.1f} | {sum(e['coll_steps'] for e in E)} | "
                  f"{100 * np.mean([e['coll_steps'] > 0 for e in E]):.0f} | "
                  f"{1000 * sum(e['n_infeasible'] for e in E) / max(cyc, 1):.1f} | "
                  f"{np.mean(tg):.1f} | {100 * np.mean([e['reached'] for e in E]):.0f} |")


if __name__ == "__main__":
    main()

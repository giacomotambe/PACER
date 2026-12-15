"""Diagnostica Mondrian (rev. 2026-11-11): gli score cambiano fra gruppi?

Legge un jsonl prodotto con PACER_SCORE_LOG=1 (righe score_log:
[k, t_iss, score, q_usato, attivo, d_robot, n_vicini_2m, v_ped, v_radiale_verso_robot, sqrt_det_Sigma1])
e, per ogni feature candidata e offset k, stampa per gruppo:
  n, quantile empirico dello score al livello 1-alpha_k, rapporto col quantile marginale
  (stesso flusso) e col quantile D_cal, miscoverage del q effettivamente usato
  (static = quantile D_cal fisso, bet = tracker online marginale) vs alpha_k nominale.
Solo t_iss >= 0 (missione, non warm-up). Gruppi fissati a priori.
Uso: python analyze_groups.py [file.jsonl] [--active]
"""
import collections
import json
import os
import sys

import numpy as np

import common as C

HERE = os.path.dirname(os.path.abspath(__file__))
args = [a for a in sys.argv[1:] if not a.startswith("--")]
F = args[0] if args else os.path.join(HERE, "results", "episodes_v9_scores_by_group.jsonl")
ONLY_ACTIVE = "--active" in sys.argv

ALPHA = {k: (C.ALPHA_TOT / C.N_MPC if k == 1 else C.ALPHA_LONG) for k in range(1, C.N_MPC + 1)}

# gruppi a priori: (nome, colonna, bordi)
FEATS = [
    ("distanza robot [m]", 5, [2.5, 5.0]),
    ("vicini entro 2 m", 6, [0.5, 1.5]),
    ("velocita' [m/s]", 7, [0.8, 1.3]),
    ("v radiale verso robot [m/s]", 8, [-0.3, 0.3]),
]


def label(edges, g):
    lo = "-inf" if g == 0 else f"{edges[g - 1]:g}"
    hi = "inf" if g == len(edges) else f"{edges[g]:g}"
    return f"[{lo},{hi})"


def main():
    dcal = np.load(C.DCAL)
    data = collections.defaultdict(list)        # (method, n_peds) -> righe
    for line in open(F):
        e = json.loads(line)
        rows = [r for r in e["score_log"] if r[1] >= 0 and (r[4] or not ONLY_ACTIVE)]
        data[(e["method"], e["n_peds"])].extend(rows)
    for key in data:
        data[key] = np.array(data[key], dtype=float)
    methods = sorted({m for m, _ in data})
    dens = sorted({n for _, n in data})
    print(f"file: {os.path.basename(F)}  {'solo attivi' if ONLY_ACTIVE else 'tutti i pedoni previsti'}")

    for k in (1, 3, 6):
        a = ALPHA[k]
        qd = float(np.quantile(dcal[f"k{k}"], 1 - a))
        print(f"\n################ k={k}  alpha_k={a:.4f}  q_Dcal={qd:.2f} ################")
        for n in dens:
            Rall = np.concatenate([data[(m, n)] for m in methods if (m, n) in data])
            Rall = Rall[Rall[:, 0] == k]
            qm = float(np.quantile(Rall[:, 2], 1 - a))
            line = f"\n--- {n} pedoni: n={len(Rall)}  q marginale closed-loop={qm:.2f} (x{qm / qd:.2f} D_cal)"
            for m in methods:
                R = data[(m, n)]; R = R[R[:, 0] == k]
                ok = R[:, 3] > 0
                line += f"   miss {m}={100 * np.mean(R[ok, 2] > R[ok, 3]):.2f}%"
            print(line + f"  (nominale {100 * a:.2f}%)")
            for name, col, edges in FEATS:
                g = np.digitize(Rall[:, col], edges)
                print(f"  {name}")
                for gi in range(len(edges) + 1):
                    S = Rall[g == gi]
                    if len(S) < 50:
                        print(f"    {label(edges, gi):12s} n={len(S):6d}  (troppo pochi)")
                        continue
                    qg = float(np.quantile(S[:, 2], 1 - a))
                    s = (f"    {label(edges, gi):12s} n={len(S):6d} ({100 * len(S) / len(Rall):4.1f}%)  "
                         f"q_g={qg:6.2f}  x{qg / qm:4.2f} marg  x{qg / qd:4.2f} Dcal")
                    for m in methods:
                        R = data[(m, n)]; R = R[R[:, 0] == k]
                        gm = np.digitize(R[:, col], edges) == gi
                        ok = gm & (R[:, 3] > 0)
                        if ok.sum():
                            s += f"   miss {m} {100 * np.mean(R[ok, 2] > R[ok, 3]):5.2f}%"
                    print(s)


if __name__ == "__main__":
    main()

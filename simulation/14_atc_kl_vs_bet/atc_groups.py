"""Diagnostica Mondrian su ATC (rev. 2026-11-11).

scores.npz non contiene densita' locale ne' storico osservato: si usano feature note
al tempo di emissione e ricavabili dalla predizione stessa (quindi prevedibili):
  - velocita' prevista  |mu_2 - mu_1| / dt  (dt = 0.4 s)
  - dimensione della Sigma_1: sqrt(det Sigma_1)  (lo score e' gia' normalizzato per Sigma:
    se il predittore e' calibrato in forma, lo score non dovrebbe dipenderne)
Gruppi a terzili calcolati su D_cal (fissati prima di guardare il test).
Per gruppo: quantile del test e di D_cal a 1-alpha, miscoverage di static e BET marginali
(calibrati su tutto D_cal) e di static/BET Mondrian (calibrati sul D_cal del gruppo).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from atc_kl_vs_bet import run  # noqa: E402

DT = 0.4


def main():
    d = np.load(os.path.join(HERE, "..", "data_raw_atc", "scores.npz"))
    Rc, Rt, Sc, St, Mt = d["R_cal"], d["R_test"], d["S_cal"], d["S_test"], d["Mu_test"]
    for alpha in (0.1, 0.05):
        for k in (1, 4):
            rc, rt = Rc[:, k - 1], Rt[:, k - 1]
            okc = np.isfinite(rc)
            feats = {"sqrt det Sigma_1": (np.sqrt(np.abs(np.linalg.det(Sc[:, 0])))[okc],
                                          np.sqrt(np.abs(np.linalg.det(St[:, 0]))))}
            # velocita' prevista: disponibile solo sul test (Mu_cal non salvato) -> terzili del test
            # (feature del solo input, non dello score: la scelta dei bordi non guarda le etichette)
            feats["v prevista [m/s]"] = (None, np.linalg.norm(Mt[:, 1] - Mt[:, 0], axis=1) / DT)
            rc = rc[okc]
            q_marg = {m: run(m, rc, rt, alpha) for m in ("static", "bet")}
            print(f"\n=== alpha={alpha} k={k}: test n={len(rt)}  miss static={100*np.mean(rt > q_marg['static']):.1f}%"
                  f"  bet={100*np.mean(rt > q_marg['bet']):.1f}%")
            for name, (fc, ft) in feats.items():
                edges = np.quantile(fc if fc is not None else ft, [1 / 3, 2 / 3])
                gt = np.digitize(ft, edges)
                gc = np.digitize(fc, edges) if fc is not None else None
                print(f"  {name}  bordi {np.round(edges, 4).tolist()}")
                for g in range(3):
                    m = gt == g
                    s = (f"    g{g}: n_test={m.sum():5d}  q_test={np.quantile(rt[m], 1 - alpha):5.2f}"
                         f"  miss marg: static {100*np.mean(rt[m] > q_marg['static'][m]):5.1f}%"
                         f"  bet {100*np.mean(rt[m] > q_marg['bet'][m]):5.1f}%")
                    if gc is not None:
                        rcg = rc[gc == g]
                        s += f"   | q_Dcal_g={np.quantile(rcg, 1 - alpha):5.2f} (n={len(rcg)})"
                        for meth in ("static", "bet"):
                            qg = run(meth, rcg, rt[m], alpha)
                            s += f"  mondrian {meth} {100*np.mean(rt[m] > qg):5.1f}%"
                    print(s)


if __name__ == "__main__":
    main()

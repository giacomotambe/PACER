"""KL-TUPAC vs BET-TUPAC (vs static, ACI, conformal PID) sullo stream ATC reale (rev. 2026-11-05).

Riusa data_raw_atc/scores.npz (stesso predittore, D_cal e stream di test delle
Tab. IV/VI del paper): nessuna nuova inferenza, cambia solo il calibratore.
Le finestre di test sono NON sovrapposte (stride 20 > H), uno score per
evento: ogni score matura prima della finestra successiva, quindi basta un
tracker per offset (nessun interleaving).

Per ogni offset k e livello alpha: miscoverage online sul test, quantile e area
media (pi q^2 sqrt(det Sigma)), miscoverage peggiore su blocchi di 200 eventi,
frazione di istanti con q sotto il quantile (1-alpha) dello stream di test
(proxy di r*).
Uso: python atc_kl_vs_bet.py   -> results_atc_kl_vs_bet.json + tabella markdown
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "13_closed_loop_benchmark"))
import common  # noqa: E402,F401  (sys.path per quantile_tupac)
from trackers import ACI, PID, Static, _BetPhase, _KLPhase  # noqa: E402
from quantile_tupac import HFunction  # noqa: E402

DELTA = 0.1
ALPHAS = (0.1, 0.05)
KS = (1, 4, 8, 12)
BLOCK = 200


def run(method, rcal, rtest, alpha):
    if method == "static":
        tr = Static(rcal, alpha)
        qf, add = (lambda: tr.q()), (lambda r: None)
    elif method == "aci":
        tr = ACI(rcal, alpha)
        qf, add = (lambda: tr.q()), (lambda r: tr.update(0, [r]))
    elif method == "pid":
        tr = PID(rcal, alpha)
        qf, add = (lambda: tr.q()), (lambda r: tr.update(0, [r]))
    elif method == "kl":
        tr = _KLPhase(rcal, alpha, DELTA, HFunction("heavy_tail"))
        qf, add = (lambda: tr._q), tr.add
    else:
        grid = np.linspace(0.0, 2.0 * float(np.quantile(rcal, 0.999)), 800)
        tr = _BetPhase(rcal, alpha, DELTA, grid)
        qf, add = (lambda: tr._q), (lambda r: tr.add_batch(np.array([r])))
    qs = np.empty(len(rtest))
    for i, r in enumerate(rtest):
        qs[i] = qf()
        add(float(r))
    return qs


def main():
    d = np.load(os.path.join(HERE, "..", "data_raw_atc", "scores.npz"))
    Rc, Rt, St = d["R_cal"], d["R_test"], d["S_test"]
    out, rows = {}, []
    for alpha in ALPHAS:
        for k in KS:
            rc, rt = Rc[:, k - 1], Rt[:, k - 1]
            rc = rc[np.isfinite(rc)]
            sq = np.sqrt(np.abs(np.linalg.det(St[:, k - 1])))
            rstar = float(np.quantile(rt, 1 - alpha))
            for m in ("static", "aci", "pid", "kl", "bet"):
                qs = run(m, rc, rt, alpha)
                miss = (rt > qs).astype(float)
                nb = len(rt) // BLOCK
                blk = miss[: nb * BLOCK].reshape(nb, BLOCK).mean(1)
                res = dict(alpha=alpha, k=k, method=m,
                           miscov=float(miss.mean()),
                           worst_block_miscov=float(blk.max()),
                           q_mean=float(np.mean(qs)), q_final=float(qs[-1]),
                           area_mean=float(np.mean(math.pi * qs ** 2 * sq)),
                           frac_below_rstar=float(np.mean(qs < rstar)),
                           rstar_proxy=rstar)
                out[f"{alpha}_{k}_{m}"] = res
                rows.append(res)
                print(f"a={alpha} k={k:2d} {m:6s} miss={res['miscov']:.3f} "
                      f"worst200={res['worst_block_miscov']:.3f} q={res['q_mean']:.2f} "
                      f"area={res['area_mean']:.3f} below_r*={res['frac_below_rstar']:.2f}", flush=True)
    with open(os.path.join(HERE, "results_atc_kl_vs_bet.json"), "w") as f:
        json.dump(out, f, indent=1)
    lines = ["| α | k | metodo | miscoverage | peggior blocco 200 | q̂ medio | area media [m²] | % tempo q̂ < r* |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['alpha']} | {r['k']} | {r['method']} | {100*r['miscov']:.1f}% | "
                     f"{100*r['worst_block_miscov']:.1f}% | {r['q_mean']:.2f} | {r['area_mean']:.3f} | "
                     f"{100*r['frac_below_rstar']:.0f}% |")
    with open(os.path.join(HERE, "results_atc_kl_vs_bet.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

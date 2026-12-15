"""Limite di efficienza del calibratore anytime per i vicini a k=1 (rev. 2026-11-23, §3s).
Con puntata ottima a posteriori (oracolo), la ricchezza al candidato r dopo n osservazioni e' circa
exp(n KL(p(r) || 1-alpha)), p(r) = copertura di r. Il q piu' piccolo certificabile con confidenza delta e' il minimo r
con n KL(p_hat(r) || 1-alpha) >= log(1/delta). Nessun test a scommesse fa meglio (a meno di termini lenti).
Si calcola sul pool D_cal dei vicini per n reale e per n moltiplicato (stessa distribuzione)."""
import math, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
A1 = 0.1 / 6

def kl(p, q):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))

for tag in ("shyB_crossing", "shyB_sidewalk", "shyB"):
    dg = np.load(os.path.join(R, f"dcal_groups_{tag}.npz"))
    pn = np.sort(np.asarray(dg["k1"])[np.asarray(dg["d1"]) < 2.5])
    r = np.linspace(np.quantile(pn, 0.9), np.quantile(pn, 0.9995), 2000)
    p = np.searchsorted(pn, r, side="right") / len(pn)
    qd = np.quantile(pn, 1 - A1)
    out = []
    for mult in (1, 3, 10, 30):
        n = len(pn) * mult
        for d in (0.05, 0.1):
            ok = (p > 1 - A1) & (n * kl(p, 1 - A1) >= math.log(1 / d))
            qo = r[np.argmax(ok)] if ok.any() else math.inf
            out.append(f"n x{mult:<2d} delta {d:.2f}: q* {qo:.2f} ({(qo / qd) ** 2:.2f}x area)")
    print(f"{tag} vicini k=1: n={len(pn)}, quantile D_cal {qd:.2f}\n   " + "\n   ".join(out))

"""Prova offline dell'adattamento a un cambio di comportamento (rev. 2026-11-20, nota §3s).
Flusso di score del gruppo 'vicini' a k=1 (D_cal shy_sidewalk): 2000 cicli normali, poi 1500 cicli
con score moltiplicati per SHIFT (persone piu' imprevedibili), poi 1500 di nuovo normali.
Batch di 3 score per ciclo. Misura il miss per finestra e il quantile.
Uso: python results/demo/shift_test_fbet.py [SHIFT]"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, ROOT)
os.environ.setdefault("PACER_DCAL", "shy_sidewalk")
import common as C                                          # noqa: E402
import trackers_fast as TF                                  # noqa: E402
from trackers import ACI, PID, Static, Interleaved          # noqa: E402

SHIFT = float(sys.argv[1]) if len(sys.argv) > 1 else 1.3
dg = np.load(C.DCAL_GROUPS)
k = 1
gk = (np.asarray(dg[f"d{k}"]) < C.D_NEAR).astype(int)
pool = np.asarray(dg[f"k{k}"])[gk == 1]                    # vicini al robot
alpha = C.ALPHA_TOT / C.N_MPC
delta = C.DELTA * C.N_MPC / C.N_GROUPS                     # come SPLIT=front, per gruppo
grid = np.linspace(0.0, 2.0 * float(np.quantile(pool, 0.999)), 800)
rng = np.random.default_rng(0)
T1, T2, T3, B = 2000, 1500, 1500, 3
segs = [(T1, 1.0), (T2, SHIFT), (T3, 1.0)]


def make(name):
    r = np.random.default_rng(1)
    if name == "static": return Static(pool, alpha)
    if name == "aci": return ACI(pool, alpha)
    if name == "pid": return PID(pool, alpha)
    if name == "bet": return Interleaved("bet", pool, alpha, delta, k, C.N_MPC, r, grid=grid)
    if name.startswith("rbet"):
        kw = dict(x.split("=") for x in name.split(":")[1:]) if ":" in name else {}
        return TF.RestartBet(pool, alpha, delta, k, C.N_MPC, r, grid=grid, **{a: float(b) for a, b in kw.items()})
    _, cap, lam = name.split("_")
    return TF.FastInterleaved(pool, alpha, delta, k, C.N_MPC, r, grid=grid, cap=float(cap), lam=float(lam))


stream = []
for T, s in segs:
    for _ in range(T):
        stream.append(rng.choice(pool, B) * s)
names = (sys.argv[2].split(",") if len(sys.argv) > 2 else
         ["static", "aci", "bet", "fbet_1_0.5", "rbet", "rbet:boost=0.05", "rbet:a_up=10", "rbet:lam_up=0.9"])
print(f"alpha_1 = {alpha:.4f}, SHIFT = {SHIFT}, finestre: normale | cambio 0-50 | 50-300 | 300-1500 | ritorno 0-300 | 300-1500")
for nm in names:
    tr = make(nm); miss = []; qs = []
    for t, rs in enumerate(stream):
        q = tr.q(); qs.append(q); miss.append(np.mean(rs > q)); tr.update(t, rs)
    miss = np.array(miss) * 100; qs = np.array(qs)
    w = lambda a, b: miss[a:b].mean()
    o = T1; o2 = T1 + T2
    print(f"{nm:18s} miss % {w(500, o):5.2f} | {w(o, o + 50):5.2f} | {w(o + 50, o + 300):5.2f} | {w(o + 300, o2):5.2f} | "
          f"{w(o2, o2 + 300):5.2f} | {w(o2 + 300, len(miss)):5.2f}    q: normale {np.median(qs[500:o]):.2f}, "
          f"cambio {np.median(qs[o + 300:o2]):.2f}, ritorno {np.median(qs[o2 + 300:]):.2f}"
          + (f"  [spinte {tr.n_boost}, ripartenze {tr.n_restart}]" if hasattr(tr, "n_boost") else ""))

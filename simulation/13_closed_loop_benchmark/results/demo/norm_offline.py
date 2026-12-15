"""Score normalizzato per persona, prova offline (rev. 2026-11-20, nota §3s).
s = max(SMIN, h/C)^P, h = media ultimi 3 score k=1 della persona (h<0 -> s=1).
Quantile statico dal D_cal normale (shyN_<scena>, meta' per calibrare e meta' per test),
poi miss e 'area' media ~ (q s)^2 relativa al metodo non normalizzato, su normale e stress (v42 mbet)."""
import json, os, sys
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
A = {1: 0.1 / 6}
for k in range(2, 7): A[k] = 0.1

def scale(h, C, P, SMIN):
    return np.where(h < 0, 1.0, np.maximum(SMIN, h / C) ** P)

def stress(S, k):
    out = []
    for l in open(os.path.join(R, f"episodes_v42_diag_{S}.jsonl")):
        e = json.loads(l)
        if e["method"] != "mbet": continue
        for r in e["score_log"]:
            if r[0] == k and len(r) >= 16 and r[1] % 6 == 0:
                hh = [v for v in r[12:15] if v >= 0]; out.append((r[2], np.mean(hh) if hh else -1.0))
    return np.array(out).T

CFG = [(None, 1, 1)] + [(C, P, SMIN) for C in (0.8, 1.0, 1.5) for P in (0.5, 1.0) for SMIN in (0.5, 1.0)]
for S in ("crossing", "sidewalk"):
    d = np.load(os.path.join(R, f"dcal_groups_shyN_{S}.npz"))
    for k in (1, 3, 6):
        s, h = d[f"k{k}"], d[f"h{k}"]
        rng = np.random.default_rng(0); idx = rng.permutation(len(s)); ca, te = idx[: len(s) // 2], idx[len(s) // 2:]
        ss, hs = stress(S, k)
        print(f"\n== {S} k={k} alpha={A[k]:.4f} (normale test n={len(te)}, stress n={len(ss)})")
        base = None
        for C, P, SMIN in CFG:
            sc = np.ones_like(s) if C is None else scale(h, C, P, SMIN)
            scs = np.ones_like(ss) if C is None else scale(hs, C, P, SMIN)
            q = np.quantile(s[ca] / sc[ca], 1 - A[k])
            area = np.mean((q * sc[te]) ** 2); area_s = np.mean((q * scs) ** 2)
            if base is None: base = (area, area_s)
            print(f"  {'raw' if C is None else f'C={C} P={P} smin={SMIN}':22s} miss normale {100*np.mean(s[te] > q*sc[te]):5.2f}%  "
                  f"stress {100*np.mean(ss > q*scs):5.2f}%   area rel. normale {area/base[0]:.2f} stress {area_s/base[1]:.2f}")

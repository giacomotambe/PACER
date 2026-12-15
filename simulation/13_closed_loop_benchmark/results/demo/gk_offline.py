"""g per orizzonte (rev. 2026-11-22, nota §3s): Sigma_k -> Sigma_k^{g_k}. Per ogni k sceglie g su un terzo dei dati
(minima area media a copertura 1-alpha_k), calibra q sul secondo terzo, misura sul terzo. Scelta per scena e
scelta unica (dati delle 3 scene insieme). D_cal shyB con residui. Uso: python results/demo/gk_offline.py"""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
AL = {k: (0.1 / 6 if k == 1 else 0.1) for k in range(1, 7)}
GR = np.round(np.arange(0.2, 1.01, 0.05), 2)

def load(tag):
    out = {k: [] for k in AL}
    for l in open(os.path.join(R, f"dcal_{tag}_episodes.jsonl")):
        for r in json.loads(l)["score_log"]:
            if r[1] >= 0 and r[1] % 6 == 0 and len(r) >= 22:
                out[int(r[0])].append([r[5]] + r[16:21])
    return {k: np.array(v) for k, v in out.items()}

def sc_area(X, g):
    e = X[:, 1:3]; S = np.stack([np.stack([X[:, 3], X[:, 4]], -1), np.stack([X[:, 4], X[:, 5]], -1)], -2)
    w, V = np.linalg.eigh(S); w = np.maximum(w, 1e-9) ** g
    inv = V @ ((1 / w)[..., None] * np.swapaxes(V, -1, -2))
    return np.sqrt(np.einsum("ni,nij,nj->n", e, inv, e)), np.sqrt(w.prod(-1))

def q_of(x, a):
    return np.sort(x)[min(len(x) - 1, int(np.ceil((len(x) + 1) * (1 - a))) - 1)]

D = {t: load(t) for t in ("shyB_crossing", "shyB_sidewalk", "shyB")}
D["tutte"] = {k: np.concatenate([D[t][k] for t in ("shyB_crossing", "shyB_sidewalk", "shyB")]) for k in AL}
best = {}
for tag, data in D.items():
    print(f"\n== {tag} ==")
    best[tag] = []
    for k in AL:
        X = data[k]; rng = np.random.default_rng(k)
        idx = rng.permutation(len(X)); n3 = len(X) // 3
        fi, ca, te = X[idx[:n3]], X[idx[n3:2 * n3]], X[idx[2 * n3:]]
        a = AL[k]
        ar = []
        for g in GR:
            s, sq = sc_area(fi, g); ar.append(np.pi * q_of(s, a) ** 2 * sq.mean())
        g = float(GR[int(np.argmin(ar))]); best[tag].append(g)
        res = []
        for gg in (1.0, 0.5, g):
            q = q_of(sc_area(ca, gg)[0], a); s, sq = sc_area(te, gg)
            near = te[:, 0] < 2.5
            res.append((gg, 100 * np.mean(s > q), 100 * np.mean(s[near] > q), np.pi * q ** 2 * sq.mean()))
        b = res[0][3]
        print(f"  k={k} g*={g:.2f} | " + " | ".join(f"g={r[0]:.2f}: miss {r[1]:.2f}% vic {r[2]:.2f}% area {r[3]:.3f} ({r[3] / b:.2f}x)" for r in res))
print("\nPACER_SIGMA_POW per orizzonte:")
for t, v in best.items():
    print(f"  {t}: " + ",".join(f"{x:.2f}" for x in v))

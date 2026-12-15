"""Prova B offline (rev. 2026-11-20, nota §3s): ricalibrare la FORMA dell'ellisse di predizione.
Regione di una persona a passo k: {y: (y-mu)^T St^-1 (y-mu) <= q^2}, St = trasformazione di Sigma con
parametri theta. Area = pi q^2 sqrt(det St). Per ogni famiglia: theta scelto su un terzo dei dati
(minimo dell'area media a copertura 1-alpha), q calibrato sul secondo terzo, miss e area misurati sul
terzo (validita': theta e q non vedono i dati di test, lo score resta scambiabile).

Famiglie (Sigma ruotata nel riferimento del moto della persona: x lungo il moto, y trasversale):
  base      St = Sigma
  +tau      St = Sigma + tau^2 I                         (pavimento isotropo)
  stretch   St = D Sigma D, D = diag(a, 1)                (lungo/trasversale)
  pow       St = Sigma^g (autovalori alla g)              (eccentricita')
  +tau+a    St = D Sigma D + tau^2 diag(a^2, 1)
  cerchio   St = I                                        (riferimento)
Dati: D_cal normale con residui (dcal_shyB_*_episodes.jsonl), t_iss multiplo di 6.
Uso: python results/demo/shape_offline_B.py"""
import itertools, json, os, sys
import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ALPHA = {1: 0.1 / 6, 3: 0.1, 6: 0.1}
D_NEAR = 2.5


def load(tag):
    out = {k: [] for k in ALPHA}
    for l in open(os.path.join(R, f"dcal_{tag}_episodes.jsonl")):
        e = json.loads(l)
        for r in e["score_log"]:
            k = int(r[0])
            if k in out and r[1] >= 0 and r[1] % 6 == 0 and len(r) >= 22:
                # r[5] dist, r[15] direzione del moto, r[16:18] residuo, r[18:21] Sigma
                out[k].append([r[5], r[15]] + r[16:21])
    return {k: np.array(v) for k, v in out.items()}


def frame(X):
    d, ang, ex, ey, s00, s01, s11 = X.T
    c, s = np.cos(-ang), np.sin(-ang)
    e = np.stack([c * ex - s * ey, s * ex + c * ey], 1)
    S = np.stack([np.stack([s00, s01], -1), np.stack([s01, s11], -1)], -2)
    Rm = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)
    S = Rm @ S @ np.swapaxes(Rm, -1, -2)
    return d, e, S


def transform(S, fam, th):
    I = np.eye(2)[None]
    if fam == "base":
        return S
    if fam == "cerchio":
        return np.repeat(I, len(S), 0)
    if fam == "+tau":
        return S + th[0] ** 2 * I
    if fam == "stretch":
        D = np.diag([th[0], 1.0])[None]
        return D @ S @ D
    if fam == "pow":
        w, V = np.linalg.eigh(S)
        w = np.maximum(w, 1e-9) ** th[0]
        return V @ (w[..., None] * np.swapaxes(V, -1, -2))
    if fam == "+tau+a":
        D = np.diag([th[0], 1.0])[None]
        return D @ S @ D + th[1] ** 2 * np.diag([th[0] ** 2, 1.0])[None]
    raise ValueError(fam)


def score_area(e, St):
    inv = np.linalg.inv(St)
    sc = np.sqrt(np.einsum("ni,nij,nj->n", e, inv, e))
    return sc, np.sqrt(np.linalg.det(St))


def q_of(x, a):
    n = len(x)
    return np.sort(x)[min(n - 1, int(np.ceil((n + 1) * (1 - a))) - 1)]


GRID = {"base": [()], "cerchio": [()],
        "+tau": [(t,) for t in (0.02, 0.05, 0.08, 0.12, 0.16, 0.2, 0.3)],
        "stretch": [(a,) for a in (0.5, 0.6, 0.7, 0.8, 0.9, 1.1, 1.25, 1.5, 2.0)],
        "pow": [(g,) for g in (0.25, 0.5, 0.75, 1.25)],
        "+tau+a": list(itertools.product((0.6, 0.8, 1.0, 1.25, 1.5), (0.03, 0.06, 0.1, 0.15, 0.2)))}

tags = sys.argv[1:] or ["shyB_crossing", "shyB_sidewalk", "shyB"]
for tag in tags:
    p = os.path.join(R, f"dcal_{tag}_episodes.jsonl")
    if not os.path.exists(p):
        continue
    data = load(tag)
    for k, X in data.items():
        d, e, S = frame(X)
        for sub, m in (("tutti", np.ones(len(d), bool)), ("vicini", d < D_NEAR)):
            if k != 1 and sub == "vicini":
                continue
            ee, SS = e[m], S[m]
            rng = np.random.default_rng(0)
            idx = rng.permutation(len(ee)); n3 = len(ee) // 3
            fi, ca, te = idx[:n3], idx[n3:2 * n3], idx[2 * n3:]
            a = ALPHA[k]
            print(f"\n== {tag} k={k} {sub} (n={len(ee)}, alpha={a:.4f}) ==")
            base_area = None
            for fam, grid in GRID.items():
                best = None
                for th in grid:
                    sc, sq = score_area(ee[fi], transform(SS[fi], fam, th))
                    area = np.pi * q_of(sc, a) ** 2 * np.mean(sq)
                    if best is None or area < best[0]:
                        best = (area, th)
                th = best[1]
                sc_c, _ = score_area(ee[ca], transform(SS[ca], fam, th))
                q = q_of(sc_c, a)
                sc_t, sq_t = score_area(ee[te], transform(SS[te], fam, th))
                area = np.pi * q ** 2 * np.mean(sq_t)
                if base_area is None:
                    base_area = area
                print(f"   {fam:8s} theta={str(tuple(round(v, 3) for v in th)):14s} q={q:6.2f}  miss test "
                      f"{100 * np.mean(sc_t > q):5.2f}%  area media {area:.3f} m2  ({area / base_area:.2f}x base)")

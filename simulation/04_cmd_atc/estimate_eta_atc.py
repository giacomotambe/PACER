"""Stima del gap CMD eta sui dati ATC reali (rev. 2026-11-04).

Teoria (method_section.tex, Sez. IV-C): eta_alpha = ess sup_s P(R_s > r* | G_{s-1}) - alpha.
CMD <=> eta = 0 <=> l'eccedenza della soglia non e' prevedibile dal passato.
Il sup essenziale non e' stimabile, quindi si stima la DISPERSIONE della probabilita'
condizionata di eccedenza p(x) = P(R_s > r | x_s), con x_s misurabile all'issue time:
  - classificatore (gradient boosting) cross-fittato a blocchi contigui dello stream;
  - quantili di p_hat e affidabilita' (p_hat vs frequenza empirica per decili);
  - null: stesso procedimento con etichette permutate a blocchi -> dispersione
    dovuta al solo rumore di stima.
Proxy riportati: eta_q = Q_q(p_hat) - alpha per q in {0.9, 0.95, 0.99}, insieme
ai quantili sotto il null; AUC cross-fittata (0.5 = eccedenza imprevedibile).

Soglia r: quantile marginale (1-alpha) di R_cal (proxy di r*), alpha in {0.1, 0.05}.
Dati: data_raw_atc/scores.npz (stream di test, 4013 finestre non sovrapposte).
"""
import json
import os

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data_raw_atc", "scores.npz")
BLOCK = 100
OFFSETS = [1, 6, 12]
ALPHAS = [0.10, 0.05]
SEED = 0


def features(R, S, Mu):
    """x_s: solo informazione disponibile quando la finestra s viene emessa."""
    n = len(R)
    ld = np.log(np.linalg.det(S) + 1e-12)                       # (n, 12)
    tr = np.log(np.trace(S, axis1=2, axis2=3) + 1e-12)
    v = np.linalg.norm(np.diff(Mu, axis=1), axis=2)              # (n, 11) passo predetto
    heading = np.arctan2(np.diff(Mu[:, :, 1], axis=1), np.diff(Mu[:, :, 0], axis=1))
    turn = np.abs(np.angle(np.exp(1j * (heading[:, -1] - heading[:, 0]))))
    lag1 = np.vstack([np.full((1, R.shape[1]), np.nan), R[:-1]])      # finestra precedente (gia' maturata)
    lag2 = np.vstack([np.full((2, R.shape[1]), np.nan), R[:-2]])
    roll = np.array([np.nanmean(R[max(0, s - 10):s, 0]) if s else np.nan for s in range(n)])
    X = np.column_stack([ld[:, [0, 5, 11]], tr[:, [0, 5, 11]], v[:, [0, 5, 10]], turn,
                         lag1[:, [0, 5, 11]], lag2[:, [0, 11]], roll])
    return X


def crossfit(X, y, groups, rng, permute=False):
    yy = y.copy()
    if permute:  # permutazione a blocchi: rompe il legame x->y, conserva la struttura
        ub = np.unique(groups)
        perm = rng.permutation(ub)
        idx = np.concatenate([np.nonzero(groups == b)[0] for b in perm])
        yy = y[idx][: len(y)] if len(idx) == len(y) else rng.permutation(y)
    p = np.empty(len(y))
    for tr_i, te_i in GroupKFold(5).split(X, yy, groups):
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3,
                                             min_samples_leaf=40, l2_regularization=1.0,
                                             random_state=SEED)
        clf.fit(X[tr_i], yy[tr_i])
        p[te_i] = clf.predict_proba(X[te_i])[:, 1]
    return p, yy


def reliability(p, y, nb=10):
    q = np.quantile(p, np.linspace(0, 1, nb + 1))
    out = []
    for i in range(nb):
        m = (p >= q[i]) & (p <= q[i + 1]) if i == nb - 1 else (p >= q[i]) & (p < q[i + 1])
        if m.sum():
            out.append({"p_hat": float(p[m].mean()), "freq": float(y[m].mean()), "n": int(m.sum())})
    return out


def main():
    d = np.load(DATA)
    R, S, Mu, Rc = d["R_test"], d["S_test"], d["Mu_test"], d["R_cal"]
    X = features(R, S, Mu)
    groups = np.arange(len(R)) // BLOCK
    rng = np.random.default_rng(SEED)
    res = []
    for k in OFFSETS:
        for a in ALPHAS:
            r = float(np.quantile(Rc[:, k - 1], 1 - a))
            y = (R[:, k - 1] > r).astype(int)
            p, _ = crossfit(X, y, groups, rng)
            p0, y0 = crossfit(X, y, groups, rng, permute=True)
            row = {"k": k, "alpha": a, "r": r, "exceed_rate_test": float(y.mean()),
                   "auc": float(roc_auc_score(y, p)), "auc_null": float(roc_auc_score(y0, p0))}
            for q in (0.5, 0.9, 0.95, 0.99):
                row[f"p_q{q}"] = float(np.quantile(p, q))
                row[f"p_null_q{q}"] = float(np.quantile(p0, q))
            row["eta_q0.95"] = row["p_q0.95"] - a
            row["eta_q0.95_null"] = row["p_null_q0.95"] - a
            row["reliability"] = reliability(p, y)
            res.append(row)
            print(f"k={k:2d} a={a:.2f} exceed={y.mean():.3f} AUC={row['auc']:.3f} (null {row['auc_null']:.3f}) "
                  f"p_hat q50/q90/q95/q99 = {row['p_q0.5']:.3f}/{row['p_q0.9']:.3f}/{row['p_q0.95']:.3f}/{row['p_q0.99']:.3f} "
                  f"(null q95 {row['p_null_q0.95']:.3f})  eta~{row['eta_q0.95']:+.3f}", flush=True)
            hi = [b for b in row["reliability"]][-2:]
            print("    top deciles p_hat->freq:", [(round(b['p_hat'], 3), round(b['freq'], 3)) for b in hi])
    with open(os.path.join(HERE, "eta_atc_results.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()

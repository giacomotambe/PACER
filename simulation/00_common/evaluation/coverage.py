"""Copertura empirica nel tempo (§5, punto 1 spec): istante per istante e
minimo cumulativo, confronto TUPAC vs split-conformal statico vs TUC.
Aggrega sui k=1..H (media per bin temporale sull'unione degli eventi,
replica lo spirito della Tabella 1 del paper TUPAC)."""
import os
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def load_calib(h_kind):
    d = np.load(os.path.join(ROOT, f"results/calib_{h_kind}.npz"))
    H = int(d["H"])
    return d, H


def pooled_series(d, H, field_cov):
    """Unisce gli eventi di tutti i k in un'unica serie ordinata per tempo
    globale t (t = t_glob+k), per un confronto a grana temporale fine."""
    ts, covs = [], []
    for k in range(1, H + 1):
        ts.append(d[f"k{k}_t"])
        covs.append(d[f"k{k}_{field_cov}"])
    ts = np.concatenate(ts)
    covs = np.concatenate(covs)
    order = np.argsort(ts)
    return ts[order], covs[order]


def binned_coverage(ts, covs, n_bins=40, agg="mean"):
    """Copertura (o altra quantita') aggregata per bin temporale. agg="median"
    e' usato per l'area dell'ellisse (metrica a coda pesante, sensibile a
    outlier con la media)."""
    edges = np.linspace(ts.min(), ts.max() + 1, n_bins + 1)
    idx = np.digitize(ts, edges) - 1
    idx = np.clip(idx, 0, n_bins - 1)
    out = np.zeros(n_bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    f = np.median if agg == "median" else np.mean
    for b in range(n_bins):
        m = idx == b
        out[b] = f(covs[m]) if m.any() else np.nan
    return centers, out


def cumulative_min_coverage(ts, covs, n_points=200):
    """Copertura cumulativa (frazione di r<=q̂ su [1..t]) e relativo minimo
    corrente nel tempo — mostra se/quando la copertura scende sotto 1-alpha."""
    order = np.argsort(ts)
    ts, covs = ts[order], covs[order]
    cum_cov = np.cumsum(covs) / np.arange(1, len(covs) + 1)
    # sottocampiona per il plotting
    sel = np.linspace(0, len(ts) - 1, min(n_points, len(ts))).astype(int)
    t_sel = ts[sel]
    cum_sel = cum_cov[sel]
    running_min = np.minimum.accumulate(cum_cov)[sel]
    return t_sel, cum_sel, running_min


if __name__ == "__main__":
    for h_kind in ["heavy_tail", "peaked"]:
        d, H = load_calib(h_kind)
        print(f"--- h={h_kind} ---")
        for method, field in [("TUPAC", "cov_tupac"), ("TUC", "cov_tuc"), ("static", "cov_static")]:
            ts, covs = pooled_series(d, H, field)
            print(f"  {method:8s}: copertura media complessiva = {covs.mean():.4f} "
                  f"(target 1-alpha = {1-0.1:.2f})")

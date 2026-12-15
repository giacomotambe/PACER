"""Risolve il costo computazionale del metodo ibrido sfruttando il fatto,
notato dall'utente, che la mappa e' nota A PRIORI e statica: tutto cio' che
dipende SOLO dalla mappa (non da mu/Sigma/q, che cambiano per ogni query)
si calcola una volta sola, offline, invece di essere ricostruito ad ogni
query come fa l'implementazione attuale (hybrid_area_real.py).

Cosa viene precomputato una volta (precompute_map_grid):
  - una griglia regolare fissa (passo CELL) su TUTTA la mappa, con la
    maschera libero/occupato gia' campionata vettorialmente (niente
    chiamata Python a is_occupied_world cella per cella).

Cosa resta online, per ogni query (mu, Sigma, q):
  - uno SLICING della maschera globale gia' pronta (invece di ricostruirla)
  - costruzione degli archi del sottografo 8-connesso con operazioni numpy
    vettoriali (shift + AND logico), invece di un doppio for Python
  - i pesi Mahalanobis (che DIPENDONO da Sigma, quindi non sono precomputabili
    una volta per tutte) calcolati vettorialmente con un singolo einsum
    invece che arco per arco
  - Dijkstra su scipy (gia' efficiente, invariato)

Stessa procedura esatta di hybrid_area_real.hybrid_reachable_area (nessuna
approssimazione sul metodo), solo senza rilavorare ad ogni query cio' che
dipende solo dalla mappa fissa."""
import os
import time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

HERE = os.path.dirname(os.path.abspath(__file__))
from compute_geo_scores import RES, OX, OY, H_PIX, W_PIX, occupied_native  # noqa: E402

CELL = 0.15
GRID_CACHE = os.path.join(HERE, "map_grid_precomputed.npz")


def precompute_map_grid(cell=CELL, force=False):
    """Offline, una volta sola: maschera libero/occupato su una griglia
    regolare a passo `cell` che copre l'intera mappa, derivata
    vettorialmente da occupied_native (stessa logica esatta di
    is_occupied_world: nearest-neighbor sui pixel nativi gia' dilatati)."""
    if os.path.exists(GRID_CACHE) and not force:
        d = np.load(GRID_CACHE)
        return d["xs"], d["ys"], d["free"]

    t0 = time.time()
    n_cols = int(W_PIX * RES / cell)
    n_rows = int(H_PIX * RES / cell)
    xs = OX + (np.arange(n_cols) + 0.5) * cell
    ys = OY + (np.arange(n_rows) + 0.5) * cell

    # world_to_pix vettoriale (stessa formula di compute_geo_scores.world_to_pix)
    Xg, Yg = np.meshgrid(xs, ys)  # (n_rows, n_cols)
    col = (Xg - OX) / RES
    row = H_PIX - 1 - (Yg - OY) / RES
    ri = np.round(row).astype(np.int64)
    ci = np.round(col).astype(np.int64)
    out_of_bounds = (ri < 0) | (ri >= H_PIX) | (ci < 0) | (ci >= W_PIX)
    ri_c = np.clip(ri, 0, H_PIX - 1)
    ci_c = np.clip(ci, 0, W_PIX - 1)
    occupied = occupied_native[ri_c, ci_c] | out_of_bounds
    free = ~occupied

    np.savez_compressed(GRID_CACHE, xs=xs, ys=ys, free=free)
    print(f"precompute_map_grid: {free.shape} celle, {free.mean()*100:.1f}% libere, "
          f"elapsed={time.time()-t0:.2f}s -> cache salvata in {GRID_CACHE}")
    return xs, ys, free


def ellipse_area_exact(Sigma, q, eps=1e-6):
    import math
    Sreg = Sigma + eps * np.eye(2)
    det = max(float(np.linalg.det(Sreg)), 0.0)
    if not np.isfinite(q):
        return np.inf
    return float(np.pi * (q ** 2) * math.sqrt(det))


def hybrid_reachable_mask_fast(mu, Sigma, q, cap, xs_g, ys_g, free_g,
                                margin_factor=1.25, max_half=40.0):
    """Stessa identica procedura di hybrid_area_real.hybrid_reachable_area,
    ma usando lo slicing della griglia globale precomputata invece di
    ricostruire free/topologia da zero. Ritorna (xs_local, ys_local,
    reached_bool, area)."""
    if not np.isfinite(q) or q <= 0:
        return None, None, None, ((np.inf if q > 0 else 0.0))

    Sigma_r = Sigma + 1e-9 * np.eye(2)
    Sinv = np.linalg.inv(Sigma_r)
    vals = np.linalg.eigvalsh(Sigma_r)
    vals = np.clip(vals, 1e-9, None)
    half = min(q * np.sqrt(vals.max()) * margin_factor, max_half)

    cell = xs_g[1] - xs_g[0]
    ix0 = int(np.clip(np.searchsorted(xs_g, mu[0] - half), 0, len(xs_g) - 1))
    ix1 = int(np.clip(np.searchsorted(xs_g, mu[0] + half) + 1, 0, len(xs_g)))
    iy0 = int(np.clip(np.searchsorted(ys_g, mu[1] - half), 0, len(ys_g) - 1))
    iy1 = int(np.clip(np.searchsorted(ys_g, mu[1] + half) + 1, 0, len(ys_g)))
    if ix1 <= ix0 or iy1 <= iy0:
        return None, None, None, 0.0

    xs = xs_g[ix0:ix1]
    ys = ys_g[iy0:iy1]
    free = free_g[iy0:iy1, ix0:ix1]  # SLICING, non ricostruzione (era il collo di bottiglia)
    cell_area = cell * cell

    if not free.any():
        return xs, ys, np.zeros_like(free), 0.0

    n_rows, n_cols = free.shape
    ix_mu = int(np.clip(np.searchsorted(xs, mu[0]), 0, n_cols - 1))
    iy_mu = int(np.clip(np.searchsorted(ys, mu[1]), 0, n_rows - 1))
    if not free[iy_mu, ix_mu]:
        yy, xx = np.where(free)
        d2 = (yy - iy_mu) ** 2 + (xx - ix_mu) ** 2
        j = int(np.argmin(d2))
        iy_mu, ix_mu = int(yy[j]), int(xx[j])

    idx_of = -np.ones((n_rows, n_cols), dtype=np.int64)
    idx_of[free] = np.arange(int(free.sum()))
    coords_rc = np.array(np.where(free)).T  # (M,2) = (iy, ix)
    pts = np.stack([xs[coords_rc[:, 1]], ys[coords_rc[:, 0]]], axis=1)  # (M,2) world coords

    # --- costruzione VETTORIALE degli archi 8-connessi (niente loop Python) ---
    shifts = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    rows_all, cols_all = [], []
    for dy, dx in shifts:
        src = idx_of[max(0, -dy):n_rows - max(0, dy), max(0, -dx):n_cols - max(0, dx)]
        dst = idx_of[max(0, dy):n_rows - max(0, -dy), max(0, dx):n_cols - max(0, -dx)]
        valid = (src >= 0) & (dst >= 0)
        rows_all.append(src[valid])
        cols_all.append(dst[valid])
    rows_all = np.concatenate(rows_all)
    cols_all = np.concatenate(cols_all)

    diff = pts[cols_all] - pts[rows_all]  # (E,2)
    weights = np.sqrt(np.clip(np.einsum("ei,ij,ej->e", diff, Sinv, diff), 0, None))

    M = pts.shape[0]
    graph = coo_matrix((weights, (rows_all, cols_all)), shape=(M, M)).tocsr()
    src = idx_of[iy_mu, ix_mu]
    d_geo = dijkstra(graph, directed=False, indices=src)

    diff_mu = pts - mu[None, :]
    d_eu = np.sqrt(np.clip(np.einsum("mi,ij,mj->m", diff_mu, Sinv, diff_mu), 0, None))
    extra = np.maximum(d_geo - d_eu, 0.0)
    d_hybrid = d_eu + np.minimum(extra, cap)

    reach_flat = d_hybrid <= q
    reached = np.zeros((n_rows, n_cols), dtype=bool)
    reached[coords_rc[reach_flat, 0], coords_rc[reach_flat, 1]] = True
    area = float(reach_flat.sum() * cell_area)
    return xs, ys, reached, area


if __name__ == "__main__":
    import sys
    sys.path.insert(0, HERE)
    from hybrid_area_real import hybrid_reachable_area  # versione attuale (lenta)

    print("=== precompute (una tantum) ===")
    xs_g, ys_g, free_g = precompute_map_grid()

    print("\n=== confronto correttezza + velocita', versione attuale vs. precomputata ===")
    hyb = np.load(os.path.join(HERE, "hybrid_calibration.npz"))
    scores = np.load(os.path.join(HERE, "scores_compare.npz"))
    sigma_all = scores["sigma"]
    mu_all = scores["mu"]
    test_idx = hyb["C1.0_bet_test_idx"]
    q_all = hyb["C1.0_bet_q"]

    rng = np.random.default_rng(3)
    sample = rng.choice(len(test_idx), size=25, replace=False)

    t_old, t_new = 0.0, 0.0
    diffs = []
    for t in sample:
        gi = int(test_idx[t])
        k = int(rng.integers(1, 13))
        mu = mu_all[gi, k - 1]
        Sigma = sigma_all[gi, k - 1]
        q = float(q_all[t, k - 1])
        if not np.isfinite(q) or q <= 0:
            continue

        t0 = time.time()
        a_old, capped = hybrid_reachable_area(mu, Sigma, q, 1.0, max_cells_side=160)
        t_old += time.time() - t0

        t0 = time.time()
        _, _, _, a_new = hybrid_reachable_mask_fast(mu, Sigma, q, 1.0, xs_g, ys_g, free_g)
        t_new += time.time() - t0

        if np.isfinite(a_old) and a_old > 0:
            diffs.append(abs(a_new - a_old) / a_old)

    n = len(sample)
    print(f"tempo totale  VECCHIO: {t_old*1000:.1f} ms  ({t_old/n*1000:.2f} ms/query)")
    print(f"tempo totale  NUOVO:   {t_new*1000:.1f} ms  ({t_new/n*1000:.2f} ms/query)")
    print(f"speedup: {t_old/t_new:.1f}x")
    print(f"differenza relativa area (vecchio vs nuovo), media={np.mean(diffs)*100:.2f}%  "
          f"max={np.max(diffs)*100:.2f}%  (atteso: pochi % per via del diverso allineamento di griglia)")

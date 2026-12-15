"""Rifà la 'solita immagine' (coverage + area di incertezza lungo la
missione, come in figures_updated/scripts/make_figures_merged.py PART A)
ma per il confronto euclideo vs. map-aware (hybrid, cap=1.0), BET-TUPAC,
con gli stessi colori usati nelle figure overlay ATC:
  blu  #1f77b4 = euclideo (attuale)
  viola #9467bd = map-aware (ibrido, cap=1.0)

Coverage: usa l'intero test set (2700 finestre x 12 k) per entrambi i
metodi, gia' disponibile in calibration_compare.npz / hybrid_calibration.npz
(nessun bisogno di flood-fill: e' solo r<=q booleano).

Area: euclidea = formula ellisse esatta (gia' disponibile, stesso dato
usato in tutte le altre figure del progetto). Map-aware = area REALE
(flood-fill sulla mappa, esclude i muri), ora calcolata su TUTTE le 32400
combinazioni finestra x k (non piu' un campione), grazie a
fast_geodesic.py (precompute offline della griglia mappa, ~29x piu'
veloce) — vedi compute_full_hybrid_area.py.

'mission virtual time' t = indice progressivo nel test set + k, stessa
definizione usata in atc_recompute.py (t_glob + k)."""
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
from hybrid_area_real import hybrid_reachable_area  # noqa: E402
from area_real import ellipse_area_exact  # noqa: E402

H = 12
ALPHA = 0.1
CAP = 1.0
COL_EU = "#1f77b4"
COL_HYBRID = "#9467bd"

BIG = dict(label=18, title=20, tick=16, legend=15)
plt.rcParams.update({
    "axes.labelsize": BIG["label"],
    "axes.titlesize": BIG["title"],
    "xtick.labelsize": BIG["tick"],
    "ytick.labelsize": BIG["tick"],
    "legend.fontsize": BIG["legend"],
    "font.size": BIG["label"],
})

cal_eu = np.load(os.path.join(HERE, "calibration_compare.npz"))
hyb = np.load(os.path.join(HERE, "hybrid_calibration.npz"))
scores = np.load(os.path.join(HERE, "scores_compare.npz"))
sigma_all = scores["sigma"]
mu_all = scores["mu"]

eu_test_idx = cal_eu["eu_test_idx"]          # (n_test,) indice globale
hyb_test_idx = hyb[f"C{CAP}_bet_test_idx"]   # stesso split/seed -> uguale a eu_test_idx
assert np.array_equal(eu_test_idx, hyb_test_idx), "split diverso tra eu e hybrid: non confrontabile"
n_test = len(eu_test_idx)

eu_cov_bet = cal_eu["eu_cov_bet"]            # (n_test, H) bool
eu_area_bet = cal_eu["eu_area_bet"]          # (n_test, H) m^2, formula ellisse
hyb_cov_bet = hyb[f"C{CAP}_bet_cov"]         # (n_test, H) bool
hyb_q_bet = hyb[f"C{CAP}_bet_q"]             # (n_test, H)

t_row = np.arange(n_test)[:, None] + np.arange(1, H + 1)[None, :]  # (n_test,H) = t_glob+k

# ---------------------------------------------------------------
# pannello coverage: usa tutto il test set, entrambi i metodi
# ---------------------------------------------------------------
def pooled(vals):
    return t_row.ravel(), vals.ravel()


def cum_min(ts, covs, n_points=200):
    order = np.argsort(ts)
    ts, covs = ts[order], covs[order]
    cum = np.cumsum(covs) / np.arange(1, len(covs) + 1)
    sel = np.linspace(0, len(ts) - 1, min(n_points, len(ts))).astype(int)
    return ts[sel], np.minimum.accumulate(cum)[sel]


def binned(ts, vals, n_bins=40, agg="median"):
    edges = np.linspace(ts.min(), ts.max() + 1, n_bins + 1)
    idx = np.clip(np.digitize(ts, edges) - 1, 0, n_bins - 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    f = np.median if agg == "median" else np.mean
    out = np.full(n_bins, np.nan)
    for b in range(n_bins):
        m = idx == b
        if m.any():
            out[b] = f(vals[m])
    return centers, out


ts_eu, covs_eu = pooled(eu_cov_bet.astype(float))
ts_hyb, covs_hyb = pooled(hyb_cov_bet.astype(float))

# ---------------------------------------------------------------
# pannello area: euclidea = formula ellisse su tutto il test set;
# map-aware = area reale (flood-fill) su un campione di finestre
# ---------------------------------------------------------------
ts_area_eu, areas_eu = pooled(eu_area_bet)

# area reale completa (tutte le 32400 combinazioni finestra x k), gia'
# calcolata da compute_full_hybrid_area.py grazie a fast_geodesic.py
FULL = os.path.join(HERE, "hybrid_area_full.npz")
full = np.load(FULL)
areas_full = full["areas"]  # (n_test, H)
assert np.array_equal(full["test_idx"], eu_test_idx), "split diverso: non confrontabile"
ts_hyb_area, areas_hyb_real = pooled(areas_full)
print(f"area map-aware completa: {len(ts_hyb_area)} punti (tutto il test set, nessun campionamento)")

# ---------------------------------------------------------------
# figura
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.0))

t_sel, run_min = cum_min(ts_eu, covs_eu)
axes[0].plot(t_sel, run_min, label="BET-TUPAC — euclidean (current)", color=COL_EU, lw=2.8)
t_sel, run_min = cum_min(ts_hyb, covs_hyb)
axes[0].plot(t_sel, run_min, label=f"BET-TUPAC — map-aware (hybrid, cap={CAP})", color=COL_HYBRID, lw=2.8)
axes[0].axhline(1 - ALPHA, color="k", ls="--", lw=1.6, label=r"target $1-\alpha$")
axes[0].set_xlabel("mission virtual time (t)")
axes[0].set_ylabel("cumulative minimum coverage")
axes[0].set_title("Coverage")
axes[0].set_ylim(0.75, 1.02)
axes[0].grid(alpha=0.25)

N_BINS_AREA = 40
finite = np.isfinite(areas_eu)
centers, meds = binned(ts_area_eu[finite], areas_eu[finite], n_bins=N_BINS_AREA, agg="median")
axes[1].plot(centers, meds, label="BET-TUPAC — euclidean (current)", color=COL_EU, lw=2.4)
finite = np.isfinite(areas_hyb_real)
centers, meds = binned(ts_hyb_area[finite], areas_hyb_real[finite], n_bins=N_BINS_AREA, agg="median")
axes[1].plot(centers, meds, label=f"BET-TUPAC — map-aware (hybrid, cap={CAP})", color=COL_HYBRID, lw=2.4)
axes[1].set_xlabel("mission virtual time (t)")
axes[1].set_ylabel(r"median region area [m$^2$]")
axes[1].set_title("Prediction-region area")
axes[1].set_yscale("log")
axes[1].grid(alpha=0.25)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=BIG["legend"],
           bbox_to_anchor=(0.5, -0.06), frameon=False)
fig.tight_layout(rect=[0, 0.09, 1, 1])
out_path = os.path.join(HERE, "atc_coverage_area_merged.png")
fig.savefig(out_path, dpi=170, bbox_inches="tight")
plt.close(fig)
print("saved", out_path)

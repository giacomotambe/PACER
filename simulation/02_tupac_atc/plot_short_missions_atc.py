"""Figure per l'esperimento missioni brevi ATC (results/short_missions_atc.json)."""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import percorsi  # noqa: E402  (librerie condivise, configurazione, modelli)
percorsi.cartella_di(__file__)
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

d = json.load(open("results/short_missions_atc.json"))
Ts = [32, 16, 8, 4, 2, 1]
S = [d[str(T)]["summary"] for T in Ts]

cov_t_mean = [s["cov_tupac_mean"] for s in S]
cov_s_mean = [s["cov_static_mean"] for s in S]
cov_s_p5 = [s["cov_static_p5"] for s in S]
cov_s_p95 = [s["cov_static_p95"] for s in S]
cov_c_mean = [s["cov_tuc_mean"] for s in S]
n0_med = [s["n0_median"] for s in S]
n0_min = [s["n0_min"] for s in S]
area_s = [s["area_static_median"] for s in S]
corr = [s["lag1_autocorr_mean"] for s in S]

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

ax = axes[0, 0]
ax.plot(Ts, cov_t_mean, "o-", color="#1f77b4", label="TUPAC (media, sempre 100%)")
ax.plot(Ts, cov_c_mean, "^--", color="#7f7f7f", label="TUC/Hoeffding (media, sempre 100%)")
ax.plot(Ts, cov_s_mean, "o-", color="#2ca02c", label="statico (media)")
ax.fill_between(Ts, cov_s_p5, cov_s_p95, color="#2ca02c", alpha=0.15, label="statico, p5-p95 tra blocchi")
ax.axhline(1 - 0.1 / 12, color="k", ls="--", lw=1, label="target implicito 99.17%")
ax.set_xlabel("durata blocco T (minuti)")
ax.set_ylabel("copertura")
ax.set_title("Copertura: media e dispersione tra blocchi")
ax.invert_xaxis()
ax.legend(fontsize=7.5, loc="lower right")

ax = axes[0, 1]
ax.plot(Ts, n0_med, "o-", color="#8e44ad", label="n0 mediano")
ax.plot(Ts, n0_min, "s--", color="#8e44ad", alpha=0.5, label="n0 minimo osservato")
ax.axhline(100, color="k", ls=":", lw=1)
ax.set_xlabel("durata blocco T (minuti)")
ax.set_ylabel("n0 (finestre in D_cal^(blocco))")
ax.set_title("n0 per blocco (saturato dai tetti computazionali,\nnon dalla durata del blocco)")
ax.invert_xaxis()
ax.legend(fontsize=8)

ax = axes[1, 0]
ax.plot(Ts, area_s, "o-", color="#d62728")
ax.set_xlabel("durata blocco T (minuti)")
ax.set_ylabel("area mediana statico [m²]")
ax.set_title("Area statico (TUPAC/TUC: SEMPRE infinita/vacua, non in figura)")
ax.invert_xaxis()

ax = axes[1, 1]
ax.plot(Ts, corr, "o-", color="#c0392b")
ax.axhline(0, color="k", lw=1, ls=":")
ax.set_xlabel("durata blocco T (minuti)")
ax.set_ylabel("autocorrelazione lag-1 entro blocco")
ax.set_title("Dipendenza seriale (stride=1) entro blocco")
ax.invert_xaxis()

fig.suptitle("Missioni brevi indipendenti — ATC, stride=1, split 20/40/40, tutte le 10 giornate", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig("figures/short_missions_atc.png", dpi=140)
print("salvato figures/short_missions_atc.png")

# Figura 2: soglia di vacuita' del bound KL al variare della dimensione del pool
import sys
from quantile_tupac import HFunction, quantile_from_sorted_pool
h = HFunction("heavy_tail")
rng = np.random.default_rng(0)
s_values = np.unique(np.round(np.geomspace(50, 12000, 40)).astype(int))
q_vals = []
for s in s_values:
    pool = np.sort(rng.random(int(s)) * 2)
    q = quantile_from_sorted_pool(pool, int(s), 0.1 / 12, 0.1, h, t0=0, bound="kl")
    q_vals.append(q)
finite = np.isfinite(q_vals)

fig2, ax2 = plt.subplots(figsize=(7, 4.5))
ax2.plot(s_values[finite], np.array(q_vals)[finite], "o-", color="#1f77b4", label="quantile KL finito")
ax2.scatter(s_values[~finite], [2.05] * (~finite).sum(), marker="x", color="#c0392b", label="vacuo (infinito)")
ax2.axvline(200, color="gray", ls=":", label="n0 tipico dei blocchi qui usati (~200)")
ax2.set_xscale("log")
ax2.set_xlabel("dimensione del pool s (scala log)")
ax2.set_ylabel("quantile TUPAC (KL)")
ax2.set_title(r"Soglia di vacuità del bound KL ($\alpha_{win}\approx0.0083$, $\delta=0.1$)"
              "\n(pool sintetico uniforme, solo illustrativo)")
ax2.legend(fontsize=8)
fig2.tight_layout()
fig2.savefig("figures/vacuous_threshold_illustration.png", dpi=140)
print("salvato figures/vacuous_threshold_illustration.png")

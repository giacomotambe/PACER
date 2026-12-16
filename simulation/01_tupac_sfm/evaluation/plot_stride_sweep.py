"""Figura dello sweep sullo stride di windowing (§10.3 report): autocorrelazione
lag-1 dello score entro traiettoria, copertura e area vs stride=1..20."""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
with open(os.path.join(ROOT, "results/stride_sweep_open_field.json")) as f:
    R = json.load(f)

stride = [r["stride"] for r in R]
corr = [r["lag1_autocorr"] for r in R]
npairs = [r["n_pairs"] for r in R]
cov_t = [r["cov_tupac"] for r in R]
cov_s = [r["cov_static"] for r in R]
area_ratio = [r["area_ratio"] for r in R]

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

ax = axes[0]
reliable = [n >= 20 for n in npairs]
sx = [s for s, ok in zip(stride, reliable) if ok]
sc = [c for c, ok in zip(corr, reliable) if ok and c is not None]
sx_c = [s for s, c, ok in zip(stride, corr, reliable) if ok and c is not None]
ux = [s for s, ok in zip(stride, reliable) if not ok]
uc = [c for c, ok in zip(corr, reliable) if not ok and c is not None]
ux_c = [s for s, c, ok in zip(stride, corr, reliable) if not ok and c is not None]
ax.plot(sx_c, sc, "o-", color="#c0392b", label=r"$n_{coppie}\geq20$ (affidabile)")
ax.plot(ux_c, uc, "o", color="#c0392b", alpha=0.35, label=r"$n_{coppie}<20$ (rumoroso)")
ax.axhline(0, color="k", lw=1, ls=":")
ax.set_xlabel("stride (1=max sovrapposizione, 20=SEQ_LEN=nessuna sovrapposizione)")
ax.set_ylabel("autocorrelazione lag-1 dello score $R$ (k=12)\nentro la stessa traiettoria")
ax.set_title("Dipendenza seriale introdotta dalla sovrapposizione")
ax.legend(fontsize=8)
ax2 = ax.twinx()
ax2.bar(stride, npairs, alpha=0.12, color="gray", width=0.6)
ax2.set_ylabel("n. coppie disponibili", color="gray")

ax = axes[1]
ax.plot(stride, cov_t, "o-", color="#1f77b4", label="copertura TUPAC")
ax.plot(stride, cov_s, "o-", color="#2ca02c", label="copertura statico")
ax.axhline(1 - 0.1 / 12, color="k", ls="--", lw=1, label="target implicito")
ax.set_xlabel("stride")
ax.set_ylabel("copertura empirica")
ax.set_ylim(0.9, 1.0)
ax.set_title("Copertura aggregata vs stride (sostanzialmente piatta)")
ax.legend(fontsize=8, loc="lower right")
ax3 = ax.twinx()
ax3.plot(stride, area_ratio, "s--", color="#8e44ad", alpha=0.7, label="area TUPAC/statico")
ax3.set_ylabel("area TUPAC/statico", color="#8e44ad")
ax3.set_ylim(1.5, 2.0)

fig.suptitle("Sweep sullo stride di windowing — campo aperto, $k_{dep}=0$", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.94])
out = os.path.join(ROOT, "figures/stride_sweep_open_field.png")
fig.savefig(out, dpi=140)
print("salvato", out)

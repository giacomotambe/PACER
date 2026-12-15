"""
Esperimento 2 -- figure e tabelle riassuntive (PASSO 5). Legge i CSV/JSON prodotti da exp1_yolo_extract.py,
exp1_yolo_calibrate.py, exp1_yolo_cmd.py; ricalcola solo il percorso del quantile PACER per due seed.
Figure in figures/exp2_yolo_*.png (le reliability vengono da exp1_yolo_extract.py).
"""
import bisect
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "00_common", "calibration"))
import exp1_yolo_calibrate as E  # noqa: E402
from quantile_tupac import HFunction  # noqa: E402

RES, FIG = E.RES, os.path.join(HERE, "figures")
COL = {"pacer": "#1f77b4", "static": "#ff7f0e", "uncal": "#7f7f7f", "argmax": "#2ca02c"}
LBL = {"pacer": "PACER", "static": "statico", "uncal": "non calibrato", "argmax": "argmax"}


def fig_sizedist():
    D = pd.read_csv(os.path.join(RES, "exp1_yolo_calib_sizedist.csv"))
    cases = [("A", "lac"), ("A", "aps"), ("B", "lac")]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    cmap = ["#d62728", "#2ca02c", "#ff7f0e", "#9467bd"]
    for ax, (v, s) in zip(axs, cases):
        sub = D[(D.variant == v) & (D.score == s) & (D.method.isin(["pacer", "static"]))]
        labels, bottoms = [], None
        rows = []
        for a in E.ALPHAS:
            for m in ("pacer", "static"):
                r = sub[(sub.alpha == a) & (sub.method == m)].iloc[0]
                rows.append([r.get(f"frac_size{k}", 0) for k in range(4)])
                labels.append(f"{LBL[m]}\n$\\alpha$={a:.2f}")
        rows = np.nan_to_num(np.array(rows, float))
        x = np.arange(len(rows)); bottoms = np.zeros(len(rows))
        for k in range(4 if v == "A" else 3):
            ax.bar(x, rows[:, k], bottom=bottoms, color=cmap[k], label=f"|C|={k}" + (" (vuoto)" if k == 0 else ""))
            bottoms += rows[:, k]
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7)
        ax.set_title(f"variante {v}, score {s.upper()}", fontsize=10)
    axs[0].set_ylabel("frazione di istanti"); axs[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp2_yolo_sizedist.png"), dpi=150); plt.close(fig)


def fig_perclass():
    C = pd.read_csv(os.path.join(RES, "exp1_yolo_calib_perclass.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    classes = E.VARIANTS["A"]
    for ax, s in zip(axs, ("lac", "aps")):
        sub = C[(C.variant == "A") & (C.score == s)]
        w = 0.25
        for j, a in enumerate(E.ALPHAS):
            for i, c in enumerate(classes):
                for k, m in enumerate(("pacer", "static")):
                    val = sub[(sub.alpha == a) & (sub.method == m) & (sub.true_class == c)].miscov.iloc[0]
                    xpos = j * 4 + i + (k - 0.5) * w * 1.6
                    ax.bar(xpos, val, width=w * 1.5, color=COL[m], label=LBL[m] if (j, i) == (0, 0) else None)
            ax.hlines(a, j * 4 - 0.5, j * 4 + 2.5, colors="k", linestyles="--", lw=1,
                      label="$\\alpha_c$" if j == 0 else None)
        am = sub[(sub.method == "argmax")].drop_duplicates("true_class").set_index("true_class").miscov
        for j in range(3):
            for i, c in enumerate(classes):
                ax.plot(j * 4 + i, am[c], "x", color=COL["argmax"], label="argmax" if (j, i) == (0, 0) else None)
        ax.set_xticks([j * 4 + i for j in range(3) for i in range(3)])
        ax.set_xticklabels([f"{c}\n$\\alpha$={a:.2f}" for a in E.ALPHAS for c in classes], fontsize=7)
        ax.set_title(f"variante A, score {s.upper()}: miscov per classe vera", fontsize=10)
    axs[0].set_ylabel("miscov condizionata"); axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp2_yolo_perclass_miscov.png"), dpi=150); plt.close(fig)


def fig_quantile_path(variant="A", score="lac", alpha=0.05, seeds_try=range(200)):
    """F_pop(q_t) lungo lo stream per un seed con violazione e uno senza."""
    h = HFunction("heavy_tail")
    d, K, S, _ = E.load(variant)
    st = E.class_scores(K, score)[np.arange(len(S)), S]
    seqs = d.seq.to_numpy(); cal = np.isin(seqs, E.CAL_SEQS); ref = np.sort(st)
    test = sorted(set(seqs[~cal])); blocks = {s: np.where(seqs == s)[0] for s in test}
    n0, T = int(cal.sum()), int((~cal).sum()); rk = E.pacer_ranks(n0, T, alpha, h)
    qs = E.static_split_conformal_quantile(np.sort(st[cal]), alpha)
    paths = {}
    for seed in seeds_try:
        order = np.random.default_rng(seed).permutation(len(test))
        idx = np.concatenate([blocks[test[i]] for i in order]); x = st[idx]
        pool = list(np.sort(st[cal])); F = np.empty(T)
        for t in range(T):
            F[t] = np.searchsorted(ref, pool[rk[t] - 1], side="right") / len(ref)
            bisect.insort(pool, x[t])
        viol = (F < 1 - alpha).any()
        key = "viol" if viol else "ok"
        if key not in paths:
            bounds = np.cumsum([len(blocks[test[i]]) for i in order])
            paths[key] = (seed, F, bounds, [test[i] for i in order])
        if len(paths) == 2:
            break
    fig, axs = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
    for ax, key in zip(axs, ("viol", "ok")):
        if key not in paths:
            continue
        seed, F, bounds, names = paths[key]
        ax.plot(F, color=COL["pacer"], lw=1, label="PACER: $F_s(\\hat q_t)$")
        ax.axhline(1 - alpha, color="k", ls="--", lw=1, label="$1-\\alpha_c$")
        ax.axhline(np.searchsorted(ref, qs, side="right") / len(ref), color=COL["static"], lw=1, label="statico")
        ax.fill_between(np.arange(T), 0, 1, where=F < 1 - alpha, color="red", alpha=.15, transform=ax.get_xaxis_transform())
        lo = min(F.min(), 1 - alpha) - 0.003
        for b, n in zip(np.r_[0, bounds[:-1]], names):
            ax.axvline(b, color="gray", lw=.4)
            ax.text(b + 40, lo + 0.0005, n, fontsize=6, rotation=90, va="bottom")
        ax.set_ylim(lo, max(F.max(), 1 - alpha) + 0.003)
        ax.set_title(f"seed {seed} ({'con violazione' if key == 'viol' else 'senza violazione'}), "
                     f"variante {variant}, {score.upper()}, $\\alpha_c$={alpha}", fontsize=9)
        ax.set_ylabel("$F_s$ (popolazione)")
    axs[0].legend(fontsize=7, loc="lower right"); axs[1].set_xlabel("passo t dello stream di test")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp2_yolo_quantile_path.png"), dpi=150); plt.close(fig)


def fig_tail_per_seq():
    J = json.load(open(os.path.join(RES, "exp1_yolo_cmd_summary.json")))
    fig, ax = plt.subplots(figsize=(11, 3.6))
    cases = [("A_lac", "A, LAC"), ("B_lac", "B, LAC"), ("A_aps", "A, APS")]
    seqs = sorted(J["A_lac"]["D_heterogeneity"]["0.05"]["rate_per_seq"])
    w = 0.27
    for k, (key, lab) in enumerate(cases):
        r = J[key]["D_heterogeneity"]["0.05"]["rate_per_seq"]
        chi = J[key]["D_heterogeneity"]["0.05"]["chi2"]
        ax.bar(np.arange(len(seqs)) + (k - 1) * w, [r[s] for s in seqs], width=w, label=f"{lab} ($\\chi^2$={chi:.0f})")
    ax.axhline(0.05, color="k", ls="--", lw=1, label="popolazione (0.05)")
    ax.set_xticks(np.arange(len(seqs)))
    ax.set_xticklabels([s + ("\n(cal)" if s in E.CAL_SEQS else "") for s in seqs], fontsize=7)
    ax.set_ylabel("quota score > $q_{pop}(0.95)$")
    ax.set_title("Eterogeneita' tra sequenze della coda degli score (test D)", fontsize=10)
    ax.legend(fontsize=7); fig.tight_layout()
    fig.savefig(os.path.join(FIG, "exp2_yolo_tail_per_seq.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    fig_sizedist(); fig_perclass(); fig_tail_per_seq(); fig_quantile_path()
    print("figure scritte in", FIG, sorted(os.listdir(FIG)))

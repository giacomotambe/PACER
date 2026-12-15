"""
Esperimento 2b -- tabella finale e figure. Legge results/exp2b_summary.csv, exp2b_perclass.csv, exp2b_cmd.csv
(prodotti da exp2b_units.py). Scrive results/exp2b_final_table.csv, results/exp2b_final_table.md e
figures/exp2b_*.png.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
KINDS = ["baseline", "track-max", "track-mean", "thin-10", "thin-30"]
ALPHAS = (0.05, 0.10, 0.15)
DELTA = 0.10


def final_table():
    S = pd.read_csv(os.path.join(RES, "exp2b_summary.csv"))
    C = pd.read_csv(os.path.join(RES, "exp2b_perclass.csv"))
    rows = []
    for v in ("A", "B"):
        for kind in KINDS:
            for a in ALPHAS:
                g = S[(S.kind == kind) & (S.variant == v) & (S.alpha == a)].set_index("method")
                p, pn = g.loc["pacer"], g.loc["pacer_nonempty"]
                cc = C[(C.kind == kind) & (C.variant == v) & (C.alpha == a)].set_index(["method", "true_class"])
                vru = "ciclista" if v == "A" else "vru"
                rows.append(dict(
                    variante=v, stream=kind, alpha=a, n0=int(p.n0), T=int(p["T"]), passi_q_inf=int(p.n_inf_steps),
                    P_viol_pool=p.P_viol, P_viol_boot=p.P_viol_boot, miscov=p.miscov, miscov_max=p.miscov_max,
                    size=p["size"], frac_vuoti=p.frac_empty_before, miscov_cicl=cc.loc[("pacer", vru), "miscov"],
                    NE_P_viol_pool=pn.P_viol, NE_P_viol_boot=pn.P_viol_boot, NE_miscov=pn.miscov,
                    NE_miscov_max=pn.miscov_max, NE_size=pn["size"], NE_miscov_cicl=cc.loc[("pacer_nonempty", vru), "miscov"],
                    static_P_viol_boot=g.loc["static"].P_viol_boot, static_miscov=g.loc["static"].miscov))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(RES, "exp2b_final_table.csv"), index=False, float_format="%.4f")
    lines = []
    for v in ("A", "B"):
        cl = "ciclista" if v == "A" else "vru"
        lines += [f"\n**Variante {v}** — PACER-LAC standard | mai vuoti (miscov {cl} = miscov condizionata alla classe vera {cl})\n",
                  f"| stream | $\\alpha_c$ | $n_0$ | T | passi q=+∞ | P(viol) pool/boot | miscov | size | vuoti | miscov {cl} "
                  f"| NE miscov | NE size | NE miscov {cl} |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in T[T.variante == v].iterrows():
            lines.append(f"| {r.stream} | {r.alpha:.2f} | {r.n0} | {r['T']} | {r.passi_q_inf} | "
                         f"{r.P_viol_pool:.3f}/{r.P_viol_boot:.3f} | {r.miscov:.4f} | {r['size']:.3f} | {r.frac_vuoti:.3f} | "
                         f"{r.miscov_cicl:.3f} | {r.NE_miscov:.4f} | {r.NE_size:.3f} | {r.NE_miscov_cicl:.3f} |")
    open(os.path.join(RES, "exp2b_final_table.md"), "w").write("\n".join(lines) + "\n")
    return T


def fig_pviol(T):
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    w = 0.16
    for ax, v in zip(axs, ("A", "B")):
        sub = T[T.variante == v]
        for k, kind in enumerate(KINDS):
            s = sub[sub.stream == kind].set_index("alpha")
            x = np.arange(len(ALPHAS)) + (k - 2) * w
            ax.bar(x, s.loc[list(ALPHAS), "P_viol_pool"], width=w, label=kind, color=f"C{k}")
            ax.plot(x, s.loc[list(ALPHAS), "P_viol_boot"], "k_", ms=10, mew=2,
                    label="boot" if k == 0 else None)
        ax.axhline(DELTA, color="r", ls="--", lw=1, label="$\\delta_c$=0.1")
        ax.set_xticks(range(len(ALPHAS))); ax.set_xticklabels([f"$\\alpha_c$={a}" for a in ALPHAS])
        ax.set_title(f"variante {v}: P(viol) PACER-LAC (barre: pool, trattini: boot)", fontsize=10)
    axs[0].set_ylabel("P(viol)"); axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp2b_pviol.png"), dpi=150); plt.close(fig)


def fig_nonempty(T):
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.2))
    for i, v in enumerate(("A", "B")):
        sub = T[T.variante == v]
        cl = "ciclista" if v == "A" else "vru"
        for j, (col, ncol, lab) in enumerate([("miscov", "NE_miscov", "miscov marginale"),
                                               ("size", "NE_size", "size media"),
                                               ("miscov_cicl", "NE_miscov_cicl", f"miscov {cl}")]):
            ax = axs[i, j]
            for k, kind in enumerate(KINDS):
                s = sub[sub.stream == kind].set_index("alpha").loc[list(ALPHAS)]
                ax.plot(ALPHAS, s[col], "o-", color=f"C{k}", label=f"{kind}" if (i, j) == (0, 0) else None)
                ax.plot(ALPHAS, s[ncol], "s--", color=f"C{k}", mfc="none")
            if col == "miscov":
                ax.plot(ALPHAS, ALPHAS, "k:", lw=1, label="$\\alpha_c$" if i == 0 else None)
            ax.set_title(f"variante {v}: {lab}", fontsize=9); ax.set_xticks(ALPHAS); ax.set_xlabel("$\\alpha_c$")
    axs[0, 0].plot([], [], "ko-", label="standard"); axs[0, 0].plot([], [], "ks--", mfc="none", label="mai vuoti")
    axs[0, 0].legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp2b_nonempty.png"), dpi=150); plt.close(fig)


def fig_cmd():
    D = pd.read_csv(os.path.join(RES, "exp2b_cmd_effect.csv"))
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    w = 0.38
    for j, (col, lab) in enumerate([("cramer_V_0.05", "D: V di Cramer = $\\sqrt{\\chi^2/n}$ tra sequenze ($\\alpha$=0.05)"),
                                    ("B_lag1", "B: autocorrelazione lag 1"),
                                    ("C2_seq", "C2 per sequenza: P(sup M $\\geq$ 10)")]):
        ax = axs[j]
        for i, v in enumerate(("A", "B")):
            s = D[D.variant == v].set_index("kind").loc[KINDS]
            ax.bar(np.arange(len(KINDS)) + (i - 0.5) * w, s[col], width=w, label=f"variante {v}")
        if col == "B_lag1":
            s = D[D.variant == "A"].set_index("kind").loc[KINDS]
            ax.plot(np.arange(len(KINDS)), s["B_band"], "r_", ms=14, mew=2, label="banda 2/$\\sqrt{n}$")
        if col == "C2_seq":
            ax.axhline(0.1, color="r", ls="--", lw=1, label="nominale 0.1")
        ax.set_xticks(range(len(KINDS))); ax.set_xticklabels(KINDS, fontsize=7); ax.set_title(lab, fontsize=9)
        ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp2b_cmd.png"), dpi=150); plt.close(fig)


def cmd_effect():
    """V di Cramer = sqrt(chi2 / n_unita'): misura di effetto dell'eterogeneita' tra sequenze (test D) che,
    a differenza del chi^2, non cresce col numero di unita'. Scrive results/exp2b_cmd_effect.csv."""
    import json
    D = pd.read_csv(os.path.join(RES, "exp2b_cmd.csv"))
    info = {(i["kind"], i["variant"]): i["n0"] + i["T"]
            for i in json.load(open(os.path.join(RES, "exp2b_units_info.json")))}
    D["n_units_tot"] = [info[(k, v)] for k, v in zip(D.kind, D.variant)]
    for a in ("0.05", "0.1"):
        D[f"cramer_V_{a}"] = np.sqrt(D[f"D_chi2_{a}"] / D.n_units_tot)
    D.to_csv(os.path.join(RES, "exp2b_cmd_effect.csv"), index=False, float_format="%.5g")


def margins_and_depth():
    """(1) margine k(s)/s-(1-alpha) dello stimatore PACER a inizio (s=n0) e fine stream per ogni unita';
    (2) baseline, variante A: profondita' delle violazioni ((1-alpha) - min_t F_pool(q_t)) sui seed che violano,
    e frazione di insiemi vuoti con argmax corretto (seed 0). Scrive results/exp2b_margins.csv e
    results/exp2b_violation_depth.csv."""
    import bisect
    import json
    import sys
    sys.path.insert(0, os.path.join(HERE, "..", "00_common", "calibration"))
    import exp2b_units as U
    from quantile_tupac import HFunction, quantile_from_sorted_pool
    h = HFunction("heavy_tail")
    rows = []
    for i in json.load(open(os.path.join(RES, "exp2b_units_info.json"))):
        if i["variant"] != "A":
            continue
        for a in ALPHAS:
            for when, s in (("inizio", i["n0"]), ("fine", i["n0"] + i["T"] - 1)):
                k = quantile_from_sorted_pool(np.arange(1, s + 1, dtype=float), s, a, DELTA, h)
                rows.append(dict(kind=i["kind"], alpha=a, when=when, s=s,
                                 margin=(k / s - (1 - a)) if np.isfinite(k) else np.inf))
    pd.DataFrame(rows).to_csv(os.path.join(RES, "exp2b_margins.csv"), index=False, float_format="%.5g")
    rows = []
    D = U.build_units("baseline", "A")
    seqs, y, SC = D["seq"], D["y"], D["SC"]; st = SC[np.arange(len(y)), y]
    cal = np.isin(seqs, U.CAL_SEQS); test = sorted(set(seqs[~cal])); bl = {s: np.where(seqs == s)[0] for s in test}
    ref = np.sort(st); n0, T = int(cal.sum()), int((~cal).sum())
    for a in ALPHAS:
        rk = U.pacer_ranks(n0, T, a, h); gaps = []
        for seed in range(200):
            o = np.random.default_rng(seed).permutation(len(test)); idx = np.concatenate([bl[test[j]] for j in o])
            x = st[idx]; pool = list(np.sort(st[cal])); q = np.empty(T)
            for t in range(T):
                q[t] = pool[rk[t] - 1]; bisect.insort(pool, x[t])
            F = np.searchsorted(ref, q, side="right") / len(ref)
            if (F < 1 - a).any():
                gaps.append((1 - a) - F.min())
            if seed == 0:
                sc = SC[idx]; e = ~(sc <= q[:, None]).any(1)
                emp_ok = float((sc[e].argmin(1) == y[idx][e]).mean()); n_emp = int(e.sum())
        rows.append(dict(alpha=a, n_seed_viol=len(gaps), depth_median=float(np.median(gaps)), depth_max=float(np.max(gaps)),
                         seed0_n_empty=n_emp, seed0_empty_argmax_correct=emp_ok))
    pd.DataFrame(rows).to_csv(os.path.join(RES, "exp2b_violation_depth.csv"), index=False, float_format="%.5g")


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    margins_and_depth()
    T = final_table(); fig_pviol(T); fig_nonempty(T); cmd_effect(); fig_cmd()
    print(open(os.path.join(RES, "exp2b_final_table.md")).read())

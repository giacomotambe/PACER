"""
Esperimento 2c -- tabelle e figure delle tre parti. Legge results/exp2c_*.csv (exp2c_online_thin.py,
exp2c_mondrian.py, exp2c_split_sensitivity.py) e, per i confronti, results/exp2b_summary.csv e
exp2b_perclass.csv. Scrive results/exp2c_table_*.csv|md e figures/exp2c_*.png.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
ALPHAS = (0.05, 0.10, 0.15)
CYC = {"A": "ciclista", "B": "vru"}
CLASSES = {"A": ["pedone", "ciclista", "veicolo"], "B": ["vru", "veicolo"]}
SEQS = [f"{i:04d}" for i in range(21)]


def rd(name):
    return pd.read_csv(os.path.join(RES, name))


def md_table(df, fmt=None):
    fmt = fmt or {}
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt.get(c, "{}").format(r[c]) if not (isinstance(r[c], float) and np.isnan(r[c]))
                                     else "—" for c in cols) + " |")
    return "\n".join(out)


# ------------------------------------------------------------------ parte 1
def part1():
    O, Oc = rd("exp2c_online_summary.csv"), rd("exp2c_online_perclass.csv")
    B, Bc = rd("exp2b_summary.csv"), rd("exp2b_perclass.csv")
    rows = []
    for v in ("A", "B"):
        for a in ALPHAS:
            for label, src, cls, filt, cfilt in [
                ("baseline (tutte, 2b)", B, Bc, (B.kind == "baseline"), (Bc.kind == "baseline")),
                ("thin-10 solo tenute (2b)", B, Bc, (B.kind == "thin-10"), (Bc.kind == "thin-10")),
                ("thin-10 online (tutte)", O, Oc, (O.N == 10), (Oc.N == 10)),
                ("thin-30 solo tenute (2b)", B, Bc, (B.kind == "thin-30"), (Bc.kind == "thin-30")),
                ("thin-30 online (tutte)", O, Oc, (O.N == 30), (Oc.N == 30))]:
                online = "online" in label
                m, mn = ("online", "online_nonempty") if online else ("pacer", "pacer_nonempty")
                g = src[filt & (src.variant == v) & (src.alpha == a)].set_index("method")
                gc = cls[cfilt & (cls.variant == v) & (cls.alpha == a)].set_index(["method", "true_class"])
                p, pn = g.loc[m], g.loc[mn]
                rows.append(dict(
                    variante=v, alpha=a, stream=label,
                    P_viol=f"{p.P_viol_all if online else p.P_viol:.3f}/{p.P_viol_all_boot if online else p.P_viol_boot:.3f}",
                    miscov=p.miscov, miscov_max=p.miscov_max, size=p["size"], vuoti=p.frac_empty_before,
                    miscov_cicl=gc.loc[(m, CYC[v]), "miscov"], NE_miscov=pn.miscov, NE_size=pn["size"],
                    NE_miscov_cicl=gc.loc[(mn, CYC[v]), "miscov"]))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(RES, "exp2c_table_online.csv"), index=False, float_format="%.4f")
    f = {c: "{:.4f}" for c in ("miscov", "miscov_max", "NE_miscov")}
    f.update({c: "{:.3f}" for c in ("size", "vuoti", "miscov_cicl", "NE_size", "NE_miscov_cicl")})
    f["alpha"] = "{:.2f}"
    open(os.path.join(RES, "exp2c_table_online.md"), "w").write(md_table(T, f) + "\n")
    # figura: miscov su tutte vs tenute, per N e alpha
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, v in zip(axs, ("A", "B")):
        s = O[(O.variant == v) & (O.method == "online")]
        for k, N in enumerate((10, 30)):
            x = s[s.N == N].set_index("alpha").loc[list(ALPHAS)]
            ax.plot(ALPHAS, x.miscov, "o-", color=f"C{k}", label=f"thin-{N} online: tutte le detection")
            ax.plot(ALPHAS, x.miscov_on_kept, "s--", color=f"C{k}", mfc="none", label=f"thin-{N}: sole tenute")
        b = B[(B.kind == "baseline") & (B.variant == v) & (B.method == "pacer")].set_index("alpha").loc[list(ALPHAS)]
        ax.plot(ALPHAS, b.miscov, "k^-", label="baseline (tutte)")
        ax.plot(ALPHAS, ALPHAS, "k:", lw=1, label="$\\alpha_c$")
        ax.set_title(f"variante {v}: miscov PACER-LAC", fontsize=10); ax.set_xlabel("$\\alpha_c$"); ax.set_xticks(ALPHAS)
    axs[0].set_ylabel("miscov"); axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp2c_online.png"), dpi=150); plt.close(fig)
    return T


# ------------------------------------------------------------------ parte 2
def part2():
    M, Mc = rd("exp2c_mondrian_summary.csv"), rd("exp2c_mondrian_perclass.csv")
    B, Bc = rd("exp2b_summary.csv"), rd("exp2b_perclass.csv")
    rows = []
    for kind in ("baseline", "thin-10"):
        for v in ("A", "B"):
            for a in ALPHAS:
                b = B[(B.kind == kind) & (B.variant == v) & (B.alpha == a) & (B.method == "pacer")].iloc[0]
                bc = Bc[(Bc.kind == kind) & (Bc.variant == v) & (Bc.alpha == a) & (Bc.method == "pacer")].set_index("true_class")
                r = dict(unita=kind, variante=v, alpha=a, metodo="non-Mondrian (2b)",
                         P_viol=f"{b.P_viol:.3f}/{b.P_viol_boot:.3f}", miscov=b.miscov, size=b["size"],
                         vuoti=b.frac_empty_before)
                for c in CLASSES[v]:
                    r[f"mis_{c}"] = bc.loc[c, "miscov"]; r[f"Pv_{c}"] = "—"; r[f"inf_{c}"] = "—"
                rows.append(r)
                for bud in ("perclass", "union"):
                    m = M[(M.kind == kind) & (M.variant == v) & (M.alpha == a) & (M.budget == bud)].iloc[0]
                    mc = Mc[(Mc.kind == kind) & (Mc.variant == v) & (Mc.alpha == a) & (Mc.budget == bud)].set_index("true_class")
                    r = dict(unita=kind, variante=v, alpha=a, metodo=f"Mondrian {bud} (δ={m.delta_class:.3f})",
                             P_viol=f"{m.P_viol_any:.3f}/{m.P_viol_any_boot:.3f}", miscov=m.miscov, size=m["size"],
                             vuoti=m.frac_empty)
                    for c in CLASSES[v]:
                        r[f"mis_{c}"] = mc.loc[c, "miscov"]
                        r[f"Pv_{c}"] = f"{mc.loc[c, 'P_viol_c']:.3f}/{mc.loc[c, 'P_viol_c_boot']:.3f}"
                        # passi dello stream (su T totali) con q_c=+inf, e campioni di classe c oltre D_cal necessari
                        r[f"inf_{c}"] = (f"{mc.loc[c, 'steps_q_inf_mean']:.0f}/{int(m['T'])} "
                                         f"(+{int(mc.loc[c, 'need_extra_for_finite'])} su {int(mc.loc[c, 'T_class'])})")
                    rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(RES, "exp2c_table_mondrian.csv"), index=False, float_format="%.4f")
    f = {"alpha": "{:.2f}", "miscov": "{:.4f}", "size": "{:.3f}", "vuoti": "{:.3f}"}
    f.update({c: "{:.3f}" for c in T.columns if c.startswith("mis_")})
    txt = []
    for v in ("A", "B"):
        cols = ["unita", "alpha", "metodo", "P_viol", "miscov", "size", "vuoti"] + \
               [f"{p}_{c}" for c in CLASSES[v] for p in ("mis", "Pv", "inf")]
        txt += [f"\n**Variante {v}**\n", md_table(T[T.variante == v][cols], f)]
    open(os.path.join(RES, "exp2c_table_mondrian.md"), "w").write("\n".join(txt) + "\n")
    # figura: miscov per classe vera, A, baseline e thin-10
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.4), sharey="row")
    for i, kind in enumerate(("baseline", "thin-10")):
        for j, c in enumerate(CLASSES["A"]):
            ax = axs[i, j]
            bc = Bc[(Bc.kind == kind) & (Bc.variant == "A") & (Bc.method == "pacer") & (Bc.true_class == c)].set_index("alpha")
            ax.plot(ALPHAS, bc.loc[list(ALPHAS), "miscov"], "ko-", label="non-Mondrian (2b)")
            for k, bud in enumerate(("perclass", "union")):
                mc = Mc[(Mc.kind == kind) & (Mc.variant == "A") & (Mc.budget == bud) & (Mc.true_class == c)].set_index("alpha")
                ax.plot(ALPHAS, mc.loc[list(ALPHAS), "miscov"], "s--", color=f"C{k}", label=f"Mondrian {bud}")
            ax.plot(ALPHAS, ALPHAS, "k:", lw=1, label="$\\alpha_c$")
            ax.set_title(f"{kind}, classe vera {c}", fontsize=9); ax.set_xticks(ALPHAS)
            if i == 1:
                ax.set_xlabel("$\\alpha_c$")
        axs[i, 0].set_ylabel("miscov condizionata")
    axs[0, 0].legend(fontsize=7)
    fig.suptitle("Variante A: miscov per classe vera, PACER-LAC vs PACER Mondrian", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp2c_mondrian.png"), dpi=150); plt.close(fig)
    return T


# ------------------------------------------------------------------ parte 3
def part3():
    S, Sc, meta = rd("exp2c_split_summary.csv"), rd("exp2c_split_perclass.csv"), rd("exp2c_split_meta.csv")
    S["split_id"] = S.split_id.astype(str); Sc["split_id"] = Sc.split_id.astype(str)
    meta["split_id"] = meta.split_id.astype(str)
    B = rd("exp2b_summary.csv")
    cyc = Sc[Sc.true_class.isin(["ciclista", "vru"])][["split_id", "kind", "variant", "alpha", "miscov"]]
    S = S.merge(cyc.rename(columns={"miscov": "miscov_cicl"}), on=["split_id", "kind", "variant", "alpha"])
    S = S.merge(meta, on="split_id")
    R = S[S.split_id != "fixed"]
    rows = []
    for kind in ("baseline", "thin-10"):
        for v in ("A", "B"):
            for a in ALPHAS:
                g = R[(R.kind == kind) & (R.variant == v) & (R.alpha == a)]
                fx = S[(S.split_id == "fixed") & (S.kind == kind) & (S.variant == v) & (S.alpha == a)].iloc[0]
                b200 = B[(B.kind == kind) & (B.variant == v) & (B.alpha == a) & (B.method == "pacer")].iloc[0]
                def dist(x):
                    return f"{x.mean():.3f} [{x.min():.3f}; {x.quantile(.1):.3f}-{x.quantile(.9):.3f}; {x.max():.3f}]"
                in0, in13 = g["in_cal_0000"], g["in_cal_0013"]
                rows.append(dict(
                    unita=kind, variante=v, alpha=a, n_split=len(g),
                    P_viol_pool=dist(g.P_viol), P_viol_boot=dist(g.P_viol_boot),
                    frac_split_Pviol_gt_delta=f"{(g.P_viol > 0.1).mean():.2f}",
                    miscov=dist(g.miscov), size=dist(g["size"]), miscov_cicl=dist(g.miscov_cicl),
                    fisso_30seed=f"{fx.P_viol:.3f}/{fx.P_viol_boot:.3f}", fisso_200seed_2b=f"{b200.P_viol:.3f}/{b200.P_viol_boot:.3f}",
                    Pviol_0000_test=f"{g.P_viol[~in0].mean():.3f} (n={int((~in0).sum())})",
                    Pviol_0000_cal=f"{g.P_viol[in0].mean():.3f} (n={int(in0.sum())})" if in0.any() else "— (n=0)",
                    Pviol_0013_test=f"{g.P_viol[~in13].mean():.3f} (n={int((~in13).sum())})",
                    Pviol_0013_cal=f"{g.P_viol[in13].mean():.3f} (n={int(in13.sum())})" if in13.any() else "— (n=0)",
                    corr_Pviol_calcyc=f"{np.corrcoef(g.P_viol, g.cal_cyc)[0, 1]:.2f}" if g.P_viol.std() > 0 else "—"))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(RES, "exp2c_table_split.csv"), index=False)
    # effetto per sequenza: P(viol) medio quando la sequenza e' in calibrazione vs in test (A, baseline)
    eff = []
    for a in ALPHAS:
        g = R[(R.kind == "baseline") & (R.variant == "A") & (R.alpha == a)]
        for s in SEQS:
            m = g[f"in_cal_{s}"]
            eff.append(dict(alpha=a, seq=s, n_cal=int(m.sum()), Pviol_seq_in_cal=g.P_viol[m].mean() if m.any() else np.nan,
                            Pviol_seq_in_test=g.P_viol[~m].mean(),
                            diff_test_minus_cal=(g.P_viol[~m].mean() - g.P_viol[m].mean()) if m.any() else np.nan))
    E = pd.DataFrame(eff); E.to_csv(os.path.join(RES, "exp2c_split_seq_effect.csv"), index=False, float_format="%.4f")
    txt = ["\n**Distribuzione tra split** (media [min; q10-q90; max] su 30 split casuali, 30 seed ciascuno)\n",
           md_table(T[["unita", "variante", "alpha", "P_viol_pool", "P_viol_boot", "frac_split_Pviol_gt_delta",
                       "fisso_30seed", "fisso_200seed_2b"]], {"alpha": "{:.2f}"}),
           "\n**miscov, size, miscov ciclista/vru tra split**\n",
           md_table(T[["unita", "variante", "alpha", "miscov", "size", "miscov_cicl"]], {"alpha": "{:.2f}"}),
           "\n**Associazione con 0000 e 0013** (P(viol) pool medio sugli split con la sequenza in test / in calibrazione; "
           "correlazione con il n. di ciclisti in D_cal)\n",
           md_table(T[["unita", "variante", "alpha", "Pviol_0000_test", "Pviol_0000_cal", "Pviol_0013_test",
                       "Pviol_0013_cal", "corr_Pviol_calcyc"]], {"alpha": "{:.2f}"})]
    open(os.path.join(RES, "exp2c_table_split.md"), "w").write("\n".join(txt) + "\n")
    # figura
    fig, axs = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [2, 1.2]})
    ax = axs[0]; pos, labels, k = [], [], 0
    for kind in ("baseline", "thin-10"):
        for v in ("A", "B"):
            for a in ALPHAS:
                g = R[(R.kind == kind) & (R.variant == v) & (R.alpha == a)]
                fx = S[(S.split_id == "fixed") & (S.kind == kind) & (S.variant == v) & (S.alpha == a)].iloc[0]
                ax.boxplot(g.P_viol, positions=[k], widths=0.6, showfliers=True)
                ax.plot(k + 0.05 * np.random.default_rng(k).standard_normal(len(g)), g.P_viol, ".", color="gray", ms=3, alpha=.6)
                ax.plot(k, fx.P_viol, "r*", ms=9, label="split fisso (30 seed)" if k == 0 else None)
                labels.append(f"{kind}\n{v} {a:.2f}"); k += 1
    ax.axhline(0.1, color="r", ls="--", lw=1, label="$\\delta_c$=0.1")
    ax.set_xticks(range(k)); ax.set_xticklabels(labels, fontsize=6); ax.set_ylabel("P(viol) pool")
    ax.set_title("P(viol) PACER-LAC su 30 split casuali per sequenza", fontsize=10); ax.legend(fontsize=7)
    ax = axs[1]
    e = E[E.alpha == 0.05].sort_values("diff_test_minus_cal", ascending=False)
    ax.bar(range(len(e)), e.diff_test_minus_cal, color=["C3" if s in ("0000", "0013") else "C0" for s in e.seq])
    ax.set_xticks(range(len(e))); ax.set_xticklabels(e.seq, rotation=90, fontsize=6)
    ax.set_ylabel("P(viol) seq in test − seq in cal")
    ax.set_title("A, baseline, $\\alpha_c$=0.05: effetto di ogni sequenza", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "exp2c_split.png"), dpi=150); plt.close(fig)
    return T, E


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    have = lambda f: os.path.exists(os.path.join(RES, f))  # noqa: E731
    if have("exp2c_online_summary.csv"):
        part1()
    if have("exp2c_mondrian_summary.csv"):
        part2()
    if have("exp2c_split_summary.csv"):
        part3()
    for f in ("exp2c_table_online.md", "exp2c_table_mondrian.md", "exp2c_table_split.md"):
        if have(f):
            print(f"\n===== {f}\n" + open(os.path.join(RES, f)).read())

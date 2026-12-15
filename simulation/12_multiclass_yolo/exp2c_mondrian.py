"""
Esperimento 2c, PARTE 2 -- PACER Mondrian per classe vera.
Per ogni classe c si mantiene un pool (D_cal + stream) con gli score s_c(x)=1-kappa_c(x) delle sole detection la
cui classe vera e' c, e un quantile q_c = quantile_from_sorted_pool(pool_c, |pool_c|, alpha_c, delta_class, h),
stimatore INVARIATO (bound="kl", h(t)=1/(t(t+1))). Insieme: C(x) = {c : s_c(x) <= q_c}.
Ogni classe riceve il suo stream: dopo il passo (lag 0) la detection con classe vera c entra nel pool di c.
Unita': baseline (una detection = un campione) e thin-10 (regola dell'Esp. 2b, anche su D_cal); valutazione
sulle unita' dello stream (come Esp. 2b, non online).

Budget di delta (due versioni, entrambe eseguite):
  (i)  "perclass": delta_class = delta_c = 0.1 per ogni classe -> garanzia per classe:
       P(exists t: F_{s,c}(q_{c,t}) < 1-alpha_c) <= delta_c per ciascuna c (nessuna garanzia congiunta).
  (ii) "union":    delta_class = delta_c/|C| (0.1/3 in A, 0.1/2 in B) -> per union bound
       P(exists t, c: F_{s,c}(q_{c,t}) < 1-alpha_c) <= delta_c.
P(viol) (evento della spec): exists t e una classe c con F_{s,c}(q_{c,t}) < 1-alpha_c; F_{s,c} = CDF empirica degli
score veri delle unita' di classe vera c delle 21 sequenze ("pool") o di un bootstrap delle 21 sequenze ("boot",
rng 99_999 come Esp. 2/2b; se una classe manca nel campione bootstrap, per quel seed la sua violazione non si
valuta e si conta in n_boot_missing). Si riporta anche P(viol)_c per singola classe.

SCELTE NON DA SPEC:
  * Burn-in: finche' q_c = +inf la classe c e' sempre nell'insieme; si riporta, per classe, il numero medio di
    passi dello stream con q_c = +inf e quanti campioni di classe c servono oltre D_cal per un q_c finito.
  * Stream e permutazioni come Esp. 2b (seed 0..199, ordine temporale dentro la sequenza).
  * Non si applica la regola "mai vuoti" (non richiesta); si riporta la frazione di insiemi vuoti.
"""
import bisect
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "00_common", "calibration"))
import exp2b_units as U  # noqa: E402
from exp2c_online_thin import rank_table, ecdf, ALPHAS, DELTA, N_SEEDS, RES  # noqa: E402

KINDS = ("baseline", "thin-10")
BUDGETS = ("perclass", "union")


def run(kind, variant):
    C = U.VARIANTS[variant]; M = len(C)
    D = U.build_units(kind, variant)
    seqs, y, SC = D["seq"], D["y"], D["SC"]
    st = SC[np.arange(len(y)), y]
    cal = np.isin(seqs, U.CAL_SEQS)
    test = sorted(set(seqs[~cal])); blocks = {s: np.where(seqs == s)[0] for s in test}
    T = int((~cal).sum())
    n0 = [int((cal & (y == c)).sum()) for c in range(M)]
    Tc = [int((~cal & (y == c)).sum()) for c in range(M)]
    combos = [(a, b) for a in ALPHAS for b in BUDGETS]
    dcls = {"perclass": DELTA, "union": DELTA / M}
    tabs = {(a, b): rank_table(a, dcls[b]) for a, b in combos}
    need = {}
    for a, b in combos:
        fin = np.where(tabs[(a, b)] > 0)[0]
        need[(a, b)] = [int(max(fin[0] - n0[c], 0)) for c in range(M)]
    ref_c = [np.sort(st[y == c]) for c in range(M)]
    all_seqs = sorted(set(seqs)); sidx = {s: np.where(seqs == s)[0] for s in all_seqs}
    rng = np.random.default_rng(99_999)
    boots = []
    for _ in range(N_SEEDS):
        bi = np.concatenate([sidx[all_seqs[j]] for j in rng.integers(0, len(all_seqs), len(all_seqs))])
        boots.append([np.sort(st[bi][y[bi] == c]) for c in range(M)])
    print(f"\n### Mondrian {kind}, variante {variant}: n0 per classe={dict(zip(C, n0))}, T per classe={dict(zip(C, Tc))}",
          flush=True)
    for a, b in combos:
        print(f"  alpha={a} {b} (delta_classe={dcls[b]:.4f}): campioni di classe oltre D_cal per q finito = "
              f"{dict(zip(C, need[(a, b)]))}", flush=True)
    agg = {}
    for seed in range(N_SEEDS):
        order = np.random.default_rng(seed).permutation(len(test))
        idx = np.concatenate([blocks[test[i]] for i in order])
        sc, yy, sv = SC[idx], y[idx], st[idx]
        pools = [list(np.sort(st[cal & (y == c)])) for c in range(M)]
        sz = list(n0)
        def qval(key, c):
            r = tabs[key][sz[c]]
            return pools[c][r - 1] if r > 0 else np.inf
        cur = {key: np.array([qval(key, c) for c in range(M)]) for key in combos}
        Q = {key: np.empty((T, M)) for key in combos}
        for t in range(T):
            for key in combos:
                Q[key][t] = cur[key]
            c = yy[t]
            bisect.insort(pools[c], sv[t]); sz[c] += 1
            for key in combos:
                cur[key][c] = qval(key, c)
        for key in combos:
            a, b = key
            q = Q[key]
            S_ = sc <= q
            cov = S_[np.arange(T), yy]; size = S_.sum(1)
            Fp = np.column_stack([ecdf(ref_c[c], q[:, c]) for c in range(M)])
            vp = (Fp < 1 - a).any(0)
            vb, miss = np.zeros(M, bool), 0
            for c in range(M):
                if len(boots[seed][c]):
                    vb[c] = (ecdf(boots[seed][c], q[:, c]) < 1 - a).any()
                else:
                    miss += 1
            r = agg.setdefault(key, {k: [] for k in ("vp", "vb", "miss", "mis", "size", "empty", "cmis", "csize", "ninf")})
            r["vp"].append(vp); r["vb"].append(vb); r["miss"].append(miss)
            r["mis"].append(1 - cov.mean()); r["size"].append(size.mean()); r["empty"].append((size == 0).mean())
            r["cmis"].append([1 - cov[yy == c].mean() for c in range(M)])
            r["csize"].append([size[yy == c].mean() for c in range(M)])
            r["ninf"].append(np.isinf(q).sum(0))
    rows, crows = [], []
    for (a, b), r in agg.items():
        vp, vb = np.array(r["vp"]), np.array(r["vb"])
        rows.append(dict(kind=kind, variant=variant, alpha=a, budget=b, delta_class=dcls[b], T=T,
                         P_viol_any=vp.any(1).mean(), P_viol_any_boot=vb.any(1).mean(),
                         n_boot_missing_class=int(np.sum(r["miss"])),
                         miscov=np.mean(r["mis"]), miscov_max=np.max(r["mis"]), size=np.mean(r["size"]),
                         frac_empty=np.mean(r["empty"])))
        cm, cs, ni = np.mean(r["cmis"], 0), np.mean(r["csize"], 0), np.mean(r["ninf"], 0)
        for c, name in enumerate(C):
            crows.append(dict(kind=kind, variant=variant, alpha=a, budget=b, true_class=name, n0=n0[c], T_class=Tc[c],
                              need_extra_for_finite=need[(a, b)][c], steps_q_inf_mean=ni[c],
                              P_viol_c=vp[:, c].mean(), P_viol_c_boot=vb[:, c].mean(), miscov=cm[c], size=cs[c]))
        print(f"  a={a:.2f} {b:8s} P(viol) any={rows[-1]['P_viol_any']:.3f}/{rows[-1]['P_viol_any_boot']:.3f} "
              f"miscov={rows[-1]['miscov']:.4f} size={rows[-1]['size']:.3f} vuoti={rows[-1]['frac_empty']:.3f} | "
              + " ".join(f"{n}: mis={cm[c]:.3f} Pv={vp[:, c].mean():.3f}/{vb[:, c].mean():.3f} inf={ni[c]:.0f}"
                         for c, n in enumerate(C)), flush=True)
    return rows, crows


def main():
    rows, crows = [], []
    for kind in KINDS:
        for v in U.VARIANTS:
            r, c = run(kind, v); rows += r; crows += c
    pd.DataFrame(rows).to_csv(os.path.join(RES, "exp2c_mondrian_summary.csv"), index=False, float_format="%.5g")
    pd.DataFrame(crows).to_csv(os.path.join(RES, "exp2c_mondrian_perclass.csv"), index=False, float_format="%.5g")


if __name__ == "__main__":
    main()

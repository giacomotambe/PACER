"""
Esperimento 2c, PARTE 1 -- uso online del thinning: PACER si calibra sullo stream sfoltito (thin-N), ma
l'insieme {c : s_c(x) <= q_t} si calcola per OGNI detection TP dello stream, con l'ultimo q_t disponibile.
Riusa exp2b_units.py (build_units, thin_mask, load_tp) e quantile_tupac.py INVARIATO
(quantile_from_sorted_pool, bound="kl", h(t)=1/(t(t+1))).

Contiene anche rank_table(), usata dalle altre parti dell'Esp. 2c: il rango scelto da quantile_from_sorted_pool
dipende solo da (s, alpha, delta); lo si calcola UNA volta per s = 1..S chiamando la funzione invariata su
pool=[1..s] (equivalenza con pacer_ranks dell'Esp. 2b verificata: identica per la baseline A, alpha=0.05).

SCELTE NON DA SPEC:
  * Stream di valutazione = TUTTE le detection TP delle sequenze di test, in ordine (frame, indice di detection)
    dentro la sequenza, ordine tra sequenze da default_rng(seed), seed 0..199 (come Esp. 2/2b).
  * Ordine dentro il frame: le detection si processano una alla volta nell'ordine dello stream; ognuna usa il
    q corrente; se la detection e' tenuta dalla regola thin-N, dopo il passo (lag 0) il suo score vero entra nel
    pool. Quindi una detection dello stesso frame che viene dopo una tenuta vede gia' il q aggiornato.
  * D_cal = detection TP tenute dalla regola thin-N nelle sequenze di calibrazione (come Esp. 2b).
  * P(viol) "all": F_s = CDF empirica degli score veri di TUTTE le detection TP delle 21 sequenze (pool) o di un
    bootstrap delle 21 sequenze (boot, rng 99_999, come Esp. 2/2b). In piu' P(viol) "thinref", con F_s calcolata
    sulle sole detection tenute (il riferimento usato nell'Esp. 2b), per separare l'effetto del riferimento.
  * "Mai vuoti": se l'insieme e' vuoto si aggiunge argmax_c kappa_c (Esp. 2b).
"""
import bisect
import functools
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "00_common", "calibration"))
from quantile_tupac import HFunction, quantile_from_sorted_pool  # noqa: E402
import exp2b_units as U  # noqa: E402

RES = os.path.join(HERE, "results")
ALPHAS, DELTA = (0.05, 0.10, 0.15), 0.10
N_SEEDS = int(os.environ.get("N_SEEDS", 200))
NS = (10, 30)
H = HFunction("heavy_tail")


@functools.lru_cache(maxsize=None)
def rank_table(alpha, delta, s_max=29760):
    """k[s] = rango (1-based) scelto da quantile_from_sorted_pool con pool di taglia s; -1 se q=+inf."""
    k = np.full(s_max + 1, -1, dtype=np.int64)
    for s in range(1, s_max + 1):
        r = quantile_from_sorted_pool(np.arange(1, s + 1, dtype=float), s, alpha, delta, H)
        k[s] = int(r) if np.isfinite(r) else -1
    return k


def ecdf(ref_sorted, q):
    q = np.asarray(q, float)
    return np.where(np.isfinite(q), np.searchsorted(ref_sorted, q, side="right") / len(ref_sorted), 1.0)


def boot_refs(scores, seqs, n, seed=99_999):
    """Bootstrap delle sequenze come in Esp. 2/2b: uno per seed, ECDF ordinate."""
    all_seqs = sorted(set(seqs)); idx = {s: np.where(seqs == s)[0] for s in all_seqs}
    rng = np.random.default_rng(seed)
    return [np.sort(scores[np.concatenate([idx[all_seqs[j]] for j in rng.integers(0, len(all_seqs), len(all_seqs))])])
            for _ in range(n)]


def run_online(variant, N):
    C = U.VARIANTS[variant]; M = len(C)
    d, K = U.load_tp(variant)
    SC = 1.0 - K
    y, seqs = d.y.to_numpy(), d.seq.to_numpy()
    keep = U.thin_mask(d, N)
    st = SC[np.arange(len(y)), y]
    cal = np.isin(seqs, U.CAL_SEQS)
    test = sorted(set(seqs[~cal])); blocks = {s: np.where(seqs == s)[0] for s in test}
    ref_all = np.sort(st); ref_thin = np.sort(st[keep])
    boots_all = boot_refs(st, seqs, N_SEEDS)
    boots_thin = boot_refs(st[keep], seqs[keep], N_SEEDS)
    cal_pool = np.sort(st[cal & keep]); n0 = len(cal_pool)
    T = int((~cal).sum()); T_kept = int((~cal & keep).sum())
    tabs = {a: rank_table(a, DELTA) for a in ALPHAS}
    print(f"\n### online thin-{N}, variante {variant}: n0={n0} (tenute in D_cal), stream T={T} detection "
          f"(di cui {T_kept} tenute e usate per aggiornare q)", flush=True)
    agg = {}
    for seed in range(N_SEEDS):
        order = np.random.default_rng(seed).permutation(len(test))
        idx = np.concatenate([blocks[test[i]] for i in order])
        sc, yy, kp, sv = SC[idx], y[idx], keep[idx], st[idx]
        pool = list(cal_pool); s = n0
        qpath = {a: np.empty(T) for a in ALPHAS}
        for t in range(T):
            for a in ALPHAS:
                r = tabs[a][s]
                qpath[a][t] = pool[r - 1] if r > 0 else np.inf
            if kp[t]:
                bisect.insort(pool, sv[t]); s += 1
        amax = K[idx].argmax(1)
        for a in ALPHAS:
            base = sc <= qpath[a][:, None]
            empty = ~base.any(1)
            ne = base.copy(); ne[empty, amax[empty]] = True
            Fa, Ft = ecdf(ref_all, qpath[a]), ecdf(ref_thin, qpath[a])
            v = dict(viol_all=bool((Fa < 1 - a).any()), viol_all_boot=bool((ecdf(boots_all[seed], qpath[a]) < 1 - a).any()),
                     viol_thinref=bool((Ft < 1 - a).any()),
                     viol_thinref_boot=bool((ecdf(boots_thin[seed], qpath[a]) < 1 - a).any()),
                     n_inf=int(np.isinf(qpath[a]).sum()))
            for m, S_ in (("online", base), ("online_nonempty", ne)):
                cov = S_[np.arange(T), yy]; size = S_.sum(1)
                r = agg.setdefault((a, m), {k: [] for k in ("v", "mis", "size", "dist", "cmis", "csize", "empty",
                                                           "mis_kept", "mis_notkept")})
                r["v"].append(v); r["mis"].append(1 - cov.mean()); r["size"].append(size.mean())
                r["dist"].append(np.bincount(size, minlength=M + 1) / T)
                r["cmis"].append([1 - cov[yy == c].mean() for c in range(M)])
                r["csize"].append([size[yy == c].mean() for c in range(M)])
                r["empty"].append(empty.mean())
                r["mis_kept"].append(1 - cov[kp].mean()); r["mis_notkept"].append(1 - cov[~kp].mean())
    rows, crows = [], []
    for (a, m), r in agg.items():
        V = pd.DataFrame(r["v"]); dist = np.mean(r["dist"], 0)
        rows.append(dict(variant=variant, N=N, alpha=a, method=m, n0=n0, T=T, T_kept=T_kept,
                         n_inf_steps_mean=V.n_inf.mean(),
                         P_viol_all=V.viol_all.mean(), P_viol_all_boot=V.viol_all_boot.mean(),
                         P_viol_thinref=V.viol_thinref.mean(), P_viol_thinref_boot=V.viol_thinref_boot.mean(),
                         miscov=np.mean(r["mis"]), miscov_max=np.max(r["mis"]), size=np.mean(r["size"]),
                         frac_empty_before=np.mean(r["empty"]),
                         miscov_on_kept=np.mean(r["mis_kept"]), miscov_on_notkept=np.mean(r["mis_notkept"]),
                         **{f"frac_size{k}": dist[k] for k in range(M + 1)}))
        cm, cs = np.mean(r["cmis"], 0), np.mean(r["csize"], 0)
        for c, name in enumerate(C):
            crows.append(dict(variant=variant, N=N, alpha=a, method=m, true_class=name,
                              n_test=int((y[~cal] == c).sum()), miscov=cm[c], size=cs[c]))
        if m == "online":
            print(f"  a={a:.2f} P(viol) all={rows[-1]['P_viol_all']:.3f}/{rows[-1]['P_viol_all_boot']:.3f} "
                  f"thinref={rows[-1]['P_viol_thinref']:.3f}/{rows[-1]['P_viol_thinref_boot']:.3f} "
                  f"miscov={rows[-1]['miscov']:.4f} (tenute {rows[-1]['miscov_on_kept']:.4f}, "
                  f"non tenute {rows[-1]['miscov_on_notkept']:.4f}) size={rows[-1]['size']:.3f} "
                  f"vuoti={rows[-1]['frac_empty_before']:.3f}", flush=True)
    return rows, crows


def main():
    rows, crows = [], []
    for N in NS:
        for v in U.VARIANTS:
            r, c = run_online(v, N); rows += r; crows += c
    pd.DataFrame(rows).to_csv(os.path.join(RES, "exp2c_online_summary.csv"), index=False, float_format="%.5g")
    pd.DataFrame(crows).to_csv(os.path.join(RES, "exp2c_online_perclass.csv"), index=False, float_format="%.5g")


if __name__ == "__main__":
    main()

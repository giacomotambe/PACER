"""
Esperimento 2 (livello 1 su dati reali) -- PASSO 3: calibrazione online PACER sullo stream YOLO/KITTI.
Replica la struttura di 11_multiclass/exp1_synthetic_classification.py con le confidenze reali
(results/exp1_yolo_detections.csv, prodotto da exp1_yolo_extract.py). Stimatore: quantile_tupac.py
(quantile_from_sorted_pool, bound="kl", h(t)=1/(t(t+1))), riusato SENZA modifiche.

Metodi: PACER-LAC, PACER-APS (confidenze rinormalizzate), statico (split-CP, quantile fisso su D_cal),
non calibrato (LAC: s<=alpha_c; APS: s<=1-alpha_c), argmax.  alpha_c in {0.05,0.10,0.15}, delta_c=0.1.
Varianti di classi A (pedone/ciclista/veicolo) e B (vru/veicolo), come nell'estrazione.

SCELTE (quelle non fissate dalla spec marcate [NON SPEC]):
  * Popolazione: solo detection TP (oggetto rilevato e associato), TAU_DET=0.25 (vedi exp1_yolo_extract.py).
  * Split per SEQUENZA [NON SPEC, concordata]: D_cal = sequenze 0001, 0015, 0016, 0017; test = le altre 17.
  * Stream: sequenze di test in ordine temporale (frame crescente; dentro il frame per indice di detection,
    cioe' confidenza YOLO decrescente) [NON SPEC], ordine tra sequenze permutato con
    np.random.default_rng(seed), seed = 0..N_SEEDS-1, N_SEEDS=200 [NON SPEC, spec: >=100].
  * Etichetta vera rivelata dopo ogni passo (lag 0); quantile PACER aggiornato a OGNI passo (STRIDE=1;
    il sintetico usava 5). Il pool parte da D_cal (warm start) e cresce con gli score dello stream.
  * Implementazione: il rango scelto da quantile_from_sorted_pool dipende solo da (s, alpha, delta), non dai
    valori del pool; lo si ottiene chiamando la funzione INVARIATA su pool=[1..s] e si legge la statistica
    d'ordine corrispondente (equivalenza verificata su 300 casi con ties, 0 discordanze).
  * F_s [NON SPEC, concordata]: CDF empirica dello score della classe vera su TUTTI i TP delle 21 sequenze
    (riferimento "pool"). Controllo: per ogni seed, F_s da un bootstrap delle 21 sequenze con reinserimento
    (riferimento "boot"); per statico e non calibrato (quantile fisso, split fisso) e' l'unica sorgente di
    variabilita' tra seed.
  * APS: deterministico (non randomizzato), s(x,y) = somma delle confidenze rinormalizzate >= quella di y.
"""
import bisect
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "00_common", "calibration"))
from quantile_tupac import HFunction, quantile_from_sorted_pool, static_split_conformal_quantile  # noqa: E402

RES = os.path.join(HERE, "results")
CAL_SEQS = ["0001", "0015", "0016", "0017"]
ALPHAS, DELTA = (0.05, 0.10, 0.15), 0.10
N_SEEDS = int(os.environ.get("N_SEEDS", 200))
VARIANTS = {"A": ["pedone", "ciclista", "veicolo"], "B": ["vru", "veicolo"]}
SCORES = ("lac", "aps")
METHODS = ("pacer", "static", "uncal", "argmax")


def class_scores(K, score):
    """(n, M) score di ogni classe candidata."""
    if score == "lac":
        return 1.0 - K
    P = K / K.sum(1, keepdims=True)
    return (P[:, None, :] * (P[:, None, :] >= P[:, :, None])).sum(-1)


def load(variant):
    d = pd.read_csv(os.path.join(RES, "exp1_yolo_detections.csv"), dtype={"seq": str})
    d = d[d.status == "TP"].sort_values(["seq", "frame", "det"]).reset_index(drop=True)
    C = VARIANTS[variant]
    K = d[[f"k{variant}_{c}" for c in C]].to_numpy()
    S = pd.Categorical(d[f"true{variant}"], C).codes
    return d, K, S, C


_RANK_CACHE = {}


def pacer_ranks(n0, T, alpha, h):
    """k(s) per s = n0..n0+T-1 (pool prima dell'osservazione t). Dipende solo da (n0, T, alpha)."""
    if (n0, T, alpha) in _RANK_CACHE:
        return _RANK_CACHE[(n0, T, alpha)]
    out = np.empty(T, dtype=np.int64)
    for t in range(T):
        s = n0 + t
        r = quantile_from_sorted_pool(np.arange(1, s + 1, dtype=float), s, alpha, DELTA, h)
        out[t] = int(r) if np.isfinite(r) else -1
    _RANK_CACHE[(n0, T, alpha)] = out
    return out


def ecdf(ref_sorted, q):
    q = np.asarray(q, float)
    return np.where(np.isfinite(q), np.searchsorted(ref_sorted, q, side="right") / len(ref_sorted), 1.0)


def main():
    h = HFunction("heavy_tail")
    rows, cls_rows, size_rows = [], [], []
    for variant, C in VARIANTS.items():
        d, K, S, _ = load(variant)
        M = len(C)
        seqs = d.seq.to_numpy()
        cal = np.isin(seqs, CAL_SEQS)
        test_seqs = sorted(set(seqs[~cal]))
        blocks = {s: np.where(seqs == s)[0] for s in test_seqs}
        seq_idx_all = {s: np.where(seqs == s)[0] for s in sorted(set(seqs))}
        n0, T = int(cal.sum()), int((~cal).sum())
        print(f"\n### variante {variant}: n_cal={n0} (classi {np.bincount(S[cal], minlength=M).tolist()}), "
              f"T={T} (classi {np.bincount(S[~cal], minlength=M).tolist()}), sequenze test={len(test_seqs)}")
        for score in SCORES:
            SC = class_scores(K, score)
            s_true = SC[np.arange(len(S)), S]
            ref = np.sort(s_true)
            cal_sorted = np.sort(s_true[cal])
            # bootstrap delle sequenze per F_s (uno per seed, stesso per tutti i metodi)
            boot_rng = np.random.default_rng(99_999)
            all_seqs = sorted(seq_idx_all)
            boots = [np.sort(s_true[np.concatenate([seq_idx_all[all_seqs[j]] for j in
                                                    boot_rng.integers(0, len(all_seqs), len(all_seqs))])])
                     for _ in range(N_SEEDS)]
            ranks = {a: pacer_ranks(n0, T, a, h) for a in ALPHAS}
            for a in ALPHAS:
                assert (ranks[a] > 0).all(), "quantile PACER infinito: burn-in insufficiente"
            qs = {a: static_split_conformal_quantile(cal_sorted, a) for a in ALPHAS}
            nominal = {a: (a if score == "lac" else 1 - a) for a in ALPHAS}
            agg = {}
            for seed in range(N_SEEDS):
                order = np.random.default_rng(seed).permutation(len(test_seqs))
                idx = np.concatenate([blocks[test_seqs[i]] for i in order])
                st, sc, y = s_true[idx], SC[idx], S[idx]
                pool = list(cal_sorted)
                qpath = {a: np.empty(T) for a in ALPHAS}
                for t in range(T):
                    for a in ALPHAS:
                        qpath[a][t] = pool[ranks[a][t] - 1]
                    bisect.insort(pool, st[t])
                for a in ALPHAS:
                    sets = {"pacer": sc <= qpath[a][:, None], "static": sc <= qs[a],
                            "uncal": sc <= nominal[a], "argmax": np.eye(M, dtype=bool)[K[idx].argmax(1)]}
                    qfor = {"pacer": qpath[a], "static": np.array([qs[a]]), "uncal": np.array([nominal[a]])}
                    for m, st_set in sets.items():
                        cov = st_set[np.arange(T), y]
                        size = st_set.sum(1)
                        if m in qfor:
                            v_pool = bool((ecdf(ref, qfor[m]) < 1 - a).any())
                            v_boot = bool((ecdf(boots[seed], qfor[m]) < 1 - a).any())
                        else:
                            v_pool = v_boot = np.nan
                        key = (variant, score, a, m)
                        r = agg.setdefault(key, dict(viol=[], viol_boot=[], mis=[], size=[], dist=[], cls_mis=[],
                                                     cls_size=[], q_end=[]))
                        r["viol"].append(v_pool); r["viol_boot"].append(v_boot)
                        r["mis"].append(1 - cov.mean()); r["size"].append(size.mean())
                        r["dist"].append(np.bincount(size, minlength=M + 1) / T)
                        r["cls_mis"].append([1 - cov[y == c].mean() for c in range(M)])
                        r["cls_size"].append([size[y == c].mean() for c in range(M)])
                        r["q_end"].append(qfor[m][-1] if m in qfor else np.nan)
            for (v, sco, a, m), r in agg.items():
                rows.append(dict(variant=v, score=sco, alpha=a, method=m,
                                 P_viol=np.mean(r["viol"]) if m != "argmax" else np.nan,
                                 P_viol_boot=np.mean(r["viol_boot"]) if m != "argmax" else np.nan,
                                 miscov=np.mean(r["mis"]), miscov_sd=np.std(r["mis"]),
                                 miscov_max=np.max(r["mis"]), size=np.mean(r["size"]),
                                 q_final=np.mean(r["q_end"]),
                                 F_at_qfinal=float(ecdf(ref, np.mean(r["q_end"]))) if m != "argmax" else np.nan))
                dist = np.mean(r["dist"], 0)
                size_rows.append(dict(variant=v, score=sco, alpha=a, method=m,
                                      **{f"frac_size{k}": dist[k] for k in range(len(dist))}))
                cm, cs = np.mean(r["cls_mis"], 0), np.mean(r["cls_size"], 0)
                for c, name in enumerate(VARIANTS[v]):
                    cls_rows.append(dict(variant=v, score=sco, alpha=a, method=m, true_class=name,
                                         n_test=int((S[~cal] == c).sum()), miscov=cm[c], size=cs[c]))
            print(f"  score={score}: fatto ({N_SEEDS} seed)", flush=True)
    R = pd.DataFrame(rows); D = pd.DataFrame(size_rows); Cc = pd.DataFrame(cls_rows)
    R.to_csv(os.path.join(RES, "exp1_yolo_calib_summary.csv"), index=False, float_format="%.5g")
    D.to_csv(os.path.join(RES, "exp1_yolo_calib_sizedist.csv"), index=False, float_format="%.5g")
    Cc.to_csv(os.path.join(RES, "exp1_yolo_calib_perclass.csv"), index=False, float_format="%.5g")
    pd.set_option("display.width", 200)
    for v in VARIANTS:
        for sco in SCORES:
            print(f"\n=== variante {v}, score {sco}: P(viol)[pool] / P(viol)[boot] / miscov / size ===")
            sub = R[(R.variant == v) & (R.score == sco)]
            tab = sub.assign(cell=sub.apply(lambda r: f"{r.P_viol:.3f}/{r.P_viol_boot:.3f}/{r.miscov:.4f}/{r['size']:.2f}", 1))
            print(tab.pivot(index="alpha", columns="method", values="cell")[list(METHODS)].to_string())
            sc = Cc[(Cc.variant == v) & (Cc.score == sco)]
            print("miscov per classe vera:")
            print(sc.pivot_table(index=["alpha", "method"], columns="true_class", values="miscov").round(4)
                  .reindex(columns=VARIANTS[v]).to_string())


if __name__ == "__main__":
    main()

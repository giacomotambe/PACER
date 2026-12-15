"""
Esperimento 2b -- unita' statistica dello stream e insiemi mai vuoti (YOLO su KITTI tracking, livello 1 PACER).
Estende l'Esperimento 2 (exp1_yolo_calibrate.py, exp1_yolo_cmd.py) senza modificarne i file. Riusa
results/exp1_yolo_detections.csv (nessuna nuova inferenza). Stimatore: quantile_tupac.py INVARIATO
(quantile_from_sorted_pool, bound="kl", h(t)=1/(t(t+1)) = HFunction("heavy_tail")), delta_c=0.1.

UNITA' DELLO STREAM (score LAC; APS escluso perche' degenere, vedi Esp. 2):
  baseline   : una detection TP = un campione (come Esp. 2).
  track-max  : un campione per TRACCIA GT-associata (seq, track_id); score della classe candidata c =
               max sulle detection TP della traccia di (1 - kappa_c).
  track-mean : come track-max con la media.
  thin-N     : per ogni traccia si tiene la prima detection TP, poi la prima con frame >= ultimo tenuto + N
               (N=10 -> 1 s, N=30 -> 3 s a 10 Hz); score per detection come baseline.
Lo stesso tipo di unita' si usa per D_cal (calibrazione) e per lo stream, e per il riferimento F_s.

SCELTE NON DA SPEC (dichiarate anche nella nota 2b):
  * Fine traccia = frame dell'ULTIMA detection TP della traccia (non l'ultimo frame del GT): e' l'istante in cui
    lo score aggregato e' noto. A parita' di frame di fine, ordine per track_id.
  * Traccia = (sequenza, track_id GT) ristretta alle detection TP con TAU_DET=0.25 (come Esp. 2); tracce senza
    TP non esistono per lo stream (sono falsi negativi, fuori garanzia).
  * Insieme a livello traccia = {c : s_c(traccia) <= q}, con s_c aggregato (max o media) come sopra; la classe
    vera della traccia e' costante (verificato: 0 tracce con tipo GT misto).
  * thin-N: la regola si applica anche a D_cal (coerenza calibrazione/stream). Ordine dello stream: temporale
    dentro la sequenza (frame, poi indice di detection), come la baseline.
  * Ordine tra sequenze permutato con np.random.default_rng(seed), seed 0..199; F_s "pool" = CDF empirica degli
    score delle unita' delle 21 sequenze; F_s "boot" = bootstrap delle 21 sequenze, rng(99_999), uno per seed
    (stessa costruzione dell'Esp. 2, quindi la baseline riproduce i numeri dell'Esp. 2).
  * Burn-in: finche' quantile_from_sorted_pool restituisce +inf, l'insieme e' l'intero C (copertura banale) e
    F_s(q)=1; si riporta il numero di passi con q=+inf.
  * "Mai vuoti" (modifica 5): se l'insieme PACER-LAC e' vuoto si aggiunge argmax_c kappa_agg(c), con
    kappa_agg = 1 - s_c aggregato (per track-max: min_t kappa_c; per track-mean: media; per detection: kappa).
    Il quantile non cambia, quindi P(viol) (definita su F_s(q_t)) e' identica per costruzione.
  * Statico (split-CP, quantile fisso su D_cal) riportato come riferimento, senza "mai vuoti".
  * Diagnostica CMD sullo stream del seed 0 (funzioni di exp1_yolo_cmd.py):
      A2: R^2 OLS delle feature F_{s-1}-misurabili vs nullo con permutazione delle unita' (300 perm.);
      B : autocorrelazione lag 1-5 (banda +-2/sqrt(n));
      C2: Ville al livello operativo (soglia = quantile 0.90 di D_cal, p_hat=0.9, alternativa q=0.7, delta=0.1),
          raggruppato per TRACCIA (solo per baseline/thin: con track-max/mean c'e' un campione per traccia) e
          per SEQUENZA (tutte le varianti, per confronto);
      D : chi^2 di omogeneita' tra le 21 sequenze della quota di unita' con score > q_pop(1-a), a=0.05 e 0.10;
          p-value Monte Carlo (2000 permutazioni delle etichette di sequenza tra le unita'), perche' con poche
          tracce per sequenza l'approssimazione chi^2 non vale.
"""
import bisect
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "00_common", "calibration"))
from quantile_tupac import HFunction, quantile_from_sorted_pool, static_split_conformal_quantile  # noqa: E402
import exp1_yolo_cmd as CMD  # noqa: E402

RES = os.path.join(HERE, "results")
CAL_SEQS = ["0001", "0015", "0016", "0017"]
ALPHAS, DELTA = (0.05, 0.10, 0.15), 0.10
N_SEEDS = int(os.environ.get("N_SEEDS", 200))
VARIANTS = {"A": ["pedone", "ciclista", "veicolo"], "B": ["vru", "veicolo"]}
KINDS = ["baseline", "track-max", "track-mean", "thin-10", "thin-30"]
N_PERM_CMD, N_PERM_D = 300, 2000


# ------------------------------------------------------------------ unita'
def load_tp(variant):
    d = pd.read_csv(os.path.join(RES, "exp1_yolo_detections.csv"), dtype={"seq": str})
    d = d[d.status == "TP"].sort_values(["seq", "frame", "det"]).reset_index(drop=True)
    C = VARIANTS[variant]
    d["y"] = pd.Categorical(d[f"true{variant}"], C).codes
    return d, d[[f"k{variant}_{c}" for c in C]].to_numpy()


def thin_mask(d, N):
    keep = np.zeros(len(d), bool)
    for _, g in d.groupby(["seq", "track_id"], sort=False):
        last = -10 ** 9
        for i, f in zip(g.index, g.frame):
            if f >= last + N:
                keep[i] = True; last = f
    return keep


def build_units(kind, variant):
    """Ritorna dict con: seq (n,), track (n,), y (n,), SC (n,M) score LAC per classe, gia' in ordine temporale
    dentro ogni sequenza."""
    d, K = load_tp(variant)
    SC = 1.0 - K
    if kind == "baseline" or kind.startswith("thin-"):
        m = np.ones(len(d), bool) if kind == "baseline" else thin_mask(d, int(kind.split("-")[1]))
        return dict(seq=d.seq.to_numpy()[m], track=d.track_id.to_numpy()[m], y=d.y.to_numpy()[m], SC=SC[m])
    agg = "max" if kind == "track-max" else "mean"
    cols = [f"s{j}" for j in range(SC.shape[1])]
    t = pd.concat([d[["seq", "track_id", "frame", "y"]], pd.DataFrame(SC, columns=cols)], axis=1)
    g = t.groupby(["seq", "track_id"]).agg(end=("frame", "max"), y=("y", "first"), **{c: (c, agg) for c in cols})
    g = g.reset_index().sort_values(["seq", "end", "track_id"]).reset_index(drop=True)
    return dict(seq=g.seq.to_numpy(), track=g.track_id.to_numpy(), y=g.y.to_numpy(), SC=g[cols].to_numpy())


# ------------------------------------------------------------------ PACER
_RANKS = {}


def pacer_ranks(n0, T, alpha, h):
    key = (n0, T, alpha)
    if key not in _RANKS:
        out = np.empty(T, dtype=np.int64)
        for t in range(T):
            s = n0 + t
            r = quantile_from_sorted_pool(np.arange(1, s + 1, dtype=float), s, alpha, DELTA, h)
            out[t] = int(r) if np.isfinite(r) else -1
        _RANKS[key] = out
    return _RANKS[key]


def ecdf(ref_sorted, q):
    q = np.asarray(q, float)
    return np.where(np.isfinite(q), np.searchsorted(ref_sorted, q, side="right") / len(ref_sorted), 1.0)


def run_calibration(kind, variant, h):
    U = build_units(kind, variant)
    C = VARIANTS[variant]; M = len(C)
    seqs, y, SC = U["seq"], U["y"], U["SC"]
    st = SC[np.arange(len(y)), y]
    cal = np.isin(seqs, CAL_SEQS)
    test = sorted(set(seqs[~cal])); blocks = {s: np.where(seqs == s)[0] for s in test}
    all_seqs = sorted(set(seqs)); seq_idx = {s: np.where(seqs == s)[0] for s in all_seqs}
    n0, T = int(cal.sum()), int((~cal).sum())
    ref = np.sort(st); cal_sorted = np.sort(st[cal])
    boot_rng = np.random.default_rng(99_999)
    boots = [np.sort(st[np.concatenate([seq_idx[all_seqs[j]] for j in boot_rng.integers(0, len(all_seqs), len(all_seqs))])])
             for _ in range(N_SEEDS)]
    ranks = {a: pacer_ranks(n0, T, a, h) for a in ALPHAS}
    qs = {a: static_split_conformal_quantile(cal_sorted, a) for a in ALPHAS}
    info = dict(kind=kind, variant=variant, n0=n0, T=T,
                n0_per_class=np.bincount(y[cal], minlength=M).tolist(),
                T_per_class=np.bincount(y[~cal], minlength=M).tolist(),
                n_inf_steps={str(a): int((ranks[a] < 0).sum()) for a in ALPHAS})
    print(f"\n### {kind} / variante {variant}: n0={n0} {info['n0_per_class']}  T={T} {info['T_per_class']}  "
          f"passi con q=+inf: {info['n_inf_steps']}", flush=True)
    agg = {}
    for seed in range(N_SEEDS):
        order = np.random.default_rng(seed).permutation(len(test))
        idx = np.concatenate([blocks[test[i]] for i in order])
        s_true, sc, yy = st[idx], SC[idx], y[idx]
        kag_argmax = (1.0 - sc).argmax(1)
        pool = list(cal_sorted)
        qpath = {a: np.empty(T) for a in ALPHAS}
        for t in range(T):
            for a in ALPHAS:
                r = ranks[a][t]
                qpath[a][t] = pool[r - 1] if r > 0 else np.inf
            bisect.insort(pool, s_true[t])
        for a in ALPHAS:
            base = sc <= qpath[a][:, None]
            empty = ~base.any(1)
            ne = base.copy(); ne[empty, kag_argmax[empty]] = True
            sets = {"pacer": base, "pacer_nonempty": ne, "static": sc <= qs[a]}
            qfor = {"pacer": qpath[a], "pacer_nonempty": qpath[a], "static": np.array([qs[a]])}
            for m, S_ in sets.items():
                cov = S_[np.arange(T), yy]; size = S_.sum(1)
                r = agg.setdefault((a, m), {k: [] for k in ("viol", "viol_boot", "mis", "size", "dist", "cmis",
                                                             "csize", "empty_before")})
                r["viol"].append(bool((ecdf(ref, qfor[m]) < 1 - a).any()))
                r["viol_boot"].append(bool((ecdf(boots[seed], qfor[m]) < 1 - a).any()))
                r["mis"].append(1 - cov.mean()); r["size"].append(size.mean())
                r["dist"].append(np.bincount(size, minlength=M + 1) / T)
                r["cmis"].append([1 - cov[yy == c].mean() if (yy == c).any() else np.nan for c in range(M)])
                r["csize"].append([size[yy == c].mean() if (yy == c).any() else np.nan for c in range(M)])
                r["empty_before"].append(empty.mean())
    rows, crow = [], []
    for (a, m), r in agg.items():
        dist = np.mean(r["dist"], 0)
        rows.append(dict(kind=kind, variant=variant, alpha=a, method=m, n0=n0, T=T,
                         n_inf_steps=info["n_inf_steps"][str(a)],
                         P_viol=np.mean(r["viol"]), P_viol_boot=np.mean(r["viol_boot"]),
                         miscov=np.mean(r["mis"]), miscov_max=np.max(r["mis"]), size=np.mean(r["size"]),
                         frac_empty_before=np.mean(r["empty_before"]),
                         **{f"frac_size{k}": dist[k] for k in range(M + 1)}))
        cm, cs = np.nanmean(r["cmis"], 0), np.nanmean(r["csize"], 0)
        for c, name in enumerate(C):
            crow.append(dict(kind=kind, variant=variant, alpha=a, method=m, true_class=name,
                             n_test=int((y[~cal] == c).sum()), miscov=cm[c], size=cs[c]))
    return rows, crow, info


# ------------------------------------------------------------------ CMD
def chi2_stat(exceed, seq_codes, n_seq):
    n1 = np.bincount(seq_codes, weights=exceed, minlength=n_seq); n = np.bincount(seq_codes, minlength=n_seq)
    keep = n > 0; n1, n = n1[keep], n[keep]
    p = exceed.mean()
    if p in (0.0, 1.0):
        return 0.0
    e1, e0 = n * p, n * (1 - p)
    return float(np.sum((n1 - e1) ** 2 / e1 + ((n - n1) - e0) ** 2 / e0))


def run_cmd(kind, variant):
    U = build_units(kind, variant)
    seqs, y, SC, trk = U["seq"], U["y"], U["SC"], U["track"]
    st = SC[np.arange(len(y)), y]
    cal = np.isin(seqs, CAL_SEQS)
    test = sorted(set(seqs[~cal])); blocks = {s: np.where(seqs == s)[0] for s in test}
    order = np.random.default_rng(0).permutation(len(test))
    idx = np.concatenate([blocks[test[i]] for i in order])
    r, r_dcal = st[idx], st[cal]
    out = dict(kind=kind, variant=variant, n_stream=int(len(r)), n_dcal=int(len(r_dcal)))
    thresholds = list(np.percentile(r_dcal, [25, 50, 75]))
    if len(r) > 3 * CMD.MIN_LAG_HISTORY:
        obs = CMD.r2_all(r, thresholds)
        rng = np.random.default_rng(CMD.SEED * 1000 + 2)
        null = np.array([CMD.r2_all(rng.permutation(r), thresholds) for _ in range(N_PERM_CMD)])
        p = [float((null[:, j] >= obs[j]).mean()) for j in range(len(obs))]
        out.update(A2_r2_cont=obs[0], A2_r2_max_ind=max(obs[1:]), A2_p_min=min(p), A2_reject=bool(min(p) < 0.05))
    ac = CMD.autocorr(r)
    out.update(B_lag1=ac[0]["autocorr"], B_max_abs=max(abs(a["autocorr"]) for a in ac), B_band=ac[0]["band_2se"],
               B_n_sig=int(sum(a["significant"] for a in ac)))
    thr90 = float(np.quantile(r_dcal, 0.90))
    seq_s, trk_s = seqs[idx], trk[idx]
    if kind in ("baseline",) or kind.startswith("thin-"):
        groups = [r[(seq_s == s) & (trk_s == t)] for s in test for t in np.unique(trk_s[seq_s == s])]
        c = CMD.ville([g for g in groups if len(g)], thr90, 0.90, 0.70)
        out.update(C2_track=c["empirical_P_sup_M_ge_1_over_delta"], C2_track_n=c["n_tracks"])
    else:
        out.update(C2_track=np.nan, C2_track_n=0)
    c = CMD.ville([r[seq_s == s] for s in test], thr90, 0.90, 0.70)
    out.update(C2_seq=c["empirical_P_sup_M_ge_1_over_delta"], C2_seq_n=c["n_tracks"],
               C2_P_x1_stream=c["empirical_P_x1_stream"])
    allseq = sorted(set(seqs)); codes = pd.Categorical(seqs, allseq).codes
    rng = np.random.default_rng(7)
    for a in (0.05, 0.10):
        ex = (st > np.quantile(st, 1 - a)).astype(float)
        obs = chi2_stat(ex, codes, len(allseq))
        null = np.array([chi2_stat(ex, rng.permutation(codes), len(allseq)) for _ in range(N_PERM_D)])
        out[f"D_chi2_{a}"] = obs
        out[f"D_p_mc_{a}"] = float((1 + (null >= obs).sum()) / (1 + N_PERM_D))
        out[f"D_rate_range_{a}"] = [float(min(ex[codes == i].mean() for i in range(len(allseq)) if (codes == i).any())),
                                    float(max(ex[codes == i].mean() for i in range(len(allseq)) if (codes == i).any()))]
    return out


def main():
    h = HFunction("heavy_tail")
    only = os.environ.get("KINDS")
    kinds = only.split(",") if only else KINDS
    rows, crows, infos, cmds = [], [], [], []
    for kind in kinds:
        for v in VARIANTS:
            r, c, info = run_calibration(kind, v, h)
            rows += r; crows += c; infos.append(info)
            cm = run_cmd(kind, v); cmds.append(cm)
            sub = pd.DataFrame(r)
            for a in ALPHAS:
                p = sub[(sub.alpha == a) & (sub.method == "pacer")].iloc[0]
                pn = sub[(sub.alpha == a) & (sub.method == "pacer_nonempty")].iloc[0]
                print(f"  a={a:.2f} PACER P(viol)={p.P_viol:.3f}/{p.P_viol_boot:.3f} miscov={p.miscov:.4f} "
                      f"size={p['size']:.3f} vuoti={p.frac_empty_before:.3f} | mai-vuoti miscov={pn.miscov:.4f} "
                      f"size={pn['size']:.3f}", flush=True)
            print(f"  CMD: A2 p={cm.get('A2_p_min', np.nan):.3f} B lag1={cm['B_lag1']:+.3f} (banda {cm['B_band']:.3f}) "
                  f"C2 traccia={cm['C2_track']:.3f} C2 seq={cm['C2_seq']:.3f} D chi2(0.05)={cm['D_chi2_0.05']:.1f} "
                  f"p_mc={cm['D_p_mc_0.05']:.4f}", flush=True)
    suffix = "" if not only else "_" + "-".join(kinds)
    pd.DataFrame(rows).to_csv(os.path.join(RES, f"exp2b_summary{suffix}.csv"), index=False, float_format="%.5g")
    pd.DataFrame(crows).to_csv(os.path.join(RES, f"exp2b_perclass{suffix}.csv"), index=False, float_format="%.5g")
    pd.DataFrame(cmds).to_csv(os.path.join(RES, f"exp2b_cmd{suffix}.csv"), index=False, float_format="%.5g")
    json.dump(infos, open(os.path.join(RES, f"exp2b_units_info{suffix}.json"), "w"), indent=2)


if __name__ == "__main__":
    main()

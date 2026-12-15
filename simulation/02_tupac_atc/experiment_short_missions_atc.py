"""
Esperimento "missioni brevi indipendenti" su ATC (spec:
spec_short_missions_atc.md). Tutte e 10 le giornate ATC disponibili
(data_raw/atc_*.txt), split 20/40/40 (train/cal/test) per pedone per
giornata, stride=1 in calibrazione/test. Per ogni durata di blocco
T in {32,16,8,4,2,1} minuti, l'asse temporale di ogni giornata viene
diviso in blocchi indipendenti: per ciascun blocco si ricostruiscono
D_cal^(blocco) e test^(blocco) SOLO dai pedoni attivi in quell'intervallo,
e si esegue l'intera procedura di calibrazione online da zero (nessuno
stato condiviso tra blocchi).

Adattamenti per trattabilita' computazionale (documentati anche nel
report): predittore riusato (results/predictor.pt, non riallenato — §2
della spec, opzione di fallback dichiarata), N_BLOCKS_PER_DAY=10 blocchi
per giornata per livello T (100 blocchi/livello, posizionati a intervalli
regolari lungo la giornata), tetto di 30 pedoni cal + 30 pedoni test per
blocco (finestre COMPLETE per pedone incluso, non sottocampionate
singolarmente, per preservare la struttura di autocorrelazione entro
traiettoria a stride=1).
"""
import os
import sys
import time
import json
import numpy as np
import pandas as pd
import torch
import yaml

ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(ROOT, "data"))
sys.path.insert(0, os.path.join(ROOT, "calibration"))
sys.path.insert(0, os.path.join(ROOT, "predictor"))

from split import stratified_split                                     # noqa: E402
from windowing import build_windows, OBS_LEN, PRED_LEN, SEQ_LEN            # noqa: E402
from online_loop import predict_window, compute_cal_pools                    # noqa: E402
from nonconformity import mahalanobis_score, ellipse_area                       # noqa: E402
from quantile_tupac import HFunction, quantile_from_sorted_pool, static_split_conformal_quantile  # noqa: E402
from social_stgcnn import SocialSTGCNN                                             # noqa: E402

ATC_SITES = ["atc_20121024", "atc_20121028", "atc_20121031", "atc_20121104",
             "atc_20121107", "atc_20121111", "atc_20121114", "atc_20121118",
             "atc_20121121", "atc_20121125"]

TICKS_PER_MIN = 150  # 2.5 Hz -> 150 tick/minuto
N_BLOCKS_PER_DAY = 10
MAX_PEDS_PER_BLOCK = 20
MAX_WINDOWS_PER_PED_PER_BLOCK = 15  # pedoni che sostano a lungo altrimenti dominano il blocco
MIN_CAL_WINDOWS = 5  # sotto questa soglia il blocco e' "degenere", escluso


def load_site_df(site):
    path = os.path.join(ROOT, "data_raw", f"{site}.txt")
    df = pd.read_csv(path, sep="\t", header=None, names=["frame", "ped", "x", "y"],
                      dtype={"frame": np.int64, "ped": np.int64, "x": np.float32, "y": np.float32})
    df["frame_idx"] = df["frame"] // 10
    df = df.sort_values("frame_idx").reset_index(drop=True)
    return df


def make_site_data_slice(df, frame_idx_arr, lo_frame, hi_frame_incl, ped_whitelist=None):
    """Costruzione vettorizzata (pandas groupby, non loop per-riga) della
    slice frames/peds per un blocco. ped_whitelist (opzionale, gia' unione
    cal_active+test_active PRIMA del tetto per blocco) evita di processare
    pedoni che non serviranno comunque (blocchi molto affollati)."""
    lo = np.searchsorted(frame_idx_arr, lo_frame, side="left")
    hi = np.searchsorted(frame_idx_arr, hi_frame_incl, side="right")
    sub = df.iloc[lo:hi]
    if ped_whitelist is not None:
        sub = sub[sub["ped"].isin(ped_whitelist)]

    peds = {pid: list(zip(g["frame_idx"].tolist(), g["x"].tolist(), g["y"].tolist()))
            for pid, g in sub.groupby("ped", sort=False)}

    frames = {}
    for fi, g in sub.groupby("frame_idx", sort=False):
        frames[int(fi)] = dict(zip(g["ped"].tolist(), zip(g["x"].tolist(), g["y"].tolist())))
    return {"frames": frames, "peds": peds}


def cap_windows_per_ped(windows, max_n):
    """Limita a max_n finestre per pedone primario (le prime in ordine
    temporale, start_frame), cosi' un pedone che sosta a lungo nel blocco
    non domina il numero di eventi ne' i tempi di calcolo."""
    windows = sorted(windows, key=lambda w: w["start_frame"])
    counts = {}
    out = []
    for w in windows:
        pid = w["node_ids"][w["primary_idx"]]
        c = counts.get(pid, 0)
        if c < max_n:
            out.append(w)
            counts[pid] = c + 1
    return out


def run_block(model, cal_windows, test_windows, cfg, h_kind):
    """Procedura di calibrazione online completa, da zero, su un singolo
    blocco indipendente (nessuno stato condiviso con altri blocchi)."""
    H = cfg["H"]
    alpha, delta = cfg["alpha"], cfg["delta"]
    alpha_win = alpha / H
    h = HFunction(h_kind, mode=cfg.get("h_peaked_mode", 150))

    pools = compute_cal_pools(model, cal_windows, H)
    n0 = len(cal_windows)
    s = {k: n0 for k in range(1, H + 1)}
    q_static = {k: static_split_conformal_quantile(np.array(pools[k]), alpha_win) for k in range(1, H + 1)}

    events_by_k = {k: [] for k in range(1, H + 1)}
    for t_glob, w in enumerate(test_windows):
        mu_abs, Sigma = predict_window(model, w)
        truth = w["pred_abs"][:, w["primary_idx"], :]
        for k in range(1, H + 1):
            r = mahalanobis_score(truth[k - 1], mu_abs[k - 1], Sigma[k - 1])
            events_by_k[k].append((t_glob + k, r, Sigma[k - 1]))

    records = []
    for k in range(1, H + 1):
        events_by_k[k].sort(key=lambda e: e[0])
        pool_k = list(pools[k])
        for t_mat, r, Sigma_k in events_by_k[k]:
            import bisect
            bisect.insort(pool_k, r)
            s[k] += 1
            q_tupac = quantile_from_sorted_pool(np.array(pool_k), s[k], alpha_win, delta, h, t0=0, bound="kl")
            q_tuc = quantile_from_sorted_pool(np.array(pool_k), s[k], alpha_win, delta, h, t0=0, bound="hoeffding")
            records.append({
                "cov_tupac": bool(r <= q_tupac), "cov_tuc": bool(r <= q_tuc),
                "cov_static": bool(r <= q_static[k]),
                "area_tupac": ellipse_area(Sigma_k, q_tupac),
                "area_static": ellipse_area(Sigma_k, q_static[k]),
            })
    return records, n0


def lag1_autocorr(test_windows, model, H):
    rs, keys = [], []
    for w in test_windows:
        mu_abs, Sigma = predict_window(model, w)
        truth = w["pred_abs"][:, w["primary_idx"], :]
        r = mahalanobis_score(truth[H - 1], mu_abs[H - 1], Sigma[H - 1])
        rs.append(r)
        keys.append(w["node_ids"][w["primary_idx"]])
    pa, pb = [], []
    for i in range(1, len(rs)):
        if keys[i] == keys[i - 1]:
            pa.append(rs[i - 1]); pb.append(rs[i])
    if len(pa) < 5:
        return None, len(pa)
    return float(np.corrcoef(pa, pb)[0, 1]), len(pa)


def summarize_block(records):
    cov_tupac = float(np.mean([r["cov_tupac"] for r in records]))
    cov_tuc = float(np.mean([r["cov_tuc"] for r in records]))
    cov_static = float(np.mean([r["cov_static"] for r in records]))
    at = np.array([r["area_tupac"] for r in records])
    as_ = np.array([r["area_static"] for r in records])
    area_tupac = float(np.median(at[np.isfinite(at)])) if np.isfinite(at).any() else None
    area_static = float(np.median(as_[np.isfinite(as_)])) if np.isfinite(as_).any() else None
    return {"cov_tupac": cov_tupac, "cov_tuc": cov_tuc, "cov_static": cov_static,
            "area_tupac": area_tupac, "area_static": area_static}


def main():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config.yaml")))
    H = cfg["H"]
    seed = cfg["seed"]
    h_kind = "heavy_tail"
    t0 = time.time()

    print(f"carico predittore riusato (results/predictor.pt)...  ({time.time()-t0:.0f}s)")
    model = SocialSTGCNN(obs_len=OBS_LEN, pred_len=PRED_LEN, hidden_dim=cfg["predictor"]["hidden_dim"])
    model.load_state_dict(torch.load(os.path.join(ROOT, "results/predictor.pt")))
    model.eval()

    print(f"carico e ordino le 10 giornate ATC...  ({time.time()-t0:.0f}s)")
    site_dfs, site_frame_arr, site_span = {}, {}, {}
    ped_key_sites = {}
    for site in ATC_SITES:
        df = load_site_df(site)
        site_dfs[site] = df
        site_frame_arr[site] = df["frame_idx"].values
        fmin, fmax = int(df["frame_idx"].min()), int(df["frame_idx"].max())
        site_span[site] = (fmin, fmax)
        ped_key_sites[site] = {"peds": {pid: None for pid in df["ped"].unique()}}
        print(f"  {site}: {len(df)} righe, {len(ped_key_sites[site]['peds'])} pedoni, "
              f"{(fmax-fmin)/TICKS_PER_MIN/60:.1f}h  ({time.time()-t0:.0f}s)")

    print(f"split 20/40/40 per pedone per giornata (seed={seed})...  ({time.time()-t0:.0f}s)")
    splits = stratified_split(ped_key_sites, fracs=(0.20, 0.40, 0.40), seed=seed)
    for site in ATC_SITES:
        print(f"  {site}: train={len(splits['train'][site])} cal={len(splits['cal'][site])} "
              f"test={len(splits['test'][site])}")

    T_LEVELS = [32, 16, 8, 4, 2, 1]
    all_results = {}
    rng_global = np.random.default_rng(seed)

    for T in T_LEVELS:
        block_ticks = int(round(T * TICKS_PER_MIN))
        pad = SEQ_LEN - 1
        level_rows = []
        n_degenerate = 0
        t_level_start = time.time()

        for site in ATC_SITES:
            fmin, fmax = site_span[site]
            usable_span = fmax - fmin - block_ticks
            if usable_span <= 0:
                continue
            starts = np.linspace(fmin, fmin + usable_span, N_BLOCKS_PER_DAY).astype(int)
            df = site_dfs[site]
            farr = site_frame_arr[site]
            cal_ids_site = splits["cal"][site]
            test_ids_site = splits["test"][site]

            site_idx = ATC_SITES.index(site)
            for bi, block_start in enumerate(starts):
                block_end = block_start + block_ticks  # esclusivo
                hi_incl = block_end - 1 + pad
                lo = np.searchsorted(farr, block_start, side="left")
                hi = np.searchsorted(farr, hi_incl, side="right")
                active_in_range = set(df["ped"].values[lo:hi])

                cal_active = cal_ids_site.intersection(active_in_range)
                test_active = test_ids_site.intersection(active_in_range)
                if len(cal_active) == 0 or len(test_active) == 0:
                    n_degenerate += 1
                    continue

                block_seed = seed * 100000 + T * 1000 + site_idx * 100 + bi
                brng = np.random.default_rng(block_seed)
                if len(cal_active) > MAX_PEDS_PER_BLOCK:
                    cal_active = set(brng.choice(sorted(cal_active), MAX_PEDS_PER_BLOCK, replace=False))
                if len(test_active) > MAX_PEDS_PER_BLOCK:
                    test_active = set(brng.choice(sorted(test_active), MAX_PEDS_PER_BLOCK, replace=False))

                sdata = make_site_data_slice(df, farr, block_start, hi_incl,
                                              ped_whitelist=cal_active | test_active)

                cal_w_raw = build_windows(sdata, cal_active, stride=1)
                test_w_raw = build_windows(sdata, test_active, stride=1)
                cal_w = [w for w in cal_w_raw if block_start <= w["start_frame"] < block_end]
                test_w = [w for w in test_w_raw if block_start <= w["start_frame"] < block_end]
                cal_w = cap_windows_per_ped(cal_w, MAX_WINDOWS_PER_PED_PER_BLOCK)
                test_w = cap_windows_per_ped(test_w, MAX_WINDOWS_PER_PED_PER_BLOCK)

                if len(cal_w) < MIN_CAL_WINDOWS or len(test_w) == 0:
                    n_degenerate += 1
                    continue

                records, n0 = run_block(model, cal_w, test_w, cfg, h_kind)
                summ = summarize_block(records)
                corr, n_pairs = lag1_autocorr(test_w, model, H)

                if (len(level_rows) + n_degenerate) % 10 == 0:
                    print(f"    T={T} progresso: {len(level_rows)} usati, {n_degenerate} degeneri "
                          f"({time.time()-t_level_start:.0f}s)", flush=True)

                level_rows.append({
                    "site": site, "block_idx": int(bi), "n0": n0,
                    "n_test_events": len(test_w) * H,
                    "n_test_windows": len(test_w),
                    **summ, "lag1_autocorr": corr, "n_pairs": n_pairs,
                })

        cov_t = [r["cov_tupac"] for r in level_rows]
        cov_s = [r["cov_static"] for r in level_rows]
        cov_c = [r["cov_tuc"] for r in level_rows]
        area_t = [r["area_tupac"] for r in level_rows if r["area_tupac"] is not None]
        area_s = [r["area_static"] for r in level_rows if r["area_static"] is not None]
        n0s = [r["n0"] for r in level_rows]
        corrs = [r["lag1_autocorr"] for r in level_rows if r["lag1_autocorr"] is not None]

        def pct(a, p):
            return float(np.percentile(a, p)) if len(a) else None

        summary = {
            "T_minutes": T, "n_blocks_used": len(level_rows), "n_blocks_degenerate": n_degenerate,
            "cov_tupac_mean": float(np.mean(cov_t)) if cov_t else None,
            "cov_tupac_p5": pct(cov_t, 5), "cov_tupac_p50": pct(cov_t, 50), "cov_tupac_p95": pct(cov_t, 95),
            "cov_static_mean": float(np.mean(cov_s)) if cov_s else None,
            "cov_static_p5": pct(cov_s, 5), "cov_static_p50": pct(cov_s, 50), "cov_static_p95": pct(cov_s, 95),
            "cov_tuc_mean": float(np.mean(cov_c)) if cov_c else None,
            "area_tupac_median": float(np.median(area_t)) if area_t else None,
            "area_static_median": float(np.median(area_s)) if area_s else None,
            "n0_mean": float(np.mean(n0s)) if n0s else None, "n0_median": float(np.median(n0s)) if n0s else None,
            "n0_min": int(np.min(n0s)) if n0s else None,
            "lag1_autocorr_mean": float(np.mean(corrs)) if corrs else None,
            "elapsed_s": time.time() - t_level_start,
        }
        all_results[str(T)] = {"summary": summary, "blocks": level_rows}
        print(f"T={T:2d}min: blocchi_usati={len(level_rows)} degeneri={n_degenerate} "
              f"cov_tupac={summary['cov_tupac_mean']:.4f} (p5={summary['cov_tupac_p5']:.3f}) "
              f"cov_static={summary['cov_static_mean']:.4f} (p5={summary['cov_static_p5']:.3f}) "
              f"n0_med={summary['n0_median']:.0f} corr={summary['lag1_autocorr_mean']}  "
              f"[{summary['elapsed_s']:.0f}s, tot {time.time()-t0:.0f}s]")

        with open(os.path.join(ROOT, "results/short_missions_atc.json"), "w") as f:
            json.dump(all_results, f, indent=2)

    print(f"fatto in {time.time()-t0:.0f}s totali.")


if __name__ == "__main__":
    main()

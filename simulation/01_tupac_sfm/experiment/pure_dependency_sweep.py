"""
Esperimento "rompi TUPAC" — DIPENDENZA PURA, marginale fissata.

Risolve la criticità sollevata su §12-§16: densità/gruppi/scontro frontale
cambiano insieme la difficoltà marginale di predizione (score dei singoli
eventi sistematicamente più grandi) E la dipendenza/correlazione tra gli
score — due fisicamente inseparabili in un simulatore realistico, quindi
nessuno di quegli esperimenti isola davvero l'effetto "dipendenza da sola".

Disegno qui: costruisco UN pool di finestre di test FISSO, generato UNA
SOLA VOLTA a densità/scenario fissati (nessun cambio di densità in tutto
l'esperimento) — la sua distribuzione marginale di score non cambia MAI.
Predittore e D_cal sono allenati/costruiti sulla STESSA densità (nessuno
shift residuo tra calibrazione e test: il predittore vede esattamente le
condizioni del pool di test). Per iniettare dipendenza, costruisco lo
STREAM di test non con un semplice mescolamento (build_stream standard,
quasi-indipendente) ma con un BLOCK BOOTSTRAP: ad ogni "blocco" pesco UNA
finestra a caso dal pool fisso e la ripeto B volte consecutive nello
stream, poi ripeto con un nuovo pescaggio per il blocco successivo, fino a
raggiungere la lunghezza target dello stream. Proprietà chiave (dimostrata,
non solo osservata): la distribuzione marginale di UNA posizione qualsiasi
dello stream resta ESATTAMENTE quella del pool fisso, qualunque sia B — il
bootstrap a blocchi cambia SOLO l'autocorrelazione seriale (blocchi da B=1,
indipendenza quasi pura, fino a B grande, dipendenza fortissima), non la
difficoltà media dei singoli eventi. Qualunque degrado osservato al
crescere di B è quindi attribuibile ESCLUSIVAMENTE alla dipendenza.
"""
import os
import sys
import time
import json
import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
import percorsi  # noqa: E402  (librerie condivise, configurazione, modelli)
sys.path.insert(0, os.path.dirname(__file__))

from generate_dataset import generate_pool, OBS_LEN, PRED_LEN    # noqa: E402
from independence import filter_windows_by_kdep                    # noqa: E402
from train import train as train_predictor                           # noqa: E402
from online_loop import run_online, predict_window                     # noqa: E402
from nonconformity import mahalanobis_score                              # noqa: E402
from dependency_sweep import subsample, save_calib                        # noqa: E402
from density_sweep import n_runs_for_density                               # noqa: E402

N_PEDS_MATCHED = 50          # densita' unica: predittore, D_cal e pool di test TUTTI qui
K_DEP_FIXED = 0
STREAM_LEN = 1500
BLOCK_GRID = [1, 2, 5, 10, 20, 50, 100, 200, 300]


def build_block_bootstrap_stream(pool, block_len, stream_len, rng):
    """Marginale = quella del pool ad ogni posizione, per costruzione:
    ogni blocco pesca UN elemento uniforme dal pool (stessa distribuzione
    per ogni pescaggio, indipendentemente da block_len) e lo ripete
    block_len volte. Varia solo l'autocorrelazione seriale."""
    stream = []
    while len(stream) < stream_len:
        w = pool[rng.integers(0, len(pool))]
        stream.extend([w] * block_len)
    return stream[:stream_len]


def r_k1_sequence(model, stream, cache):
    """Score di Mahalanobis a k=1 per ogni finestra dello stream, con cache
    per id(finestra) — essenziale a block_len alto: con block_len=300 su
    uno stream di 1500 eventi ci sono solo ~5 finestre DISTINTE, quindi la
    forward pass va calcolata una volta sola per finestra, non 1500 volte."""
    out = np.empty(len(stream))
    for i, w in enumerate(stream):
        key = id(w)
        if key not in cache:
            mu_abs, Sigma = predict_window(model, w)
            truth = w["pred_abs"][:, w["primary_idx"], :]
            cache[key] = mahalanobis_score(truth[0], mu_abs[0], Sigma[0])
        out[i] = cache[key]
    return out


def lag1_autocorr(rs):
    if len(rs) < 3 or rs.std() == 0:
        return float("nan")
    return float(np.corrcoef(rs[:-1], rs[1:])[0, 1])


def main():
    cfg = yaml.safe_load(open(percorsi.CONFIG_SFM))
    sfm_cfg = dict(cfg["sfm"])
    sfm_cfg.update(cfg["scenarios"]["corridor"])
    scale = cfg["dataset_scale"]
    seed = cfg["seed"]
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    t0 = time.time()

    print(f"== 1/3: training + D_cal + pool di test, TUTTI a n_peds={N_PEDS_MATCHED} (nessuno shift) ==")
    n_runs_train = n_runs_for_density(N_PEDS_MATCHED, target=scale["max_train_windows"], min_runs=60)
    raw_train = generate_pool(sfm_cfg, n_runs_train, N_PEDS_MATCHED,
                               seed0=seed * 1000 + 100000, scenario="corridor")
    train_windows = filter_windows_by_kdep(raw_train, sfm_cfg["radius"], sfm_cfg["B"], K_DEP_FIXED)
    train_windows = subsample(train_windows, scale["max_train_windows"], seed)
    print(f"   train: {len(train_windows)} finestre  ({time.time()-t0:.0f}s)")

    n_runs_cal = n_runs_for_density(N_PEDS_MATCHED, target=scale["max_cal_windows"], min_runs=60)
    raw_cal = generate_pool(sfm_cfg, n_runs_cal, N_PEDS_MATCHED,
                             seed0=seed * 1000 + 600000, scenario="corridor")
    cal_windows = filter_windows_by_kdep(raw_cal, sfm_cfg["radius"], sfm_cfg["B"], K_DEP_FIXED)
    cal_windows = subsample(cal_windows, scale["max_cal_windows"], seed)
    print(f"   D_cal: {len(cal_windows)} finestre (n0)  ({time.time()-t0:.0f}s)")

    model = train_predictor(train_windows, cfg,
                             out_path=os.path.join(ROOT, "results/predictor_matched50.pt"),
                             log_path=os.path.join(ROOT, "results/train_log_matched50.json"),
                             seed=seed)
    print(f"   predittore allenato  ({time.time()-t0:.0f}s)")

    n_runs_test = n_runs_for_density(N_PEDS_MATCHED, target=scale["max_test_windows_per_kdep"] * 2, min_runs=60)
    raw_test = generate_pool(sfm_cfg, n_runs_test, N_PEDS_MATCHED,
                              seed0=seed * 1000 + 990000, scenario="corridor")
    test_pool = filter_windows_by_kdep(raw_test, sfm_cfg["radius"], sfm_cfg["B"], K_DEP_FIXED)
    test_pool = subsample(test_pool, scale["max_test_windows_per_kdep"] * 2, seed)
    print(f"   pool di test FISSO: {len(test_pool)} finestre (mai più rigenerato)  ({time.time()-t0:.0f}s)")

    print("== 2/3: verifica preliminare che la marginale del pool sia stabile/nota ==")
    r_cache = {}
    r_pool = r_k1_sequence(model, test_pool, r_cache)
    print(f"   pool: mean={r_pool.mean():.3f} std={r_pool.std():.3f} "
          f"p50={np.percentile(r_pool,50):.3f} p95={np.percentile(r_pool,95):.3f} "
          f"max={r_pool.max():.3f}  ({time.time()-t0:.0f}s)")

    print("== 3/3: sweep su block_len (dipendenza pura, marginale fissata per costruzione) ==")
    h_kind = cfg["h_variants"][0]
    # r_cache popolata al passo 2/3 (stesse finestre del pool fisso, riusata qui)
    summary = []
    for block_len in BLOCK_GRID:
        rng = np.random.default_rng(seed * 1000 + 777000 + block_len)
        stream = build_block_bootstrap_stream(test_pool, block_len, STREAM_LEN, rng)

        r_stream = r_k1_sequence(model, stream, r_cache)
        autocorr = lag1_autocorr(r_stream)

        records, n0 = run_online(model, cal_windows, stream, cfg, h_kind)
        save_calib(records, cfg["H"], n0, len(stream),
                   os.path.join(ROOT, f"results/calib_puredep_block{block_len}.npz"))

        cov_tupac = float(np.mean([r["cov_tupac"] for r in records]))
        cov_tuc = float(np.mean([r["cov_tuc"] for r in records]))
        cov_static = float(np.mean([r["cov_static"] for r in records]))
        area_tupac_vals = np.array([r["area_tupac"] for r in records], dtype=float)
        area_static_vals = np.array([r["area_static"] for r in records], dtype=float)
        n_finite_tupac = int(np.isfinite(area_tupac_vals).sum())

        summary.append({
            "block_len": block_len,
            "n_stream_events": len(stream),
            "n_distinct_windows_used": len(set(id(w) for w in stream)),
            "r_marginal_mean": float(r_stream.mean()),
            "r_marginal_std": float(r_stream.std()),
            "r_marginal_p95": float(np.percentile(r_stream, 95)),
            "lag1_autocorr": autocorr,
            "cov_tupac": cov_tupac,
            "cov_tuc": cov_tuc,
            "cov_static": cov_static,
            "n0": n0,
            "n_finite_area_tupac": n_finite_tupac,
            "n_records": len(records),
            "area_tupac_median_finite": float(np.median(area_tupac_vals[np.isfinite(area_tupac_vals)]))
                if n_finite_tupac else None,
            "area_static_median": float(np.median(area_static_vals)),
        })
        print(f"   block_len={block_len:4d}: r_mean={r_stream.mean():.3f} r_std={r_stream.std():.3f} "
              f"autocorr_lag1={autocorr:.3f} | cov TUPAC={cov_tupac:.4f} TUC={cov_tuc:.4f} "
              f"static={cov_static:.4f}  ({time.time()-t0:.0f}s)")

        with open(os.path.join(ROOT, "results/pure_dependency_summary.json"), "w") as f:
            json.dump({"n_peds_matched": N_PEDS_MATCHED, "k_dep_fixed": K_DEP_FIXED,
                       "stream_len": STREAM_LEN, "pool_size": len(test_pool),
                       "pool_r_mean": float(r_pool.mean()), "pool_r_std": float(r_pool.std()),
                       "summary": summary}, f, indent=2)

    print(f"fatto in {time.time()-t0:.0f}s totali. Riepilogo in results/pure_dependency_summary.json")


if __name__ == "__main__":
    main()

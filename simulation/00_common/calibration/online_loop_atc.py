"""
Versione ATC + ETH/UCY (progetto tupac_mpc), recuperata dall'archivio originale:
contiene load_everything e build_test_stream, assenti in online_loop.py (versione SFM).
Rispetto all'originale cambiano solo i percorsi.

Ciclo di calibrazione online (§4 della spec, §12.5 della nota).

Design implementativo (scelte non specificate esplicitamente nella spec,
documentate qui e nel report tecnico):

- D_cal (Split 2) e' usato per il warm start: TUTTE le finestre stride=1
  disponibili (n0 = |Split2| finestre valide), per k=1..H (spec §7: "n0 =
  tutto lo Split 2").
- Split 3 (test) e' organizzato in traiettorie indipendenti: per ciascun
  sito, per ciascun pedone primario, le finestre stride=1 costituiscono la
  sequenza locale t=1,2,... di quel "incontro". Le traiettorie (pedoni) sono
  mescolate con seed fisso e concatenate (§2.1) a formare un unico stream
  globale artificiale; l'indice temporale globale t_glob e' semplicemente la
  posizione della finestra nello stream concatenato.
- Poiche' il dataset di test e' offline (verita' futura gia' nota), la
  "maturazione" del buffer non richiede tenere in memoria le predizioni in
  attesa: lo score realizzato R_k della finestra al tempo t_glob e' gia'
  disponibile dalla finestra stessa (pred_abs[k-1]) e viene semplicemente
  schedulato per essere incorporato nel pool_k all'istante virtuale
  t_glob + k, esattamente come nello pseudocodice (aggiornamento causale:
  pool_k/s_k/q̂_k al tempo t_glob+k dipendono solo da score con tempo di
  maturazione <= t_glob+k).
- Ogni k=1..H mantiene un tracker indipendente (pool_k, s_k, q̂_k), come da
  spec ("H tracker di quantile indipendenti", §12.5 nota).
- La copertura registrata (r <= q̂_k) usa q̂_k ricalcolato DOPO aver inserito
  r nel pool, esattamente come nello pseudocodice della spec (§4):
      pool_k := pool_k ∪ {r}; s_k := s_k+1; q̂_k := QUANTILE_TUPAC(...); registra r<=q̂_k
"""
import os
import sys
import bisect
import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
import percorsi  # noqa: E402  (librerie condivise, configurazione, modelli)
from load_raw import load_all_sites               # noqa: E402
from split import stratified_split                  # noqa: E402
from windowing import build_windows, social_adjacency, subsample_windows, OBS_LEN, PRED_LEN, SEQ_LEN  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from nonconformity import mahalanobis_score, ellipse_area   # noqa: E402
from quantile_tupac import (HFunction, quantile_from_sorted_pool,   # noqa: E402
                              static_split_conformal_quantile)

from social_stgcnn import SocialSTGCNN                # noqa: E402
from train import to_velocity                          # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def predict_window(model, window):
    """PREDICT(Y_{<=t}, k) per k=1..H in un solo forward pass (§1 spec).
    Ritorna mu_abs (H,2), Sigma (H,2,2) per il pedone PRIMARIO della finestra."""
    obs_abs = window["obs_abs"]
    last_pos = obs_abs[-1]
    X = torch.tensor(to_velocity(obs_abs), dtype=torch.float32)
    A = torch.tensor(social_adjacency(obs_abs), dtype=torch.float32)
    with torch.no_grad():
        raw = model(X, A)
        mu, sx, sy, rho = SocialSTGCNN.raw_to_gaussian(raw)
        Sigma = SocialSTGCNN.sigma_matrix(sx, sy, rho)
    p = window["primary_idx"]
    mu_abs = mu[:, p, :].numpy() + last_pos[p][None, :]
    Sigma_np = Sigma[:, p, :, :].numpy()
    return mu_abs, Sigma_np


def compute_cal_pools(model, cal_windows, H):
    """Warm start: pool_k, per k=1..H, dalle finestre di D_cal (Split 2)."""
    pools = {k: [] for k in range(1, H + 1)}
    for w in cal_windows:
        mu_abs, Sigma = predict_window(model, w)
        truth = w["pred_abs"][:, w["primary_idx"], :]
        for k in range(1, H + 1):
            r = mahalanobis_score(truth[k - 1], mu_abs[k - 1], Sigma[k - 1])
            pools[k].append(r)
    for k in pools:
        pools[k] = sorted(pools[k])
    return pools


def build_test_stream(all_sites, test_ids, seed, stride=None, max_traj_per_site=None):
    """Raggruppa le finestre di Split3 per (sito, pedone primario) =
    "incontro indipendente", le mescola con seed fisso e le concatena
    (§2.1). Ritorna lista di finestre nell'ordine globale dello stream.

    stride di default = SEQ_LEN (=OBS_LEN+PRED_LEN, 20 frame): finestre NON
    sovrapposte, ne' nella parte osservata ne' in quella predetta, anche
    all'interno della STESSA traiettoria. Risolve il problema segnalato in
    §12.6 della nota ("IID vs exchangeability"): con stride=1 due finestre
    consecutive dello stesso pedone condividono 7 frame osservati su 8 e
    sono fortemente correlate, violando l'IID richiesta dal Teorema 2.3 sul
    flusso Z_1,Z_2,... . Con finestre disgiunte, ogni evento che entra nel
    pool_k di un dato k proviene da un segmento temporale del tutto separato
    (nessun frame, osservato o predetto, in comune con l'evento precedente
    dello stesso pedone) — l'unica correlazione residua e' quella fisica tra
    segmenti diversi della stessa traiettoria (stessa persona, stesso stile
    di moto), non piu' la condivisione diretta di dati come con stride=1."""
    stride = stride or SEQ_LEN
    site_rng = np.random.default_rng(seed)
    trajectories = []
    for site, sdata in all_sites.items():
        w = build_windows(sdata, test_ids[site], stride=stride)
        by_ped = {}
        for win in w:
            by_ped.setdefault(win["node_ids"][win["primary_idx"]], []).append(win)
        site_trajs = []
        for pid, wins in by_ped.items():
            wins.sort(key=lambda x: x["start_frame"])
            site_trajs.append(wins)
        # Tetto al numero di "incontri indipendenti" per sito (necessario a
        # scala ATC: senza tetto lo stream di test arriva a decine di
        # migliaia di eventi e gli aggiornamenti online via bisect.insort,
        # O(dimensione pool) per inserimento, diventano intrattabili in
        # sessione). Sottocampiona TRAIETTORIE intere, non singole finestre,
        # cosi' la struttura "incontro indipendente" (§2.1 spec) resta intatta.
        if max_traj_per_site is not None and len(site_trajs) > max_traj_per_site:
            idx = site_rng.choice(len(site_trajs), size=max_traj_per_site, replace=False)
            site_trajs = [site_trajs[i] for i in sorted(idx)]
        trajectories.extend(site_trajs)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(trajectories))
    stream = []
    for i in order:
        stream.extend(trajectories[i])
    return stream, len(trajectories)


def run_online(model, cal_windows, stream, cfg, h_kind, bound="kl", H=None):
    H = H or cfg["H"]
    alpha, delta = cfg["alpha"], cfg["delta"]
    alpha_win = alpha / H
    h = HFunction(h_kind, mode=cfg.get("h_peaked_mode", 150))

    pools = compute_cal_pools(model, cal_windows, H)
    n0 = len(cal_windows)
    s = {k: n0 for k in range(1, H + 1)}
    q_static = {k: static_split_conformal_quantile(np.array(pools[k]), alpha_win)
                for k in range(1, H + 1)}

    # eventi: per ogni finestra t_glob (posizione nello stream) e ogni k,
    # score gia' noto (dataset offline), schedulato a maturare a t_glob+k
    events_by_k = {k: [] for k in range(1, H + 1)}
    for t_glob, w in enumerate(stream):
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
            bisect.insort(pool_k, r)
            s[k] += 1
            q_tupac = quantile_from_sorted_pool(np.array(pool_k), s[k], alpha_win,
                                                 delta, h, t0=0, bound=bound)
            q_tuc = quantile_from_sorted_pool(np.array(pool_k), s[k], alpha_win,
                                               delta, h, t0=0, bound="hoeffding")
            records.append({
                "k": k, "t": t_mat, "r": r,
                "q_tupac": q_tupac, "cov_tupac": bool(r <= q_tupac),
                "q_tuc": q_tuc, "cov_tuc": bool(r <= q_tuc),
                "q_static": q_static[k], "cov_static": bool(r <= q_static[k]),
                "area_tupac": ellipse_area(Sigma_k, q_tupac),
                "area_static": ellipse_area(Sigma_k, q_static[k]),
            })
    return records, n0


def load_everything(cfg):
    sites = cfg["dataset"]["sites"]
    all_sites = load_all_sites(percorsi.DATA_RAW, sites)
    splits = stratified_split(all_sites, cfg["dataset"]["split_fracs"], seed=cfg["seed"])
    model = SocialSTGCNN(obs_len=OBS_LEN, pred_len=PRED_LEN,
                          hidden_dim=cfg["predictor"]["hidden_dim"])
    model.load_state_dict(torch.load(percorsi.PREDICTOR_ATC))
    model.eval()
    cal_stride = cfg["dataset"].get("cal_stride", 1)
    max_cal_per_site = cfg["dataset"].get("max_cal_windows_per_site")
    cal_windows = []
    for site in sites:
        w = build_windows(all_sites[site], splits["cal"][site], stride=cal_stride)
        w = subsample_windows(w, max_cal_per_site, seed=cfg["seed"])
        cal_windows.extend(w)
    max_test_traj = cfg["dataset"].get("max_test_trajectories_per_site")
    stream, n_traj = build_test_stream(all_sites, splits["test"], cfg["test_stream"]["shuffle_seed"],
                                        max_traj_per_site=max_test_traj)
    return model, cal_windows, stream, n_traj, all_sites, splits


if __name__ == "__main__":
    cfg = yaml.safe_load(open(percorsi.CONFIG_ATC))
    model, cal_windows, stream, n_traj, *_ = load_everything(cfg)
    print(f"D_cal (Split2): {len(cal_windows)} finestre (n0)")
    print(f"Stream test (Split3): {len(stream)} finestre, {n_traj} traiettorie indipendenti concatenate")
    recs, n0 = run_online(model, cal_windows[:500], stream[:500], cfg, "heavy_tail")
    print(f"prova rapida: {len(recs)} record, copertura TUPAC media = "
          f"{np.mean([r['cov_tupac'] for r in recs]):.3f}")

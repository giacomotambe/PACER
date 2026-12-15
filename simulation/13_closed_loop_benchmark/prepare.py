"""Passo 0 del benchmark: riaddestra il predittore open-field (il checkpoint
results/predictor_open_field.pt usato in 06_mpc_hard non e' piu' presente
nell'archivio) e calcola i pool D_cal per offset k=1..N_MPC.

Training e D_cal sono generati da run SFM open_field indipendenti con seed
disgiunti fra loro e da quelli degli episodi del benchmark (seed >= 10^6)."""
import os
import time
import numpy as np
import torch
import yaml

import common as C
from generate_dataset import generate_pool, OBS_LEN, PRED_LEN   # noqa: E402
from train import train                                           # noqa: E402
from online_loop import compute_cal_pools                          # noqa: E402

N_PEDS = 10
N_RUNS_TRAIN = 600
MAX_TRAIN_WINDOWS = 5000
N_RUNS_CAL = 1500
SEED_TRAIN = 11_000
SEED_CAL = 21_000


def main():
    os.makedirs(C.RESULTS, exist_ok=True)
    cfg = yaml.safe_load(open(C.CONFIG))
    sfm_cfg = dict(cfg["sfm"])
    sfm_cfg.update(cfg["scenarios"]["open_field"])
    torch.set_num_threads(max(1, os.cpu_count() // 2))

    t0 = time.time()
    tr = generate_pool(sfm_cfg, N_RUNS_TRAIN, N_PEDS, seed0=SEED_TRAIN, scenario="open_field")
    rng = np.random.default_rng(0)
    if len(tr) > MAX_TRAIN_WINDOWS:
        tr = [tr[i] for i in rng.choice(len(tr), MAX_TRAIN_WINDOWS, replace=False)]
    print(f"train windows: {len(tr)} ({time.time()-t0:.0f}s)", flush=True)
    model = train(tr, cfg, out_path=C.PREDICTOR,
                  log_path=os.path.join(C.RESULTS, "train_log.json"))
    model.eval()

    t0 = time.time()
    cal = generate_pool(sfm_cfg, N_RUNS_CAL, N_PEDS, seed0=SEED_CAL, scenario="open_field")
    pools = compute_cal_pools(model, cal, C.N_MPC)
    np.savez(C.DCAL, **{f"k{k}": np.asarray(pools[k]) for k in range(1, C.N_MPC + 1)})
    print(f"D_cal: {len(cal)} windows ({time.time()-t0:.0f}s) -> {C.DCAL}", flush=True)
    for k in range(1, C.N_MPC + 1):
        p = np.asarray(pools[k])
        print(f"  k={k}: median {np.median(p):.2f}  q0.983 {np.quantile(p, 1 - C.ALPHA_TOT / C.N_MPC):.2f}")


if __name__ == "__main__":
    main()

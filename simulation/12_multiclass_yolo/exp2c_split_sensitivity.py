"""
Esperimento 2c, PARTE 3 -- sensibilita' di PACER-LAC allo split di calibrazione per sequenza.
Ripete la valutazione standard dell'Esp. 2b (exp2b_units.run_calibration, riusata senza modifiche) per unita'
baseline e thin-10, varianti A e B, alpha_c in {0.05,0.10,0.15}, delta_c=0.1, con split diversi.

SCELTE (quelle non da spec marcate [NON SPEC]):
  * 30 split casuali per sequenza: 4 sequenze di calibrazione e 17 di test, estratti con
    np.random.default_rng(SPLIT_SEED=20261008) [NON SPEC]: a ogni estrazione rng.choice(21, 4, replace=False).
    Vincolo: D_cal con >= 100 detection TP per classe nella variante A (unita' baseline). Gli split che non lo
    rispettano sono scartati e contati; i duplicati sono scartati e contati a parte.
  * 30 seed di permutazione dello stream per split (seed 0..29), invece di 200, per il costo (spec).
  * Lo split fisso dell'Esp. 2 (0001, 0015, 0016, 0017) e' rieseguito con gli stessi 30 seed per un confronto alla
    pari (split_id = "fixed"); i valori a 200 seed sono quelli dell'Esp. 2b.
  * [NON SPEC] Il rango PACER si legge da rank_table (exp2c_online_thin.py) invece che da exp2b_units.pacer_ranks:
    stessa funzione invariata, stessi valori (verificato), calcolata una volta per tutti gli split.
  * Bootstrap per F_s "boot": stessa costruzione dell'Esp. 2b (rng 99_999), indipendente dallo split.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "00_common", "calibration"))
from quantile_tupac import HFunction  # noqa: E402
import exp2b_units as U  # noqa: E402
from exp2c_online_thin import rank_table, ALPHAS, DELTA, RES  # noqa: E402

SPLIT_SEED, N_SPLITS, MIN_PER_CLASS = 20261008, 30, 100
N_SEEDS_SPLIT = int(os.environ.get("N_SEEDS_SPLIT", 30))
KINDS = ("baseline", "thin-10")
FIXED = ["0001", "0015", "0016", "0017"]
SEQS = [f"{i:04d}" for i in range(21)]


def fast_ranks(n0, T, alpha, h):
    return rank_table(alpha, DELTA)[n0:n0 + T]


def draw_splits():
    d, _ = U.load_tp("A")
    cnt = d.groupby(["seq", "y"]).size().unstack(fill_value=0).reindex(SEQS, fill_value=0)
    rng = np.random.default_rng(SPLIT_SEED)
    splits, seen, n_rej, n_dup, n_draw = [], set(), 0, 0, 0
    while len(splits) < N_SPLITS:
        s = tuple(sorted(SEQS[i] for i in rng.choice(21, 4, replace=False))); n_draw += 1
        if s in seen:
            n_dup += 1; continue
        seen.add(s)
        if (cnt.loc[list(s)].sum(0) >= MIN_PER_CLASS).all():
            splits.append(list(s))
        else:
            n_rej += 1
    return splits, dict(n_draws=n_draw, n_rejected_constraint=n_rej, n_duplicates=n_dup), cnt


def main():
    U.pacer_ranks = fast_ranks
    U.N_SEEDS = N_SEEDS_SPLIT
    h = HFunction("heavy_tail")
    splits, stats, cnt = draw_splits()
    print(f"split: {stats}", flush=True)
    rows, crows, meta = [], [], []
    for sid, cal in [("fixed", FIXED)] + [(f"{i:02d}", s) for i, s in enumerate(splits)]:
        U.CAL_SEQS = cal
        c = cnt.loc[cal].sum(0)
        meta.append(dict(split_id=sid, cal_seqs="-".join(cal), cal_ped=int(c.get(0, 0)), cal_cyc=int(c.get(1, 0)),
                         cal_veh=int(c.get(2, 0)), **{f"in_cal_{s}": s in cal for s in SEQS}))
        for kind in KINDS:
            for v in U.VARIANTS:
                r, cr, _ = U.run_calibration(kind, v, h)
                for x in r:
                    x["split_id"] = sid
                for x in cr:
                    x["split_id"] = sid
                rows += [x for x in r if x["method"] == "pacer"]
                crows += [x for x in cr if x["method"] == "pacer"]
        pd.DataFrame(rows).to_csv(os.path.join(RES, "exp2c_split_summary.csv"), index=False, float_format="%.5g")
        pd.DataFrame(crows).to_csv(os.path.join(RES, "exp2c_split_perclass.csv"), index=False, float_format="%.5g")
        pd.DataFrame(meta).to_csv(os.path.join(RES, "exp2c_split_meta.csv"), index=False)
    pd.DataFrame([stats | dict(split_seed=SPLIT_SEED, n_splits=N_SPLITS, min_per_class=MIN_PER_CLASS,
                               n_seeds_per_split=N_SEEDS_SPLIT)]).to_csv(
        os.path.join(RES, "exp2c_split_draws.csv"), index=False)


if __name__ == "__main__":
    main()

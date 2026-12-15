"""Calibrazione online sullo stream SiT (rev. 2026-11-12, nota §3m).

Stream di test: fase 0 (2.5 Hz) di ogni scena, tutte le partenze; le scene in
ordine casuale (20 permutazioni), tempo globale = 1000*indice_scena + start.
Stessa semantica del benchmark closed-loop: a ogni istante di emissione si usa
tracker.q() (solo score gia' maturati), gli score emessi a t maturano a t+k e
arrivano come batch (un batch per istante di emissione). Tracker di
13_closed_loop_benchmark/trackers.py, configurazione PACER: alpha_1 = 0.1/6,
alpha_k = 0.05 per k = 2..6, delta = 0.1 per offset (split "front").

D_cal:
  atc  = data_raw_atc/scores.npz R_cal (stesso predittore, finestre ATC)
  sit  = in dominio, 2-fold per scena: scene pari calibrano le dispari e viceversa;
         D_cal = tutte le fasi, start multiplo di 4, delle scene di calibrazione
Metodi: none, static, aci, pid, kl, bet, mbet (Mondrian per n_vicini: 0 / >=1).
Uso: python calib_sit.py [n_perm] [metodi separati da virgola]   (env SIT_DCAL=atc,sit  SIT_OUT=file.json)  -> results_calib_sit.json + tabelle a schermo
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(CODE, "13_closed_loop_benchmark"))
import common  # noqa: E402,F401  (sys.path)
from trackers import make_tracker  # noqa: E402

N_MPC, DELTA, L = 6, 0.1, 0.6
ALPHA = {k: (0.1 / N_MPC if k == 1 else 0.05) for k in range(1, N_MPC + 1)}
METHODS = ["none", "static", "aci", "pid", "kl", "bet", "mbet"]
# Mondrian: metodo -> (calibratore base, feature di gruppo). rev. 2026-11-12:
# "_d" = distanza dal robot < D_NEAR all'istante di emissione (soglia fissata a priori,
# la stessa usata nell'analisi per gruppi)
MOND = {"mbet": ("bet", "near"), "mbet_d": ("bet", "dist"), "mstatic_d": ("static", "dist")}
D_NEAR = 2.5
if len(sys.argv) > 2:
    METHODS = sys.argv[2].split(",")
KS = (1, 3, 6)


def make(method, dcal, k, rng, groups=None):
    a, d = ALPHA[k], DELTA * N_MPC
    if method in MOND:
        return {g: make_tracker(MOND[method][0], dcal[groups == g], k, N_MPC, a, d / 2, rng,
                                grid=np.linspace(0, 2 * np.quantile(dcal[groups == g], 0.999), 800))
                for g in (0, 1)}
    return make_tracker(method, dcal, k, N_MPC, a, d, rng,
                        grid=np.linspace(0, 2 * np.quantile(dcal, 0.999), 800))


def run_stream(method, k, dcal, gcal, ev, rng):
    """ev: dict di array dello stream (gia' ordinato per tempo globale t).
    Ritorna q usato per ogni evento."""
    tr = make(method, dcal, k, rng, gcal)
    mond = method in MOND
    q = np.zeros(len(ev["t"]))
    pending = {}                          # t_maturazione -> lista (t_iss, g, r)
    ts = ev["t"]
    i = 0
    while i < len(ts):
        t = ts[i]
        for tm in sorted(m for m in pending if m <= t):
            batch = {}
            for t_iss, g, r in pending.pop(tm):
                batch.setdefault((t_iss, g if mond else 0), []).append(r)
            for (t_iss, g), rs in sorted(batch.items()):
                (tr[g] if mond else tr).update(t_iss, rs)
        j = i
        while j < len(ts) and ts[j] == t:
            j += 1
        for e in range(i, j):
            g = int(ev["g"][MOND[method][1]][e]) if mond else 0
            q[e] = (tr[g] if mond else tr).q()
            pending.setdefault(t + k, []).append((t, g, float(ev["R"][e, k - 1])))
        i = j
    return q


def forb_area(S, q):
    lam = np.maximum(np.linalg.eigvalsh(S), 1e-9)
    a, b = q * np.sqrt(lam[:, 1]), q * np.sqrt(lam[:, 0])
    h = ((a - b) / np.maximum(a + b, 1e-12)) ** 2
    per = math.pi * (a + b) * (1 + 3 * h / (10 + np.sqrt(4 - 3 * h)))
    return math.pi * q ** 2 * np.sqrt(lam[:, 0] * lam[:, 1]) + L * per + math.pi * L ** 2


def main():
    n_perm = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    D = np.load(os.path.join(HERE, "data", "sit_scores.npz"))
    scenes = sorted(set(D["scene"]))
    sid = {s: i for i, s in enumerate(scenes)}
    sc_idx = np.array([sid[s] for s in D["scene"]])
    GR = {"near": (D["n_near"] >= 1).astype(int), "dist": (D["d_robot"] < D_NEAR).astype(int)}
    atc = np.load(os.path.join(CODE, "data_raw_atc", "scores.npz"))
    test_mask = D["phase"] == 0
    res = []
    for dc in (os.environ.get("SIT_DCAL", "atc,sit").split(",")):
        for k in KS:
            agg = {m: dict(miss=[], area=[], q=[], miss_g=[[], []], miss_near=[], miss_far=[], scene_miss=[])
                   for m in METHODS}
            for p in range(n_perm):
                rng = np.random.default_rng(p)
                order = rng.permutation(len(scenes))
                for fold in ((0, 1) if dc == "sit" else (None,)):
                    if dc == "atc":
                        rc = atc["R_cal"][:, k - 1]; rc = rc[np.isfinite(rc)]
                        gc = None
                        test_sc = set(range(len(scenes)))
                    else:
                        cal_sc = {i for i in range(len(scenes)) if i % 2 == fold}
                        test_sc = set(range(len(scenes))) - cal_sc
                        cm = np.isin(sc_idx, list(cal_sc)) & (D["start"] % 4 == 0)
                        rc = D["R"][cm, k - 1]
                        gcs = {f: v[cm] for f, v in GR.items()}
                    m = test_mask & np.isin(sc_idx, list(test_sc))
                    idx = np.where(m)[0]
                    pos = {s: r for r, s in enumerate(order)}
                    t = np.array([1000 * pos[sc_idx[i]] + D["start"][i] for i in idx])
                    o = np.argsort(t, kind="stable"); idx, t = idx[o], t[o]
                    ev = dict(t=t, R=D["R"][idx], g={f: v[idx] for f, v in GR.items()})
                    r = D["R"][idx, k - 1]
                    for meth in METHODS:
                        if meth in MOND and dc == "atc":
                            continue          # il D_cal ATC salvato non ha le feature di gruppo
                        gc = gcs[MOND[meth][1]] if meth in MOND else None
                        q = np.zeros(len(r)) if meth == "none" else run_stream(meth, k, rc, gc, ev, rng)
                        fin = np.isfinite(q)
                        miss = r > np.where(fin, q, np.inf)
                        A = agg[meth]
                        A["miss"].append(miss.mean())
                        A["q"].append(np.mean(q[fin]))
                        A["area"].append(np.mean(forb_area(D["S"][idx, k - 1][fin], q[fin])))
                        for g in (0, 1):
                            A["miss_g"][g].append(miss[ev["g"]["near"] == g].mean())
                        dr = D["d_robot"][idx]
                        A["miss_near"].append(miss[dr < 2.5].mean())
                        A["miss_far"].append(miss[dr >= 2.5].mean())
                        A["scene_miss"].append(max(miss[sc_idx[idx] == s].mean() for s in set(sc_idx[idx])
                                                   if (sc_idx[idx] == s).sum() >= 50))
            print(f"\n=== D_cal {dc}  k={k}  alpha_k={ALPHA[k]:.4f}  test n={len(r)} eventi per fold ===")
            print("| metodo | miss % | isolati % | con vicini % | robot < 2.5 m % | robot ≥ 2.5 m % | scena peggiore % | q | area vietata m² |")
            print("|---|---|---|---|---|---|---|---|---|")
            for meth in METHODS:
                A = agg[meth]
                if not A["miss"]:
                    continue
                row = dict(dcal=dc, k=k, method=meth, miss=float(np.mean(A["miss"])),
                           miss_g0=float(np.nanmean(A["miss_g"][0])), miss_g1=float(np.nanmean(A["miss_g"][1])),
                           miss_near=float(np.nanmean(A["miss_near"])), miss_far=float(np.nanmean(A["miss_far"])),
                           worst_scene=float(np.mean(A["scene_miss"])), q=float(np.mean(A["q"])),
                           area=float(np.mean(A["area"])))
                res.append(row)
                print(f"| {meth} | {100*row['miss']:.2f} | {100*row['miss_g0']:.2f} | {100*row['miss_g1']:.2f} | "
                      f"{100*row['miss_near']:.2f} | {100*row['miss_far']:.2f} | {100*row['worst_scene']:.1f} | "
                      f"{row['q']:.2f} | {row['area']:.2f} |", flush=True)
    json.dump(res, open(os.path.join(HERE, os.environ.get("SIT_OUT", "results_calib_sit.json")), "w"), indent=1)


if __name__ == "__main__":
    main()

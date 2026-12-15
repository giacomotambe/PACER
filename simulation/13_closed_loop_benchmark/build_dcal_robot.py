"""D_cal con robot reattivo in scena (rev. 2026-11-12, nota §3l).

Input: results/dcal_robot_episodes.jsonl, episodi closed-loop generati con
  PACER_SCORE_LOG=1 run_benchmark.py --methods static --first-episode 500 --episodes 100
  (seed SEED0 + 1000 n + e con e >= 500: disgiunti dagli episodi di test, e < 40;
  robot guidato dall'MPC con q statico del D_cal senza robot, pedoni reattivi, 5/10/20 pedoni).
Si tengono gli score di TUTTI i pedoni previsti (attivi e no) con t_iss >= 0 e
t_iss multiplo di STRIDE = N_MPC: per un dato pedone gli orizzonti di predizione
usati non si sovrappongono (come le finestre non sovrapposte del D_cal SFM).
Gli score censurati (pedone rigenerato prima della maturazione) mancano gia' nel log.

Output:
  results/dcal_pools_robot.npz   k1..kN: score ordinati (come dcal_pools.npz)
  results/dcal_groups_robot.npz  k1..kN: score, g1..gN: gruppo al tempo di emissione
Uso del benchmark con questo D_cal: PACER_DCAL=robot
"""
import json
import os

import numpy as np

import common as C

HERE = os.path.dirname(os.path.abspath(__file__))
# rev. 2026-11-13: TAG = argv[1] (default "robot"): dcal_<TAG>_episodes.jsonl -> dcal_pools_<TAG>.npz,
# dcal_groups_<TAG>.npz (demo Mondrian: TAG = "shy", nota §3o)
import sys
TAG = sys.argv[1] if len(sys.argv) > 1 else "robot"
IN = os.path.join(C.RESULTS, f"dcal_{TAG}_episodes.jsonl")
# rev. 2026-11-20 (§3s, prova B): argv[2] = tag di uscita; con PACER_SIGMA_POW != 1 lo score e' ricalcolato
# dal residuo e da Sigma registrati (righe >= 22 campi, Sigma del log non trasformata)
TAG_OUT = sys.argv[2] if len(sys.argv) > 2 else TAG
STRIDE = C.N_MPC


def main():
    S = {k: [] for k in range(1, C.N_MPC + 1)}
    G = {k: [] for k in range(1, C.N_MPC + 1)}
    DR = {k: [] for k in range(1, C.N_MPC + 1)}      # distanza dal robot all'emissione (rev. 2026-11-12)
    # rev. 2026-11-20 (score normalizzato, §3s): h = media degli ultimi 3 score k=1 della persona
    # all'emissione (-1 se nessuno), a = accelerazione osservata; solo log con il formato nuovo
    H = {k: [] for k in range(1, C.N_MPC + 1)}
    AC = {k: [] for k in range(1, C.N_MPC + 1)}
    n_ep = 0
    for line in open(IN):
        e = json.loads(line)
        n_ep += 1
        for r in e["score_log"]:
            k, t_iss = int(r[0]), int(r[1])
            if t_iss < 0 or t_iss % STRIDE:
                continue
            if C.SIGMA_POW_ON:
                e2 = np.array(r[16:18]); Sg = np.array([[r[18], r[19]], [r[19], r[20]]])
                S[k].append(float(np.sqrt(e2 @ np.linalg.solve(C.sigma_pow(Sg, C.g_of(k)), e2))))
            else:
                S[k].append(r[2])
            G[k].append(int(r[-1]))
            DR[k].append(float(r[5]))
            if len(r) >= 16:
                hh = [v for v in r[12:15] if v >= 0]
                H[k].append(float(np.mean(hh)) if hh else -1.0)
                AC[k].append(float(r[11]))
    print(f"{n_ep} episodi")
    pools = {f"k{k}": np.sort(np.array(S[k])) for k in S}
    np.savez(os.path.join(C.RESULTS, f"dcal_pools_{TAG_OUT}.npz"), **pools)
    np.savez(os.path.join(C.RESULTS, f"dcal_groups_{TAG_OUT}.npz"),
             **{f"k{k}": np.array(S[k]) for k in S}, **{f"g{k}": np.array(G[k]) for k in G},
             **{f"d{k}": np.array(DR[k]) for k in DR},
             **({f"h{k}": np.array(H[k]) for k in H} if all(len(H[k]) == len(S[k]) for k in S) else {}),
             **({f"a{k}": np.array(AC[k]) for k in AC} if all(len(AC[k]) == len(S[k]) for k in S) else {}))
    old = np.load(os.path.join(C.RESULTS, "dcal_pools.npz"))
    dg = np.load(os.path.join(C.RESULTS, "dcal_groups.npz"))
    g_old = np.array([C.group_of(int(v)) for v in dg["n_near"]])
    for k in range(1, C.N_MPC + 1):
        a = C.ALPHA_TOT / C.N_MPC if k == 1 else C.ALPHA_LONG
        s, g = np.array(S[k]), np.array(G[k])
        so = np.asarray(dg[f"k{k}"])
        print(f"k={k} (alpha {a:.4f}): n={len(s)} (con vicini {100 * g.mean():.0f}%)  "
              f"q marg {np.quantile(s, 1 - a):.2f} [senza robot {np.quantile(old[f'k{k}'], 1 - a):.2f}]  "
              f"isolati {np.quantile(s[g == 0], 1 - a):.2f} [{np.quantile(so[g_old == 0], 1 - a):.2f}]  "
              f"con vicini {np.quantile(s[g == 1], 1 - a):.2f} [{np.quantile(so[g_old == 1], 1 - a):.2f}]")


if __name__ == "__main__":
    main()

"""Diagnostica PASSO 3: quando avvengono le violazioni di PACER e quali sequenze le precedono."""
import bisect, numpy as np, pandas as pd
import exp1_yolo_calibrate as E
from quantile_tupac import HFunction
h = HFunction("heavy_tail")
for v, sc, a in [("A", "lac", 0.05), ("A", "lac", 0.10), ("A", "aps", 0.10), ("B", "aps", 0.10), ("B", "lac", 0.05)]:
    d, K, S, C = E.load(v); SC = E.class_scores(K, sc); st = SC[np.arange(len(S)), S]
    seqs = d.seq.to_numpy(); cal = np.isin(seqs, E.CAL_SEQS); ref = np.sort(st)
    test = sorted(set(seqs[~cal])); blocks = {s: np.where(seqs == s)[0] for s in test}
    n0, T = cal.sum(), (~cal).sum(); rk = E.pacer_ranks(n0, T, a, h)
    # quota di score "alti" (> quantile pop 1-a) per sequenza: quanto e' "difficile" ogni sequenza
    thr = np.quantile(st, 1 - a)
    hard = {s: float((st[seqs == s] > thr).mean()) for s in sorted(set(seqs))}
    first, pre_hard = [], []
    for seed in range(200):
        order = np.random.default_rng(seed).permutation(len(test)); idx = np.concatenate([blocks[test[i]] for i in order])
        pool = list(np.sort(st[cal])); fv = -1; sidx = st[idx]
        for t in range(T):
            if fv < 0 and np.searchsorted(ref, pool[rk[t] - 1], side="right") / len(ref) < 1 - a:
                fv = t
            bisect.insort(pool, sidx[t])
        first.append(fv)
        # posizione (frazione dello stream) in cui compaiono le 3 sequenze test piu' "difficili"
        hardest = sorted(test, key=lambda s: -hard[s])[:3]
        pos = np.cumsum([0] + [len(blocks[test[i]]) for i in order])[:-1] / T
        pre_hard.append(np.mean([pos[list(order).index(test.index(s))] for s in hardest]))
    first, pre_hard = np.array(first), np.array(pre_hard)
    viol = first >= 0
    print(f"\n{v} {sc} alpha={a}: P(viol)={viol.mean():.3f}; quota>q_pop per seq (cal={E.CAL_SEQS}):")
    print("  ", {s: round(x, 3) for s, x in hard.items()})
    print(f"  calibrazione: quota score>q_pop = {(st[cal] > thr).mean():.4f} (popolazione {a})")
    if viol.any():
        print(f"  t prima violazione: mediana {np.median(first[viol]):.0f} su T={T} (quantili 10/90%: "
              f"{np.percentile(first[viol],10):.0f}/{np.percentile(first[viol],90):.0f})")
    print(f"  posizione media delle 3 seq piu' difficili nello stream: con violazione {pre_hard[viol].mean() if viol.any() else np.nan:.3f}, "
          f"senza {pre_hard[~viol].mean() if (~viol).any() else np.nan:.3f}")

"""v58 (rev. 2026-11-26): costo di occupazione solo per chi viene incontro (OCC_APPROACH), con e senza
selettore a corsie fisse, contro le varianti precedenti sugli stessi episodi. Uso: python compare_v58.py [modo]"""
import json, os, sys
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MODE = sys.argv[1] if len(sys.argv) > 1 else "norm"
CFG = [("standard", "v51_norm_std" if MODE == "norm" else "v52_nonreact"), ("occupazione (v53)", "v53_occ60_" + MODE),
       ("v60 incontro+goal", "v60occAG_" + MODE), ("v60 + selettore", "v60lanesAG_" + MODE),
       ("selettore corsie (v56)", "v56lanes_" + MODE), ("occ. chi viene incontro", "v58occA_" + MODE),
       ("idem + selettore corsie", "v58lanesA_" + MODE), ("incontro + goal", "v59occAG_" + MODE),
       ("incontro + goal + selettore", "v59lanesAG_" + MODE)]


def ld(t, S):
    p = os.path.join(R, f"episodes_{t}_{S}.jsonl")
    return {(e["n_peds"], e["seed"]): e for e in map(json.loads, open(p))} if os.path.exists(p) else None


for S in ("sidewalk", "open", "crossing"):
    base = ld("v60occAG_" + MODE, S)
    if not base:
        continue
    K = sorted(base)
    print(f"=== {S}, {'reattivi' if MODE == 'norm' else 'non reattivi'} ({len(K)} episodi)")
    for lab, t in CFG:
        d = ld(t, S)
        if not d or not set(K) <= set(d):
            continue
        L = [d[k] for k in K]
        print(f"  {lab:24s} t {np.mean([e['t_goal'] for e in L]):6.1f}  percorso {np.mean([e['path_len'] for e in L]):5.1f} m  "
              f"fermo {100 * sum(e['n_stopped'] for e in L) / sum(e['n_cycles'] for e in L):5.1f}%  "
              f"cont fermo {sum(e['coll_steps'] > 0 for e in L)}  moto {sum(e.get('coll_moving', 0) > 0 for e in L)}  "
              f"min d p5 {np.percentile([e['min_dist'] for e in L], 5):.2f}")

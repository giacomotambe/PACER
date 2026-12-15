"""v65 (rev. 2026-11-30): versione candidata (occupazione + limite mirato), mxbet, con D_cal shyB (v63) e con
D_cal shyBS (normale + stress, v65). Miss k=1 per gruppo (vicini < 2.5 m), area, tempi, contatti.
Uso: python compare_v65.py"""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for cond, pairs in (("stress", (("D_cal shyB", "v63stress_occvf_nonreact"), ("D_cal shyBS", "v65stress_bs_nonreact"), ("D_cal shyS", "v66stress_s_nonreact"))),
                    ("normali", (("D_cal shyB", "v63occvf_norm"), ("D_cal shyBS", "v65bs_norm")))):
    for S in ("crossing", "sidewalk", "open"):
        print(f"\n=== {cond}, {S}")
        for lab, t in pairs:
            L = [e for e in map(json.loads, open(os.path.join(R, f"episodes_{t}_{S}.jsonl"))) if e["method"] == "mxbet"]
            m = np.zeros((2, 2))
            for e in L:
                for s in e.get("score_log") or []:
                    if s[0] == 1 and s[4] and s[3] >= 0:
                        g = int(s[-1]); m[g, 0] += 1; m[g, 1] += s[2] > s[3]
            nc = sum(e["n_cycles"] for e in L); tg = [e["t_goal"] for e in L if e.get("reached")]
            ev = [x for e in L for x in e.get("coll_events", []) if x["v_robot"] > 0.05]
            print(f"  {lab:12s} n {len(L)} t {np.mean(tg):6.1f} fermo {100*sum(e['n_stopped'] for e in L)/nc:5.1f}% "
                  f"ep cont {sum(e['coll_steps']>0 for e in L):2d} ep moto {sum(e.get('coll_moving',0)>0 for e in L):2d} "
                  f"(verso p. {sum(1 for x in ev if x.get('close_robot',0)>0.05)}, vmax {max([x['v_robot'] for x in ev], default=0):.2f}) "
                  f"miss vicini {100*m[1,1]/max(m[1,0],1):5.2f}% lontani {100*m[0,1]/max(m[0,0],1):5.2f}% "
                  f"area k1 {np.mean([e['area_k1_mean'] for e in L]):.2f} p5 {np.percentile([e['min_dist'] for e in L],5):.2f}"
                  + ("" if len(tg) == len(L) else f" goal {100*len(tg)/len(L):.0f}%"))

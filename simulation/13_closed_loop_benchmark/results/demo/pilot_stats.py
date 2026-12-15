import json, sys, numpy as np
sys.path.insert(0, "../..")
D_NEAR = 2.5
for f in sys.argv[1:]:
    print(f)
    by = {}
    for line in open(f):
        e = json.loads(line); by.setdefault(e["method"], []).append(e)
    for m, E in by.items():
        R = np.array([r[:6] for e in E for r in e["score_log"] if r[1] >= 0 and r[4] and r[3] > 0], float)
        cells = []
        for k in (1, 3, 6):
            Rk = R[R[:, 0] == k]; miss = Rk[:, 2] > Rk[:, 3]; near = Rk[:, 5] < D_NEAR
            cells.append(f"k={k}: {100*miss[near].mean():.2f}% (n={near.sum()}) / {100*miss[~near].mean():.2f}%")
        print(f"  {m:6s} " + " | ".join(cells) + f" | contatti {sum(e['coll_steps'] for e in E)} | goal {np.mean([e['reached'] for e in E]):.2f}"
              f" | q_g0 k1/k6 {np.mean([e['q_g0_mean'][0] for e in E]):.2f}/{np.mean([e['q_g0_mean'][5] for e in E]):.2f}"
              f" q_g1 {np.mean([e['q_g1_mean'][0] for e in E]):.2f}/{np.mean([e['q_g1_mean'][5] for e in E]):.2f}")

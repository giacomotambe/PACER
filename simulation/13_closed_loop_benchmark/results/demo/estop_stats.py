"""Tabella stop d'emergenza (rev. 2026-11-16, nota §3q): v15 (con stop) contro v13/v14 (senza),
stessi seed. Uso: python results/demo/estop_stats.py"""
import json, os, numpy as np
R = os.path.join(os.path.dirname(__file__), "..")
PAIRS = {"crossing": ("episodes_v14_mondrian_crossing.jsonl", "episodes_v15_estop_crossing.jsonl"),
         "sidewalk": ("episodes_v14_mondrian_sidewalk.jsonl", "episodes_v15_estop_sidewalk.jsonl"),
         "open": ("episodes_v13_mondrian_shy.jsonl", "episodes_v15_estop_open.jsonl")}
D_NEAR = 2.5


def load(f):
    p = os.path.join(R, f)
    if not os.path.exists(p):
        return []
    E = {}
    for l in open(p):       # dedup per (metodo, densita', seed): episodi deterministici
        e = json.loads(l)
        E[(e["method"], e["n_peds"], e["seed"])] = e
    return list(E.values())


def near_miss(E, k):
    rows = [r for e in E for r in e.get("score_log", []) if r[0] == k and r[1] >= 0 and r[4] and r[3] > 0]
    if not rows:
        return float("nan")
    R_ = np.array([r[:6] for r in rows], float)
    nr = R_[:, 5] < D_NEAR
    return 100 * (R_[nr, 2] > R_[nr, 3]).mean()


def boot(x, B=2000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    m = rng.choice(x, (B, len(x))).mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


if __name__ == "__main__":
    for S, (f0, f1) in PAIRS.items():
        E0, E1 = load(f0), load(f1)
        if not E1:
            continue
        print(f"\n=== {S} ({len(E1)} episodi con stop) ===")
        print(f"{'metodo':7s} {'N':>3s} | {'stop/min':>16s} {'stop/ep':>6s} {'%cicli':>6s} | cause cov/miss/inact/unpred"
              f" | contatti (moving) | t_goal no-stop -> stop | miss vicini k1/k6")
        for n in sorted({e["n_peds"] for e in E1}):
            for m in ("static", "bet", "mbet"):
                A = [e for e in E1 if e["method"] == m and e["n_peds"] == n]
                if not A:
                    continue
                B0 = {e["seed"]: e for e in E0 if e["method"] == m and e["n_peds"] == n}
                dur = [e["n_cycles"] * 0.4 / 60 for e in A]
                rate = [e.get("estop_events", 0) / d for e, d in zip(A, dur)]
                mu, lo, hi = boot(rate)
                ev = sum(e.get("estop_events", 0) for e in A)
                cyc = 100 * sum(e.get("estop_cycles", 0) for e in A) / sum(e["n_cycles"] for e in A)
                cause = "/".join(str(sum(e.get(f"estop_{c}", 0) for e in A)) for c in ("covered", "miss", "inactive", "unpred"))
                coll = sum(e["coll_steps"] for e in A); mov = sum(e.get("coll_moving", 0) for e in A)
                c0 = sum(B0[e["seed"]]["coll_steps"] for e in A if e["seed"] in B0)
                tg1 = np.mean([e["t_goal"] for e in A if e["reached"]] or [np.nan])
                tg0 = np.mean([B0[e["seed"]]["t_goal"] for e in A if e["seed"] in B0 and B0[e["seed"]]["reached"]] or [np.nan])
                reach = np.mean([e["reached"] for e in A])
                print(f"{m:7s} {n:3d} | {mu:5.2f} [{lo:4.2f},{hi:4.2f}] {ev / len(A):6.1f} {cyc:5.1f}% | {cause:>15s}"
                      f" | {coll:3d} ({mov}) vs {c0} senza stop | {tg0:5.1f} -> {tg1:5.1f}s goal {reach:.2f}"
                      f" | {near_miss(A, 1):4.1f} / {near_miss(A, 6):4.1f}%")

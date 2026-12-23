"""knn contro reach: legge gli episodi act_* riga per riga, stampa solo aggregati."""
import json, os, sys
import numpy as np
R = "/home/giacomo/Progetti/ANCORA/simulazione/simulation/13_closed_loop_benchmark/results"
SC = ("crossing", "sidewalk", "open")


def reduce(e):
    g = [[0, 0], [0, 0]]
    for s in e.pop("score_log", None) or []:
        if s[0] != 1 or not s[4] or s[3] < 0:
            continue
        k = int(s[-1]); g[k][0] += 1; g[k][1] += int(s[2] > s[3])
    e["g"] = g
    return e


def load(tag):
    L = []
    for S in SC:
        p = os.path.join(R, f"episodes_{tag}_{S}.jsonl")
        if os.path.exists(p):
            with open(p) as f:
                L += [reduce(json.loads(l)) for l in f]
    return L


def stats(L):
    nc = sum(e["n_cycles"] for e in L); tg = [e["t_goal"] for e in L if e.get("reached")]
    ac = max(sum(e.get("act_cycles", 0) for e in L), 1)
    ev = [x for e in L for x in (e.get("coll_events") or []) if x["v_robot"] > 0.05]
    g = np.sum([e["g"] for e in L], axis=0)
    return dict(n=len(L), goal=100 * len(tg) / len(L), t=float(np.mean(tg)) if tg else float("nan"),
                stop=100 * sum(e["n_stopped"] for e in L) / nc,
                epc=sum(e["coll_steps"] > 0 for e in L),
                epm=sum(any(x["v_robot"] > 0.05 for x in (e.get("coll_events") or [])) for e in L),
                vmax=max([x["v_robot"] for x in ev], default=0.0),
                infeas=100 * sum(e["n_infeasible"] for e in L) / nc,
                miss=100 * sum(e["k1_active_miss"] for e in L) / max(sum(e["k1_active_n"] for e in L), 1),
                miss_near=100 * g[1, 1] / max(g[1, 0], 1),
                p5=float(np.percentile([e["min_dist"] for e in L], 5)),
                solve=1000 * sum(e["solve_s"] for e in L) / nc,
                solve_max=1000 * max(e["solve_max_s"] for e in L),
                n_act=sum(e.get("act_n_sum", 0) for e in L) / ac,
                n_act_max=max(e.get("act_n_max", 0) for e in L),
                safe_max=max(e.get("act_safe_max", 0) for e in L),
                over_cap=sum(e.get("act_safe_over_cap", 0) for e in L),
                missed=sum(e.get("act_safe_missed", 0) for e in L),
                missed_cyc=sum(e.get("act_safe_missed_cyc", 0) for e in L),
                ep_missed=sum(e.get("act_safe_missed", 0) > 0 for e in L), cyc=ac,
                late=100 * sum(e.get("n_deadline", 0) for e in L) / nc, prev=100 * sum(e.get("n_deadline_prev", 0) for e in L) / nc)


H = (f"  {'scope':9s} {'n':>3s} {'goal%':>5s} {'t_goal':>6s} {'fermo%':>6s} {'epCon':>5s} {'epMot':>5s} {'vmax':>4s} "
     f"{'inf%':>5s} {'miss%':>5s} {'vic%':>5s} {'p5':>4s} {'solv':>5s} {'sMax':>5s} | {'nAtt':>4s} {'max':>3s} "
     f"{'A1max':>5s} {'>cap':>4s} {'esclusi':>7s} {'cicli':>5s} {'ep':>3s} {'cicliTot':>8s} {'tardi%':>6s} {'prev%':>5s}")
PRE = sys.argv[1] if len(sys.argv) > 1 else "act"
for cond in ("", "_stress"):
    for A in ("knn", "reach"):
        tag = f"{PRE}_{A}{cond}_" + ("norm" if not cond else "nonreact")
        L = load(tag)
        if not L:
            continue
        print(f"\n=== {A} {'stress' if cond else 'normali'}"); print(H)
        for sc in ("all",) + SC:
            Lm = [e for e in L if sc == "all" or e["scene"] == sc]
            if not Lm:
                continue
            r = stats(Lm)
            print(f"  {sc:9s} {r['n']:3d} {r['goal']:5.0f} {r['t']:6.1f} {r['stop']:6.1f} {r['epc']:5d} {r['epm']:5d} "
                  f"{r['vmax']:4.2f} {r['infeas']:5.2f} {r['miss']:5.2f} {r['miss_near']:5.2f} {r['p5']:4.2f} "
                  f"{r['solve']:5.1f} {r['solve_max']:5.0f} | {r['n_act']:4.1f} {r['n_act_max']:3d} {r['safe_max']:5d} "
                  f"{r['over_cap']:4d} {r['missed']:7d} {r['missed_cyc']:5d} {r['ep_missed']:3d} {r['cyc']:8d} {r['late']:6.2f} {r['prev']:5.2f}")

"""v53/v54 (rev. 2026-11-25): costo di occupazione (W_OCC) e passare dietro (W_AHEAD) contro lo standard."""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SRC = {"reattivi std (v51)": "episodes_v51_norm_std_{}.jsonl", "reattivi occ60 (v53)": "episodes_v53_occ60_norm_{}.jsonl", "non reatt. std (v52)": "episodes_v52_nonreact_{}.jsonl", "non reatt. occ60": "episodes_v53_occ60_nonreact_{}.jsonl", "reattivi strategia (v54)": "episodes_v54_strat_norm_{}.jsonl", "non reatt. strategia": "episodes_v54_strat_nonreact_{}.jsonl"}
out = {}
for S in ("crossing", "sidewalk", "open"):
    print(f"\n=== {S} ===")
    print(f"  {"pedoni":22s} {'n':>3s} {'goal':>5s} {'t_goal':>7s} {'fermo%':>6s} {'stop ev':>7s} {'contatti':>8s} "
          f"{'ep cont':>7s} {'ep moto':>7s} {'robot->p':>8s} {'v max':>6s} {'min d p5':>8s}")
    for lab, pat in SRC.items():
        p = os.path.join(R, pat.format(S))
        if not os.path.exists(p):
            continue
        L = [json.loads(l) for l in open(p)]
        L = [e for e in L if e["method"] == "mxbet"]
        if not L:
            continue
        tg = [e["t_goal"] for e in L if e.get("reached")]
        ev = [x for e in L for x in e.get("coll_events", [])]
        mov = [x for x in ev if x["v_robot"] > 0.05]
        mov_r = [x for x in mov if x["close_robot"] > 0.05]
        ep_c = sum(1 for e in L if e["coll_steps"] > 0)
        ep_m = sum(1 for e in L if e.get("coll_moving", 0) > 0)   # contato anche senza PACER_COLL_LOG
        ep_mr = sum(1 for e in L if any(x["v_robot"] > 0.05 and x["close_robot"] > 0.05 for x in e.get("coll_events", [])))
        nc = sum(e["n_cycles"] for e in L)
        row = dict(n=len(L), goal=100 * len(tg) / len(L), t_goal=float(np.mean(tg)) if tg else float("nan"),
                   stopped=100 * sum(e["n_stopped"] for e in L) / nc,
                   estop_ev=sum(e.get("estop_events", 0) for e in L), contacts=sum(e["coll_steps"] for e in L),
                   ep_contact=ep_c, ep_moving=ep_m, ep_moving_robot=ep_mr,
                   vmax=max([x["v_robot"] for x in mov], default=0.0),
                   min_d_p5=float(np.percentile([e["min_dist"] for e in L], 5)),
                   cats={c: sum(1 for x in mov if x["cat"] == c) for c in ("covered", "miss", "inactive", "unpred")},
                   not_reached=[(e["n_peds"], e["seed"]) for e in L if not e.get("reached")])
        out.setdefault(S, {})[lab] = row
        print(f"  {lab:22s} {row['n']:3d} {row['goal']:4.0f}% {row['t_goal']:7.1f} {row['stopped']:6.1f} {row['estop_ev']:7d} "
              f"{row['contacts']:8d} {ep_c:7d} {ep_m:7d} {ep_mr:8d} {row['vmax']:6.2f} {row['min_d_p5']:8.2f}")
        if row["not_reached"]:
            print(f"      goal non raggiunto: {row['not_reached']}")
        if mov:
            print(f"      contatti in moto per categoria k=1: {row['cats']}")
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "v53_summary.json"), "w"), indent=1)
print("\nep moto = episodi con contatto a robot in moto (v > 0.05); robot->p = di questi, robot che va verso la persona")

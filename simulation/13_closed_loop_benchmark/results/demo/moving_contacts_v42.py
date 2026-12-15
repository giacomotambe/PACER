"""Diagnosi dei contatti con il robot in movimento nello stress (run v42, rev. 2026-11-20, nota §3s).
Per ogni contatto in moto (v_robot > 0.05 nell'ultimo ciclo) dice:
  cat      miss = persona fuori dalla regione k=1 emessa al ciclo prima (calibrazione)
           covered = persona dentro la regione (controllore: vincolo violato/rilassato)
           unpred = persona senza predizione (storico corto)
  switch   cicli dal cambio di meta improvviso della persona (stress), <= 3 cicli = 1.2 s
  chi chiude: velocita' di avvicinamento del robot e della persona lungo la congiungente
  status   esito del solutore nel ciclo che ha dato il comando
Uso: python results/demo/moving_contacts_v42.py"""
import collections
import json
import os

import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
A_ACC, DT = 1.0, 0.4

for S in ("crossing", "sidewalk", "open"):
    p = os.path.join(R, f"episodes_v42_diag_{S}.jsonl")
    if not os.path.exists(p):
        continue
    E = []
    for l in open(p):
        e = json.loads(l); e.pop("score_log", None); E.append(e)
    print(f"\n=== {S} ({len(E)} episodi) ===")
    for m in sorted({e["method"] for e in E}):
        A = [e for e in E if e["method"] == m]
        ev = [(e["seed"], c) for e in A for c in e.get("coll_events", []) if c["v_robot"] > 0.05]
        n_ep = len({s for s, _ in ev})
        print(f"-- {m}: {len(ev)} cicli di contatto in moto in {n_ep}/{len(A)} episodi "
              f"(contatti totali {sum(e['coll_steps'] for e in A)})")
        if not ev:
            continue
        cats = collections.Counter(c["cat"] for _, c in ev)
        print("   categoria:", dict(cats))
        for s, c in ev:
            sw = c.get("switch_ago", 10 ** 6)
            who = "persona" if c["close_ped"] > max(c["close_robot"], 0) else "robot"
            print(f"   seed {s} t={c['t']:4d} {c['cat']:8s} score/q={c.get('sq', -1):5.2f} "
                  f"v_robot={c['v_robot']:.2f} (frenata {c['v_robot'] ** 2 / (2 * A_ACC):.2f} m) "
                  f"chiude robot {c['close_robot']:+.2f} persona {c['close_ped']:+.2f} -> {who:7s} "
                  f"status={c['status']:22s} cambio meta {('%d cicli fa' % sw) if sw < 10 ** 5 else 'mai':12s} "
                  f"k1 prec {c.get('k1_prev')}")

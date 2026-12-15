"""Analisi delle cause dei contatti (rev. 2026-11-11).

Legge un jsonl prodotto con PACER_COLL_LOG=1 e stampa, per densita' e metodo,
ogni contatto (distanza < L) con: categoria (unpred = pedone senza storico
sufficiente, covered = pedone dentro la regione prevista, miss = fuori),
stato del ciclo precedente, cicli infeasible consecutivi, velocita' del robot,
velocita' del pedone e chi chiude la distanza (componente radiale di
avvicinamento del robot e del pedone).
Uso: python analyze_collisions.py [file.jsonl]
"""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
F = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results", "episodes_v7b_collisions.jsonl")


def main():
    ev = collections.defaultdict(list)
    for line in open(F):
        e = json.loads(line)
        for c in e.get("coll_events", []):
            c.update(seed=e["seed"], method=e["method"], n=e["n_peds"])
            ev[e["n_peds"]].append(c)
    for n in sorted(ev):
        E = ev[n]
        print(f"\n=== {n} pedoni: {len(E)} contatti ===")
        print("categoria:", collections.Counter(c["cat"] for c in E))
        print("stato ciclo prec.:", collections.Counter(c["status"] for c in E))
        vr = np.array([c["v_robot"] for c in E])
        cr = np.array([c["close_robot"] for c in E])
        cp = np.array([c["close_ped"] for c in E])
        print(f"robot fermo (v<0.05): {np.mean(vr < 0.05):.0%}   v_robot media {vr.mean():.2f} m/s")
        print(f"v_ped media {np.mean([c['v_ped'] for c in E]):.2f} m/s, max {max(c['v_ped'] for c in E):.2f}")
        print(f"chiusura: robot {cr.mean():.2f} m/s, pedone {cp.mean():.2f} m/s;"
              f" pedone chiude piu' del robot nel {np.mean(cp > cr):.0%} dei contatti")
        print(f"robot in allontanamento o fermo (close_robot<=0.05): {np.mean(cr <= 0.05):.0%}")
        print(f"d media {np.mean([c['d'] for c in E]):.2f} m, min {min(c['d'] for c in E):.2f}")
        print(f"pedoni entro 2 m (media): {np.mean([c['n_near'] for c in E]):.1f}")
        if n == min(ev):
            for c in sorted(E, key=lambda c: (c["method"], c["seed"], c["t"])):
                print(f"  {c['method']:6s} seed={c['seed']} t={c['t']:3d} d={c['d']:.2f} {c['cat']:7s} "
                      f"{c['status']:16s} infeas_run={c['n_infeas_run']} v_r={c['v_robot']:.2f} "
                      f"v_p={c['v_ped']:.2f} close_r={c['close_robot']:+.2f} close_p={c['close_ped']:+.2f} "
                      f"age={c['ped_age']} near2m={c['n_near']}")


if __name__ == "__main__":
    main()

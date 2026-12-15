"""v64 (rev. 2026-11-30): miss a k=1 separato per gruppo Mondrian di distanza (vicini d < D_NEAR = 2.5 m,
gruppo 1; lontani, gruppo 0), solo pedoni attivi, per metodo e versione. Uso: python miss_groups_v64.py"""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
rows = {}
for cond, tags in (("normali", ("v64std_norm", "v64new_norm")), ("stress", ("v64stress_std_nonreact", "v64stress_new_nonreact"))):
    for S in ("crossing", "sidewalk", "open"):
        for lab, t in zip(("standard", "candidato"), tags):
            for line in open(os.path.join(R, f"episodes_{t}_{S}.jsonl")):
                e = json.loads(line)
                a = rows.setdefault((cond, e["method"], lab), np.zeros((2, 2)))   # [gruppo][n, miss]
                for s in e.get("score_log") or []:
                    if s[0] != 1 or not s[4] or s[3] < 0:
                        continue
                    g = int(s[-1])
                    a[g, 0] += 1; a[g, 1] += s[2] > s[3]
for cond in ("normali", "stress"):
    print(f"\n=== {cond} (tre scene insieme), miss k=1 pedoni attivi")
    print(f"  {'metodo':7s} {'versione':9s} {'vicini n':>9s} {'vicini miss%':>12s} {'lontani n':>9s} {'lontani miss%':>13s}")
    for m in ("none", "aci", "pid", "mxbet"):
        for lab in ("standard", "candidato"):
            a = rows.get((cond, m, lab))
            if a is None:
                continue
            print(f"  {m:7s} {lab:9s} {int(a[1,0]):9d} {100*a[1,1]/max(a[1,0],1):12.2f} {int(a[0,0]):9d} {100*a[0,1]/max(a[0,0],1):13.2f}")

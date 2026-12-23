"""Confronto affiancato fknn / freach (rev. 2026-12-21): legge fknn_summary.json e freach_summary.json."""
import json, os
D = os.path.dirname(os.path.abspath(__file__))
K, R = (json.load(open(os.path.join(D, f))) for f in ("fknn_summary.json", "freach_summary.json"))
COLS = [("goal", "goal%", "{:5.0f}"), ("t", "t_goal", "{:6.1f}"), ("stop", "fermo%", "{:6.1f}"), ("epc", "epCon", "{:5d}"),
        ("epm", "epMot", "{:5d}"), ("vmax", "vmax", "{:4.2f}"), ("coll_rate", "c/1000", "{:6.2f}"), ("infeas", "inf%", "{:5.2f}"),
        ("miss_near", "vic%", "{:5.2f}"), ("miss_far", "lon%", "{:5.2f}"), ("p5", "p5", "{:4.2f}"),
        ("nact", "nAtt", "{:4.1f}"), ("late", "tardi%", "{:6.2f}"), ("safe_missed", "escl", "{:4d}"), ("solve_mean", "solv", "{:5.1f}")]
for cond in ("norm", "stress"):
    for scope in ("all", "crossing", "sidewalk", "open"):
        print(f"\n=== {cond} / {scope}")
        print(f"  {'metodo':9s} {'att':5s} " + " ".join(f"{h:>{len(f.format(0) if 'd' in f else f.format(0.0))}s}" for _, h, f in COLS))
        for key in [k for k in K if k.startswith(f"{cond}|{scope}|")]:
            m = key.split("|")[2]
            for lab, S in (("knn", K), ("reach", R)):
                if key in S:
                    r = S[key]
                    print(f"  {m:9s} {lab:5s} " + " ".join(f.format(r[c]) for c, _, f in COLS))

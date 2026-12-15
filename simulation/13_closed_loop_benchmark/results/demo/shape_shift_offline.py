"""Forma dell'ellisse e cambio di comportamento (rev. 2026-11-22, §3s, dopo v45/v47).
q calibrato (quantile statico 1-alpha_k) sul D_cal normale shyB, miss misurato sui residui dello stress v45 (base,
mbet: il robot non dipende dalla trasformazione, che si applica offline). Trasformazioni:
  base   Sigma
  pow    Sigma^g                                   (v44: perde anche la scala)
  shape  Sigma^g * det(Sigma)^((1-g)/2)            (arrotonda ma conserva sqrt(det), cioe' l'area di Sigma)
Area media = pi q^2 mean sqrt(det St) sul D_cal normale. Uso: python results/demo/shape_shift_offline.py"""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
AL = {1: 0.1 / 6, 3: 0.1, 6: 0.1}

def load(p, filt=None):
    out = {k: [] for k in AL}
    for l in open(p):
        e = json.loads(l)
        if filt and e["method"] != filt:
            continue
        for r in e["score_log"]:
            k = int(r[0])
            if k in out and r[1] >= 0 and r[1] % 6 == 0 and len(r) >= 22:
                out[k].append([r[5]] + r[16:21])
    return {k: np.array(v) for k, v in out.items()}

def tr(X, fam, g):
    S = np.stack([np.stack([X[:, 3], X[:, 4]], -1), np.stack([X[:, 4], X[:, 5]], -1)], -2)
    w, V = np.linalg.eigh(S); w = np.maximum(w, 1e-9)
    if fam == "pow":
        w = w ** g
    elif fam == "shape":
        w = w ** g * np.sqrt(w.prod(-1, keepdims=True)) ** (1 - g)
    inv = V @ ((1 / w)[..., None] * np.swapaxes(V, -1, -2))
    e = X[:, 1:3]
    return np.sqrt(np.einsum("ni,nij,nj->n", e, inv, e)), np.sqrt(w.prod(-1))

def q_of(x, a):
    return np.sort(x)[min(len(x) - 1, int(np.ceil((len(x) + 1) * (1 - a))) - 1)]

for S, cal in (("crossing", "shyB_crossing"), ("sidewalk", "shyB_sidewalk"), ("open", "shyB")):
    N = load(os.path.join(R, f"dcal_{cal}_episodes.jsonl"))
    T = load(os.path.join(R, f"episodes_v45_base_{S}.jsonl"), "mbet")
    print(f"\n== {S}: q sul D_cal normale, miss sullo stress (v45 base mbet) ==")
    for k in AL:
        a = AL[k]; out = []
        for fam, g in (("base", 1.0), ("pow", 0.5), ("shape", 0.5), ("shape", 0.25)):
            sn, dn = tr(N[k], fam, g); q = q_of(sn, a)
            st, _ = tr(T[k], fam, g)
            near = T[k][:, 0] < 2.5
            out.append(f"{fam}{g:g}: area {np.pi * q * q * dn.mean():.3f} miss stress {100 * np.mean(st > q):5.2f}% "
                       f"(vic {100 * np.mean(st[near] > q):5.2f}%)")
        print(f"  k={k} (alpha {a:.3f}): " + " | ".join(out))

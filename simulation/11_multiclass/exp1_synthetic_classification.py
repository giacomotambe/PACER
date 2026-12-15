"""
Esperimento 1 (livello 1) -- calibrazione del classificatore, sintetico.
Valida Prop. 2-3 / Teorema 3 (parte classificazione) di paper_multiclass_pacer.tex:
  - TUPAC-APS (time-uniform, riusa quantile_tupac.py) deve avere
    P(exists t: F_s(s_hat_t) < 1-alpha_c) <= delta_c sotto CMD.
Baseline: split-CP APS statico, APS non calibrato (soglia nominale 1-alpha_c),
argmax (fidati dell'etichetta, stile Mondrian).
Detector sintetico: logit = boost*1[c=target] + N(0,1), softmax a temperatura
tau<1 (overconfident). "Confusione": con prob conf_rate il target e' una classe
sbagliata. L'indicatore di confusione e' guidato da u_t:
  dep='cmd'  -> mappa caotica (CMD vale, marginale uniforme)
  dep='ar1'  -> copula AR(1) con rho alto (CMD violata: raffiche di confusione)
  dep='shift'-> tasso di confusione raddoppia a meta' missione (CMD violata)
Assunzione: l'etichetta vera S_t e' rivelata dopo ogni passo (feedback lag 0).
"""
import math, os, sys, csv
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "00_common", "calibration"))
from quantile_tupac import HFunction, quantile_from_sorted_pool, static_split_conformal_quantile

PRIORS = np.array([0.7, 0.2, 0.1]); M = 3
BOOST, TAU = 5.0, 0.5
BIAS = 2.5          # offset logit: confidenze per classe sigmoidi indipendenti (stile YOLOv8), NON sommano a 1
SCORE = os.environ.get("SCORE", "lac")   # "lac" | "apsn"
ALPHA, DELTA = float(os.environ.get('ALPHA', 0.05)), 0.10
N_CAL, T, N_REPS, STRIDE, N_REF = 200, 600, 300, 5, 40000
K_CHAOS, RHO = 997, 0.97

def gen_u(rng, T, dep):
    if dep in ("iid", "shift"):
        return rng.random(T)
    out = np.empty(T)
    if dep == "cmd":
        eta = 0.0
        for t in range(T):
            r = (rng.random() + eta) % 1.0
            out[t] = r; eta = (K_CHAOS * r) % 1.0
    else:  # ar1
        g = rng.normal()
        for t in range(T):
            if t: g = RHO * g + math.sqrt(1 - RHO**2) * rng.normal()
            out[t] = 0.5 * (1 + math.erf(g / math.sqrt(2)))
    return out

def gen_detections(rng, T, conf, dep):
    u = gen_u(rng, T, dep)
    S = rng.choice(M, size=T, p=PRIORS)
    wrong = (S + rng.integers(1, M, size=T)) % M
    c = np.full(T, conf)
    if dep == "shift":  # CMD violata: tasso di confusione raddoppia a meta' missione
        c[T // 2:] = min(2 * conf, 0.9)
    target = np.where(u < c, wrong, S)
    logits = BOOST * np.eye(M)[target] + rng.normal(size=(T, M)) - BIAS
    return 1.0 / (1.0 + np.exp(-logits / TAU)), S   # confidenze kappa in [0,1]^M

def aps_all(K):  # (T,M): score di ogni classe candidata (LAC o APS su confidenze rinormalizzate)
    if SCORE == "lac":
        return 1.0 - K
    P = K / K.sum(1, keepdims=True)
    return (P[:, None, :] * (P[:, None, :] >= P[:, :, None])).sum(-1)

# soglia "nominale" per il baseline non calibrato (si fida della confidenza come se fosse probabilita')
NOMINAL = None  # impostato dopo ALPHA

def run_mission(rng, conf, dep, h, ref_sorted):
    Pc, Sc = gen_detections(rng, N_CAL, conf, "iid")
    cal = np.sort(aps_all(Pc)[np.arange(N_CAL), Sc])
    q_static = static_split_conformal_quantile(cal, ALPHA)
    P, S = gen_detections(rng, T, conf, dep)
    sc = aps_all(P); s_true = sc[np.arange(T), S]
    pool = list(cal); q = quantile_from_sorted_pool(cal, len(cal), ALPHA, DELTA, h)
    res = {m: dict(mis=0, size=0, viol=False) for m in ("tupac", "static", "uncal", "argmax")}
    def F(qv): return 1.0 if not np.isfinite(qv) else np.searchsorted(ref_sorted, qv, side="right") / len(ref_sorted)
    Fs_static = F(q_static); Funcal = F(NOMINAL)
    for t in range(T):
        sets = {"tupac": sc[t] <= q, "static": sc[t] <= q_static,
                "uncal": sc[t] <= NOMINAL, "argmax": np.arange(M) == P[t].argmax()}
        for m, st in sets.items():
            res[m]["mis"] += (not st[S[t]]); res[m]["size"] += st.sum()
        if F(q) < 1 - ALPHA: res["tupac"]["viol"] = True
        if Fs_static < 1 - ALPHA: res["static"]["viol"] = True
        if Funcal < 1 - ALPHA: res["uncal"]["viol"] = True
        pool.append(s_true[t]); pool.sort()
        if (t + 1) % STRIDE == 0:
            q = quantile_from_sorted_pool(np.array(pool), len(pool), ALPHA, DELTA, h)
    return res

if __name__ == "__main__":
    NOMINAL = ALPHA if SCORE == "lac" else 1 - ALPHA
    h = HFunction("heavy_tail")
    rows = []
    print(f"score={SCORE} alpha_c={ALPHA} delta_c={DELTA} T={T} reps={N_REPS}")
    print(f"{'dep':5s}{'conf':>5s} | " + " | ".join(f"{m:^26s}" for m in ("tupac", "static", "uncal", "argmax")))
    print(" " * 12 + "| " + " | ".join(f"{'P(viol) miscov size':^26s}" for _ in range(4)))
    for dep in os.environ.get("DEPS", "cmd,ar1,shift").split(","):
        for conf in (0.0, 0.1, 0.2, 0.3):
            rng = np.random.default_rng(1234)
            Pr, Sr = gen_detections(rng, N_REF, conf, "iid")
            ref = np.sort(aps_all(Pr)[np.arange(N_REF), Sr])
            agg = {m: [0, 0.0, 0.0] for m in ("tupac", "static", "uncal", "argmax")}
            for r in range(N_REPS):
                out = run_mission(np.random.default_rng(10_000 + r), conf, dep, h, ref)
                for m, o in out.items():
                    agg[m][0] += o["viol"]; agg[m][1] += o["mis"] / T; agg[m][2] += o["size"] / T
            cells = []
            for m, (v, mis, sz) in agg.items():
                v, mis, sz = v / N_REPS, mis / N_REPS, sz / N_REPS
                if m == "argmax": v = float("nan")
                cells.append(f"{v:6.3f} {mis:7.3f} {sz:6.2f}")
                rows.append([dep, conf, m, v, mis, sz])
            print(f"{dep:5s}{conf:5.1f} | " + " | ".join(f"{c:^26s}" for c in cells), flush=True)
    with open(os.path.join(HERE, "results", f"exp1b_{SCORE}_alpha{int(round(ALPHA*100)):03d}_{os.environ.get('DEPS','all').replace(',','-')}.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["dep", "conf", "method", "P_viol", "miscov", "set_size"]); w.writerows(rows)

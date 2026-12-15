"""BET a miscela di puntate e delta intero ai vicini (offline, rev. 2026-11-23, nota §3s).

Tracker per il gruppo 'vicini' a k=1 (alpha1 = 0.1/6), griglia di candidati r, ipotesi H0(r): P(R <= r) < 1 - alpha.
  bet     : come trackers._BetPhase, UNA puntata lambda per tutta la griglia, stimata dalla copertura al q corrente
  mix     : K(r) = sum_j w_j prod (1 + lambda_j (Xbar(r) - (1-alpha))), lambda_j fissi in (0, 1/(1-alpha)), pesi uguali.
            Ogni componente e' monotona in r (lambda_j >= 0), quindi anche la miscela: q = min{r: K(r) >= 1/delta}
            ha la stessa garanzia anytime del BET attuale (Ville sulla supermartingala del vero quantile).
delta: 0.05 (= delta/G, come oggi) oppure 0.10 (delta intero ai vicini: il Teorema 3 usa solo i vicini a k=1).
Protocollo (come il ciclo chiuso): avvio sul pool D_cal dei vicini (shyB, ordine casuale), poi per ogni episodio si
riparte dallo stato dopo l'avvio e si scorre il flusso k=1 dei vicini per issue time: q usato = q del tracker prima
del batch, miss = score > q. Le traiettorie sono quelle registrate (replay: il q non cambia gli score).
Flussi: normale = v44 base (mbet), stress = v45 base (mfbet). Uso: python results/demo/mixbet_offline.py"""
import copy, json, math, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
A1 = 0.1 / 6


class Bet:
    def __init__(self, dcal, alpha, delta, grid, mix=False):
        self.a, self.grid, self.mix = alpha, grid, mix
        self.lt = math.log(1 / delta)
        lmax = 1 / (1 - alpha) - 1e-3
        if mix:
            self.lams = lmax * np.array([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9])
            self.logK = np.zeros((len(self.lams), len(grid)))
        else:
            self.lam_bound = lmax
            self.logK = np.zeros(len(grid)); self.ys, self.yn = 1.0, 2.0
        self._q = math.inf
        for r in np.random.default_rng(12345).permutation(np.asarray(dcal, float)):
            self.add(np.array([r]))

    def add(self, rs):
        a = self.a
        xbar = np.searchsorted(np.sort(rs), self.grid, side="right") / len(rs)
        if self.mix:
            self.logK += np.log1p(self.lams[:, None] * (xbar - (1 - a))[None, :])
            m = self.logK.max(0)
            lk = m + np.log(np.mean(np.exp(self.logK - m), 0))
        else:
            lam = min(max((self.ys / self.yn - (1 - a)) / (a * (1 - a)), 0.0), self.lam_bound)
            self.ys += float(np.mean(rs <= self._q)); self.yn += 1
            self.logK += np.log1p(lam * (xbar - (1 - a)))
            lk = self.logK
        ok = np.nonzero(lk >= self.lt)[0]
        self._q = float(self.grid[ok[0]]) if len(ok) else math.inf

    def q(self):
        return self._q


def streams(p, method=None):
    out = []
    for l in open(p):
        e = json.loads(l)
        if method and e["method"] != method:
            continue
        b = {}
        for r in e["score_log"]:
            if r[0] == 1 and r[1] >= 0 and r[5] < 2.5:
                b.setdefault(int(r[1]), []).append(r[2])
        out.append([np.array(b[t]) for t in sorted(b)])
    return out


def replay(tr0, S):
    qs, miss, n = [], 0, 0
    for ep in S:
        tr = copy.deepcopy(tr0)
        for rs in ep:
            q = tr.q(); qs.append(q); miss += int(np.sum(rs > q)); n += len(rs)
            tr.add(rs)
    return np.mean(qs), 100 * miss / n, n


for S, tag in (("crossing", "shyB_crossing"), ("sidewalk", "shyB_sidewalk"), ("open", "shyB")):
    dg = np.load(os.path.join(R, f"dcal_groups_{tag}.npz"))
    pn = np.asarray(dg["k1"])[np.asarray(dg["d1"]) < 2.5]
    grid = np.linspace(0, 2 * np.quantile(pn, 0.999), 800)
    qd = np.quantile(pn, 1 - A1)
    st = {"normale": streams(os.path.join(R, f"episodes_v44_base_{S}.jsonl")),
          "stress": streams(os.path.join(R, f"episodes_v45_base_{S}.jsonl"), "mfbet")}
    print(f"\n=== {S}: vicini k=1, D_cal n={len(pn)}, quantile empirico D_cal {qd:.2f} ===")
    base = None
    for name, mix, d in (("bet  delta 0.05 (oggi)", False, 0.05), ("bet  delta 0.10", False, 0.10),
                         ("mix  delta 0.05", True, 0.05), ("mix  delta 0.10", True, 0.10)):
        tr = Bet(pn, A1, d, grid, mix)
        res = {k: replay(tr, v) for k, v in st.items()}
        if base is None:
            base = res["normale"][0]
        print(f"  {name:24s} q avvio {tr.q():5.2f} | " + " | ".join(
            f"{k}: q medio {v[0]:5.2f} ({(v[0] / base) ** 2:.2f}x area) miss {v[1]:5.2f}% (n={v[2]})" for k, v in res.items()))
print(f"\nalpha1 = {100 * A1:.2f}%")

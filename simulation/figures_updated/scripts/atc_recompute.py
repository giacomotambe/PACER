import os, sys, bisect, math, time
import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(ROOT, "figures_updated")
os.makedirs(OUT, exist_ok=True)

ALPHA = DELTA = 0.1
H = 12

d = np.load(os.path.join(ROOT, "data_raw_atc", "scores.npz"))
R_cal, S_cal = d["R_cal"], d["S_cal"]
R_test, S_test, Mu_test, Truth_test = d["R_test"], d["S_test"], d["Mu_test"], d["Truth_test"]
n0 = int(d["n0"]); n_test = int(d["n_test"])
print("n0", n0, "n_test", n_test, "H", H)


def psi_bernoulli_kl(x, p, eps=1e-12):
    x = np.clip(x, eps, 1 - eps)
    p = np.clip(p, eps, 1 - eps)
    return p * np.log(p / x) + (1 - p) * np.log((1 - p) / (1 - x))


def log_h_heavy_tail(s):
    if s < 1:
        return -np.inf
    return -math.log(s) - math.log(s + 1)


def u_s(s, delta):
    log_hs = log_h_heavy_tail(s)
    if not np.isfinite(log_hs):
        return np.inf
    return (math.log(1.0 / delta) - log_hs) / (s + 1)


def quantile_kl(pool_sorted, s, alpha, delta):
    if s == 0:
        return np.inf
    us = u_s(s, delta)
    ranks = np.arange(1, s + 1)
    F = ranks / s
    p = (s / (s + 1.0)) * F
    cond2 = ranks >= (1 - alpha) * (s + 1)
    psi = psi_bernoulli_kl(1 - alpha, p)
    cond1 = psi >= us
    ok = cond1 & cond2
    idx = int(np.argmax(ok))
    if not ok[idx]:
        return np.inf
    return float(pool_sorted[idx])


def static_quantile(pool_sorted, alpha):
    n = len(pool_sorted)
    if n == 0:
        return np.inf
    k = int(np.ceil((1 - alpha) * (n + 1)))
    k = min(max(k, 1), n)
    return float(pool_sorted[k - 1])


def ellipse_area(Sigma, q, eps=1e-6):
    Sreg = Sigma + eps * np.eye(2)
    det = max(float(np.linalg.det(Sreg)), 0.0)
    if not np.isfinite(q):
        return np.inf
    return float(np.pi * (q ** 2) * math.sqrt(det))


class BettingQuantileTracker:
    def __init__(self, alpha, delta, eps=1e-9):
        self.alpha = alpha
        self.delta = delta
        self.lam_bound = 1.0 / (1 - alpha) - eps
        self.log_target = math.log(1.0 / delta)
        self._sorted_R = []
        self._weights = []
        self._cum = []
        self._C = 0.0
        self._Y_sum = 1.0
        self._Y_n = 2.0
        self._q_prev = math.inf

    def warmup(self, scores):
        for r in scores:
            self._step(float(r))

    def update(self, r):
        return self._step(float(r))

    def _step(self, Rt):
        alpha = self.alpha
        m_hat = self._Y_sum / self._Y_n
        lam = (m_hat - (1 - alpha)) / (alpha * (1 - alpha))
        lam = min(max(lam, 0.0), self.lam_bound)
        Yt = 1.0 if Rt <= self._q_prev else 0.0
        self._Y_sum += Yt
        self._Y_n += 1.0
        w = math.log(1 + lam * alpha) - math.log(1 - lam * (1 - alpha))
        self._C += math.log(1 - lam * (1 - alpha))
        idx = bisect.bisect_left(self._sorted_R, Rt)
        self._sorted_R.insert(idx, Rt)
        self._weights.insert(idx, w)
        # incremental cumulative sum array rebuilt via numpy (vectorized)
        cumw = np.cumsum(self._weights)
        thresh = self.log_target - self._C
        total = cumw[-1] if len(cumw) else 0.0
        if not len(cumw) or thresh > total:
            q_t = math.inf
        else:
            pos = int(np.searchsorted(cumw, thresh, side="left"))
            q_t = self._sorted_R[pos] if pos < len(cumw) else math.inf
        self._q_prev = q_t
        return q_t


alpha_win = ALPHA / H
WARMUP_SEED = 999

K_LIST = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else list(range(1, H + 1))

series = {}
t0 = time.time()
for k in K_LIST:
    pool_k = sorted(R_cal[:, k - 1].tolist())
    s = n0
    q_static_k = static_quantile(np.array(pool_k), alpha_win)

    rng = np.random.default_rng(WARMUP_SEED + k)
    warm = rng.permutation(R_cal[:, k - 1]).tolist()
    tracker = BettingQuantileTracker(alpha_win, DELTA)
    tracker.warmup(warm)

    rec = {"t": [], "r": [], "q_tupac": [], "cov_tupac": [], "area_tupac": [],
           "q_static": [], "cov_static": [], "area_static": [],
           "q_bet": [], "cov_bet": [], "area_bet": []}

    for t_glob in range(n_test):
        r = float(R_test[t_glob, k - 1])
        Sigma_k = S_test[t_glob, k - 1]

        bisect.insort(pool_k, r)
        s += 1
        q_tupac = quantile_kl(np.asarray(pool_k), s, alpha_win, DELTA)
        q_bet = tracker.update(r)

        t_mat = t_glob + k
        rec["t"].append(t_mat)
        rec["r"].append(r)
        rec["q_tupac"].append(q_tupac)
        rec["cov_tupac"].append(r <= q_tupac)
        rec["area_tupac"].append(ellipse_area(Sigma_k, q_tupac))
        rec["q_static"].append(q_static_k)
        rec["cov_static"].append(r <= q_static_k)
        rec["area_static"].append(ellipse_area(Sigma_k, q_static_k))
        rec["q_bet"].append(q_bet)
        rec["cov_bet"].append(r <= q_bet)
        rec["area_bet"].append(ellipse_area(Sigma_k, q_bet))
    series[k] = rec
    print(f"k={k} done  elapsed={time.time()-t0:.1f}s")

out_path = os.path.join(OUT, f"atc_series_{'_'.join(map(str,K_LIST))}.npz")
arrs = {}
for k, rec in series.items():
    for key, val in rec.items():
        arrs[f"k{k}_{key}"] = np.array(val)
np.savez_compressed(out_path, **arrs, H=H)
print("saved", out_path, "total_elapsed", time.time() - t0)

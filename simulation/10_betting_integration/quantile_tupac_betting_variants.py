"""
Varianti della strategia di scommessa lambda_t per BettingQuantileTracker
(Teorema 2.3-B, §13), tutte trascritte dall'Appendice B di Waudby-Smith &
Ramdas 2020 (bibliography/Estimating_betting.pdf) e ristrette al caso
particolare di TUPAC-BET: qui m = 1-alpha e' FISSO (non un'ignota da
stimare su una griglia come nel problema generale del paper), quindi
GRAPA (root-finding esatto) diventa economico: O(1) per iterazione di
bisezione sulle sole cardinalita' cumulate n0,n1 di Y_t=0/1, non serve
rifare il root-finding su una griglia di m come nel paper originale (dove
il costo era proibitivo, Table 2: 197s/1000 passi).

Tutte le varianti restano predicibili (lambda_t dipende solo da Y_1..Y_{t-1},
o nel caso ONS da tutta la storia FINO al passo precedente incluso
l'aggiornamento post-osservazione) e clippate in [0, 1/(1-alpha)-eps] come
nella versione base -> Lemma C1 (martingala non-negativa) vale identico per
costruzione, indipendentemente da quale di queste si usi: la scelta di
lambda_t e' solo efficienza, mai validita'.
"""
import math
import bisect
import numpy as np


class BettingQuantileTrackerV:
    STRATEGIES = ("plugin", "agrapa", "grapa", "ons")

    def __init__(self, alpha, delta, strategy="plugin", eps=1e-9, ons_c=1.0):
        assert strategy in self.STRATEGIES
        self.alpha = alpha
        self.delta = delta
        self.strategy = strategy
        self.m = 1 - alpha
        self.lam_bound = 1.0 / (1 - alpha) - eps
        self.log_target = math.log(1.0 / delta)
        self._sorted_R = []
        self._weights = []
        self._C = 0.0
        self._Y_sum = 1.0    # Laplace smoothing, a=1
        self._Y_n = 2.0      # a+b=2
        self._q_prev = math.inf
        self.n_seen = 0
        # stato extra ONS
        self._lam_ons = 0.0
        self._A_ons = 1.0

    def warmup(self, scores):
        for r in scores:
            self._step(float(r))

    def update(self, r):
        return self._step(float(r))

    # ---- selezione di lambda_t (predicibile: usa solo lo stato PRIMA di Rt) ----
    def _pick_lambda(self):
        m = self.m
        if self.strategy == "ons":
            return max(0.0, min(self._lam_ons, self.lam_bound))

        m_hat = self._Y_sum / self._Y_n
        if self.strategy == "plugin":
            lam = (m_hat - m) / (self.alpha * (1 - self.alpha))
        elif self.strategy == "agrapa":
            sigma2 = m_hat * (1 - m_hat)
            lam = (m_hat - m) / (sigma2 + (m_hat - m) ** 2 + 1e-12)
        elif self.strategy == "grapa":
            n1, n0 = self._Y_sum, self._Y_n - self._Y_sum
            lam = self._grapa_root(n0, n1)
        return max(0.0, min(lam, self.lam_bound))

    def _grapa_root(self, n0, n1):
        # risolve g(lam) = n1*alpha/(1+lam*alpha) - n0*m/(1-lam*m) = 0
        # g e' monotona decrescente in lam su [0, lam_bound]
        m, alpha = self.m, self.alpha

        def g(lam):
            return n1 * alpha / (1 + lam * alpha) - n0 * m / (1 - lam * m)

        if g(0.0) <= 0.0:
            return 0.0
        lo, hi = 0.0, self.lam_bound
        if g(hi) >= 0.0:
            return hi
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if g(mid) > 0.0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def _step(self, Rt):
        alpha, m = self.alpha, self.m
        lam = self._pick_lambda()

        Yt = 1.0 if Rt <= self._q_prev else 0.0
        self._Y_sum += Yt
        self._Y_n += 1.0

        if self.strategy == "ons":
            y = Yt - m
            z = y / (1 - y * lam)
            self._A_ons += z * z
            step = (2.0 / (2.0 - math.log(3.0))) * z / self._A_ons
            self._lam_ons = max(0.0, min(lam - step, self.lam_bound))

        w = math.log(1 + lam * alpha) - math.log(1 - lam * (1 - alpha))
        self._C += math.log(1 - lam * (1 - alpha))
        idx = bisect.bisect_left(self._sorted_R, Rt)
        self._sorted_R.insert(idx, Rt)
        self._weights.insert(idx, w)

        thresh = self.log_target - self._C
        if not self._weights or thresh > sum(self._weights):
            q_t = math.inf
        else:
            cum = np.cumsum(self._weights)
            pos = int(np.searchsorted(cum, thresh, side="left"))
            q_t = self._sorted_R[pos] if pos < len(cum) else math.inf

        self._q_prev = q_t
        self.n_seen += 1
        return q_t

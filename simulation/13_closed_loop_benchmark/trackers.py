"""Calibratori per offset del benchmark closed-loop.

Interfaccia comune, per UN offset k:
    tr.q()                -> quantile da usare ORA (issue time t)
    tr.update(t_issue, scores)  -> batch di score maturati, emessi a t_issue

Metodi:
  none    q = 0: MPC senza CP (solo media predetta + margine L)
  static  split-conformal fisso su D_cal (Lindemann et al.)
  aci     adaptive conformal inference (Gibbs-Candes, come Dixit et al.)
  kl      KL-TUPAC, interlacciato per fase t mod k, un pedone a caso per
          batch (rev. 2026-11-03, Sez. IV-B/C del paper)
  bet     betting con media di batch su griglia, interlacciato per fase
  pid     conformal PID (Angelopoulos et al. 2023) senza scorecaster:
          quantile tracking + integratore saturato, come CoCoNav (rev. 2026-11-10)
"""
import bisect
import math
import numpy as np

from quantile_tupac import HFunction, quantile_from_sorted_pool, static_split_conformal_quantile


class Zero:
    def __init__(self, *a, **kw):
        pass

    def q(self):
        return 0.0

    def update(self, t_issue, scores):
        pass


class Static:
    def __init__(self, dcal, alpha, **kw):
        self._q = static_split_conformal_quantile(np.sort(dcal), alpha)

    def q(self):
        return self._q

    def update(self, t_issue, scores):
        pass


class ACI:
    """alpha_{t+1} = alpha_t + gamma (alpha - err_t), q = quantile empirico
    (1-alpha_t) di D_cal + score online (Gibbs & Candes 2021)."""

    def __init__(self, dcal, alpha, gamma=0.005, **kw):
        self.alpha, self.gamma = alpha, gamma
        self.a = alpha
        self.pool = sorted(map(float, dcal))
        self._q = self._quant()

    def _quant(self):
        if self.a <= 0:
            return self.pool[-1]
        if self.a >= 1:
            return 0.0
        i = min(len(self.pool) - 1, int(math.ceil((1 - self.a) * (len(self.pool) + 1))) - 1)
        return self.pool[max(i, 0)]

    def q(self):
        return self._q

    def update(self, t_issue, scores):
        for r in scores:
            err = 1.0 if r > self._q else 0.0
            self.a += self.gamma * (self.alpha - err)
            bisect.insort(self.pool, float(r))
        self._q = self._quant()


class PID:
    """Conformal PID control (Angelopoulos, Candes, Tibshirani 2023), senza
    scorecaster (termine D), aggiornato sugli score maturati come ACI:
        S_t = sum_i (err_i - alpha)
        q_t = q0 + lr * B * S_t + K_I * tan(S_t log(t+1) / ((t+1) C_sat))
    Il primo termine e' il quantile tracking (P), il secondo l'integratore
    saturato (I). q0 = quantile split-conformal di D_cal (stesso warm start
    degli altri metodi), B = quantile 0.99 di D_cal (scala degli score).
    Garanzia: solo coverage media di lungo periodo, come ACI."""

    def __init__(self, dcal, alpha, lr=0.01, k_i=0.1, c_sat=5.0, **kw):
        pool = np.sort(np.asarray(dcal, dtype=float))
        self.alpha = alpha
        self.q0 = static_split_conformal_quantile(pool, alpha)
        self.B = float(np.quantile(pool, 0.99))
        self.lr, self.k_i, self.c_sat = lr, k_i * self.B, c_sat
        self.S, self.t = 0.0, 0
        self._q = self.q0

    def q(self):
        return self._q

    def update(self, t_issue, scores):
        for r in scores:
            self.S += (1.0 if r > self._q else 0.0) - self.alpha
            self.t += 1
            arg = self.S * math.log(self.t + 1) / ((self.t + 1) * self.c_sat)
            arg = max(min(arg, math.pi / 2 - 1e-3), -(math.pi / 2 - 1e-3))
            self._q = max(0.0, self.q0 + self.lr * self.B * self.S + self.k_i * math.tan(arg))


class _KLPhase:
    def __init__(self, dcal, alpha, delta, h):
        self.pool = sorted(map(float, dcal))
        self.alpha, self.delta, self.h = alpha, delta, h
        self._q = self._recompute()

    def _recompute(self):
        return quantile_from_sorted_pool(np.asarray(self.pool), len(self.pool),
                                         self.alpha, self.delta, self.h, t0=0, bound="kl")

    def add(self, r):
        bisect.insort(self.pool, float(r))
        self._q = self._recompute()


class _BetPhase:
    """K_t(r) su griglia, fattore (1 + lambda (Xbar(r) - (1-alpha)))."""

    def __init__(self, dcal, alpha, delta, grid, eps=1e-3):
        self.alpha, self.grid = alpha, grid
        self.lam_bound = 1 / (1 - alpha) - eps
        self.log_target = math.log(1 / delta)
        self.logK = np.zeros(len(grid))
        self.y_sum, self.y_n = 1.0, 2.0
        self._q = math.inf
        # warm start: eventi a score singolo, in ordine CASUALE. Il pool D_cal
        # e' salvato ordinato, e un ordine monotono e' avversariale per il
        # betting (lambda si adatta alla sequenza): con score crescenti il
        # quantile collassa vicino a 0.
        for r in np.random.default_rng(12345).permutation(np.asarray(dcal, dtype=float)):
            self.add_batch(np.array([r]))

    def add_batch(self, rs):
        a = self.alpha
        lam = min(max((self.y_sum / self.y_n - (1 - a)) / (a * (1 - a)), 0.0), self.lam_bound)
        self.y_sum += float(np.mean(rs <= self._q))
        self.y_n += 1.0
        # Xbar(grid_i) = frazione del batch con R <= grid_i
        xbar = np.searchsorted(np.sort(rs), self.grid, side="right") / len(rs)
        self.logK += np.log1p(lam * (xbar - (1 - a)))
        ok = np.nonzero(self.logK >= self.log_target)[0]
        self._q = float(self.grid[ok[0]]) if len(ok) else math.inf


class Interleaved:
    """k tracker per fase phi = t_issue mod k, confidenza delta/(N_MPC k);
    quantile usato = minimo sulle fasi (Sez. IV-B)."""

    def __init__(self, kind, dcal, alpha, delta, k, n_offsets, rng, grid=None):
        self.k, self.kind, self.rng = k, kind, rng
        d = delta / (n_offsets * k)
        if kind == "kl":
            h = HFunction("heavy_tail")
            self.ph = [_KLPhase(dcal, alpha, d, h) for _ in range(k)]
        else:
            first = _BetPhase(dcal, alpha, d, grid)
            self.ph = [first] + [_clone_bet(first) for _ in range(k - 1)]

    def q(self):
        return min(p._q for p in self.ph)

    def update(self, t_issue, scores):
        if not len(scores):
            return
        p = self.ph[t_issue % self.k]
        if self.kind == "kl":
            p.add(scores[self.rng.integers(len(scores))])   # un pedone a caso
        else:
            p.add_batch(np.asarray(scores, dtype=float))


def _clone_bet(b):
    c = object.__new__(_BetPhase)
    c.__dict__ = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in b.__dict__.items()}
    return c


def make_tracker(method, dcal, k, n_offsets, alpha_k, delta, rng, grid=None):
    if method == "none":
        return Zero()
    if method == "static":
        return Static(dcal, alpha_k)
    if method == "aci":
        return ACI(dcal, alpha_k)
    if method == "pid":
        return PID(dcal, alpha_k)
    if method in ("kl", "bet"):
        return Interleaved(method, dcal, alpha_k, delta, k, n_offsets, rng, grid=grid)
    raise ValueError(method)

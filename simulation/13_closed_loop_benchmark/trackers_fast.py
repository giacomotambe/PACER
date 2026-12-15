"""BET con capitale limitato ("fbet"), rev. 2026-11-20, nota PACER §3s.

Problema: nel BET (_BetPhase) il capitale K_t(r) di ogni soglia r cresce senza limite durante il
warm start su D_cal e nei periodi tranquilli. Dopo un cambio di comportamento delle persone servono
moltissimi errori prima che K(r) alla vecchia soglia scenda sotto 1/delta: il quantile resta basso
(inerzia, run v37: miss a k=1 ~2.9% contro alpha ~1.7%).

Correzione: capitale limitato, K_{t+1}(r) = min(K_t(r) * (1 + lambda_t (Xbar_t(r) - (1-alpha))), C).
- Validita': con fattore f_t di media <= 1 sotto H0(r) e lambda_t prevedibile,
  E[min(K f, C) | F_t] <= min(K E[f|F_t], C) <= K: il processo limitato e' ancora una
  supermartingala non negativa, quindi vale Ville e la garanzia anytime-valid resta.
- Conseguenza: K(r) non supera mai C = exp(log(1/delta) + CAP), quindi bastano CAP/|log fattore|
  batch con errori per riportarlo sotto 1/delta e far salire il quantile. A parita' di traiettoria
  K_limitato <= K, quindi il quantile non e' mai piu' basso di quello del BET normale.
- lambda_t: media mobile esponenziale (EMA) della copertura recente invece della media su tutta la
  storia; resta prevedibile (dipende solo dal passato).
"""
import math

import numpy as np

from trackers import _BetPhase, Interleaved, make_tracker as _make_tracker_base

CAP = 1.0          # [nats] margine del capitale sopra log(1/delta) (prova offline 2026-11-20)
EMA = 0.98         # memoria della stima di copertura per lambda (solo se LAM = "ema")
LAM = 0.5          # puntata: frazione fissa di lam_bound (prevedibile, quindi valida), oppure "ema"
# Nota: con lambda dalla EMA, appena la copertura scende sotto 1-alpha lambda va a 0, il capitale si
# congela e il quantile non sale piu' (prova offline 2026-11-20). Una puntata fissa > 0 fa perdere
# capitale quando le persone escono dalla regione, ed e' questo che fa salire il quantile.


class _FastBetPhase(_BetPhase):
    def __init__(self, dcal, alpha, delta, grid, eps=1e-3, cap=CAP, ema=EMA, lam=LAM):
        self.cap, self.ema, self.lam_mode = cap, ema, lam
        self.log_cap = math.log(1 / delta) + cap
        self.y_ema = 1.0 - alpha                       # copertura stimata (EMA)
        super().__init__(dcal, alpha, delta, grid, eps)

    def add_batch(self, rs):
        a = self.alpha
        if self.lam_mode == "ema":
            lam = min(max((self.y_ema - (1 - a)) / (a * (1 - a)), 0.0), self.lam_bound)
        else:
            lam = float(self.lam_mode) * self.lam_bound
        cov = float(np.mean(rs <= self._q)) if math.isfinite(self._q) else 1.0
        self.y_ema = self.ema * self.y_ema + (1 - self.ema) * cov
        xbar = np.searchsorted(np.sort(rs), self.grid, side="right") / len(rs)
        self.logK = np.minimum(self.logK + np.log1p(lam * (xbar - (1 - a))), self.log_cap)
        ok = np.nonzero(self.logK >= self.log_target)[0]
        self._q = float(self.grid[ok[0]]) if len(ok) else math.inf


def _clone(b):
    c = object.__new__(type(b))
    c.__dict__ = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in b.__dict__.items()}
    return c


class FastInterleaved(Interleaved):
    def __init__(self, dcal, alpha, delta, k, n_offsets, rng, grid=None, cap=CAP, ema=EMA, lam=LAM):
        self.k, self.kind, self.rng = k, "bet", rng
        d = delta / (n_offsets * k)
        first = _FastBetPhase(dcal, alpha, d, grid, cap=cap, ema=ema, lam=lam)
        self.ph = [first] + [_clone(first) for _ in range(k - 1)]


class _MixBetPhase(_BetPhase):
    """BET a miscela di puntate con capitale limitato ("xbet", rev. 2026-11-23, nota PACER §3s).

    K(r) = media_j K_j(r), K_j(r) = min(K_j(r) (1 + lam_j (Xbar(r) - (1-alpha))), C), lam_j fissi in
    (0, 1/(1-alpha)). Ogni K_j e' una supermartingala non negativa sotto H0(r) (come fbet) e monotona in r
    (lam_j >= 0, Xbar crescente in r, il min con una costante conserva la monotonia); la media di
    supermartingale e' una supermartingala ed e' monotona. Quindi q = min{r: K(r) >= 1/delta} ha la stessa
    garanzia anytime di bet/fbet. Rispetto a fbet (lam fisso 0.5 lam_max) la miscela insegue la puntata
    migliore per ogni r, in particolare quelle piccole vicino al quantile (offline: area vicini k=1 -6/9%)."""

    LAMS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9)

    def __init__(self, dcal, alpha, delta, grid, eps=1e-3, cap=CAP):
        self.lams = (1 / (1 - alpha) - eps) * np.array(self.LAMS)
        self.log_cap = math.log(1 / delta) + cap + math.log(len(self.LAMS))   # cap per componente
        self.logKj = np.zeros((len(self.LAMS), len(grid)))
        super().__init__(dcal, alpha, delta, grid, eps)

    def add_batch(self, rs):
        a = self.alpha
        xbar = np.searchsorted(np.sort(rs), self.grid, side="right") / len(rs)
        self.logKj = np.minimum(self.logKj + np.log1p(self.lams[:, None] * (xbar - (1 - a))[None, :]),
                                self.log_cap)
        m = self.logKj.max(0)
        self.logK = m + np.log(np.mean(np.exp(self.logKj - m), 0))
        ok = np.nonzero(self.logK >= self.log_target)[0]
        self._q = float(self.grid[ok[0]]) if len(ok) else math.inf


class MixInterleaved(Interleaved):
    def __init__(self, dcal, alpha, delta, k, n_offsets, rng, grid=None, cap=CAP):
        self.k, self.kind, self.rng = k, "bet", rng
        d = delta / (n_offsets * k)
        first = _MixBetPhase(dcal, alpha, d, grid, cap=cap)
        self.ph = [first] + [_clone(first) for _ in range(k - 1)]


class RestartBet:
    """fbet con due e-detector sul miss (rev. 2026-11-20, nota PACER §3s): "rbet".

    - Ripartenza (verso il basso). Un e-detector accumula evidenza che il miss sia SOTTO alpha:
      D_dn = max(D_dn, 1) * (1 + lam_dn (alpha - m_t)), m_t = frazione del batch oltre q usato.
      Se D_dn >= A e q e' salito sopra il quantile di calibrazione, si riparte: un nuovo fbet
      caricato su D_cal (lo stesso stato iniziale del BET), con budget delta_j = delta 6/(pi^2 j^2).
      Ogni processo e' valido da solo e sum_j delta_j <= delta, quindi tutti i processi sono validi
      INSIEME con prob. >= 1 - delta e si puo' usare quello piu' recente (selezione qualsiasi).
    - Spinta (verso l'alto). Un secondo e-detector accumula evidenza che il miss sia SOPRA alpha:
      D_up = max(D_up, 1) * (1 + lam_up (m_t - alpha)); a ogni allarme q_boost = q_usato (1 + BOOST).
      q_usato = max(q_processo, q_boost) >= q_processo: alzare q non rompe mai la garanzia.
    Gli allarmi controllano solo QUANDO intervenire (tempo medio fra falsi allarmi >= A); la
    validita' viene dal processo BET, non dai detector.
    """

    def __init__(self, dcal, alpha, delta, k, n_offsets, rng, grid=None, cap=CAP, lam=LAM,
                 a_up=20.0, a_dn=20.0, lam_up=0.2, lam_dn=0.9, boost=0.10, elevated=1.05):   # lam_up 0.2: prova offline 2026-11-20
        self.args = (dcal, alpha, k, n_offsets, rng, grid, cap, lam)
        self.alpha, self.delta = alpha, delta
        self.a_up, self.a_dn, self.boost, self.elevated = a_up, a_dn, boost, elevated
        self.lam_up = lam_up / alpha                      # in [0, 1/alpha)
        self.lam_dn = lam_dn / (1 - alpha)                # in [0, 1/(1-alpha))
        self.j = 0
        self.n_restart, self.n_boost = 0, 0
        self._restart()
        self.q_cal = self.proc.q()                       # quantile dello stato di calibrazione
        self.q_boost = 0.0
        self.D_up = self.D_dn = 1.0

    def _restart(self):
        self.j += 1
        dcal, alpha, k, n_offsets, rng, grid, cap, lam = self.args
        d_j = self.delta * 6.0 / (math.pi ** 2 * self.j ** 2)
        self.proc = FastInterleaved(dcal, alpha, d_j, k, n_offsets, rng, grid=grid, cap=cap, lam=lam)

    def q(self):
        return max(self.proc.q(), self.q_boost)

    def update(self, t_issue, scores):
        if not len(scores):
            return
        rs = np.asarray(scores, dtype=float)
        q_used = self.q()
        m = float(np.mean(rs > q_used)) if math.isfinite(q_used) else 0.0
        self.proc.update(t_issue, rs)
        self.D_up = max(self.D_up, 1.0) * (1 + self.lam_up * (m - self.alpha))
        self.D_dn = max(self.D_dn, 1.0) * (1 + self.lam_dn * (self.alpha - m))
        if self.D_up >= self.a_up and math.isfinite(q_used):
            self.q_boost = q_used * (1 + self.boost)
            self.n_boost += 1
            self.D_up = 1.0
        if self.D_dn >= self.a_dn:
            self.D_dn = 1.0
            if self.q() > self.elevated * self.q_cal:
                self._restart()
                self.q_boost = 0.0
                self.D_up = 1.0
                self.n_restart += 1


def make_tracker(method, dcal, k, n_offsets, alpha_k, delta, rng, grid=None):
    if method == "fbet":
        return FastInterleaved(dcal, alpha_k, delta, k, n_offsets, rng, grid=grid)
    if method == "xbet":
        return MixInterleaved(dcal, alpha_k, delta, k, n_offsets, rng, grid=grid)
    if method == "rbet":
        return RestartBet(dcal, alpha_k, delta, k, n_offsets, rng, grid=grid)
    return _make_tracker_base(method, dcal, k, n_offsets, alpha_k, delta, rng, grid=grid)

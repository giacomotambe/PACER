"""
QUANTILE_TUPAC-BET — variante a scommessa predicibile (Teorema 2.3-B, §13
della nota "Dimostrazione TUPAC sotto dipendenza a martingala (CMD)").

Interfaccia volutamente parallela a quantile_tupac.py (00_common/calibration),
ma STATEFUL: a differenza di quantile_from_sorted_pool (funzione pura del
pool ordinato corrente, nessuna memoria oltre il pool), qui la scommessa
lambda_t dipende dalla storia del feedback di copertura Y_s, quindi serve un
oggetto persistente che accumula stato passo-passo lungo lo stream.

Non richiede alcuna assunzione sulla scala/distribuzione del punteggio R
(funziona identico su [0,1] sintetico o sul punteggio di Mahalanobis reale
in [0, infinito) usato da SFM/ATC): l'unico oggetto rilevante e' l'indicatore
X_s(r) = 1{R_s <= r}, insensibile alla scala di R.

ATTENZIONE (bug evitato, vedi nota di integrazione): il warm-start con un
pool di calibrazione D_cal deve avvenire in un ORDINE CASUALE (o comunque
non correlato al valore dei punteggi) — alimentare il tracker con D_cal
ORDINATO violerebbe (CMD) durante il warm-up (un ordine crescente non e'
affatto "condizionatamente distribuito come la marginale", e' l'opposto).
compute_cal_pools() del progetto restituisce liste GIA' ORDINATE: va
mescolata con un seed fisso PRIMA di passarla a warmup() — la funzione
integrate_betting_run() qui sotto lo fa automaticamente.
"""
import math
import bisect
import numpy as np


class BettingQuantileTracker:
    """Tracker online per un singolo offset/orizzonte k. Uso:
        tr = BettingQuantileTracker(alpha, delta)
        tr.warmup(cal_scores_in_random_order)     # opzionale, D_cal
        for r in stream_scores:
            q_hat = tr.update(r)                   # predicibile: usa solo il passato
    """

    def __init__(self, alpha, delta, eps=1e-9):
        assert 0 < alpha < 1 and 0 < delta < 1
        self.alpha = alpha
        self.delta = delta
        self.lam_bound = 1.0 / (1 - alpha) - eps
        self.log_target = math.log(1.0 / delta)
        self._sorted_R = []
        self._weights = []
        self._C = 0.0
        self._Y_sum = 1.0   # Laplace smoothing: a=1
        self._Y_n = 2.0     # a+b=2
        self._q_prev = math.inf
        self.n_seen = 0     # numero di aggiornamenti (warmup incluso)

    def warmup(self, scores):
        """Alimenta il tracker con punteggi di D_cal (o qualunque priming),
        aggiornando lo stato SENZA restituire q_hat per quei punti — analogo
        al warm-start del pool in quantile_from_sorted_pool (s parte da n0
        invece che da 0). Vedi avviso sull'ordine casuale in cima al file."""
        for r in scores:
            self._step(float(r))

    def update(self, r):
        """Alimenta un nuovo punteggio REALMENTE osservato nello stream e
        ritorna q_hat_t (puo' essere +inf se l'evidenza non basta ancora)."""
        return self._step(float(r))

    def _step(self, Rt):
        alpha = self.alpha
        m_hat = self._Y_sum / self._Y_n
        lam = (m_hat - (1 - alpha)) / (alpha * (1 - alpha))
        if lam < 0.0:
            lam = 0.0
        elif lam > self.lam_bound:
            lam = self.lam_bound

        # Y_t usa q_prev = q_hat_{t-1} (gia' noto), quindi e' F_{t-1}-misurabile
        # una volta osservato Rt; lambda sopra e' invece calcolato PRIMA di
        # osservare Rt, usando solo Y_1..Y_{t-1} -> predicibile.
        Yt = 1.0 if Rt <= self._q_prev else 0.0
        self._Y_sum += Yt
        self._Y_n += 1.0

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

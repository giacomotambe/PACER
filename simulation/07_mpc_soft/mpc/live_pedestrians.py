"""Popolazione SFM "open_field" a numero fisso di pedoni, avanzabile passo per
passo dall'esterno (a cadenza dt_out) invece che in un unico ciclo chiuso come
`sfm.model.simulate_open_field_continuous` — necessario per interlacciare
l'avanzamento fisico dei pedoni con il ciclo di ripianificazione MPC del
robot (§4 spec_mpc_unicycle.md). Stessa fisica (forza motrice + repulsione +
muri), stessa logica di rigenerazione dell'obiettivo alla cattura (popolazione
sempre densa n_peds costante). Nessuna forza dal/verso il robot (§5 spec,
limite dichiarato: pedoni "ciechi" al robot, caso peggiore per la sicurezza)."""
import os
import sys
from collections import deque
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
import percorsi  # noqa: E402  (librerie condivise, configurazione, modelli)
from model import _driving_force, _pairwise_repulsion, _box_wall_repulsion   # noqa: E402


class LiveOpenField:
    def __init__(self, n_peds, cfg, seed, obs_len=8):
        self.cfg = cfg
        self.n = n_peds
        self.obs_len = obs_len
        self.rng = np.random.default_rng(seed)
        S = cfg["field_size"]
        self.S = S
        radius = cfg["radius"]
        self.pos = np.zeros((n_peds, 2))
        self.goal = np.zeros((n_peds, 2))
        for i in range(n_peds):
            self._spawn(i)
        self.v0 = np.clip(self.rng.normal(cfg["v0_mean"], cfg["v0_std"], n_peds), 0.5, 2.2)
        self.tau = np.full(n_peds, cfg["tau"])
        self.rad = np.full(n_peds, radius)
        diff = self.goal - self.pos
        self.vel = (diff / (np.linalg.norm(diff, axis=1, keepdims=True) + 1e-9)) * self.v0[:, None] * 0.5

        self.virtual_id = np.arange(n_peds)
        self._next_id = n_peds
        self.hist = {i: deque(maxlen=obs_len) for i in range(n_peds)}
        for i in range(n_peds):
            self.hist[i].append(tuple(self.pos[i]))

    def _spawn(self, i):
        radius = self.cfg["radius"]
        S = self.S
        self.pos[i] = self.rng.uniform(radius * 1.5, S - radius * 1.5, size=2)
        while True:
            g = self.rng.uniform(radius * 1.5, S - radius * 1.5, size=2)
            if np.linalg.norm(g - self.pos[i]) >= S * 0.5:
                self.goal[i] = g
                return

    def step(self):
        """Avanza esattamente dt_out (sotto-passi dt_sim), rigenera gli
        obiettivi raggiunti con nuovo virtual_id, registra la nuova posizione
        nello storico. Nessun input dal robot."""
        cfg = self.cfg
        dt_sim, dt_out = cfg["dt_sim"], cfg["dt_out"]
        n_sub = max(1, int(round(dt_out / dt_sim)))
        A, B = cfg["A"], cfg["B"]
        for _ in range(n_sub):
            diff = self.goal - self.pos
            e_goal = diff / (np.linalg.norm(diff, axis=1, keepdims=True) + 1e-9)
            f0 = _driving_force(self.vel, e_goal, self.v0, self.tau)
            frep = _pairwise_repulsion(self.pos, self.rad, A, B)
            fwall = _box_wall_repulsion(self.pos, self.rad, 0.0, self.S, 0.0, self.S,
                                         cfg["A_wall"], cfg["B_wall"])
            acc = f0 + frep + fwall
            self.vel = self.vel + acc * dt_sim
            speed = np.linalg.norm(self.vel, axis=1)
            too_fast = speed > 2.5
            if too_fast.any():
                self.vel[too_fast] *= (2.5 / speed[too_fast])[:, None]
            self.pos = self.pos + self.vel * dt_sim

        reached = np.linalg.norm(self.pos - self.goal, axis=1) <= 0.4
        for i in np.where(reached)[0]:
            old_vid = self.virtual_id[i]
            self.hist.pop(old_vid, None)
            new_vid = self._next_id
            self._next_id += 1
            self.virtual_id[i] = new_vid
            self.hist[new_vid] = deque(maxlen=self.obs_len)
            self._spawn(i)
            self.vel[i] = (self.goal[i] - self.pos[i])
            self.vel[i] = self.vel[i] / (np.linalg.norm(self.vel[i]) + 1e-9) * self.v0[i] * 0.5

        for i in range(self.n):
            self.hist[self.virtual_id[i]].append(tuple(self.pos[i]))

    def predictable_indices(self):
        """Indici (0..n-1) dei pedoni con storico pieno (obs_len campioni sotto
        lo stesso virtual_id, nessun respawn nel mezzo)."""
        return [i for i in range(self.n) if len(self.hist[self.virtual_id[i]]) == self.obs_len]

    def build_window(self, primary_i, max_neighbors=12):
        """Costruisce un window dict compatibile con
        calibration/online_loop.py::predict_window per il pedone (indice
        locale) primary_i, usando come vicini gli altri pedoni predicibili
        piu' vicini (stessa politica di sfm/generate_dataset.py)."""
        idxs = self.predictable_indices()
        if primary_i not in idxs:
            return None
        px, py = self.pos[primary_i]
        others = [i for i in idxs if i != primary_i]
        others.sort(key=lambda i: (self.pos[i, 0] - px) ** 2 + (self.pos[i, 1] - py) ** 2)
        chosen = [primary_i] + others[:max_neighbors]
        N = len(chosen)
        obs_abs = np.zeros((self.obs_len, N, 2))
        for ni, i in enumerate(chosen):
            seq = list(self.hist[self.virtual_id[i]])
            for ti in range(self.obs_len):
                obs_abs[ti, ni] = seq[ti]
        return {"obs_abs": obs_abs, "primary_idx": 0}

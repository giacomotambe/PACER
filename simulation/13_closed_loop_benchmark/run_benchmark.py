"""Benchmark closed-loop multi-episodio (rev. 2026-11-03, problema #10 della
revisione): missione A->B nell'open field SFM, 5 metodi di calibrazione x
densita' di pedoni, episodi ACCOPPIATI (stesso seed della scena per tutti i
metodi). Ogni episodio parte dallo stesso warm start D_cal.

Uso:
    python run_benchmark.py --episodes 40 --densities 5 10 20 --workers 10
Output: results/episodes.jsonl (una riga per episodio, scritta appena pronta).
"""
import argparse
import copy
import json
import math
import os
import time
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import common as C

METHODS = ["none", "static", "aci", "pid", "kl", "bet", "mstatic", "mbet", "fbet", "mfbet", "rbet", "mrbet", "xbet", "mxbet"]
MONDRIAN = {"mstatic": "static", "mbet": "bet", "mfbet": "fbet", "mrbet": "rbet", "mxbet": "xbet"}   # Mondrian per densita' locale (rev. 2026-11-12, nota §3j)
# score normalizzato per persona (rev. 2026-11-20, nota §3s): r' = r / s_i, s_i dagli ultimi score k=1
# della stessa persona (C.norm_scale), regione q' s_i. Serve un D_cal con la feature (h1..hN).
NORM = {"nstatic": "static", "nbet": "bet", "nfbet": "fbet", "nmstatic": "mstatic", "nmbet": "mbet",
        "nmfbet": "mfbet", "nmrbet": "mrbet"}
METHODS = METHODS + list(NORM)
SEED0 = 1_000_000
PERR_BIN, PERR_NB = 0.05, 121   # istogramma dell'errore del predittore: 0.05 m, ultimo bin = oltre 6 m
_G = {}


def _init_worker(only=None):
    import torch
    import yaml
    torch.set_num_threads(1)
    from social_stgcnn import SocialSTGCNN
    from generate_dataset import OBS_LEN, PRED_LEN
    from trackers_fast import make_tracker   # include "fbet" (BET a capitale limitato, rev. 2026-11-20)

    cfg = yaml.safe_load(open(C.CONFIG))
    sfm_cfg = dict(cfg["sfm"])
    sfm_cfg.update(cfg["scenarios"]["open_field"])
    model = SocialSTGCNN(obs_len=OBS_LEN, pred_len=PRED_LEN, hidden_dim=cfg["predictor"]["hidden_dim"])
    model.load_state_dict(torch.load(C.PREDICTOR))
    model.eval()
    d = np.load(C.DCAL)
    dg = np.load(C.DCAL_GROUPS)
    # gruppo per finestra (D_cal SFM: n_vicini) o per score e offset (D_cal robot: g1..gN)
    g_cal = (None if "g1" in dg.files else np.array([C.group_of(int(v)) for v in dg["n_near"]]))
    alpha_k = C.ALPHA_TOT / C.N_MPC
    templates = {}
    rng = np.random.default_rng(0)
    for m in METHODS:
        if only and m not in only:     # rev. 2026-11-23: solo i metodi richiesti (avvio piu' rapido)
            continue
        norm = m in NORM
        if norm and "h1" not in dg.files:
            continue                      # D_cal senza feature: metodi normalizzati non disponibili
        templates[m] = {}
        mb = NORM.get(m, m)
        for k in range(1, C.N_MPC + 1):
            sc = C.norm_scale(np.asarray(dg[f"h{k}"])) if norm else 1.0
            pool = np.sort(np.asarray(dg[f"k{k}"]) / sc) if norm else d[f"k{k}"]
            grid = np.linspace(0.0, 2.0 * float(np.quantile(pool, 0.999)), 800)
            a_k, d_k = alpha_k, C.DELTA
            if C.SPLIT == "front":
                # Teorema 3 usa solo l'offset 1: alpha_1 invariato, piu' rischio sugli offset k>=2;
                # delta pieno per ogni offset (Interleaved divide per n_offsets*k, quindi moltiplico)
                a_k = alpha_k if k == 1 else C.ALPHA_LONG
                d_k = C.DELTA * C.N_MPC
            if mb in MONDRIAN:
                # un tracker per (gruppo, offset), D_cal del solo gruppo, delta/G per la
                # validita' simultanea sui G sotto-flussi
                for g in range(C.N_GROUPS):
                    if C.GROUP_FEAT == "dist":
                        gk = (np.asarray(dg[f"d{k}"]) < C.D_NEAR).astype(int)
                    else:
                        gk = np.asarray(dg[f"g{k}"]) if g_cal is None else g_cal
                    pg = (np.asarray(dg[f"k{k}"]) / sc)[gk == g]
                    gg = np.linspace(0.0, 2.0 * float(np.quantile(pg, 0.999)), 800)
                    a_g = C.ALPHA_FAR if (k == 1 and g == 0 and C.ALPHA_FAR is not None) else a_k   # g=0: lontani (§3s, A)
                    m_k = C.LONG_CAL if (k >= 2 and C.LONG_CAL) else MONDRIAN[mb]   # v48 (§3s)
                    # NEAR_FULL_DELTA (rev. 2026-11-23): il Teorema 3 usa solo i vicini (g=1): delta intero a loro
                    d_g = d_k if (C.NEAR_FULL_DELTA and g == 1) else d_k / C.N_GROUPS
                    templates[m][(g, k)] = make_tracker(m_k, pg, k, C.N_MPC, a_g, d_g,
                                                        rng, grid=gg)
            else:
                templates[m][k] = make_tracker(C.LONG_CAL if (k >= 2 and C.LONG_CAL) else mb, pool, k, C.N_MPC,
                                               a_k, d_k, rng, grid=grid)
    _G.update(model=model, sfm_cfg=sfm_cfg, templates=templates, obs_len=OBS_LEN)


def run_episode(method, n_peds, seed, evasive=False, reactive=False):
    import unicycle_nmpc as nmpc
    import unicycle_nmpc_v2 as nmpc2
    from live_pedestrians import LiveOpenField
    from online_loop import predict_window
    from nonconformity import mahalanobis_score, ellipse_area

    model, sfm_cfg, obs_len = _G["model"], _G["sfm_cfg"], _G["obs_len"]
    nmpc.set_dt(sfm_cfg["dt_out"])
    if nmpc2.DT != sfm_cfg["dt_out"]:
        nmpc2.set_dt(sfm_cfg["dt_out"])
    trackers = {key: copy.deepcopy(tr) for key, tr in _G["templates"][method].items()}
    norm = method in NORM
    mondrian = NORM.get(method, method) in MONDRIAN
    n_near_window = C.n_near_window
    for tr in trackers.values():
        if hasattr(tr, "rng"):
            tr.rng = np.random.default_rng(seed + 7)

    A, B = np.array(C.A_POINT), np.array(C.B_POINT)
    robot_ref = {"xy": A.copy()}

    class SafeSpawnLive(LiveOpenField):
        """Rigenerazione dei pedoni ad almeno SPAWN_CLEAR dal robot: nel
        simulatore originale un pedone che raggiunge l'obiettivo ricompare in
        un punto casuale, anche addosso al robot (teletrasporto non fisico)."""
        def _spawn(self, i):
            for _ in range(200):
                if C.SCENE == "open":
                    super()._spawn(i)
                else:
                    self._spawn_scene(i)
                if np.linalg.norm(self.pos[i] - robot_ref["xy"]) >= C.SPAWN_CLEAR:
                    return

        def _spawn_scene(self, i):
            """Flussi strutturati (rev. 2026-11-13). Al primo popolamento la persona
            nasce lungo tutto il percorso, poi sempre all'ingresso del flusso."""
            S, rng = self.S, self.rng
            first = not getattr(self, "_populated", False)
            d = rng.choice([-1.0, 1.0])
            lo, hi = -C.FLOW_EXT, S + C.FLOW_EXT
            if C.SCENE == "sidewalk":
                y0, y1 = C.SIDEWALK_Y
                y = rng.uniform(y0 + 0.5, y1 - 0.5)
                x = rng.uniform(lo, hi) if first else (lo if d > 0 else hi)
                self.pos[i] = (x, y)
                self.goal[i] = (hi if d > 0 else lo, np.clip(y + rng.normal(0, 0.5), y0 + 0.5, y1 - 0.5))
            else:
                x = rng.uniform(*C.CROSS_X)
                y = rng.uniform(lo, hi) if first else (lo if d > 0 else hi)
                self.pos[i] = (x, y)
                self.goal[i] = (np.clip(x + rng.normal(0, 0.5), *C.CROSS_X), hi if d > 0 else lo)
            if abs(self.goal[i][0] - self.pos[i][0]) + abs(self.goal[i][1] - self.pos[i][1]) < 4.0:
                self.goal[i] = (S - self.pos[i][0], self.goal[i][1]) if C.SCENE == "sidewalk" else \
                    (self.goal[i][0], S - self.pos[i][1])

        def step(self):
            """Come LiveOpenField.step; con reactive=True il robot e' un agente
            SFM in piu' (fermo durante i sotto-passi): i pedoni ne ricevono la
            stessa repulsione esponenziale che ricevono tra loro."""
            if C.ERRATIC > 0:
                # stress (rev. 2026-11-20, nota §3s): con probabilita' ERRATIC per ciclo una persona
                # cambia obiettivo all'improvviso (punto a caso nella scena): svolte e inversioni
                # che il modello a velocita' costante del filtro e il predittore non anticipano
                if not hasattr(self, "_rng_err"):
                    self._rng_err = np.random.default_rng(10_000 + seed)
                xmin, xmax, ymin, ymax = C.scene_box(self.S)
                if not hasattr(self, "_last_switch"):
                    self._last_switch, self._tclock = {}, 0
                self._tclock += 1
                for i in np.where(self._rng_err.random(self.n) < C.ERRATIC)[0]:
                    self._last_switch[self.virtual_id[i]] = self._tclock
                    self.goal[i] = (self._rng_err.uniform(xmin + 0.5, xmax - 0.5),
                                    self._rng_err.uniform(ymin + 0.5, ymax - 0.5))
            # rev. 2026-11-25 (v52, nota §3s): con persone non reattive LiveOpenField.step usava i muri del
            # campo aperto (quadrato 0..S) anche in sidewalk/crossing, dove i flussi entrano ed escono 6 m
            # oltre: le persone si ammassavano contro i muri x=0/x=S (o y=0/y=S), proprio su A e B.
            # Ora stessa dinamica del ramo reattivo (muri della scena), senza la repulsione del robot.
            # PACER_WALLFIX=0 riproduce le run precedenti (stress v41-v51, v52 prima della correzione).
            if not reactive and (C.SCENE == "open" or os.environ.get("PACER_WALLFIX", "1") == "0"):
                return super().step()
            from model import _driving_force, _pairwise_repulsion, _box_wall_repulsion
            cfg = self.cfg
            n_sub = max(1, int(round(cfg["dt_out"] / cfg["dt_sim"])))
            A_, B_ = cfg["A"], cfg["B"]
            rxy = robot_ref["xy"]
            for _ in range(n_sub):
                diff = self.goal - self.pos
                e_goal = diff / (np.linalg.norm(diff, axis=1, keepdims=True) + 1e-9)
                acc = (_driving_force(self.vel, e_goal, self.v0, self.tau)
                       + _pairwise_repulsion(self.pos, self.rad, A_, B_)
                       + _box_wall_repulsion(self.pos, self.rad, *C.scene_box(self.S),
                                             cfg["A_wall"], cfg["B_wall"]))
                dr = self.pos - rxy[None, :]
                dist = np.linalg.norm(dr, axis=1) + 1e-9
                acc += float(reactive) * (A_ * C.ROBOT_A_MULT * np.exp((self.rad + C.ROBOT_BODY_R - dist) / (B_ * C.ROBOT_B_MULT))
                        / dist)[:, None] * dr
                self.vel = self.vel + acc * cfg["dt_sim"]
                speed = np.linalg.norm(self.vel, axis=1)
                fast = speed > 2.5
                if fast.any():
                    self.vel[fast] *= (2.5 / speed[fast])[:, None]
                self.pos = self.pos + self.vel * cfg["dt_sim"]
            # rigenerazione e storico: stessa logica di LiveOpenField.step
            reached = np.linalg.norm(self.pos - self.goal, axis=1) <= 0.4
            for i in np.where(reached)[0]:
                self.hist.pop(self.virtual_id[i], None)
                self.virtual_id[i] = self._next_id
                self._next_id += 1
                self.hist[self.virtual_id[i]] = deque(maxlen=self.obs_len)
                self._spawn(i)
                v = self.goal[i] - self.pos[i]
                self.vel[i] = v / (np.linalg.norm(v) + 1e-9) * self.v0[i] * 0.5
            for i in range(self.n):
                self.hist[self.virtual_id[i]].append(tuple(self.pos[i]))

    live = SafeSpawnLive(n_peds, sfm_cfg, seed=seed, obs_len=obs_len)
    live._populated = True
    x = np.array([A[0], A[1], math.atan2(B[1] - A[1], B[0] - A[0])])
    u_warm = None
    mature_at = defaultdict(list)
    # scadenza simulata (rev. 2026-11-19, nota §3s): PACER_DEADLINE [s], 0 = nessuna
    _dl = float(os.environ.get("PACER_DEADLINE", "0"))
    if _dl <= 0 and nmpc2.PREV_FALLBACK:
        _dl = 1e9                    # piano precedente come ripiego anche senza scadenza
    dsolver = nmpc2.DeadlineSolver(_dl, simulate=True) if (_dl > 0 and C.MPC_VER == "v2") else None

    st = dict(method=method, n_peds=n_peds, seed=seed, reached=False, t_goal=None,
              coll_steps=0, coll_steps_after_verified=0, min_dist=math.inf, path_len=0.0,
              evasive=evasive, reactive=reactive, n_optimal=0, n_fallback=0, n_evasive=0, n_infeasible=0, n_stopped=0, n_cycles=0,
              k1_active_n=0, k1_active_miss=0, k1_all_n=0, k1_all_miss=0, n_censored=0,
              coll_unpredicted=0, coll_inactive=0, coll_covered=0, coll_covered_verified=0, coll_miss=0, n_unpred_constraints=0,
              q_sum=[0.0] * C.N_MPC, q_n=0, area_k1_sum=0.0, area_k1_n=0, solve_s=0.0)
    last_verified = True
    last_u, last_status, n_infeas_run = (0.0, 0.0), "none", 0
    coll_events = []      # dettaglio per contatto (rev. 2026-11-11), salvato se PACER_COLL_LOG=1
    last_k1 = {}          # vid -> (mu_1, Sigma_1, q_1 usato, attivo) emessi al ciclo precedente
    score_log = [] if os.environ.get("PACER_SCORE_LOG") == "1" else None
    last_estop, last_k1_prev = False, {}
    estop_run = 0          # cicli consecutivi di stop (ESTOP_AWAY, rev. 2026-11-22)
    k1_hist = defaultdict(list)   # vid -> score k=1 maturati (rev. 2026-11-20, score normalizzato §3s)
    perr = {tag: dict(n=[0] * C.N_MPC, sum=[0.0] * C.N_MPC, sq=[0.0] * C.N_MPC,
                      hist=[[0] * PERR_NB for _ in range(C.N_MPC)]) for tag in ("all", "act")}

    for t in range(-obs_len, C.MAX_STEPS * C.LAPS + 1):
        # 1) maturazione: score dei pedoni previsti k passi fa, raggruppati per issue time
        batches = defaultdict(list)
        vid_to_idx = {live.virtual_id[j]: j for j in range(live.n)}
        for (k, vid, mu, S, t_iss, active, q_used, feat, g, s_i) in mature_at.pop(t, []):
            j = vid_to_idx.get(vid)
            if j is None:
                st["n_censored"] += 1
                continue
            r = mahalanobis_score(live.pos[j], mu, S)
            batches[(k, t_iss, g)].append(r / s_i)
            # errore euclideo del predittore (rev. 2026-12-22): per passo k, tutti i pedoni previsti e solo
            # gli attivi; somma, somma dei quadrati e istogramma a passi di PERR_BIN m (ultimo bin = oltre)
            e_k = float(np.linalg.norm(live.pos[j] - mu))
            b_k = min(int(e_k / PERR_BIN), PERR_NB - 1)
            for tag in (("all", "act") if active else ("all",)):
                pe = perr[tag]
                pe["n"][k - 1] += 1; pe["sum"][k - 1] += e_k; pe["sq"][k - 1] += e_k * e_k
                pe["hist"][k - 1][b_k] += 1
            if score_log is not None:
                # [k, t_iss, score, q usato, attivo, feature al tempo di emissione]
                score_log.append([k, t_iss, round(float(r), 4), round(float(q_used), 4) if math.isfinite(q_used) else -1.0,
                                  int(active)] + feat
                                 # rev. 2026-11-20 (forma dell'ellisse, §3s): residuo y - mu e Sigma (mondo)
                                 + [round(float(v), 5) for v in (live.pos[j] - mu)]
                                 + [round(float(S[0, 0]), 6), round(float(S[0, 1]), 6), round(float(S[1, 1]), 6)]
                                 + [g])
            if k == 1:
                k1_hist[vid].append(float(r))
                miss = int(r > q_used)
                st["k1_all_n"] += 1
                st["k1_all_miss"] += miss
                if active:
                    st["k1_active_n"] += 1
                    st["k1_active_miss"] += miss
        _tc = time.perf_counter()      # tempo online della calibrazione (rev. 2026-11-24, resoconto)
        if mondrian:
            for (k, t_iss, g), rs in sorted(batches.items(), key=lambda kv: kv[0][1]):
                trackers[(g, k)].update(t_iss, rs)
        else:
            merged = defaultdict(list)
            for (k, t_iss, g), rs in batches.items():
                merged[(k, t_iss)].extend(rs)
            for (k, t_iss), rs in sorted(merged.items(), key=lambda kv: kv[0][1]):
                trackers[k].update(t_iss, rs)
        _dc = time.perf_counter() - _tc
        st["cal_s"] = st.get("cal_s", 0.0) + _dc
        st["cal_max_s"] = max(st.get("cal_max_s", 0.0), _dc)

        # 2) sicurezza reale al tempo t (robot gia' mosso al passo precedente)
        if t >= 1:
            d = float(np.min(np.linalg.norm(live.pos - x[None, :2], axis=1)))
            st["min_dist"] = min(st["min_dist"], d)
            if d < C.CLEARANCE_L:
                st["coll_steps"] += 1
                # passive safety: contatto con robot in movimento (velocita' applicata nell'ultimo ciclo)
                st["coll_moving"] = st.get("coll_moving", 0) + int(last_u[0] > 0.05)
                st["coll_steps_after_verified"] += int(last_verified)
                for j in np.nonzero(np.linalg.norm(live.pos - x[None, :2], axis=1) < C.CLEARANCE_L)[0]:
                    e = last_k1.get(live.virtual_id[j])
                    if e is None:
                        st["coll_unpredicted"] += 1
                    elif not e[3]:
                        st["coll_inactive"] += 1
                    elif mahalanobis_score(live.pos[j], e[0], e[1]) <= e[2]:
                        st["coll_covered"] += 1
                        st["coll_covered_verified"] += int(last_verified)
                    else:
                        st["coll_miss"] += 1
                    cat = ("unpred" if e is None else "inactive" if not e[3] else
                           "covered" if mahalanobis_score(live.pos[j], e[0], e[1]) <= e[2] else "miss")
                    dr = live.pos[j] - x[:2]
                    nd = dr / (np.linalg.norm(dr) + 1e-9)
                    vr = np.array([last_u[0] * math.cos(x[2]), last_u[0] * math.sin(x[2])])
                    coll_events.append(dict(
                        t=t, d=float(np.linalg.norm(dr)), cat=cat, status=last_status,
                        n_infeas_run=n_infeas_run, v_robot=float(last_u[0]),
                        v_ped=float(np.linalg.norm(live.vel[j])),
                        close_robot=float(vr @ nd), close_ped=float(-live.vel[j] @ nd),
                        ped_age=len(live.hist[live.virtual_id[j]]),
                        sq=(float(mahalanobis_score(live.pos[j], e[0], e[1]) / e[2]) if e is not None and e[2] > 0 else -1.0),
                        switch_ago=int(getattr(live, "_tclock", 0) - getattr(live, "_last_switch", {}).get(live.virtual_id[j], -10**6)),
                        k1_prev=[round(v, 3) for v in k1_hist.get(live.virtual_id[j], [])[-4:]],
                        n_near=int(np.sum(np.linalg.norm(live.pos - x[None, :2], axis=1) < 2.0))))
        if t >= 1:
            # metriche sociali (Francis et al. 2023): spazio personale, rallentamento indotto,
            # taglio davanti, lato di passaggio (circolazione a destra: robot alla sinistra della
            # persona rispetto alla direzione di lei)
            dr_all = x[None, :2] - live.pos                     # persona -> robot
            dd = np.linalg.norm(dr_all, axis=1)
            spd = np.linalg.norm(live.vel, axis=1)
            moving_r = last_u[0] > 0.05
            st["soc_intrusion_cyc"] = st.get("soc_intrusion_cyc", 0) + int(moving_r and (dd < 1.2).any())
            st["soc_intrusion_pairs"] = st.get("soc_intrusion_pairs", 0) + int(np.sum(dd < 1.2))
            near = dd < 2.5
            if near.any():
                slow = np.maximum(0.0, live.v0[near] - spd[near]) / np.maximum(live.v0[near], 1e-6)
                st["soc_slow_sum"] = st.get("soc_slow_sum", 0.0) + float(slow.sum())
                st["soc_slow_n"] = st.get("soc_slow_n", 0) + int(near.sum())
            hd = live.vel / np.maximum(spd[:, None], 1e-6)
            along = np.sum(hd * dr_all, axis=1)
            cosang = along / np.maximum(dd, 1e-6)
            st["soc_front_cyc"] = st.get("soc_front_cyc", 0) + int(
                moving_r and np.any((dd < 2.0) & (spd > 0.3) & (cosang > math.cos(math.radians(30)))))
            cross = hd[:, 0] * dr_all[:, 1] - hd[:, 1] * dr_all[:, 0]   # > 0: robot a sinistra
            enc = st.setdefault("_enc", {})
            for j in np.nonzero((dd < 2.5) & (spd > 0.3))[0]:
                vid = int(live.virtual_id[j])
                if vid not in enc or dd[j] < enc[vid][0]:
                    enc[vid] = (float(dd[j]), float(cross[j]))
        if t >= 0 and np.linalg.norm(x[:2] - B) <= C.GOAL_TOL:
            st["laps_done"] = st.get("laps_done", 0) + 1
            if st["laps_done"] < C.LAPS:        # missione lunga (demo Mondrian): si torna indietro
                A, B = B, A
                u_warm = None
            else:
                st["reached"], st["t_goal"] = True, t * sfm_cfg["dt_out"]
                break
        if t == C.MAX_STEPS * C.LAPS:
            break

        # 3) predizioni (issue time t) e schedulazione delle maturazioni
        preds, grp = {}, {}
        _tp = time.perf_counter()      # tempo online del predittore (rev. 2026-11-24): una rete per persona
        for i in live.predictable_indices():
            w = live.build_window(i)
            preds[i] = predict_window(model, w)
            if C.SIGMA_POW_ON:          # forma dell'ellisse (§3s, prova B)
                preds[i] = (preds[i][0], C.sigma_pow(np.asarray(preds[i][1])))
            if C.GROUP_FEAT == "dist":
                grp[i] = int(np.linalg.norm(live.pos[i] - x[:2]) < C.D_NEAR)
            else:
                grp[i] = C.group_of(n_near_window(w["obs_abs"], 0))
        _dp = time.perf_counter() - _tp
        st["pred_s"] = st.get("pred_s", 0.0) + _dp
        st["pred_max_s"] = max(st.get("pred_max_s", 0.0), _dp)
        st["pred_calls"] = st.get("pred_calls", 0) + len(preds)
        if mondrian:
            q_grp = [[trackers[(g, k)].q() for k in range(1, C.N_MPC + 1)] for g in range(C.N_GROUPS)]
            q_now = [max(a) for a in zip(*q_grp)]          # solo per log/traccia
        else:
            q_now = [trackers[k].q() for k in range(1, C.N_MPC + 1)]
            q_grp = [q_now] * C.N_GROUPS
        if norm:   # scala per persona dagli ultimi 3 score k=1 (solo passato: prevedibile)
            s_of = {}
            for i in preds:
                h = k1_hist.get(live.virtual_id[i], [])[-3:]
                s_of[i] = float(C.norm_scale(np.array([np.mean(h) if h else -1.0]))[0])
        else:
            s_of = {i: 1.0 for i in preds}
        qp = {i: [q * s_of[i] for q in q_grp[grp[i]]] for i in preds}   # quantili del gruppo (x scala)
        dist = {i: float(np.linalg.norm(live.pos[i] - x[:2])) for i in preds}
        # insieme della garanzia: chi puo' toccare il robot al passo successivo (rev. 2026-12-21)
        dt_o = sfm_cfg["dt_out"]
        rho1 = C.CLEARANCE_L + min(C.V_MAX, max(last_u[0], 0.0) + C.A_ACC * dt_o) * dt_o + C.V_PED_CAP * dt_o
        safe = {i for i in preds if dist[i] <= rho1}
        if C.ACTIVE_MODE == "reach":
            R_rob = nmpc2._reach(last_u[0], C.V_MAX, C.N_MPC)      # distanza percorribile entro t+k
            plan = set()
            for i in preds:
                if i in safe:
                    continue
                mu_abs, Sig = preds[i]
                qv = np.array([q if math.isfinite(q) else 1e3 for q in qp[i]])
                lam = np.linalg.eigvalsh(Sig[:C.N_MPC] + 1e-6 * np.eye(2)[None])
                ext = (qv + C.CLEARANCE_L / np.sqrt(lam[:, 0])) * np.sqrt(lam[:, 1])
                prev = live.pos[i]
                for k in range(C.N_MPC):
                    if nmpc2._seg_dist(x[:2], prev, mu_abs[k]) - R_rob[k + 1] <= ext[k] + C.ACTIVE_MARGIN:
                        plan.add(i)
                        break
                    prev = mu_abs[k]
            active = sorted(safe | plan, key=dist.get)
        else:
            active = [i for i in sorted(preds, key=dist.get) if dist[i] <= C.CUTOFF_M][:C.K_NEIGH]
        aset = set(active)
        if t >= 0:                  # dimensione dell'insieme attivo, senza il riscaldamento
            st["act_cycles"] = st.get("act_cycles", 0) + 1
            st["act_n_sum"] = st.get("act_n_sum", 0) + len(active)
            st["act_n_max"] = max(st.get("act_n_max", 0), len(active))
            st["act_safe_sum"] = st.get("act_safe_sum", 0) + len(safe)
            st["act_safe_max"] = max(st.get("act_safe_max", 0), len(safe))
            st["act_safe_over_cap"] = st.get("act_safe_over_cap", 0) + int(len(safe) > C.K_NEIGH)   # |A1| > J_bar
            st["act_safe_missed"] = st.get("act_safe_missed", 0) + len(safe - aset)    # entro rho_1 ma esclusi
            st["act_safe_missed_cyc"] = st.get("act_safe_missed_cyc", 0) + int(bool(safe - aset))
        last_k1_prev = last_k1     # regioni k=1 emesse al ciclo precedente (causa dello stop)
        last_k1 = {live.virtual_id[i]: (preds[i][0][0], preds[i][1][0], qp[i][0], i in aset) for i in preds}
        for i, (mu_abs, Sig) in preds.items():
            vid = live.virtual_id[i]
            feat = []
            if score_log is not None:
                # feature di gruppo note al tempo di emissione (Mondrian, rev. 2026-11-11):
                # distanza dal robot, vicini entro 2 m, velocita', velocita' radiale verso il robot,
                # sqrt(det Sigma_1)
                dr = live.pos[i] - x[:2]
                nd = dr / (np.linalg.norm(dr) + 1e-9)
                feat = [round(dist[i], 3),
                        int(np.sum(np.linalg.norm(live.pos - live.pos[i][None], axis=1) < 2.0)) - 1,
                        round(float(np.linalg.norm(live.vel[i])), 3),
                        round(float(-live.vel[i] @ nd), 3),
                        round(float(math.sqrt(max(np.linalg.det(Sig[0]), 0.0))), 5)]
                # rev. 2026-11-20 (§3s, score normalizzato): id, accelerazione media osservata nella
                # finestra [m/s^2], ultimi 3 score k=1 della persona (-1 se mancano)
                ob = np.asarray(live.build_window(i)["obs_abs"])[:, 0]
                acc = np.linalg.norm(np.diff(ob, 2, axis=0), axis=1)[-3:].mean() / sfm_cfg["dt_out"] ** 2
                h = k1_hist.get(vid, [])[-3:]
                feat += [int(vid), round(float(acc), 4)] + [round(v, 4) for v in ([-1.0] * (3 - len(h)) + h)]
                feat += [round(float(math.atan2(live.vel[i][1], live.vel[i][0])), 4)]   # direzione del moto
            for k in range(1, C.N_MPC + 1):
                mature_at[t + k].append((k, vid, mu_abs[k - 1].copy(), Sig[k - 1].copy(), t,
                                         i in aset, qp[i][k - 1], feat, grp[i], s_of[i]))

        # pedoni nel raggio d'interazione ma senza predizione (storico < obs_len):
        # vincolo deterministico sull'insieme raggiungibile a k=1 (Assunzione 3)
        r_reach = C.CLEARANCE_L + C.V_PED_CAP * sfm_cfg["dt_out"]
        unpred = [j for j in range(live.n) if j not in preds
                  and np.linalg.norm(live.pos[j] - x[:2]) <= C.CUTOFF_M]

        if t < 0:                       # warm-up: robot fermo in A
            live.step()
            continue

        # 4) MPC con vincolo c_jk = q_k + L / sqrt(lambda_min)
        obstacles = []
        for i in active:
            mu_abs, Sig = preds[i]
            qi = qp[i]
            qv = np.array([q if math.isfinite(q) else 1e3 for q in qi])
            Sk = Sig[:C.N_MPC] + 1e-6 * np.eye(2)[None]
            lam_min = np.linalg.eigvalsh(Sk)[:, 0]
            c = qv + C.CLEARANCE_L / np.sqrt(lam_min)
            obstacles.append({"mu": mu_abs[:C.N_MPC], "Sigma_inv": np.linalg.inv(Sk), "q2": c ** 2,
                              "mu0": live.pos[i].copy()})
            if math.isfinite(qi[0]):
                st["area_k1_sum"] += ellipse_area(Sk[0], qi[0])
                st["area_k1_n"] += 1
            # area della regione vietata (rev. 2026-11-11), k=1 e k=N_MPC:
            # mink = ellisse di coverage (+) disco L (Steiner, esatta); mpc = ellisse
            # allargata del vincolo, c = q + L/sqrt(lambda_min)
            for kk, tag in ((0, "k1"), (C.N_MPC - 1, "kN")):
                if math.isfinite(qi[kk]):
                    lam = np.maximum(np.linalg.eigvalsh(Sk[kk]), 1e-9)
                    ea, eb = qi[kk] * math.sqrt(lam[1]), qi[kk] * math.sqrt(lam[0])
                    hh = ((ea - eb) / max(ea + eb, 1e-12)) ** 2
                    per = math.pi * (ea + eb) * (1 + 3 * hh / (10 + math.sqrt(4 - 3 * hh)))
                    sq = math.sqrt(lam[0] * lam[1])
                    st[f"forb_mink_{tag}_sum"] = st.get(f"forb_mink_{tag}_sum", 0.0) + (
                        math.pi * qi[kk] ** 2 * sq + C.CLEARANCE_L * per + math.pi * C.CLEARANCE_L ** 2)
                    st[f"forb_mpc_{tag}_sum"] = st.get(f"forb_mpc_{tag}_sum", 0.0) + math.pi * c[kk] ** 2 * sq
                    st[f"forb_{tag}_n"] = st.get(f"forb_{tag}_n", 0) + 1
        for j in unpred:
            q2 = np.zeros(C.N_MPC)
            h = live.hist[live.virtual_id[j]]
            if C.UNPRED_MODE in ("cv", "cv1") and len(h) >= 2:
                p1, p0 = np.array(h[-1]), np.array(h[-2])
                mu = p1[None] + np.arange(1, C.N_MPC + 1)[:, None] * (p1 - p0)[None]
                nk = C.N_MPC if C.UNPRED_MODE == "cv" else 1
                for kk in range(nk):
                    q2[kk] = (C.CLEARANCE_L + C.CV_Q[kk]) ** 2
            else:
                mu = np.repeat(live.pos[j][None], C.N_MPC, 0)
                q2[0] = r_reach ** 2
            obstacles.append({"mu": mu, "Sigma_inv": np.repeat(np.eye(2)[None], C.N_MPC, 0), "q2": q2,
                              "mu0": live.pos[j].copy()})
        st["n_unpred_constraints"] += len(unpred)
        if os.environ.get("PACER_TRACE") == "1":      # traccia per i video (rev. 2026-11-11)
            st.setdefault("trace", []).append(dict(
                t=t, x=x.tolist(), peds=live.pos.tolist(), status_prev=last_status,
                vids=[int(v) for v in live.virtual_id], q=[float(v) for v in q_now],
                q_grp=[[float(v) for v in a] for a in q_grp],
                grp={int(live.virtual_id[i]): int(grp[i]) for i in preds},
                obs=[dict(mu=o["mu"].tolist(), Sinv=o["Sigma_inv"].tolist(), q2=np.asarray(o["q2"]).tolist(),
                          unpred=bool(idx >= len(active)),
                          vid=int(live.virtual_id[active[idx]] if idx < len(active)
                                  else live.virtual_id[unpred[idx - len(active)]]))
                     for idx, o in enumerate(obstacles)]))
        st["q_sum"] = [a + (b if math.isfinite(b) else 0.0) for a, b in zip(st["q_sum"], q_now)]
        st["q_n"] += 1
        for g in range(C.N_GROUPS):
            st.setdefault(f"q_g{g}_sum", [0.0] * C.N_MPC)
            st[f"q_g{g}_sum"] = [a + (b if math.isfinite(b) else 0.0) for a, b in zip(st[f"q_g{g}_sum"], q_grp[g])]
        st["n_active_g1"] = st.get("n_active_g1", 0) + sum(grp[i] for i in active)
        st["n_active"] = st.get("n_active", 0) + len(active)

        plan_obs = None
        if C.MPC_VER == "v2" and nmpc2.PLANNER == "mppi":
            # pianificatore MPPI (rev. 2026-12-22): orizzonte piu' lungo dell'MPC, quindi vede anche le
            # persone fuori dall'insieme attivo entro MPPI_R metri (stesse regioni calibrate)
            plan_obs = list(obstacles)
            for i in preds:
                if i in aset or dist[i] > float(os.environ.get("PACER_MPPI_R", "8.0")):
                    continue
                mu_abs, Sig = preds[i]
                qv = np.array([q if math.isfinite(q) else 1e3 for q in qp[i]])
                Sk = Sig[:C.N_MPC] + 1e-6 * np.eye(2)[None]
                c = qv + C.CLEARANCE_L / np.sqrt(np.linalg.eigvalsh(Sk)[:, 0])
                plan_obs.append({"mu": mu_abs[:C.N_MPC], "Sigma_inv": np.linalg.inv(Sk), "q2": c ** 2,
                                 "mu0": live.pos[i].copy()})

        halfplanes = []
        if C.SCENE == "sidewalk" and C.MPC_VER == "v2":
            # v2: bordi come semipiani (robot di raggio ROBOT_BODY_R dentro il marciapiede)
            halfplanes = [(0.0, 1.0, C.SIDEWALK_Y[0] + C.ROBOT_BODY_R),
                          (0.0, -1.0, -(C.SIDEWALK_Y[1] - C.ROBOT_BODY_R))]
        elif C.SCENE == "sidewalk":
            # bordi del marciapiede come vincoli anche per il robot: dischi di raggio R_W
            # tangenti al bordo, ogni 1 m, entro 5 m dal robot (rientranza max 0.09 m)
            R_W = 1.5
            for yb, sgn in ((C.SIDEWALK_Y[0], -1.0), (C.SIDEWALK_Y[1], 1.0)):
                for xc in np.arange(math.floor(x[0]) - 5, math.floor(x[0]) + 6, 1.0):
                    obstacles.append({"mu": np.repeat([[xc, yb + sgn * R_W]], C.N_MPC, 0),
                                      "Sigma_inv": np.repeat(np.eye(2)[None], C.N_MPC, 0),
                                      "q2": np.full(C.N_MPC, (R_W + C.ROBOT_BODY_R) ** 2),
                                      "mu0": np.array([xc, yb + sgn * R_W])})
        v_max_now = C.V_MAX
        if C.VLIM:
            hd_ang = x[2]
            for j in range(live.n):
                dr = live.pos[j] - x[:2]
                dj = float(np.linalg.norm(dr))
                if dj > 7.0:
                    continue
                ang = math.atan2(dr[1], dr[0]) - hd_ang
                ang = (ang + math.pi) % (2 * math.pi) - math.pi
                vp = max(0.0, float(-live.vel[j] @ (dr / (dj + 1e-9))))
                v_max_now = min(v_max_now, C.vlim_cap(dj, ang, vp, nmpc.DT))
            v_max_now = max(v_max_now, 0.0)
            st["vlim_sum"] = st.get("vlim_sum", 0.0) + v_max_now
            st["vlim_active"] = st.get("vlim_active", 0) + int(v_max_now < C.V_MAX)
            if u_warm is not None:
                u_warm = u_warm.copy()
                u_warm[:, 0] = np.minimum(u_warm[:, 0], v_max_now)
        # rev. 2026-11-26 (stress v61, nota §3s v42/v43): limite di velocita' vicino alle persone. Con
        # qualcuno entro V_NEAR_R metri, v <= V_NEAR (= A_DEC*DT: il robot si ferma in un ciclo), cosi'
        # un cambio d'obiettivo improvviso trova il robot fermo al ciclo dopo. Il limite scende di al
        # piu' A_DEC*DT per ciclo (resta compatibile con la frenata).
        v_near = float(os.environ.get("PACER_V_NEAR", "0"))
        if v_near > 0 and live.n:
            r_near = float(os.environ.get("PACER_V_NEAR_R", "2.2"))
            rel = live.pos - x[:2][None]
            dist = np.linalg.norm(rel, axis=1)
            near = dist < r_near
            if os.environ.get("PACER_V_NEAR_MODE", "all") == "front":
                # mirato (v63): solo chi e' davanti al robot (proiezione sulla direzione > -0.3 m) o si
                # avvicina (velocita' verso il robot > 0.1 m/s)
                hd = np.array([math.cos(x[2]), math.sin(x[2])])
                ahead = rel @ hd > -0.3
                closing = -np.sum(np.asarray(live.vel) * rel, axis=1) / (dist + 1e-9) > 0.1
                near = near & (ahead | closing)
            if near.any():
                cap = max(v_near, float(last_u[0]) - nmpc2.A_DEC * nmpc2.DT + 1e-3)
                if cap < v_max_now:
                    v_max_now = cap
                    st["vnear_active"] = st.get("vnear_active", 0) + 1
                    if u_warm is not None:
                        u_warm = u_warm.copy()
                        u_warm[:, 0] = np.minimum(u_warm[:, 0], v_max_now)
        t0 = time.perf_counter()
        if C.MPC_VER == "v2":
            u0, ok, u_full, _, status = (dsolver or nmpc2.solve_step)(x, last_u[0], last_u[1], B, obstacles, C.N_MPC,
                                                         max(v_max_now, 1e-3), C.OMEGA_MAX, u_warm=u_warm,
                                                         halfplanes=halfplanes,
                                                         path_dir=(B - A) / np.linalg.norm(B - A),
                                                         path_org=A, plan_obstacles=plan_obs)
        else:
            u0, ok, u_full, _, status = nmpc.solve_step(x, B, obstacles, C.N_MPC, max(v_max_now, 1e-3), C.OMEGA_MAX,
                                                        u_warm=u_warm, evasive=evasive)
        dt_solve = time.perf_counter() - t0
        if C.MPC_VER == "v2" and getattr(nmpc2, "STRATEGY", False):    # diagnostica del selettore (rev. 2026-11-25)
            sl = nmpc2.select_strategy.last or {}
            ch = sl.get("choice", (0.0, 0))
            st.setdefault("strat_log", []).append([int(t), float(ch[0]), int(ch[1]),
                                                   int(sl.get("n_peds", -1)), round(float(last_u[0]), 2),
                                                   round(float(np.linalg.norm(B - x[:2])), 2)])
        if plan_obs is not None and nmpc2.solve_step.last_plan is not None:
            lp = nmpc2.solve_step.last_plan
            if os.environ.get("PACER_TRACE") == "1" and st.get("trace"):     # video MPPI (rev. 2026-12-22)
                import mppi_planner as _mp
                st["trace"][-1].update(mppi_traj=np.asarray(lp["traj"]).tolist(), mppi_best_used=bool(lp["best_used"]),
                                       mppi_samples=_mp.plan.samples, v_max_now=float(v_max_now))
            st["mppi_s"] = st.get("mppi_s", 0.0) + nmpc2.solve_step.mppi_time
            st["mppi_max_s"] = max(st.get("mppi_max_s", 0.0), nmpc2.solve_step.mppi_time)
            st["mppi_best_used"] = st.get("mppi_best_used", 0) + int(lp["best_used"])
            st["mppi_hard"] = st.get("mppi_hard", 0) + int(lp["n_hard"] > 0)
            st["mppi_stop"] = st.get("mppi_stop", 0) + int(lp.get("stop", False))      # rev. 2026-12-22
            st["mppi_cycles"] = st.get("mppi_cycles", 0) + 1
            k_s = "nmpc_" + str(getattr(nmpc2.solve_step, "last_solver", None))     # rev. 2026-12-22 (lite/convex)
            st[k_s] = st.get(k_s, 0) + 1
            st["nmpc_iter"] = st.get("nmpc_iter", 0) + int(getattr(nmpc2.solve_step, "iters", 0))
            nmpc2.solve_step.last_plan = None
            if nmpc2.solve_step.last_filter:      # filtro a un passo: piano MPPI diretto / griglia / ripiego
                k_f = "filt_" + nmpc2.solve_step.last_filter
                st[k_f] = st.get(k_f, 0) + 1
                nmpc2.solve_step.last_filter = None
        st["solve_s"] += dt_solve
        st["solve_max_s"] = max(st.get("solve_max_s", 0.0), dt_solve)
        st["n_cycles"] += 1
        raw_status = status
        if status.startswith("deadline_"):          # scadenza: riserva (piano traslato o ripiego)
            status = status[len("deadline_"):]
            st["n_deadline"] = st.get("n_deadline", 0) + 1
            if status == "prev":
                st["n_deadline_prev"] = st.get("n_deadline_prev", 0) + 1
                status = "optimal"
        if status == "prev":                         # nessun piano ottimo: piano precedente verificato
            st["n_prev_fallback"] = st.get("n_prev_fallback", 0) + 1
            status = "optimal"
        st["n_" + {"optimal": "optimal", "fallback_stop": "fallback",
                  "fallback_evasive": "evasive", "infeasible": "infeasible"}[status]] += 1
        last_verified = status != "infeasible"
        last_status = status
        n_infeas_run = n_infeas_run + 1 if status == "infeasible" else 0
        if status == "optimal":
            # v2: il piano traslato termina con lo stop (fattibilita' ricorsiva)
            u_warm = np.vstack([u_full[1:], [0.0, 0.0] if C.MPC_VER == "v2" else u_full[-1]])
        else:
            u_warm = None
        v, om = u0
        _tr_mpc = (float(v), float(om))
        if C.VLIM_PRED:
            # governatore sulle predizioni: la frenata dopo questo ciclo deve restare fuori
            # dalle regioni vietate calibrate (stesse dell'MPC, incl. bordi del marciapiede)
            v_g = C.pred_governor(x, float(v), float(om), nmpc.DT, obstacles, C.N_MPC)
            st["vlim_active"] = st.get("vlim_active", 0) + int(v_g < v - 1e-3)
            st["vlim_cut_sum"] = st.get("vlim_cut_sum", 0.0) + float(v - v_g)
            v = v_g
        if C.ESTOP_MODE == "cv":
            v_now = last_u[0]
            trig = C.estop_cv_violators(x, float(v), float(om), nmpc.DT, live.pos, live.vel)
            if trig:
                v_b = max(0.0, v_now - C.ESTOP_A * nmpc.DT)
                # ESTOP_AWAY (rev. 2026-11-22): a robot fermo la rotazione sul posto non sposta il disco
                v, om = v_b, (float(om) if (C.ESTOP_AWAY and v_b <= 1e-6) else 0.0)
                estop_run += 1
                if C.ESTOP_AWAY and C.ESTOP_ESCAPE and v_b <= 1e-6 and estop_run >= 3:
                    # uscita dal livelock MPC/stop (persona ferma entro la soglia): fra i comandi che
                    # passano lo stesso controllo dello stop, quello che avvicina di piu' al goal
                    best = None
                    for vc in (0.1, 0.2, 0.3, 0.4):
                        for oc in np.linspace(-C.OMEGA_MAX, C.OMEGA_MAX, 9):
                            if C.estop_cv_violators(x, vc, oc, nmpc.DT, live.pos, live.vel):
                                continue
                            th = x[2] + oc * nmpc.DT
                            p1 = x[:2] + vc * nmpc.DT * np.array([math.cos(th), math.sin(th)])
                            cst = float(np.linalg.norm(p1 - B))
                            if best is None or cst < best[0]:
                                best = (cst, vc, float(oc))
                    if best is None:
                        # nessun comando in avanti passa: rotazione sul posto (sempre sicura) verso la
                        # direzione da cui un passo a 0.3 m/s passerebbe il controllo, la piu' vicina al goal
                        for oc in np.linspace(-C.OMEGA_MAX, C.OMEGA_MAX, 17):
                            th = x[2] + oc * nmpc.DT
                            xr = np.array([x[0], x[1], th])
                            if C.estop_cv_violators(xr, 0.3, 0.0, nmpc.DT, live.pos, live.vel):
                                continue
                            p1 = x[:2] + 0.3 * nmpc.DT * np.array([math.cos(th), math.sin(th)])
                            cst = float(np.linalg.norm(p1 - B)) + 0.01 * abs(oc)
                            if best is None or cst < best[0]:
                                best = (cst, 0.0, float(oc))
                    if best is not None:
                        v, om = best[1], best[2]
                        st["estop_escape"] = st.get("estop_escape", 0) + 1
                st["estop_cycles"] = st.get("estop_cycles", 0) + 1
                if not last_estop:
                    st["estop_events"] = st.get("estop_events", 0) + 1
                    st["estop_v_trig_sum"] = st.get("estop_v_trig_sum", 0.0) + v_now
                    j = min(trig, key=lambda jj: np.linalg.norm(live.pos[jj] - x[:2]))
                    e = last_k1_prev.get(live.virtual_id[j])
                    cat = ("unpred" if e is None else "inactive" if not e[3] else
                           "covered" if mahalanobis_score(live.pos[j], e[0], e[1]) <= e[2] else "miss")
                    st[f"estop_{cat}"] = st.get(f"estop_{cat}", 0) + 1
            last_estop = bool(trig)
            if not trig:
                estop_run = 0
        elif C.ESTOP:
            # 5) stop d'emergenza: controllo sulle posizioni misurate al tempo t
            v_now = last_u[0]
            hd = np.array([math.cos(x[2]), math.sin(x[2])])
            trig = []
            for j in range(live.n):
                dr = live.pos[j] - x[:2]
                dj = float(np.linalg.norm(dr))
                if dj > 6.0:
                    continue
                nd = dr / (dj + 1e-9)
                vr = max(0.0, v_now * float(hd @ nd))
                vp = max(0.0, float(-live.vel[j] @ nd))
                if dj < C.estop_radius(vr, vp, v_now):
                    trig.append(j)
            if trig:
                v, om = max(0.0, v_now - C.ESTOP_A * nmpc.DT), 0.0
                st["estop_cycles"] = st.get("estop_cycles", 0) + 1
                if not last_estop:
                    st["estop_events"] = st.get("estop_events", 0) + 1
                    st["estop_v_trig_sum"] = st.get("estop_v_trig_sum", 0.0) + v_now
                    # causa: la persona piu' vicina era coperta dalla sua regione k=1 del ciclo prima?
                    j = min(trig, key=lambda jj: np.linalg.norm(live.pos[jj] - x[:2]))
                    e = last_k1_prev.get(live.virtual_id[j])
                    cat = ("unpred" if e is None else "inactive" if not e[3] else
                           "covered" if mahalanobis_score(live.pos[j], e[0], e[1]) <= e[2] else "miss")
                    st[f"estop_{cat}"] = st.get(f"estop_{cat}", 0) + 1
                    if C.GROUP_FEAT == "dist":
                        st["estop_trig_near_dist_sum"] = st.get("estop_trig_near_dist_sum", 0.0) + float(
                            np.linalg.norm(live.pos[j] - x[:2]))
            last_estop = bool(trig)
        if C.ACCEL_PLANT:
            # il robot reale non cambia velocita' istantaneamente: limiti di accelerazione
            # (la frenata d'emergenza usa gia' ESTOP_A, uguale a A_DEC)
            v = float(np.clip(v, last_u[0] - C.ESTOP_A * nmpc.DT, last_u[0] + C.A_ACC * nmpc.DT))
            om = float(np.clip(om, last_u[1] - C.ALPHA_W * nmpc.DT, last_u[1] + C.ALPHA_W * nmpc.DT))
            v = max(0.0, v)
        if os.environ.get("PACER_TRACE") == "1":      # video MPC v2: piano, comando, stop (rev. 2026-11-17)
            st["trace"][-1].update(plan=np.asarray(u_full).tolist() if u_full is not None else None,
                                   u_mpc=list(_tr_mpc), u_cmd=[float(v), float(om)],
                                   estop=bool(last_estop) if C.ESTOP else False, status=raw_status,
                                   solve_ms=1e3 * dt_solve, v_max_now=float(v_max_now))
        last_u = (float(v), float(om))
        st["n_stopped"] += int(v < 0.05)
        nx = np.array([x[0] + v * math.cos(x[2]) * nmpc.DT, x[1] + v * math.sin(x[2]) * nmpc.DT,
                       x[2] + om * nmpc.DT])
        st["path_len"] += float(np.linalg.norm(nx[:2] - x[:2]))
        st["turn_abs"] = st.get("turn_abs", 0.0) + abs(float(om)) * nmpc.DT
        x = nx
        robot_ref["xy"] = x[:2].copy()
        live.step()

    st["pred_err"] = perr     # errore del predittore [m] per k = 1..N: n, sum, sq, hist (bin PERR_BIN m)
    st["pred_err_bin"] = PERR_BIN
    st["alpha_tot"] = C.ALPHA_TOT
    st["erratic"] = C.ERRATIC
    if os.environ.get("PACER_COLL_LOG") == "1":
        st["coll_events"] = coll_events
    if score_log is not None:
        st["score_log"] = score_log
    if os.environ.get("PACER_TRACE") == "1":
        st.setdefault("trace", []).append(dict(t=t, x=x.tolist(), peds=live.pos.tolist(),
                                               vids=[int(v) for v in live.virtual_id],
                                               status_prev=last_status, obs=[]))
    st["split"] = C.SPLIT
    st["dcal"] = C.DCAL_TAG or "sfm"
    st["group_feat"] = C.GROUP_FEAT
    st["robot_ab"] = [C.ROBOT_A_MULT, C.ROBOT_B_MULT]
    st["scene"] = C.SCENE
    st["active_mode"] = C.ACTIVE_MODE
    st["planner"] = (os.environ.get("PACER_PLANNER", "") + ":" + os.environ.get("PACER_MPPI_MODE", "warm")
                     if os.environ.get("PACER_PLANNER") else "")
    enc = st.pop("_enc", {})
    st["soc_encounters"] = len(enc)
    st["soc_left_pass"] = int(sum(1 for d, c in enc.values() if c > 0))
    st["social"] = os.environ.get("PACER_SOCIAL", "0") == "1"
    st["mpc"] = C.MPC_VER
    st["accel_plant"] = C.ACCEL_PLANT
    st["estop"] = C.ESTOP_MODE
    st["vlim"] = C.VLIM_MODE
    st["estop_aped"] = C.ESTOP_APED
    st["estop_cfg"] = [C.ESTOP_A, C.ESTOP_MARGIN, C.ESTOP_TLAT] if C.ESTOP else None
    st["unpred_mode"] = C.UNPRED_MODE
    st["alpha_long"] = C.ALPHA_LONG
    st["sigma_pow"], st["alpha_far"] = C.SIGMA_POW, C.ALPHA_FAR
    st["estop_away"] = C.ESTOP_AWAY
    st["estop_escape_on"] = C.ESTOP_ESCAPE
    st["long_cal"] = C.LONG_CAL
    st["near_full_delta"] = C.NEAR_FULL_DELTA
    st["q_mean"] = [s / max(st["q_n"], 1) for s in st.pop("q_sum")]
    for g in range(C.N_GROUPS):
        st[f"q_g{g}_mean"] = [s / max(st["q_n"], 1) for s in st.pop(f"q_g{g}_sum", [0.0] * C.N_MPC)]
    st["area_k1_mean"] = st.pop("area_k1_sum") / max(st.pop("area_k1_n"), 1)
    for tag in ("k1", "kN"):
        n = max(st.pop(f"forb_{tag}_n", 0), 1)
        st[f"forb_mink_{tag}_mean"] = st.pop(f"forb_mink_{tag}_sum", 0.0) / n
        st[f"forb_mpc_{tag}_mean"] = st.pop(f"forb_mpc_{tag}_sum", 0.0) / n
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--densities", type=int, nargs="+", default=[5, 10, 20])
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default=os.path.join(C.RESULTS, "episodes.jsonl"))
    ap.add_argument("--first-episode", type=int, default=0)
    ap.add_argument("--evasive", action="store_true", help="fallback evasivo invece del solo stop")
    ap.add_argument("--reactive", action="store_true", help="pedoni SFM reattivi al robot")
    args = ap.parse_args()

    tasks = [(m, n, SEED0 + 1000 * n + e, args.evasive, args.reactive) for e in range(args.first_episode, args.first_episode + args.episodes)
             for n in args.densities for m in args.methods]
    done = set()
    if os.path.exists(args.out):
        for line in open(args.out):
            r = json.loads(line)
            done.add((r["method"], r["n_peds"], r["seed"], r.get("evasive", False), r.get("reactive", False)))
    tasks = [t for t in tasks if t not in done]
    print(f"{len(tasks)} episodi da eseguire ({len(done)} gia' fatti), {args.workers} worker", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(tuple(args.methods),)) as ex, open(args.out, "a") as f:
        futs = {ex.submit(run_episode, *t): t for t in tasks}
        for n, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            f.write(json.dumps(r) + "\n")
            f.flush()
            if n % 10 == 0 or n == len(tasks):
                print(f"[{n}/{len(tasks)}] {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

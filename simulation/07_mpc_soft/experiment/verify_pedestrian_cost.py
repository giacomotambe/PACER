"""Verifica del costo pedonale a gaussiane ad area costante (mpc/pedestrian_cost.py,
mpc/unicycle_nmpc_soft.py) PRIMA di usarlo in missione — non ci si fida della sola
derivazione analitica della nota, si controllano numericamente le proprieta' che
il codice deve avere:

  (1) l'area sotto g_jk(p) e' davvero A (integrazione numerica su griglia fine,
      per Sigma isotrope ed ellittiche, gamma=2 e gamma=1.3 come nel prototipo
      §7 nota) — non solo che la formula analitica e' implementata senza errori
      di trascrizione, ma che l'oggetto risultante ha davvero l'area dichiarata;
  (2) C(gamma=2)==2 esatto (coerenza tra la formula generale §7 e il caso
      particolare §2 della nota);
  (3) il solver SOFT non fallisce mai (nessuna eccezione, sempre un'azione
      valida nei box v,omega) anche in una scena affollata dove la versione a
      VINCOLO RIGIDO risulterebbe "infeasible" — e' il vantaggio dichiarato in
      §6 della nota, qui verificato con un confronto diretto sullo stesso
      scenario sintetico, non solo assunto dalla derivazione;
  (4) lambda piu' grande -> il robot passa piu' largo da un pedone sul
      percorso (sanity check di direzione, non solo che il solver non crashi);
  (5) l'arresto esplicito resta sempre un candidato genuino (non perso in un
      ottimo locale) anche partendo da un warm start "gia' lanciato";
  (6) il termine di clearance aggiuntivo (§8.2/§8.3 nota, mpc/unicycle_nmpc_soft.py
      ::clearance_cost_term) fa davvero rallentare il robot in un incrocio REALE
      con covarianza stretta (dove il solo costo gaussiano calibrato TUPAC e'
      quasi cieco, vedi (4)) — MA resta zero per un pedone lontano/non
      minaccioso vicino al goal (il caso limite che ha causato lo stallo
      pre-fix, corretto limitando il termine a k_near passi ravvicinati)."""
import os
import sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "mpc"))

from pedestrian_cost import area_const_height, gaussian_cost_value, build_soft_obstacle   # noqa: E402
import unicycle_nmpc as hard_mpc                                                            # noqa: E402
import unicycle_nmpc_soft as soft_mpc                                                       # noqa: E402


def numeric_area(mu, Sigma_inv, h, gamma_exp, half_width, n=801):
    """Integra g(p) su una griglia [mu-half_width, mu+half_width]^2 (somma di
    Riemann, non serve piu' preciso: la funzione decade rapidamente)."""
    xs = np.linspace(mu[0] - half_width, mu[0] + half_width, n)
    ys = np.linspace(mu[1] - half_width, mu[1] + half_width, n)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    P = np.stack([X, Y], axis=-1)
    G = gaussian_cost_value(P, mu, Sigma_inv, h, gamma_exp)
    dx = xs[1] - xs[0]
    dy = ys[1] - ys[0]
    return float(G.sum() * dx * dy)


def test_area_constante():
    print("== (1) verifica numerica dell'area costante ==")
    rng = np.random.default_rng(0)
    A_target = 1.0
    cases = []
    for gamma_exp in (2.0, 1.3):
        for _ in range(4):
            # Sigma casuale ma valida (simmetrica definita positiva), scala
            # realistica per il progetto (qualche unita' quadrate)
            L = rng.uniform(0.3, 2.5, size=(2, 2))
            Sigma = L @ L.T + 0.05 * np.eye(2)
            mu = rng.uniform(-3, 3, size=2)
            h = float(area_const_height(Sigma, A=A_target, gamma_exp=gamma_exp))
            Sigma_inv = np.linalg.inv(Sigma)
            hw = 6.0 * np.sqrt(np.max(np.linalg.eigvalsh(Sigma))) ** (2.0 / gamma_exp)
            hw = max(hw, 8.0)
            area = numeric_area(mu, Sigma_inv, h, gamma_exp, half_width=hw)
            err = abs(area - A_target) / A_target
            cases.append((gamma_exp, err))
            print(f"   gamma={gamma_exp:.1f} det(Sigma)={np.linalg.det(Sigma):.3f} "
                  f"area_numerica={area:.5f} (target {A_target}) errore_relativo={err:.4%}")
    max_err = max(err for _, err in cases)
    assert max_err < 0.01, f"area non costante entro 1% (errore max {max_err:.2%}) — bug"
    print(f"   OK: errore relativo massimo {max_err:.3%} su {len(cases)} casi (< 1%)")


def test_C_gamma_2():
    print("== (2) verifica C(gamma=2) == 2 ==")
    from scipy.special import gamma as gamma_fn
    C2 = (2.0 / 2.0) * 2.0 ** (2.0 / 2.0) * gamma_fn(2.0 / 2.0)
    assert abs(C2 - 2.0) < 1e-12, C2
    print(f"   OK: C(2)={C2} (atteso 2, coerente con h=A/(2*pi*sqrt(det)) di §2 nota)")


def _dense_synthetic_scene(n_peds, N, robot_xy, seed=0):
    """Scena sintetica DELIBERATAMENTE affollata attorno al robot (non una
    missione SFM realistica): n_peds pedoni con traiettorie quasi ferme
    proprio sopra/intorno alla posizione del robot, incertezza piccola — la
    versione a vincolo rigido, con cosi' tanti vincoli sovrapposti e stretti,
    non ha quasi certamente una regione ammissibile residua (infeasible)."""
    rng = np.random.default_rng(seed)
    hard_obstacles, soft_obstacles = [], []
    q_k = np.linspace(2.0, 3.0, N)   # quantile TUPAC plausibile, fisso qui (non e' l'oggetto del test)
    for j in range(n_peds):
        center = robot_xy + rng.uniform(-0.6, 0.6, size=2)
        mu_k = np.tile(center, (N, 1)) + rng.uniform(-0.1, 0.1, size=(N, 2)).cumsum(axis=0)
        Sigma_hat_k = np.tile(0.15 * np.eye(2), (N, 1, 1))
        hard_obstacles.append({"mu": mu_k, "Sigma_inv": np.linalg.inv(Sigma_hat_k),
                                 "q2": q_k ** 2})
        soft_obstacles.append(build_soft_obstacle(mu_k, Sigma_hat_k, q_k, beta=1.0, gamma_exp=1.3))
    return hard_obstacles, soft_obstacles


def test_sempre_risolvibile():
    print("== (3) confronto diretto: scena affollata -> rigido infeasible, soft sempre risolvibile ==")
    hard_mpc.set_dt(0.4)
    soft_mpc.set_dt(0.4)
    N = 6
    x0 = np.array([0.0, 0.0, 0.0])
    goal = np.array([5.0, 5.0])
    n_infeasible_hard = 0
    n_ok_soft = 0
    n_trials = 12
    for seed in range(n_trials):
        hard_obs, soft_obs = _dense_synthetic_scene(n_peds=8, N=N, robot_xy=x0[:2], seed=seed)
        _, ok, _, margin, status = hard_mpc.solve_step(x0, goal, hard_obs, N, 1.6, 2.0)
        if status == "infeasible":
            n_infeasible_hard += 1
        u0, u_full, cost_ped, status_soft = soft_mpc.solve_step_soft(
            x0, goal, soft_obs, N, 1.6, 2.0, lam=4.0)
        assert np.all(np.isfinite(u0)), "soft: azione non finita"
        assert 0.0 <= u0[0] <= 1.6 + 1e-9 and abs(u0[1]) <= 2.0 + 1e-9, "soft: box v/omega violato"
        n_ok_soft += 1
    print(f"   rigido: {n_infeasible_hard}/{n_trials} cicli 'infeasible' nella scena affollata")
    print(f"   soft:   {n_ok_soft}/{n_trials} cicli con azione valida (mai un'eccezione, mai un vincolo violato)")
    assert n_infeasible_hard >= n_trials // 2, (
        "la scena sintetica non e' abbastanza affollata da rendere il rigido infeasible "
        "quasi sempre: il confronto non dimostra nulla, va resa piu' densa")
    assert n_ok_soft == n_trials
    print("   OK: il confronto conferma il vantaggio dichiarato (§6 nota) sullo STESSO scenario")


def test_lambda_monotono():
    print("== (4) sanity: lambda piu' grande -> passa piu' largo da un pedone sul percorso ==")
    hard_mpc.set_dt(0.4)
    soft_mpc.set_dt(0.4)
    N = 6
    x0 = np.array([0.0, 1.0, 0.0])
    goal = np.array([6.0, 1.0])
    # un pedone fermo esattamente sulla retta A->B, a meta' strada
    mu_k = np.tile(np.array([3.0, 1.0]), (N, 1))
    Sigma_hat_k = np.tile(0.25 * np.eye(2), (N, 1, 1))
    q_k = np.full(N, 2.5)
    obs = build_soft_obstacle(mu_k, Sigma_hat_k, q_k, beta=1.0, gamma_exp=1.3)

    min_dists = []
    # NOTA scoperta qui, non ipotizzata: con A=1 (area = densita' di probabilita'
    # vera, §2 nota) il picco h_jk e' MINUSCOLO su covarianze dell'ordine di
    # 1-2 m^2 (~0.05, verificato sotto) — trascurabile contro i pesi tipici del
    # costo di tracking (w_goal=6.0 su distanze^2 in metri) finche' lambda non
    # arriva a ~1e4. Non e' un bug (l'area e' verificata esatta in (1)): e'
    # la conseguenza diretta di usare una densita' di probabilita' vera come
    # base del costo — un lambda "piccolo" in senso assoluto qui non fa nulla.
    for lam in (0.0, 1e2, 1e3, 1e4, 1e5):
        _, u_full, _, status = soft_mpc.solve_step_soft(x0, goal, [obs], N, 1.6, 2.0, lam=lam)
        pos = hard_mpc.rollout(x0, u_full)
        d = float(np.min(np.linalg.norm(pos - mu_k[0][None, :], axis=1)))
        min_dists.append(d)
        print(f"   lambda={lam:6.1f} -> distanza minima pianificata dal pedone = {d:.3f} m "
              f"(status={status})")
    assert min_dists[-1] > min_dists[0], (
        "lambda crescente non allontana il robot dal pedone: il termine di costo "
        "non ha l'effetto atteso (bug nel segno/costruzione, non un limite)")
    print(f"   OK: distanza minima cresce da {min_dists[0]:.3f} m (lambda=0) a "
          f"{min_dists[-1]:.3f} m (lambda=1e5) — il costo pedonale ha l'effetto atteso "
          f"(ma solo per lambda >= ~1e4 con A=1, vedi nota sopra)")


def test_fermarsi_e_unopzione():
    print("== (5) l'arresto esplicito e' sempre confrontato, mai perso in un ottimo locale ==")
    hard_mpc.set_dt(0.4)
    soft_mpc.set_dt(0.4)
    N = 6
    # pedone fermo esattamente sul percorso, molto vicino al robot: fermarsi
    # ORA e' chiaramente meglio che proseguire (qualunque traiettoria in
    # avanti entra subito nel nucleo della gaussiana), ma il warm start e'
    # deliberatamente "gia' lanciato in avanti" (velocita' massima, dritto)
    # per vedere se l'ottimizzatore locale, partendo SOLO da li', resterebbe
    # intrappolato a continuare invece di considerare l'arresto.
    # pedone fermo qualche metro avanti sul percorso: proseguire a v_max
    # entra presto nel nucleo della gaussiana, fermarsi resta piu' lontano.
    # Warm start deliberatamente "gia' lanciato" (v_max, dritto) per vedere
    # se l'ottimizzatore locale, partendo SOLO da li', resterebbe
    # intrappolato a continuare invece di (implicitamente o esplicitamente)
    # fermarsi.
    x0 = np.array([0.0, 1.0, 0.0])
    goal = np.array([10.0, 1.0])
    mu_k = np.tile(np.array([2.0, 1.0]), (N, 1))
    Sigma_hat_k = np.tile(0.05 * np.eye(2), (N, 1, 1))   # molto stretta -> picco alto
    q_k = np.full(N, 2.5)
    obs = build_soft_obstacle(mu_k, Sigma_hat_k, q_k, beta=1.0, gamma_exp=1.3, A=1.0)
    u_warm_lanciato = np.tile([1.6, 0.0], (N, 1))   # gia' a v_max, dritto nel pedone

    n_stopped_status = 0
    for lam in (1e4, 5e4, 1e5, 3e5):
        u0, u_full, cost_ped, status = soft_mpc.solve_step_soft(
            x0, goal, [obs], N, 1.6, 2.0, lam=lam, u_warm=u_warm_lanciato)
        print(f"   lambda={lam:.0e} u0={u0} status={status}")
        assert status in ("optimal", "stopped"), f"status inatteso: {status}"
        assert u0[0] < 0.35, (
            f"lambda={lam:.0e}: v0={u0[0]:.3f} ancora vicino a v_max — l'ottimizzatore "
            "e' rimasto intrappolato nel warm start 'lanciato' invece di considerare "
            "il rallentamento/arresto (il confronto multi-candidato non sta aiutando)")
        n_stopped_status += (status == "stopped")
    print(f"   OK: in tutti i casi v0 resta basso (mai intrappolato sul warm start "
          f"lanciato); il candidato 'stopped' esplicito vince in {n_stopped_status}/4 casi "
          "(negli altri l'ottimizzazione da init fermo trova gia' da sola v0~=0, "
          "un esito ANCORA migliore del semplice fallback)")


def test_clearance_term():
    print("== (6) termine di clearance (§8.2/§8.3 nota): rallenta su un incrocio "
          "REALE stretto, resta zero vicino al goal con un pedone lontano ==")
    hard_mpc.set_dt(0.4)
    soft_mpc.set_dt(0.4)
    N = 6
    weights = (6.0, 0.15, 0.02, 0.05)
    lam = 1500.0

    # --- caso A: SNAPSHOT REALE (non sintetico) di un ciclo di missione
    # (experiment/fixture_crowd_scenario.npz, congelato dal ciclo 25 della
    # missione mpc_ab_mission_soft.py PRIMA di questo fix, quello che porto'
    # a min_real_dist=1.22 m due cicli dopo — §8.2/§8.3 nota): il robot
    # punta dritto verso un gruppo di 6 pedoni che convergono a distanza
    # REALE ~1.4 m entro il passo successivo, con covarianza predetta stretta
    # (Mahalanobis ~4-5 sigma anche a quella distanza reale — la "cecita'"
    # diagnosticata in (4)). obs["Sigma"] nel fixture e' gia' la covarianza
    # SCALATA (q_k/beta)^2*Sigma_hat, come salvata in missione: si ricostruisce
    # h da quella direttamente (area_const_height), non serve rifare lo
    # scaling da Sigma_hat grezza.
    fixture = np.load(os.path.join(os.path.dirname(__file__), "fixture_crowd_scenario.npz"))
    x0 = fixture["x0"]
    goal = fixture["B"]
    u_warm = np.tile([1.6, 0.0], (N, 1))
    obstacles = []
    for mu_k, Sigma_k in zip(fixture["mu"], fixture["Sigma"]):
        h_k = area_const_height(Sigma_k, A=1.0, gamma_exp=1.3)
        obstacles.append({"mu": mu_k, "Sigma": Sigma_k, "Sigma_inv": np.linalg.inv(Sigma_k),
                            "h": h_k, "gamma": 1.3})

    u0_off, u_full_off, _, _ = soft_mpc.solve_step_soft(
        x0, goal, obstacles, N, 1.6, 2.0, lam, u_warm=u_warm, weights=weights,
        d_safe=0.0, w_clear=0.0)
    u0_on, u_full_on, _, _ = soft_mpc.solve_step_soft(
        x0, goal, obstacles, N, 1.6, 2.0, lam, u_warm=u_warm, weights=weights,
        d_safe=2.0, w_clear=6000.0)
    print(f"   senza clearance: v0={u0_off[0]:.2f}   con clearance: v0={u0_on[0]:.2f}")
    assert u0_off[0] > 1.0, (
        "il caso di controllo dovrebbe riprodurre la cecita' nota del solo costo "
        "gaussiano calibrato (v0 vicino a v_max senza il termine di clearance) — "
        "altrimenti questo test non sta verificando nulla di nuovo")
    assert u0_on[0] < u0_off[0] - 0.3, (
        "il termine di clearance non rallenta il robot nell'incrocio stretto: "
        "non fa quello per cui e' stato introdotto (§8.2 nota)")

    # --- caso B (regressione, il bug pre-fix): il termine di clearance
    # applicato a TUTTO l'orizzonte (k_near=N) faceva restare il robot fermo
    # anche vicino al goal per un pedone LONTANO ora, ma la cui predizione a
    # k grande (1.6-2.4 s nel futuro — la parte piu' incerta, §5/§7 nota)
    # sconfina entro d_safe per puro rumore della traiettoria predetta.
    # Verifica diretta e deterministica del meccanismo di fix (k_near): un
    # pedone LONTANO ai passi ravvicinati (k=0,1, quelli usati con k_near=2)
    # ma che "sconfina" entro d_safe solo ai passi lontani (k=4,5) deve dare
    # costo di clearance ESATTAMENTE zero con k_near=2, mentre con k_near=N
    # (il comportamento pre-fix) darebbe un costo non nullo.
    pos_b = np.tile(np.array([5.0, 5.0]), (N, 1))   # robot fermo, per isolare il termine
    mu_b = np.tile(np.array([5.0, 5.0]), (N, 1)).astype(float)
    mu_b[:2] += 10.0   # k=0,1 (passi ravvicinati): pedone a ~14 m, lontanissimo
    mu_b[2:] = pos_b[2:]   # k=2..5 (passi lontani): pedone esattamente sul robot
    obs_b = [{"mu": mu_b}]
    cost_near = soft_mpc.clearance_cost_term(pos_b, obs_b, d_safe=2.0, k_near=2)
    cost_full = soft_mpc.clearance_cost_term(pos_b, obs_b, d_safe=2.0, k_near=N)
    print(f"   costo clearance: k_near=2 -> {cost_near:.3f}   k_near={N} (pre-fix) -> {cost_full:.3f}")
    assert cost_near == 0.0, (
        "con k_near=2 il pedone lontano ai passi ravvicinati non deve contribuire "
        "affatto, qualunque cosa succeda ai passi lontani — altrimenti il fix non "
        "sta effettivamente limitando il termine come dichiarato")
    assert cost_full > 0.0, (
        "il caso di controllo (k_near=N, comportamento pre-fix) dovrebbe dare "
        "costo non nullo — altrimenti questo test non sta dimostrando nulla")
    print("   OK: k_near=2 isola correttamente il termine ai passi ravvicinati "
          "(il comportamento pre-fix, k_near=N, avrebbe dato lo stesso stallo spurio)")


if __name__ == "__main__":
    test_area_constante()
    test_C_gamma_2()
    test_sempre_risolvibile()
    test_lambda_monotono()
    test_fermarsi_e_unopzione()
    test_clearance_term()
    print("\nTutte le verifiche superate.")

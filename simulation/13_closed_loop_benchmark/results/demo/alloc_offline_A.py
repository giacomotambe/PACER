"""Prova A offline (rev. 2026-11-20, nota §3s): come dividere il rischio a k=1 fra i gruppi Mondrian
(vicini d < D_NEAR = 2.5 m, lontani) per ridurre l'area delle regioni senza perdere la garanzia.

Fatto geometrico: in un ciclo (0.4 s) una persona a distanza d puo' toccare il robot solo se
d <= L + (v_ped_max + v_robot_max) dt = 0.6 + (2.5 + 1.6) 0.4 = 2.24 m < D_NEAR. Quindi il contatto al
passo successivo e' possibile SOLO con persone del gruppo 'vicini': per la sicurezza passiva conta la
copertura condizionata ai vicini, non quella marginale.

Dati: D_cal normale rigenerato (dcal_shyN_*_episodes.jsonl), righe k=1 con t_iss multiplo di 6.
Area della regione k=1 di una persona = pi q^2 sqrt(det Sigma_1). Quantile statico (limite del BET).
Meta' righe per calibrare, meta' per misurare.
Uso: python results/demo/alloc_offline_A.py"""
import json, os
import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
A1 = 0.1 / 6
D_NEAR, REACH = 2.5, 0.6 + (2.5 + 1.6) * 0.4


def load(tag):
    s, d, sd = [], [], []
    for l in open(os.path.join(R, f"dcal_{tag}_episodes.jsonl")):
        e = json.loads(l)
        for r in e["score_log"]:
            if r[0] == 1 and r[1] >= 0 and r[1] % 6 == 0:
                s.append(r[2]); d.append(r[5]); sd.append(r[9])
    return np.array(s), np.array(d), np.array(sd)


def q_of(x, a):
    n = len(x)
    return np.sort(x)[min(n - 1, int(np.ceil((n + 1) * (1 - a))) - 1)]


for tag in ("shyN_crossing", "shyN_sidewalk", "shyN"):
    s, d, sd = load(tag)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(s)); ca, te = idx[: len(s) // 2], idx[len(s) // 2:]
    near = d < D_NEAR
    pn = near.mean()
    print(f"\n=== {tag}: {len(s)} righe k=1, vicini {100 * pn:.0f}%, raggiungibili in un ciclo (d<{REACH:.2f}) "
          f"{100 * np.mean(d < REACH):.0f}% ===")
    print(f"   {'schema':44s} {'q vic':>6s} {'q lon':>6s} {'miss vic':>8s} {'miss tutti':>10s} "
          f"{'area vic m2':>11s} {'area tutti':>10s}")

    def report(name, qn, qf):
        qq = np.where(near, qn, qf)
        a = np.pi * qq ** 2 * sd
        mt = s[te] > qq[te]
        print(f"   {name:44s} {qn:6.2f} {qf:6.2f} {100 * mt[near[te]].mean():7.2f}% {100 * mt.mean():9.2f}% "
              f"{a[te][near[te]].mean():11.3f} {a[te].mean():10.3f}")

    qp = q_of(s[ca], A1)
    report("static (un solo quantile, marginale)", qp, qp)
    qn, qf = q_of(s[ca][near[ca]], A1), q_of(s[ca][~near[ca]], A1)
    report("mstatic (alpha1 in ogni gruppo)", qn, qf)
    # marginale ottimo: pn an + (1-pn) af = A1, minimizza l'area totale (griglia)
    best = None
    for an in np.linspace(0.002, min(A1 / pn, 0.2), 60):
        af = (A1 - pn * an) / (1 - pn)
        if af <= 0:
            continue
        qa, qb = q_of(s[ca][near[ca]], an), q_of(s[ca][~near[ca]], af)
        area = np.mean(np.pi * np.where(near[ca], qa, qb) ** 2 * sd[ca])
        if best is None or area < best[0]:
            best = (area, an, af, qa, qb)
    report(f"marginale ottimo (a_vic {best[1]:.4f}, a_lon {best[2]:.4f})", best[3], best[4])
    for af in (0.05, 0.1):
        report(f"vicini alpha1, lontani alpha {af}", qn, q_of(s[ca][~near[ca]], af))

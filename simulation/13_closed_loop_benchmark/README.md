# 13 — Benchmark closed-loop multi-episodio (rev. 2026-11-03)

Risponde al problema #10 della revisione ([[Revisione paper PACER - stato]]): la valutazione closed-loop del paper era una sola missione (seed 777), senza baseline e con robot puntiforme.

## Setup
- Scena: open field SFM 18×18 m, pedoni ciechi al robot (caso peggiore), missione A=(1,1) → B=(17,17), al massimo 260 cicli da 0.4 s.
- Densità: 5 / 10 / 20 pedoni. Episodi **accoppiati**: stesso seed della scena per tutti i metodi.
- MPC: SLSQP sul vincolo ellittico esatto, orizzonte 6. Vincolo $c=q_k+L/\sqrt{\lambda_{\min}}$ con $L=0.6$ m (robot 0.3 + corpo pedone 0.3). Al massimo 6 pedoni attivi entro 7 m.
- Calibrazione: $\alpha_k=0.1/6$ per offset, $\delta=0.1$. Warm start da D_cal (11 976 finestre, 10 pedoni per run).
- Metodi (`trackers.py`):
  - `none`: $q=0$, solo media predetta più margine $L$;
  - `static`: split-conformal fisso (Lindemann);
  - `aci`: Gibbs–Candès, $\gamma=0.005$ (come Dixit et al.);
  - `kl`: KL-TUPAC interlacciato per fase, un pedone a caso per batch;
  - `bet`: betting con media di batch su griglia, interlacciato.

## Uso
```
C:\Users\Giacomo\.venvs\pacer\Scripts\python.exe prepare.py          # predittore + D_cal (~11 min)
C:\Users\Giacomo\.venvs\pacer\Scripts\python.exe run_benchmark.py --episodes 100 --workers 10
C:\Users\Giacomo\.venvs\pacer\Scripts\python.exe analyze.py          # -> results/summary.md
```
`run_benchmark.py` riprende da dove si era fermato (salta gli episodi già in `episodes.jsonl`).

## Note
- Il checkpoint `predictor_open_field.pt` di `06_mpc_hard` non era più nell'archivio: è stato **riaddestrato** (`prepare.py`, 10 epoche, NLL finale −0.015).
- Bug trovato in fase di test: il warm start del betting leggeva D_cal **ordinato**, e un ordine monotono è avversariale per il betting (q collassava a ~0.2). Ora D_cal viene mescolato con un seed fisso. Il KL non dipende dall'ordine.
- **Run v1 (`episodes.jsonl`) da non usare.** Collisioni uguali per tutti i metodi, anche senza CP. La diagnosi per tipo di pedone ha mostrato che venivano da pedoni **ricomparsi** (teletrasporto in un punto casuale, anche addosso al robot) e **senza predizione** per 8 passi, cioè fuori dal vincolo: una violazione dell'Assunzione 3. Le collisioni con pedoni *coperti* avvenivano tutte dopo cicli infeasible.
- **Run v2 (`episodes_v2.jsonl`)**, con due correzioni:
  - i pedoni ricompaiono ad almeno 4 m dal robot;
  - i pedoni senza predizione entro 7 m sono vincolati sull'insieme raggiungibile a k=1, $\|p_1-Y_t\|\ge L+2.5\,\mathrm{m/s}\cdot\Delta t$, dove 2.5 m/s è il limite di velocità del simulatore.

  Sul test di 15 episodi: **0 collisioni dopo cicli verificati**; tutte le collisioni rimaste seguono cicli infeasible (pedoni ciechi, uniciclo senza retromarcia).
- "Collisione" = distanza centro-centro < $L$. `coll_steps_after_verified` conta solo le collisioni dopo un ciclo con azione verificata: è il controllo empirico del Teorema 3.

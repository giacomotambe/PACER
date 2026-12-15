# Variante "betting" di QUANTILE_TUPAC

Codice a supporto della Sezione 13 della nota
`notes/PACER/Risultati/Dimostrazione TUPAC sotto dipendenza a martingala (CMD).md`.

- `verify_betting.py` — implementa sia l'algoritmo originale KL/Chernoff
  (`run_one_kl`, identico a `03_cmd_sfm/extra_synthetic_theoretical_verification/verify.py`)
  sia la nuova variante a scommessa predicibile (`run_one_betting`, si veda
  §13.1-13.2 della nota per costruzione e dimostrazione), e li confronta in
  modo appaiato (stesso flusso R_1..R_T, stesso seed) sui 10 scenari sintetici
  gia' usati in §7 (IID, CMD-caotica K=1/10/97/997, AR(1)-copula rho=0..0.97).
  Per ogni scenario riporta: copertura (validita'), frazione di repliche in
  cui la disuguaglianza di Ville diretta su K_t(r*) e' superata (controllo
  indipendente della dimostrazione), e la soglia q_hat_T mediana/media
  (proxy di area/efficienza) per entrambe le versioni.
- `results_betting.json` — output completo della run (N_REPS=3000, T=800,
  alpha=delta=0.1, seed=12345), riproducibile con `python3 verify_betting.py`.

Risultato in sintesi: sotto (CMD) (dove la garanzia vale per entrambe le
versioni) la variante betting produce un quantile mediano ~28-29% piu' vicino
al vero quantile di popolazione rispetto alla versione KL/Chernoff originale,
a fronte di una copertura empirica piu' vicina al nominale 1-delta=0.9 (la
versione KL e' invece quasi sempre conservativa al 100%). Sotto violazione di
(CMD) entrambe si rompono, ma la versione betting si rompe prima e piu'
severamente a parita' di intensita' della violazione - il prezzo della sua
maggiore efficienza.

Riproducibilita': nessuna dipendenza esterna oltre numpy (`pip install numpy`).
Tempo di esecuzione: ~13 minuti (10 scenari x 3000 repliche x T=800).

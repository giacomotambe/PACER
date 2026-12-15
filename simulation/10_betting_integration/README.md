# Integrazione BET-TUPAC (§13) con SFM e ATC

- `quantile_tupac_betting.py` — `BettingQuantileTracker`, classe stateful
  domain-agnostic (nessuna assunzione sulla scala di R). Mirror di
  `quantile_from_sorted_pool` ma con stato persistente (lambda dipende dalla
  storia).
- `online_loop_betting.py` — `run_online_betting(...)`, mirror generico di
  `run_online()` (via dependency injection su predict_window/mahalanobis_score/
  ellipse_area, stessa firma in SFM e ATC). Include `warmup_scores_random_order`:
  fix necessario perche' `compute_cal_pools` restituisce pool ORDINATI, che
  violerebbero (CMD) se usati cosi' per il warm-start.
- `sfm_smoke_test.py` / `sfm_smoke_test_results.json` — **eseguito in questa
  sessione** su dati SFM reali gia' precomputati (predictor.pt addestrato,
  nessun retraining, nessuna rigenerazione), scenario k_dep=0 (massima
  dipendenza, il piu' severo). Confronto diretto KL vs BET, 1 passaggio
  (smoke test, non Monte Carlo). Risultato: copertura media KL=0.993,
  BET=0.977 (target nominale 1-delta=0.9, entrambe conservative come atteso
  sotto CMD-violazione forte k_dep=0), area mediana ridotta del 35.6% da BET
  rispetto a KL.
- `atc_integration_template.py` — **NON eseguito**: il progetto `tupac_mpc`
  con i dati ATC reali (`data_raw/atc_*.txt`) non e' presente in questo
  snapshot del vault (`04_cmd_atc/` qui e' solo una copia di archivio).
  Struttura ricalcata sull'originale, pronta all'uso non appena il progetto
  sara' disponibile (aggiustare i `sys.path` se la posizione dei moduli e'
  cambiata).

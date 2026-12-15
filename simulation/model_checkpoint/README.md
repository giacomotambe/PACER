# Checkpoint Social-STGCNN (ATC+ETH/UCY)

- `predictor.pt` — pesi del modello allenato (stesso checkpoint usato per generare `data_raw_atc/scores.npz`: 8 epoche, Adam lr=0.005, hidden_dim=32, obs_len=8, pred_len=12; vedi `results/train_log.json` nel progetto originale, NLL finale ≈1.225).
- `social_stgcnn.py` — definizione dell'architettura (ST-GCNN + TXP-CNN), identica a `00_common/predictor/social_stgcnn.py`, necessaria per caricare il checkpoint.
- `predict_from_checkpoint.py` — script per caricare il checkpoint e generare predizioni, preprocessing incluso (velocità per differenze finite, adiacenza sociale = inverso della distanza): nessuna dipendenza fuori da numpy/torch.

## Uso rapido

```bash
python predict_from_checkpoint.py   # demo sintetica, nessun dato richiesto
```

Come libreria:

```python
from predict_from_checkpoint import load_model, predict

model = load_model("predictor.pt")
# obs_abs: (8, N, 2) posizioni assolute osservate (m) degli N nodi della
# finestra (pedone primario + vicini sociali presenti in tutti gli 8 frame
# osservati); primary_idx: indice del pedone primario in obs_abs
mu_abs, Sigma = predict(model, obs_abs, primary_idx)
# mu_abs: (12,2) traiettoria media predetta, k=1..12
# Sigma:  (12,2,2) covarianza predetta per ciascun k
```

Nota: questo script genera solo (mu, Sigma) dal predittore. Le regioni di predizione calibrate (TUPAC/BET-TUPAC) usano questi output insieme ai quantili q(k) calcolati dalla calibrazione conformale (vedi `00_common/calibration/` nel progetto) — non ricalcolati qui.

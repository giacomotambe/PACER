# Trade-off area/copertura/costo tra strategie di scommessa (BET-TUPAC)

Confronto eseguito su dati SFM reali (stesso stream, stesso predittore, scenario
k_dep=0 — il più severo). Codice: `quantile_tupac_betting_variants.py` (le 4
strategie, trascritte da Appendice B di Waudby-Smith & Ramdas 2020,
`bibliography/Estimating_betting.pdf`) + `tradeoff_betting_variants.py`
(l'esperimento). Risultati: `tradeoff_betting_variants_results.json`.

| Metodo | Copertura | Area mediana | Riduzione vs KL | Tempo [s] |
|---|---|---|---|---|
| KL (originale, §4/§7) | 99.26% | 2.57 | — | 1.44 |
| BET-plugin (già in §13) | 97.98% | 1.65 | **+35.9%** | 11.76 |
| BET-aGRAPA (var. empirica) | 99.88% | 4.78 | −86.2% (peggio del KL) | 11.86 |
| BET-GRAPA (esatto) | 97.92% | 1.66 | **+35.5%** | 12.60 |
| BET-ONS (Algoritmo 1, ONS-m) | 100% | ∞ | non funziona in questo regime | 1.76 |

**Conclusione pratica**: BET-plugin (quello già consegnato in §13/§10) e
BET-GRAPA (la versione esatta — qui economica, ~40 iterazioni di bisezione
per passo, perché a differenza del problema generale del paper qui il
bersaglio m=1-α_win è fisso, non su una griglia) sono sostanzialmente pari
(~35-36% di area in meno, copertura ~98%, costo comparabile) — GRAPA ha il
pregio teorico di essere la soluzione esatta invece di un'approssimazione,
a un costo aggiuntivo modesto. aGRAPA (con la varianza empirica invece
della costante α(1-α) usata dal plugin) e ONS-m, presi letteralmente dalle
formule del paper, **non funzionano bene in questo regime specifico**:
il bersaglio m=1-α_win è qui vicinissimo a 1 (≈0.9917, con H=12 e α=0.1),
un caso limite di media Bernoulli fortemente sbilanciata che il paper non
tara per questo caso d'uso. aGRAPA diventa instabile (la varianza empirica
vicino a 1 è quasi nulla, il rapporto esplode) e produce un'area PEGGIORE
del KL originale; ONS-m con il passo di gradiente calibrato dal paper non
accumula mai λ a sufficienza per far superare la soglia di Ville, quindi
non stringe mai la regione (q sempre infinito).

Non ho approfondito ulteriormente aGRAPA/ONS (richiederebbe ritarare le
costanti per questo regime sbilanciato, un lavoro a sé) perché il vantaggio
pratico migliore al costo più basso è già dato dal plugin/GRAPA — nessuna
delle due aggiunge beneficio reale rispetto a quanto già consegnato.

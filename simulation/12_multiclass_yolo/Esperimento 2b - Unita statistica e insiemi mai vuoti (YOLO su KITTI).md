# Esperimento 2b — Unità statistica e insiemi mai vuoti (YOLO su KITTI)

Estensione dell'[[Claude outputs/pacer-tupac-code/12_multiclass_yolo/Esperimento 2 - Calibrazione classificatore YOLO su KITTI]] (livello 1 di PACER su YOLOv8n, KITTI tracking). Sessione 2026-10-08. Due modifiche:

- **Modifica 1, unità statistica.** Nell'Esp. 2 ogni detection è un campione. Qui si confronta con uno score per traccia (**track-max**, **track-mean**) e con una detection per traccia ogni N frame (**thin-10**, **thin-30**).
- **Modifica 5, insiemi mai vuoti.** Se l'insieme PACER-LAC è vuoto, si aggiunge la classe argmax.

**Codice**: `Claude outputs/pacer-tupac-code/12_multiclass_yolo/exp2b_units.py` (unità, calibrazione online, diagnostica CMD) e `exp2b_report.py` (tabella finale e figure). Riusano `results/exp1_yolo_detections.csv` dell'Esp. 2, senza nuova inferenza. Lo stimatore `00_common/calibration/quantile_tupac.py` è **invariato**: `quantile_from_sorted_pool(bound="kl")`, $h(t)=1/(t(t+1))$, $\delta_c=0.1$. **Dati** in `results/exp2b_*.csv`: `summary`, `perclass`, `cmd`, `cmd_effect`, `final_table`, `margins`, `violation_depth`, più `exp2b_units_info.json` e `exp2b_units.log`. La baseline ricalcolata riproduce esattamente i numeri dell'Esp. 2 (es. P(viol) = 0.420 / 0.425 per A, $\alpha_c$ = 0.05).

## In breve

1. **Con ogni unità diversa dalla detection, PACER-LAC rispetta la garanzia.** P(viol) pool = 0 in tutte le 24 celle (4 varianti di stream × 3 $\alpha_c$ × 2 varianti di classi). P(viol) boot ≤ 0.065, il massimo è thin-10, A, $\alpha_c$ = 0.05. Nella baseline era 0.42 / 0.15 / 0.105 per A. **L'ipotesi è confermata** sul criterio P(viol) ≤ $\delta_c$.
2. **Il meccanismo però non è che l'eterogeneità tra sequenze sparisca.** La sua misura d'effetto, la V di Cramér, resta 0.21-0.33 nella variante A con tutte le unità (0.23 nella baseline). Cambia il numero di campioni che PACER conta: con n ≈ 800-3800 invece di ≈ 30 000, il margine KL sopra $1-\alpha_c$ è 2.5-5 volte più largo e assorbe l'eterogeneità. Il risultato è coerente con l'idea che il margine debba riflettere l'informazione effettiva, ma il costo è la conservatività: miscov tra 0.004 e 0.10, sotto $\alpha_c$, e insiemi più grandi a $\alpha_c$ = 0.05.
3. **Burn-in.** Con le tracce ($n_0$ = 150) il quantile resta $+\infty$ per **199 dei 670 passi** a $\alpha_c$ = 0.05, cioè il 30% dello stream: in quei passi l'insieme è l'intero $\mathcal C$. È il motivo principale della size 2.42 (track-max) e 1.78 (track-mean). A $\alpha_c$ = 0.10 i passi con $+\infty$ sono 3; con thin-30 a 0.05 sono 20.
4. **La dipendenza resta.** CMD è rifiutata in tutte le 10 combinazioni: test A2 con p < 1/300, autocorrelazione di lag 1 sopra la banda (0.10-0.22). Il thinning elimina invece la dipendenza *dentro* la traccia al livello operativo: Ville C2 per traccia scende da 0.25-0.32 (baseline) a 0.003-0.028, sotto il nominale 0.1.
5. **Gli insiemi mai vuoti non peggiorano mai la miscov**, verificato in tutte le 30 righe: media, massimo sui seed e miscov dei ciclisti. P(viol) resta identica per costruzione. La miscov scende al tasso di errore di argmax: 0.026-0.029 in A, ≤ 0.001 in B. La size sale a circa 1.00. **Per i ciclisti cambia poco** (baseline: 0.878 → 0.851), perché l'argmax di un ciclista confuso è "pedone": aggiungerlo non lo copre.

## Setup

Stesso setup dell'Esp. 2:
- **Popolazione:** detection TP con TAU_DET = 0.25.
- **Split per sequenza:** calibrazione su 0001, 0015, 0016, 0017; test sulle altre 17.
- **Stream:** ordine tra sequenze permutato con `default_rng(seed)`, seed 0-199. Lag 0.
- **Classi:** varianti A (pedone / ciclista / veicolo) e B (vru / veicolo).
- **Score:** solo **LAC**; APS è escluso perché degenere (vedi Esp. 2).
- $\alpha_c \in \{0.05, 0.10, 0.15\}$, $\delta_c$ = 0.1.
- **$F_s$ "pool":** CDF empirica degli score delle unità delle 21 sequenze.
- **$F_s$ "boot":** bootstrap delle 21 sequenze, rng(99 999), uno per seed.

**Unità dello stream** (lo stesso tipo di unità vale per $D_{cal}$, per lo stream e per $F_s$):

| stream | campione | score della classe candidata $c$ | ordine nello stream (dentro la sequenza) |
|---|---|---|---|
| baseline | una detection TP | $1-\kappa_c$ | frame, poi indice di detection |
| track-max | una traccia GT-associata | $\max_t (1-\kappa_{c,t})$ sulle detection TP della traccia | frame di fine traccia, poi track_id |
| track-mean | una traccia GT-associata | $\text{media}_t (1-\kappa_{c,t})$ | come track-max |
| thin-N (N = 10, 30) | una detection per traccia ogni ≥ N frame | $1-\kappa_c$ | frame, poi indice di detection |

**Numero di unità:**

| stream | $n_0$ (pedone / ciclista / veicolo) | T stream (pedone / ciclista / veicolo) |
|---|---|---|
| baseline | 5 929 (2 353 / 250 / 3 326) | 23 826 (4 862 / 731 / 18 233) |
| track-max, track-mean | **150** (37 / 11 / 102) | **670** (124 / 25 / 521) |
| thin-10 | 755 (307 / 40 / 408) | 3 047 (662 / 91 / 2 294) |
| thin-30 | 329 (124 / 21 / 184) | 1 296 (273 / 43 / 980) |

Le tracce TP in totale sono 820, tutte con classe GT costante. La lunghezza mediana di una traccia è 24 detection TP (p10-p90: 6-74).

**Burn-in di PACER.** Con $h(t)=1/(t(t+1))$ e $\delta_c$ = 0.1, `quantile_from_sorted_pool` restituisce un valore finito solo da **s = 349** ($\alpha_c$ = 0.05), **s = 153** (0.10) e **s = 93** (0.15). Le conseguenze:

| stream | passi con q = +∞, $\alpha_c$ = 0.05 | 0.10 | 0.15 |
|---|---|---|---|
| baseline | 0 | 0 | 0 |
| track-max, track-mean | **199 / 670** | 3 / 670 | 0 |
| thin-10 | 0 | 0 | 0 |
| thin-30 | 20 / 1 296 | 0 | 0 |

Non è stato fatto nulla per accorciare il burn-in: $h$ e $\delta_c$ sono rimasti invariati. Nei passi con q = +∞ l'insieme è tutto $\mathcal C$, la copertura è banale e $F_s(q)=1$.

### Scelte non da spec

| scelta | valore |
|---|---|
| traccia | (sequenza, track_id GT), ristretta alle detection **TP**. Le tracce senza TP non entrano nello stream: sono falsi negativi, fuori dalla garanzia |
| fine traccia | frame dell'**ultima detection TP** (non l'ultimo frame del GT): è l'istante in cui lo score aggregato è noto. A parità di frame, ordine per track_id |
| insieme a livello traccia | $\{c : s_c(\text{traccia}) \le q\}$ con $s_c$ aggregato come lo score vero |
| thin-N | prima detection TP della traccia, poi la prima con frame ≥ ultimo frame tenuto + N (N = 10 → 1 s, N = 30 → 3 s). La regola si applica **anche a $D_{cal}$** |
| argmax per "mai vuoti" | argmax di $\kappa_{agg} = 1 - s_c$ aggregato: track-max → $\min_t \kappa_{c,t}$; track-mean → media; detection → $\kappa$ |
| statico | split-CP sullo stesso tipo di unità, riportato come riferimento (in `exp2b_summary.csv`), senza "mai vuoti" |
| CMD, stream | ordine del seed 0, soglie dalle unità di $D_{cal}$ |
| CMD, test A2 | R² delle feature $\mathcal F_{s-1}$-misurabili (lag 1-3, media e std degli ultimi 5, t/T) contro un nullo con permutazione delle unità, 300 permutazioni |
| CMD, test C2 | Ville al livello operativo: soglia = quantile 0.90 di $D_{cal}$, $\hat p$ = 0.9, alternativa q = 0.7. Raggruppato **per traccia** (solo baseline e thin: con track-max/mean c'è un solo campione per traccia) e **per sequenza** (tutte le varianti) |
| CMD, test D | χ² di omogeneità tra le 21 sequenze della quota di unità con score > $q_{pop}(1-a)$, a = 0.05 e 0.10. **p-value Monte Carlo** (2000 permutazioni delle etichette di sequenza), perché con poche tracce per sequenza l'approssimazione χ² non vale. In più la **V di Cramér** $\sqrt{\chi^2/n}$, perché il χ² cresce con n e non è confrontabile tra stream di lunghezza diversa |

## Tabella finale

Colonne: P(viol) pool / boot, miscov marginale, size media, frazione di insiemi vuoti (cioè gli insiemi su cui la regola "mai vuoti" interviene), miscov condizionata alla classe vera ciclista (A) o vru (B). Le colonne "NE" sono le stesse metriche con gli insiemi mai vuoti. P(viol) NE è identica a P(viol) in tutte le righe, per costruzione.

**Variante A (3 classi)**

| stream | $\alpha_c$ | P(viol) pool/boot | miscov | size | vuoti | miscov ciclista | NE miscov | NE size | NE miscov ciclista |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.05 | **0.420/0.425** | 0.0389 | 0.991 | 0.013 | 0.834 | 0.0262 | 1.004 | 0.833 |
| baseline | 0.10 | **0.150/0.300** | 0.0834 | 0.941 | 0.059 | 0.868 | 0.0268 | 1.000 | 0.851 |
| baseline | 0.15 | **0.105/0.275** | 0.1304 | 0.892 | 0.108 | 0.878 | 0.0269 | 1.000 | 0.851 |
| track-max | 0.05 | 0.000/0.000 | 0.0079 | 2.417 | 0.002 | 0.211 | 0.0079 | 2.420 | 0.211 |
| track-max | 0.10 | 0.000/0.000 | 0.0276 | 1.312 | 0.012 | 0.654 | 0.0199 | 1.324 | 0.534 |
| track-max | 0.15 | 0.000/0.005 | 0.0541 | 1.022 | 0.037 | 0.846 | 0.0240 | 1.059 | 0.642 |
| track-mean | 0.05 | 0.000/0.000 | 0.0044 | 1.783 | 0.000 | 0.118 | 0.0044 | 1.783 | 0.118 |
| track-mean | 0.10 | 0.000/0.000 | 0.0262 | 1.071 | 0.004 | 0.647 | 0.0230 | 1.075 | 0.617 |
| track-mean | 0.15 | 0.000/0.000 | 0.0537 | 0.981 | 0.027 | 0.839 | 0.0290 | 1.009 | 0.777 |
| thin-10 | 0.05 | 0.000/0.065 | 0.0197 | 1.190 | 0.001 | 0.622 | 0.0191 | 1.191 | 0.622 |
| thin-10 | 0.10 | 0.000/0.010 | 0.0617 | 0.964 | 0.037 | 0.850 | 0.0263 | 1.001 | 0.850 |
| thin-10 | 0.15 | 0.000/0.000 | 0.1042 | 0.920 | 0.080 | 0.857 | 0.0266 | 1.000 | 0.857 |
| thin-30 | 0.05 | 0.000/0.005 | 0.0094 | 1.709 | 0.000 | 0.285 | 0.0094 | 1.709 | 0.285 |
| thin-30 | 0.10 | 0.000/0.000 | 0.0390 | 1.061 | 0.016 | 0.732 | 0.0248 | 1.076 | 0.732 |
| thin-30 | 0.15 | 0.000/0.000 | 0.0840 | 0.942 | 0.059 | 0.833 | 0.0284 | 1.001 | 0.833 |

**Variante B (2 classi)**

| stream | $\alpha_c$ | P(viol) pool/boot | miscov | size | vuoti | miscov vru | NE miscov | NE size | NE miscov vru |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.05 | 0.000/0.005 | 0.0390 | 0.961 | 0.039 | 0.040 | 0.0005 | 1.000 | 0.001 |
| baseline | 0.10 | 0.000/0.050 | 0.0827 | 0.918 | 0.082 | 0.088 | 0.0005 | 1.000 | 0.001 |
| baseline | 0.15 | 0.000/0.080 | 0.1318 | 0.869 | 0.131 | 0.130 | 0.0006 | 1.000 | 0.001 |
| track-max | 0.05 | 0.000/0.000 | 0.0079 | 1.292 | 0.008 | 0.010 | 0.0000 | 1.299 | 0.000 |
| track-max | 0.10 | 0.000/0.000 | 0.0365 | 0.968 | 0.037 | 0.053 | 0.0000 | 1.004 | 0.000 |
| track-max | 0.15 | 0.000/0.000 | 0.0710 | 0.929 | 0.071 | 0.085 | 0.0000 | 1.000 | 0.000 |
| track-mean | 0.05 | 0.000/0.000 | 0.0042 | 1.293 | 0.004 | 0.006 | 0.0000 | 1.297 | 0.000 |
| track-mean | 0.10 | 0.000/0.000 | 0.0248 | 0.980 | 0.025 | 0.016 | 0.0000 | 1.004 | 0.000 |
| track-mean | 0.15 | 0.000/0.000 | 0.0583 | 0.942 | 0.058 | 0.048 | 0.0000 | 1.000 | 0.000 |
| thin-10 | 0.05 | 0.000/0.000 | 0.0282 | 0.973 | 0.028 | 0.031 | 0.0010 | 1.000 | 0.000 |
| thin-10 | 0.10 | 0.000/0.000 | 0.0681 | 0.933 | 0.067 | 0.066 | 0.0010 | 1.000 | 0.000 |
| thin-10 | 0.15 | 0.000/0.000 | 0.1083 | 0.893 | 0.108 | 0.106 | 0.0010 | 1.000 | 0.000 |
| thin-30 | 0.05 | 0.000/0.000 | 0.0164 | 1.000 | 0.016 | 0.014 | 0.0007 | 1.016 | 0.000 |
| thin-30 | 0.10 | 0.000/0.000 | 0.0567 | 0.944 | 0.057 | 0.053 | 0.0008 | 1.001 | 0.000 |
| thin-30 | 0.15 | 0.000/0.000 | 0.0970 | 0.904 | 0.097 | 0.080 | 0.0008 | 1.001 | 0.000 |

La miscov massima sui 200 seed, la distribuzione completa delle size (frazioni con 0/1/2/3 classi), lo statico e la miscov/size per ogni classe vera sono in `results/exp2b_summary.csv` e `results/exp2b_perclass.csv`. Versione markdown della tabella: `results/exp2b_final_table.md`.

![[exp2b_pviol.png]]

![[exp2b_nonempty.png]]

## Modifica 1: interpretazione

**P(viol).** La garanzia torna con tutte le unità alternative (figura sopra). Nella variante B era già rispettata con la baseline (pool 0, boot ≤ 0.08) e resta a 0 ovunque.

**Perché torna: il margine di PACER.** A parità di $\alpha_c$ e $\delta_c$, il livello effettivo $k(s)/s$ scelto dallo stimatore supera $1-\alpha_c$ di un margine che dipende solo da $s$:

| stream | s di fine stream | margine $k(s)/s-(1-\alpha_c)$ a fine stream: $\alpha_c$ = 0.05 / 0.10 / 0.15 | all'inizio ($s=n_0$) |
|---|---|---|---|
| baseline | 29 754 | +0.008 / +0.012 / +0.014 | +0.017 / +0.024 / +0.029 |
| thin-10 | 3 801 | +0.021 / +0.029 / +0.035 | +0.039 / +0.056 / +0.069 |
| thin-30 | 1 624 | +0.029 / +0.042 / +0.050 | +∞ / +0.079 / +0.095 |
| track-max/mean | 819 | +0.038 / +0.055 / +0.067 | +∞ / +∞ / +0.130 |

Una violazione avviene quando il pool (calibrazione + prefisso dello stream) è più "facile" della popolazione di più del margine. Nella baseline A le violazioni sono poco profonde: nei seed che violano, $F_s(\hat q_t)$ scende sotto $1-\alpha_c$ al massimo di 0.0030 / 0.0025 / 0.0019 in mediana (massimo 0.0084 / 0.0052 / 0.0039) per $\alpha_c$ = 0.05 / 0.10 / 0.15 (`results/exp2b_violation_depth.csv`). Lo scarto pool-popolazione che le produce è quindi dell'ordine di margine + profondità ≈ 0.01-0.02. È più del margine della baseline (0.008-0.029), ma meno di quello delle altre unità per gran parte dello stream (0.021-0.13, e +∞ durante il burn-in). È un ragionamento di ordini di grandezza: lo scarto pool-popolazione non è stato misurato direttamente per le altre unità.

**L'eterogeneità tra sequenze, invece, non diminuisce** (test D, $a$ = 0.05):

| stream | var. | n unità | χ² | p (MC) | **V di Cramér** | quota di coda per sequenza (min-max) |
|---|---|---|---|---|---|---|
| baseline | A | 29 755 | 1 514 | 0.0005 | **0.226** | 0.017-0.265 |
| track-max | A | 820 | 89.9 | 0.0005 | **0.331** | 0.000-0.273 |
| track-mean | A | 820 | 74.3 | 0.0005 | **0.301** | 0.000-0.250 |
| thin-10 | A | 3 802 | 173.4 | 0.0005 | **0.214** | 0.010-0.257 |
| thin-30 | A | 1 625 | 81.6 | 0.0005 | **0.224** | 0.000-0.219 |
| baseline | B | 29 755 | 116.4 | 0.0005 | 0.063 | 0.025-0.099 |
| track-max | B | 820 | 48.7 | 0.0025 | 0.244 | 0.000-0.267 |
| track-mean | B | 820 | 40.6 | 0.0115 | 0.223 | 0.000-0.500 |
| thin-10 | B | 3 802 | 23.0 | 0.287 | 0.078 | 0.015-0.133 |
| thin-30 | B | 1 625 | 24.1 | 0.228 | 0.122 | 0.000-0.200 |

Il χ² scende di 10-20 volte, ma solo perché $n$ scende: la V di Cramér di A resta 0.21-0.33. L'eterogeneità dovuta ai ciclisti confusi (sequenze 0000, 0013) c'è con qualunque unità. Con le tracce la V **sale**; una spiegazione plausibile, non verificata, è che in sequenze con poche tracce la quota per sequenza oscilli di più (anche per puro rumore campionario). Nella variante B con thinning l'omogeneità non è rifiutata (p = 0.23-0.29).

**Lettura.** Cambiare unità rende il numero di campioni contati da PACER più vicino all'informazione effettiva, e quindi il margine più onesto. È questo che ripristina la garanzia. La dipendenza e l'eterogeneità restano. Il prezzo è la conservatività:
- miscov sotto $\alpha_c$: con le tracce 0.004-0.071 contro un target di 0.05-0.15;
- size più grandi a $\alpha_c$ = 0.05: 2.42 / 1.78 / 1.19 / 1.71 contro 0.99;
- burn-in lungo con le tracce.

**Ciclisti.** A $\alpha_c$ = 0.05 la miscov dei ciclisti scende molto (0.83 → 0.12-0.62), ma per conservatività e burn-in (insiemi pieni), non perché il metodo "veda" i ciclisti. A $\alpha_c$ = 0.15 torna a 0.83-0.86 per tutte le unità.

**Dipendenza (CMD):**

| stream | var. | A2: R² continuo (p) | B: lag 1 (banda) | lag fuori banda (su 5) | C2 per traccia | C2 per sequenza |
|---|---|---|---|---|---|---|
| baseline | A | 0.125 (0.000) | +0.295 (0.013) | 5 | 0.250 | 0.235 |
| track-max | A | 0.044 (0.000) | +0.155 (0.077) | 3 | — | 0.059 |
| track-mean | A | 0.087 (0.000) | +0.224 (0.077) | 4 | — | 0.000 |
| thin-10 | A | 0.039 (0.000) | +0.120 (0.036) | 5 | **0.028** | 0.176 |
| thin-30 | A | 0.033 (0.000) | +0.128 (0.056) | 5 | **0.007** | 0.118 |
| baseline | B | 0.127 (0.000) | +0.302 (0.013) | 4 | 0.317 | 0.235 |
| track-max | B | 0.033 (0.000) | +0.150 (0.077) | 2 | — | 0.294 |
| track-mean | B | 0.097 (0.000) | +0.220 (0.077) | 4 | — | 0.118 |
| thin-10 | B | 0.024 (0.000) | +0.102 (0.036) | 5 | **0.023** | 0.118 |
| thin-30 | B | 0.031 (0.000) | +0.140 (0.056) | 4 | **0.003** | 0.176 |

- **CMD resta rifiutata con tutte le unità.** Il p-value di A2 è sotto 1/300 ovunque e l'autocorrelazione di lag 1 è sempre fuori banda. Con le tracce la dipendenza residua viene probabilmente da tracce vicine nel tempo nella stessa sequenza (stessa scena e illuminazione, oggetti che si incrociano): ipotesi non verificata.
- **Il thinning toglie la dipendenza dentro la traccia al livello operativo**: C2 per traccia passa da 0.25-0.32 a 0.003-0.028, sotto il nominale. Non toglie quella tra tracce della stessa sequenza.
- **C2 per sequenza è poco informativo**: le sequenze di test sono solo 17, quindi la risoluzione è 1/17 ≈ 0.06.

![[exp2b_cmd.png]]

## Modifica 5: insiemi mai vuoti

**Nota teorica.** Se $C_t \subseteq C'_t$, allora $S_t \in C_t \Rightarrow S_t \in C'_t$: aggiungere elementi a un insieme conformal non può ridurre la copertura. La garanzia di PACER, $P(\exists t: F_s(\hat q_t) < 1-\alpha_c) \le \delta_c$, riguarda il quantile $\hat q_t$, che la regola non cambia. Quindi:
- P(viol) è identica (verificato: uguale in tutte le 30 righe);
- la copertura istante per istante può solo salire.

**Verifica empirica:** NE miscov ≤ miscov, NE miscov massima sui seed ≤ miscov massima, NE miscov ciclista/vru ≤ miscov ciclista/vru, in **tutte** le 30 righe (5 stream × 3 $\alpha_c$ × 2 varianti).

**Effetti:**
- **Frazione di insiemi vuoti** su cui la regola interviene:
  - baseline: 1.3% / 5.9% / 10.8% (A) e 3.9% / 8.2% / 13.1% (B);
  - con le altre unità: da 0 a 10.8%, più alta a $\alpha_c$ grande.
- **Miscov marginale.** Scende fino al tasso di errore di argmax: in A circa 0.026-0.029 (argmax 0.027), in B ≤ 0.001. Gli insiemi vuoti erano quasi sempre detection con argmax corretto ma confidenza bassa (YOLO è sotto-confidente): nel seed 0 della baseline A l'argmax degli insiemi vuoti è corretto nel 95.4% / 95.3% / 96.1% dei casi per $\alpha_c$ = 0.05 / 0.10 / 0.15 (`results/exp2b_violation_depth.csv`).
- **Size.** Sale a circa 1.00, perché gli insiemi multipli sono rari. Con LAC + mai vuoti, per $\alpha_c \ge 0.10$ l'insieme coincide quasi sempre con {argmax}: la calibrazione decide solo i pochi casi con 2 classi.
- **Ciclisti.** Cambia poco: baseline 0.878 → 0.851 a $\alpha_c$ = 0.15, cioè il tasso di errore di argmax sui ciclisti. L'eccezione sono le tracce: track-max a 0.15 va da 0.846 a 0.642. Il caso tipico dell'errore (ciclista visto come `person`) ha $\kappa(\text{pedone})$ alto e quindi un insieme non vuoto = {pedone}: la regola non interviene.

## Limiti

- **track-max/mean non sono utilizzabili online come sono.** Lo score e l'insieme di una traccia si conoscono solo a fine traccia. Qui servono come diagnostica dell'unità statistica. Una versione online dovrebbe usare il quantile calibrato sulle tracce per insiemi a livello di detection, ma la garanzia riguarderebbe un'altra quantità: con track-max, la copertura del caso peggiore della traccia.
- **thin-N misura la copertura solo sulle detection tenute.** In un uso reale si calibrerebbe sullo stream sfoltito e si applicherebbe $\hat q_t$ a tutte le detection: non è stato misurato.
- **Pochi campioni:** 150 tracce di calibrazione (11 ciclisti), 670 nello stream (25 ciclisti). La miscov per ciclista con le tracce si basa su 25 tracce e il riferimento "boot" è rumoroso.
- **Conservatività vs garanzia.** P(viol) = 0 con miscov molto sotto $\alpha_c$ indica che il ripristino viene dal margine, non da una migliore aderenza alle ipotesi. Non è stata trovata un'unità che renda le sequenze scambiabili nella variante A.
- **Split fisso** come nell'Esp. 2: una sola scelta di $D_{cal}$, nessuna sensibilità.
- **Scelte da verificare:** fine traccia (ultima TP, non ultimo frame GT), thinning applicato anche a $D_{cal}$, argmax aggregato per le tracce. Non è stata fatta un'analisi di sensibilità su queste scelte.

## Possibili passi successivi

- **Uso online con il thinning:** quantile da thin-N, insiemi su tutte le detection. Misurare la copertura e P(viol) a livello di detection.
- **PACER Mondrian per classe**, per i ciclisti. Né il cambio di unità né la regola mai vuoti risolvono la loro miscov (≈ 0.85 a $\alpha_c$ = 0.15).
- **Sensibilità a $D_{cal}$**: più split per sequenza, o validazione incrociata per sequenza.

Collegamenti: [[Claude outputs/pacer-tupac-code/12_multiclass_yolo/Esperimento 2 - Calibrazione classificatore YOLO su KITTI]], [[Esperimento 1 - Calibrazione classificatore multi-classe (sintetico)]], [[Spec Implementazione Esperimento YOLO (livello 1 su dati reali)]], [[Dimostrazione TUPAC sotto dipendenza a martingala (CMD)]], [[Idea e Analisi Letteratura|PACER]].

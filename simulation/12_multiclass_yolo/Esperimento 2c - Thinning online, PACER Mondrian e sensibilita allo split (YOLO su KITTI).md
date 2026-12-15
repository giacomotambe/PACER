# Esperimento 2c — Thinning online, PACER Mondrian e sensibilità allo split (YOLO su KITTI)

Terza estensione del livello 1 di PACER su YOLOv8n e KITTI tracking, dopo l'[[Claude outputs/pacer-tupac-code/12_multiclass_yolo/Esperimento 2 - Calibrazione classificatore YOLO su KITTI]] e l'[[Claude outputs/pacer-tupac-code/12_multiclass_yolo/Esperimento 2b - Unita statistica e insiemi mai vuoti (YOLO su KITTI)]]. Sessione 2026-10-08. Tre parti:

1. **Thinning online**: il quantile si calibra sullo stream sfoltito (thin-N), ma si applica a *tutte* le detection.
2. **PACER Mondrian per classe vera**: un pool e un quantile per ogni classe.
3. **Sensibilità allo split di calibrazione**: 30 split casuali per sequenza.

**Codice** in `Claude outputs/pacer-tupac-code/12_multiclass_yolo/`:
- `exp2c_online_thin.py` (Parte 1, più la tabella dei ranghi `rank_table` usata da tutte le parti);
- `exp2c_mondrian.py` (Parte 2);
- `exp2c_split_sensitivity.py` (Parte 3);
- `exp2c_report.py` (tabelle e figure).

Riusano `results/exp1_yolo_detections.csv`, senza nuova inferenza, e le funzioni di `exp2b_units.py`. Lo stimatore `00_common/calibration/quantile_tupac.py` è **invariato**: `quantile_from_sorted_pool(bound="kl")`, $h(t)=1/(t(t+1))$. **Dati**: `results/exp2c_*.csv|md` e i log.

**Scelte mantenute dall'Esp. 2b**: TAU_DET = 0.25, score LAC, varianti di classi A (pedone / ciclista / veicolo) e B (vru / veicolo), $\alpha_c \in \{0.05, 0.10, 0.15\}$, $\delta_c$ = 0.1, lag 0. Split fisso di calibrazione 0001, 0015, 0016, 0017 (tranne nella Parte 3). Seed 0-199 per le permutazioni dello stream (30 nella Parte 3). F_s "pool" e "boot" costruite come nell'Esp. 2b (bootstrap delle 21 sequenze, rng 99 999).

**Implementazione del quantile.** Il rango scelto da `quantile_from_sorted_pool` dipende solo da $(s,\alpha,\delta)$. `rank_table` lo calcola una volta per $s$ = 1…29 760, chiamando la funzione invariata su un pool fittizio $[1..s]$. Il risultato è identico a `pacer_ranks` dell'Esp. 2b (verificato sulla baseline A, $\alpha_c$ = 0.05).

## In breve

1. **Thinning online: la garanzia regge a livello di detection.** Calibrando con thin-10 o thin-30 e applicando $\hat q_t$ a tutte le 23 826 detection TP dello stream, P(viol) = 0 con F_s di tutte le detection (pool) e ≤ 0.020 con il bootstrap. Era 0.42 / 0.15 / 0.105 per la baseline A. La miscov su tutte le detection è **più bassa** che sulle sole tenute: 0.060 contro 0.104 (thin-10, A, $\alpha_c$ = 0.15). Le detection tenute sono le più difficili, soprattutto la prima di ogni traccia. Il thinning online è quindi conservativo a livello di detection.
2. **PACER Mondrian copre i ciclisti, ma con la baseline viola la garanzia per i ciclisti.** Con unità baseline la miscov condizionata ai ciclisti scende da 0.83-0.88 a 0.014 / 0.063 / 0.117 ($\alpha_c$ = 0.05 / 0.10 / 0.15), cioè sotto $\alpha_c$ in media. Però **P(viol)$_{ciclista}$ = 0.47 / 0.51** a $\alpha_c$ = 0.10 / 0.15, **sopra $\delta_c$**, anche con il budget più severo $\delta_c/3$ (0.445 / 0.47). Causa: i 250 ciclisti di calibrazione (11 tracce) sono più facili della popolazione. Il loro quantile 0.90 copre solo il 79% dei ciclisti. A $\alpha_c$ = 0.05 non c'è violazione, ma il quantile dei ciclisti resta $+\infty$ per 4 912-5 137 passi su 23 826.
3. **Mondrian con thin-10: garanzia rispettata, ma senza mai calibrare i ciclisti.** Con 40 ciclisti in calibrazione e 91 nello stream, il quantile dei ciclisti resta **$+\infty$ per tutto lo stream** a $\alpha_c$ = 0.05 e 0.10. Servirebbero 309 e 113 campioni in più. "Ciclista" è quindi sempre nell'insieme: miscov dei ciclisti ≈ 0, size ≈ 1.9-2.3.
4. **Lo split fisso dell'Esp. 2 è rappresentativo, un po' sfavorevole.** Sui 30 split casuali, PACER-LAC baseline A ha P(viol) medio 0.28 / 0.14 / 0.13. Lo split fisso (0.40 / 0.20 / 0.13 a 30 seed) sta all'80° percentile. P(viol) > $\delta_c$ nel 77% / 50% / 33% degli split. **Con thin-10, P(viol) pool = 0 in tutti i 30 split**, per entrambe le varianti e tutti gli $\alpha_c$. La variante B baseline viola in pochi split (3-7%), ma con P(viol) = 1 in uno (0000, 0007, 0010, 0015).
5. **Le violazioni dipendono dalla composizione di D_cal.** La correlazione tra P(viol) e numero di ciclisti in calibrazione è −0.76 (A, baseline, $\alpha_c$ = 0.05). Mettere in calibrazione 0019 o 0013 (molti ciclisti sbagliati) abbassa P(viol) di 0.15-0.18. Mettere 0007, 0001 o 0015 (sequenze facili) lo alza di 0.16-0.31. La 0000 da sola ha effetto quasi nullo (+0.001), ma è in calibrazione in soli 4 split.

## Parte 1 — Thinning online

**Setup.**
- Il quantile $\hat q_t$ si aggiorna solo con le detection tenute dalla regola thin-N (regola dell'Esp. 2b, applicata anche a $D_{cal}$: $n_0$ = 755 con N = 10, 329 con N = 30).
- L'insieme $\{c : s_c(x) \le \hat q_t\}$ si calcola per **ogni** detection TP dello stream: T = 23 826, di cui 3 047 (N = 10) o 1 296 (N = 30) aggiornano il pool.
- P(viol) "all" usa F_s di tutte le detection TP delle 21 sequenze (pool) e il bootstrap per sequenza (boot).
- P(viol) "thinref" usa F_s delle sole detection tenute, come nell'Esp. 2b, per separare l'effetto del riferimento: è 0 nel pool ovunque.

**Scelta non da spec.** Le detection si processano una alla volta nell'ordine dello stream (frame, poi indice di detection). Ognuna usa il $\hat q_t$ corrente; se è tenuta, il suo score entra nel pool dopo il passo. Una detection dello stesso frame che viene dopo una tenuta vede quindi il quantile già aggiornato.

Celle: P(viol) pool/boot; miscov e miscov massima sui 200 seed; size; frazione di insiemi vuoti; miscov dei ciclisti (A) o vru (B); le stesse con la regola "mai vuoti" (NE). Per le righe "solo tenute (2b)" P(viol) e miscov si riferiscono alle detection tenute.

| var. | $\alpha_c$ | stream | P(viol) | miscov | max | size | vuoti | miscov cicl./vru | NE miscov | NE size | NE cicl./vru |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 0.05 | baseline (tutte, 2b) | **0.420/0.425** | 0.0389 | 0.0500 | 0.991 | 0.013 | 0.834 | 0.0262 | 1.004 | 0.833 |
| A | 0.05 | thin-10 solo tenute (2b) | 0.000/0.065 | 0.0197 | 0.0331 | 1.190 | 0.001 | 0.622 | 0.0191 | 1.191 | 0.622 |
| A | 0.05 | **thin-10 online (tutte)** | **0.000/0.020** | 0.0201 | 0.0290 | 1.154 | 0.000 | 0.636 | 0.0199 | 1.154 | 0.636 |
| A | 0.05 | thin-30 solo tenute (2b) | 0.000/0.005 | 0.0094 | 0.0201 | 1.709 | 0.000 | 0.285 | 0.0094 | 1.709 | 0.285 |
| A | 0.05 | **thin-30 online (tutte)** | **0.000/0.000** | 0.0121 | 0.0197 | 1.543 | 0.000 | 0.389 | 0.0121 | 1.543 | 0.389 |
| A | 0.10 | baseline (tutte, 2b) | **0.150/0.300** | 0.0834 | 0.0954 | 0.941 | 0.059 | 0.868 | 0.0268 | 1.000 | 0.851 |
| A | 0.10 | thin-10 solo tenute (2b) | 0.000/0.010 | 0.0617 | 0.0748 | 0.964 | 0.037 | 0.850 | 0.0263 | 1.001 | 0.850 |
| A | 0.10 | **thin-10 online (tutte)** | **0.000/0.000** | 0.0403 | 0.0460 | 0.987 | 0.014 | 0.844 | 0.0266 | 1.001 | 0.843 |
| A | 0.10 | thin-30 solo tenute (2b) | 0.000/0.000 | 0.0390 | 0.0548 | 1.061 | 0.016 | 0.732 | 0.0248 | 1.076 | 0.732 |
| A | 0.10 | **thin-30 online (tutte)** | **0.000/0.000** | 0.0277 | 0.0332 | 1.042 | 0.004 | 0.771 | 0.0242 | 1.046 | 0.771 |
| A | 0.15 | baseline (tutte, 2b) | **0.105/0.275** | 0.1304 | 0.1440 | 0.892 | 0.108 | 0.878 | 0.0269 | 1.000 | 0.851 |
| A | 0.15 | thin-10 solo tenute (2b) | 0.000/0.000 | 0.1042 | 0.1155 | 0.920 | 0.080 | 0.857 | 0.0266 | 1.000 | 0.857 |
| A | 0.15 | **thin-10 online (tutte)** | **0.000/0.000** | 0.0596 | 0.0647 | 0.966 | 0.034 | 0.859 | 0.0268 | 1.000 | 0.851 |
| A | 0.15 | thin-30 solo tenute (2b) | 0.000/0.000 | 0.0840 | 0.1011 | 0.942 | 0.059 | 0.833 | 0.0284 | 1.001 | 0.833 |
| A | 0.15 | **thin-30 online (tutte)** | **0.000/0.000** | 0.0403 | 0.0447 | 0.986 | 0.014 | 0.846 | 0.0266 | 1.000 | 0.845 |
| B | 0.05 | baseline (tutte, 2b) | 0.000/0.005 | 0.0390 | 0.0413 | 0.961 | 0.039 | 0.040 | 0.0005 | 1.000 | 0.001 |
| B | 0.05 | thin-10 online (tutte) | 0.000/0.000 | 0.0109 | 0.0120 | 0.990 | 0.011 | 0.010 | 0.0005 | 1.000 | 0.001 |
| B | 0.05 | thin-30 online (tutte) | 0.000/0.000 | 0.0043 | 0.0054 | 1.009 | 0.004 | 0.004 | 0.0005 | 1.013 | 0.001 |
| B | 0.10 | baseline (tutte, 2b) | 0.000/0.050 | 0.0827 | 0.0870 | 0.918 | 0.082 | 0.088 | 0.0005 | 1.000 | 0.001 |
| B | 0.10 | thin-10 online (tutte) | 0.000/0.000 | 0.0283 | 0.0303 | 0.972 | 0.028 | 0.029 | 0.0005 | 1.000 | 0.001 |
| B | 0.10 | thin-30 online (tutte) | 0.000/0.000 | 0.0141 | 0.0160 | 0.986 | 0.014 | 0.013 | 0.0005 | 1.000 | 0.001 |
| B | 0.15 | baseline (tutte, 2b) | 0.000/0.080 | 0.1318 | 0.1389 | 0.869 | 0.131 | 0.130 | 0.0006 | 1.000 | 0.001 |
| B | 0.15 | thin-10 online (tutte) | 0.000/0.000 | 0.0478 | 0.0525 | 0.953 | 0.048 | 0.051 | 0.0005 | 1.000 | 0.001 |
| B | 0.15 | thin-30 online (tutte) | 0.000/0.000 | 0.0261 | 0.0288 | 0.974 | 0.026 | 0.027 | 0.0005 | 1.000 | 0.001 |

La tabella completa, con le righe "solo tenute" anche per B, è in `results/exp2c_table_online.md|csv`. La miscov massima della baseline B è dall'Esp. 2b.

![[exp2c_online.png]]

**Interpretazione.**
- **La garanzia regge a livello di detection.** Nessuna violazione nel pool per thin-10 e thin-30 online; il bootstrap dà al massimo 0.020 (A, thin-10, $\alpha_c$ = 0.05).
- **La miscov su tutte le detection è più bassa che sulle tenute.** Il thinning sceglie detection più difficili della media. La quota di score sopra $q_{pop}(0.90)$ è 0.181 per le tenute (thin-10) e 0.088 per le non tenute. La prima detection di ogni traccia (820, l'oggetto appena apparso, spesso piccolo o parziale) ha quota 0.389. Le altre tenute hanno 0.124, perché nello stream sfoltito le tracce brevi pesano di più. Il quantile calibrato sulle tenute è quindi più largo del necessario per la popolazione di tutte le detection.
- **Il prezzo è la conservatività.** In A la miscov resta 0.020-0.060, contro un target di 0.05-0.15. A $\alpha_c$ = 0.05 la size è 1.15 (thin-10) e 1.54 (thin-30), contro 0.99 della baseline. Con thin-30, a $\alpha_c$ = 0.05 il quantile è $+\infty$ per i primi 20 aggiornamenti, cioè in media 313 detection dello stream.
- **Ciclisti invariati**: 0.64-0.86, perché il problema è di copertura marginale, non di unità.
- **"Mai vuoti"**: come nell'Esp. 2b, porta la miscov al livello di argmax (A ≈ 0.027, B ≈ 0.0005) e non aumenta mai la miscov.

## Parte 2 — PACER Mondrian per classe vera

**Setup.**
- Per ogni classe vera $c$ c'è un pool (score $s_c=1-\kappa_c$ delle detection di $D_{cal}$ con classe vera $c$) e un quantile $\hat q_{c,t}$.
- Dopo ogni passo (lag 0), la detection con classe vera $c$ entra solo nel pool di $c$.
- Insieme: $C(x)=\{c: s_c(x)\le \hat q_c\}$.
- Unità: baseline e thin-10 (regola anche su $D_{cal}$). Valutazione sulle unità dello stream, come nell'Esp. 2b: per thin-10 solo sulle detection tenute, non online.

**Budget di $\delta$.**
- **(i) "perclass"**: $\delta$ per classe = $\delta_c$ = 0.1. Garanzia separata per ogni classe, nessuna garanzia congiunta.
- **(ii) "union"**: $\delta$ per classe = $\delta_c/|\mathcal C|$ (0.1/3 in A, 0.05 in B). Per union bound, $P(\exists t, c: F_{s,c}(\hat q_{c,t})<1-\alpha_c)\le\delta_c$.

**P(viol)** (evento della spec): $\exists t, c$ con $F_{s,c}(\hat q_{c,t})<1-\alpha_c$. $F_{s,c}$ è la CDF empirica degli score veri delle unità di classe $c$ delle 21 sequenze (pool), oppure del bootstrap delle sequenze (boot). Nel bootstrap la classe ciclista non è mai mancata. Si riportano anche P(viol)$_c$ per classe e il burn-in per classe.

**Burn-in**: campioni della classe necessari oltre $D_{cal}$ perché $\hat q_c$ sia finito.

| unità | classe | $n_0$ | T classe | $\alpha_c$=0.05 perclass / union | 0.10 | 0.15 |
|---|---|---|---|---|---|---|
| baseline | ciclista | 250 | 731 | +99 / +124 | 0 / 0 | 0 / 0 |
| baseline | pedone, veicolo | 2 353, 3 326 | 4 862, 18 233 | 0 | 0 | 0 |
| thin-10 | ciclista | 40 | **91** | **+309 / +334** (mai) | **+113 / +126** (mai) | +53 / +61 |
| thin-10 | pedone | 307 | 662 | +42 / +67 | 0 | 0 |
| thin-10 (B) | vru | 347 | 753 | +2 / +18 (121 / 398 passi su 3 047 con $\hat q=+\infty$) | 0 | 0 |

$h$ e $\delta$ non sono stati cambiati per accorciare il burn-in. Nei passi con $\hat q_c=+\infty$ la classe $c$ è sempre nell'insieme.

**Variante A.** Celle: P(viol) pool/boot (evento su tutte le classi); per ogni classe, miscov condizionata e P(viol)$_c$ pool/boot. "inf" = passi medi dello stream con $\hat q_c=+\infty$ su T.

| unità | $\alpha_c$ | metodo | P(viol) | miscov | size | vuoti | pedone: miscov | ciclista: miscov | ciclista: P(viol)$_c$ | ciclista: passi inf / T | veicolo: miscov | veicolo: P(viol)$_c$ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.05 | non-Mondrian (2b) | 0.420/0.425 | 0.0389 | 0.991 | 0.013 | 0.011 | 0.834 | — | — | 0.014 | — |
| baseline | 0.05 | Mondrian perclass | 0.000/0.000 | 0.0351 | 1.942 | 0.001 | 0.030 | **0.014** | 0.000/0.000 | 4 912 / 23 826 | 0.037 | 0.000/0.000 |
| baseline | 0.05 | Mondrian union | 0.000/0.000 | 0.0347 | 1.944 | 0.001 | 0.030 | 0.012 | 0.000/0.000 | 5 137 / 23 826 | 0.037 | 0.000/0.000 |
| baseline | 0.10 | non-Mondrian (2b) | 0.150/0.300 | 0.0834 | 0.941 | 0.059 | 0.057 | 0.868 | — | — | 0.059 | — |
| baseline | 0.10 | Mondrian perclass | **0.470/0.430** | 0.0772 | 1.845 | 0.004 | 0.069 | **0.063** | **0.470/0.385** | 0 | 0.080 | 0.000/0.065 |
| baseline | 0.10 | Mondrian union | **0.445/0.385** | 0.0766 | 1.850 | 0.004 | 0.069 | 0.059 | **0.445/0.350** | 0 | 0.079 | 0.000/0.050 |
| baseline | 0.15 | non-Mondrian (2b) | 0.105/0.275 | 0.1304 | 0.892 | 0.108 | 0.101 | 0.878 | — | — | 0.108 | — |
| baseline | 0.15 | Mondrian perclass | **0.510/0.550** | 0.1239 | 1.717 | 0.011 | 0.113 | **0.117** | **0.510/0.480** | 0 | 0.127 | 0.000/**0.150** |
| baseline | 0.15 | Mondrian union | **0.470/0.480** | 0.1232 | 1.725 | 0.011 | 0.112 | 0.114 | **0.470/0.400** | 0 | 0.127 | 0.000/**0.135** |
| thin-10 | 0.05 | non-Mondrian (2b) | 0.000/0.065 | 0.0197 | 1.190 | 0.001 | 0.001 | 0.622 | — | — | 0.001 | — |
| thin-10 | 0.05 | Mondrian perclass | 0.000/0.000 | 0.0188 | 2.239 | 0.000 | 0.010 | 0.000 | 0.000/0.000 | **3 047 / 3 047** | 0.022 | 0.000/0.000 |
| thin-10 | 0.05 | Mondrian union | 0.000/0.000 | 0.0180 | 2.255 | 0.000 | 0.009 | 0.000 | 0.000/0.000 | **3 047 / 3 047** | 0.021 | 0.000/0.000 |
| thin-10 | 0.10 | non-Mondrian (2b) | 0.000/0.010 | 0.0617 | 0.964 | 0.037 | 0.036 | 0.850 | — | — | 0.038 | — |
| thin-10 | 0.10 | Mondrian perclass | 0.000/0.000 | 0.0560 | 1.938 | 0.000 | 0.050 | 0.000 | 0.000/0.000 | **3 047 / 3 047** | 0.060 | 0.000/0.000 |
| thin-10 | 0.10 | Mondrian union | 0.000/0.000 | 0.0545 | 1.940 | 0.000 | 0.048 | 0.000 | 0.000/0.000 | **3 047 / 3 047** | 0.059 | 0.000/0.000 |
| thin-10 | 0.15 | non-Mondrian (2b) | 0.000/0.000 | 0.1042 | 0.920 | 0.080 | 0.080 | 0.857 | — | — | 0.081 | — |
| thin-10 | 0.15 | Mondrian perclass | 0.000/0.000 | 0.0916 | 1.888 | 0.001 | 0.084 | 0.007 | 0.000/0.000 | 1 717 / 3 047 | 0.097 | 0.000/0.000 |
| thin-10 | 0.15 | Mondrian union | 0.000/0.000 | 0.0899 | 1.893 | 0.001 | 0.082 | 0.003 | 0.000/0.000 | 1 954 / 3 047 | 0.096 | 0.000/0.000 |

P(viol)$_{pedone}$ = 0.000/0.000 ovunque. Con thin-10 e $\alpha_c$ = 0.05 il quantile dei pedoni è $+\infty$ per 854 (perclass) e 933 (union) passi su 3 047.

**Variante B (2 classi)**:

| unità | $\alpha_c$ | metodo | P(viol) | miscov | size | vuoti | vru: miscov | veicolo: miscov | veicolo: P(viol)$_c$ |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.05 | non-Mondrian (2b) | 0.000/0.005 | 0.0390 | 0.961 | 0.039 | 0.040 | 0.039 | — |
| baseline | 0.05 | Mondrian perclass / union | 0.000/0.000 | 0.0358 / 0.0356 | 0.965 | 0.035 | 0.032 / 0.031 | 0.037 | 0.000/0.000 |
| baseline | 0.10 | non-Mondrian (2b) | 0.000/0.050 | 0.0827 | 0.918 | 0.082 | 0.088 | 0.081 | — |
| baseline | 0.10 | Mondrian perclass / union | 0.000/0.065 · 0.000/0.055 | 0.0779 / 0.0776 | 0.922 | 0.078 | 0.072 / 0.071 | 0.080 | 0.000/0.065 · 0.000/0.055 |
| baseline | 0.15 | non-Mondrian (2b) | 0.000/0.080 | 0.1318 | 0.869 | 0.131 | 0.130 | 0.132 | — |
| baseline | 0.15 | Mondrian perclass / union | 0.000/**0.150** · 0.000/**0.145** | 0.1240 / 0.1236 | 0.876 | 0.124 | 0.114 / 0.113 | 0.127 | 0.000/**0.150** · 0.000/**0.145** |
| thin-10 | 0.05-0.15 | Mondrian perclass / union | 0.000/0.000 | 0.020-0.094 | 0.91-1.11 | 0.02-0.09 | 0.014-0.083 | 0.022-0.097 | 0.000/0.000 |

P(viol)$_{vru}$ = 0.000/0.000 ovunque. La tabella completa è in `results/exp2c_table_mondrian.md|csv`.

![[exp2c_mondrian.png]]

**Interpretazione.**
- **Mondrian copre i ciclisti in media**: con unità baseline la miscov dei ciclisti è 0.014 / 0.063 / 0.117, sotto $\alpha_c$ (contro 0.83-0.88 senza Mondrian). Il prezzo è la **size**: 1.72-1.94 classi in A, contro 0.89-0.99. Per coprire i ciclisti confusi con pedoni ($\kappa(\text{ciclista})\approx 10^{-5}$), $\hat q_{ciclista}$ deve essere ≈ 0.9999. Così "ciclista" entra in gran parte degli insiemi: la size media sale di quasi una classe intera (la ripartizione per classe vera è in `results/exp2c_mondrian_perclass.csv`).
- **La garanzia per classe non regge per i ciclisti** a $\alpha_c$ = 0.10 e 0.15: P(viol)$_{ciclista}$ 0.445-0.51, con entrambi i budget. Ridurre $\delta$ a 0.033 cambia poco (0.47 → 0.445), perché il problema non è il margine ma lo spostamento di distribuzione:
  - i ciclisti di calibrazione hanno errore di argmax 0.68, quelli in test 0.85;
  - il quantile 0.90 dei ciclisti di calibrazione (0.999954) copre solo il **79%** dei ciclisti della popolazione, il quantile 0.85 il 72%;
  - per sequenza, l'errore sui ciclisti va da 0 (0002, 0012) a 0.96 (0000, 0019);
  - le sequenze con più ciclisti sbagliati (0000, 0013, 0019) sono tutte in test.

  Con 11 tracce di ciclisti in calibrazione, la scambiabilità tra calibrazione e stream non c'è. A $\alpha_c$ = 0.05 non c'è violazione, ma solo perché il quantile è $+\infty$ per il 21% dello stream e poi molto largo.
- **Veicolo, boot**: P(viol)$_{veicolo}$ boot arriva a 0.15 (A e B, $\alpha_c$ = 0.15, perclass) e 0.135-0.145 (union), sopra $\delta_c$. Il pool è 0. Con il riferimento "boot" anche i veicoli violano di poco: è un segnale di eterogeneità tra sequenze anche per i veicoli, più debole.
- **Con thin-10 il Mondrian "rispetta" la garanzia in modo banale**: a $\alpha_c$ = 0.05 e 0.10 il quantile dei ciclisti non è mai finito, quindi il ciclista è sempre nell'insieme (miscov 0, size ≈ 1.9-2.3). Non è una calibrazione dei ciclisti: è il burn-in.
- **Budget**: "union" e "perclass" danno risultati quasi identici (miscov ±0.002, size ±0.01). L'unica differenza visibile è il burn-in più lungo con $\delta_c/|\mathcal C|$.

## Parte 3 — Sensibilità allo split di calibrazione

**Setup.**
- **Split**: 30 split casuali per sequenza (4 di calibrazione, 17 di test), estratti con `np.random.default_rng(20261008)`, `rng.choice(21, 4, replace=False)`.
- **Vincolo**: almeno 100 detection TP per classe in $D_{cal}$ (variante A). Per ottenere 30 split validi servono **56 estrazioni: 25 scartate per il vincolo e 1 duplicato**. Tra i 25 scartati, 19 hanno meno di 100 ciclisti e 15 meno di 100 pedoni (i veicoli non sono mai sotto soglia). Ogni split valido contiene quindi una delle 4 sequenze con più ciclisti (0000, 0013, 0016, 0019) oppure una combinazione di sequenze minori (es. split 04: 0012 + 0015 + 0017 = 110 ciclisti).
- **Seed**: **30 permutazioni per split** (seed 0-29), invece di 200, per il costo (spec).
- **Confronto**: lo split fisso è rieseguito con gli stessi 30 seed.
- **Valutazione**: quella standard dell'Esp. 2b (`exp2b_units.run_calibration` riusata), unità baseline e thin-10.
- **Tempo totale**: 8 min 50 s.

Gli split estratti e la composizione di $D_{cal}$ sono in `results/exp2c_split_meta.csv`.

**P(viol) PACER-LAC tra gli split** (media [min; q10-q90; max] su 30 split, 30 seed ciascuno):

| unità | var. | $\alpha_c$ | P(viol) pool | P(viol) boot | split con P(viol) > $\delta_c$ | fisso, 30 seed | fisso, 200 seed (2b) |
|---|---|---|---|---|---|---|---|
| baseline | A | 0.05 | 0.276 [0.000; 0.033-0.543; 0.833] | 0.342 [0.200; 0.230-0.467; 0.667] | **77%** | 0.400/0.467 | 0.420/0.425 |
| baseline | A | 0.10 | 0.144 [0.000; 0.000-0.333; 0.767] | 0.319 [0.233; 0.233-0.400; 0.667] | **50%** | 0.200/0.333 | 0.150/0.300 |
| baseline | A | 0.15 | 0.128 [0.000; 0.000-0.303; 1.000] | 0.281 [0.200; 0.200-0.367; 0.767] | **33%** | 0.133/0.300 | 0.105/0.275 |
| baseline | B | 0.05 | 0.000 [0.000; 0.000-0.000; 0.000] | 0.007 [0.000; 0.000-0.033; 0.067] | 0% | 0.000/0.000 | 0.000/0.005 |
| baseline | B | 0.10 | 0.038 [0.000; 0.000-0.033; 1.000] | 0.106 [0.033; 0.033-0.137; 0.767] | 3% | 0.000/0.067 | 0.000/0.050 |
| baseline | B | 0.15 | 0.050 [0.000; 0.000-0.100; 1.000] | 0.150 [0.033; 0.033-0.340; 0.967] | 7% | 0.000/0.067 | 0.000/0.080 |
| thin-10 | A | 0.05 | **0.000** [0; 0-0; 0] | 0.078 [0.033; 0.033-0.100; 0.167] | 0% (boot > $\delta_c$: 2 split) | 0.000/0.100 | 0.000/0.065 |
| thin-10 | A | 0.10 | **0.000** | 0.009 [0.000; 0.000-0.033; 0.033] | 0% | 0.000/0.033 | 0.000/0.010 |
| thin-10 | A | 0.15 | **0.000** | 0.001 [0.000; 0.000-0.000; 0.033] | 0% | 0.000/0.000 | 0.000/0.000 |
| thin-10 | B | 0.05-0.15 | **0.000** | 0.000 | 0% | 0.000/0.000 | 0.000/0.000 |

**miscov, size, miscov dei ciclisti (A) o vru (B) tra gli split:**

| unità | var. | $\alpha_c$ | miscov | size | miscov cicl./vru |
|---|---|---|---|---|---|
| baseline | A | 0.05 | 0.036 [0.022; 0.025-0.044; 0.047] | 0.998 [0.984; 0.986-1.009; 1.085] | 0.772 [0.644; 0.730-0.839; 0.857] |
| baseline | A | 0.10 | 0.080 [0.060; 0.066-0.090; 0.094] | 0.943 [0.934; 0.935-0.953; 0.963] | 0.815 [0.718; 0.775-0.871; 0.882] |
| baseline | A | 0.15 | 0.126 [0.102; 0.111-0.139; 0.143] | 0.895 [0.881; 0.883-0.910; 0.915] | 0.829 [0.736; 0.790-0.878; 0.891] |
| baseline | B | 0.05 | 0.038 [0.033; 0.035-0.041; 0.043] | 0.962 [0.957; 0.959-0.966; 0.968] | 0.040 [0.035; 0.037-0.043; 0.048] |
| baseline | B | 0.10 | 0.083 [0.070; 0.074-0.090; 0.094] | 0.917 [0.906; 0.910-0.926; 0.930] | 0.087 [0.078; 0.079-0.094; 0.101] |
| baseline | B | 0.15 | 0.129 [0.111; 0.117-0.140; 0.145] | 0.872 [0.856; 0.860-0.883; 0.889] | 0.126 [0.113; 0.117-0.136; 0.146] |
| thin-10 | A | 0.05 | 0.023 [0.013; 0.014-0.029; 0.032] | 1.142 [1.025; 1.048-1.255; 1.456] | 0.647 [0.492; 0.559-0.729; 0.748] |
| thin-10 | A | 0.10 | 0.059 [0.042; 0.050-0.070; 0.076] | 0.972 [0.955; 0.959-0.982; 1.060] | 0.813 [0.735; 0.781-0.864; 0.882] |
| thin-10 | A | 0.15 | 0.101 [0.081; 0.090-0.109; 0.116] | 0.924 [0.914; 0.917-0.930; 0.951] | 0.823 [0.750; 0.798-0.882; 0.892] |
| thin-10 | B | 0.05 | 0.024 [0.021; 0.021-0.028; 0.030] | 0.977 [0.971; 0.973-0.979; 0.999] | 0.023 [0.012; 0.015-0.029; 0.030] |
| thin-10 | B | 0.10 | 0.063 [0.057; 0.059-0.067; 0.070] | 0.938 [0.931; 0.934-0.942; 0.944] | 0.058 [0.043; 0.049-0.065; 0.069] |
| thin-10 | B | 0.15 | 0.104 [0.092; 0.097-0.110; 0.111] | 0.897 [0.890; 0.891-0.903; 0.909] | 0.100 [0.087; 0.095-0.105; 0.107] |

La miscov media per split resta sempre sotto $\alpha_c$. La miscov **massima su un singolo seed** supera $\alpha_c$ di poco in 9 celle su 372 (31 split × 12 celle). Il valore più alto è 0.0547 a $\alpha_c$ = 0.05 (split 11); gli altri casi sono baseline A negli split 00, 02, 04, 11, 14 e baseline B nello split 21. È la prima volta, in questi esperimenti, che la copertura realizzata di PACER-LAC supera $\alpha_c$ su un singolo stream.

![[exp2c_split.png]]

**Quali sequenze sono associate alle violazioni** (A, baseline): P(viol) pool medio negli split con la sequenza in test e in calibrazione.

| $\alpha_c$ | 0000 in test | 0000 in cal | 0013 in test | 0013 in cal | corr(P(viol), n. ciclisti in $D_{cal}$) |
|---|---|---|---|---|---|
| 0.05 | 0.276 (n=26) | 0.275 (n=4) | 0.325 (n=20) | 0.177 (n=10) | **−0.76** |
| 0.10 | 0.128 (n=26) | 0.250 (n=4) | 0.170 (n=20) | 0.093 (n=10) | −0.58 |
| 0.15 | 0.112 (n=26) | 0.233 (n=4) | 0.163 (n=20) | 0.057 (n=10) | −0.45 |

Effetto di ogni sequenza (A, baseline, $\alpha_c$ = 0.05): differenza di P(viol) medio tra split con la sequenza in test e in calibrazione (`results/exp2c_split_seq_effect.csv`). Valori positivi: averla in calibrazione **riduce** le violazioni.

| sequenza | 0019 | 0013 | 0004 | 0006 | 0005 | … | 0000 | … | 0017 | 0015 | 0001 | 0007 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P(viol) test − cal | +0.18 | +0.15 | +0.14 | +0.13 | +0.12 | … | +0.00 | … | −0.10 | −0.16 | −0.24 | −0.31 |
| n split in cal | 9 | 10 | 4 | 5 | 9 | … | 4 | … | 3 | 6 | 5 | 4 |

**Interpretazione.**
- **Lo split fisso non è un caso fortunato né sfortunato estremo.** Per la baseline A sta all'80° percentile della distribuzione di P(viol) a 30 seed: un po' peggio della mediana, perché contiene 0001 e 0015 (facili) e né 0013 né 0019. La conclusione dell'Esp. 2 ("PACER-LAC baseline a 3 classi viola") **vale per la maggioranza degli split**: 77% a $\alpha_c$ = 0.05. Non vale per tutti: il minimo è 0.
- **Thin-10 è robusto allo split**: P(viol) pool = 0 in tutti i 30 split; il boot arriva al massimo a 0.167 (A, $\alpha_c$ = 0.05, sopra $\delta_c$ in 2 split su 30). La conclusione dell'Esp. 2b non dipende dallo split.
- **La variante B non è immune.** Lo split 21 (0000, 0007, 0010, 0015) ha P(viol) = 1.0 a $\alpha_c$ = 0.10 e 0.15. Nella variante B la 0000 (ciclisti confusi con pedoni, ma entrambi "vru") è facile, e con 0007 e 0015 la calibrazione è tutta di sequenze facili. Anche lo split 04 (0003, 0012, 0015, 0017) viola (0.20 a $\alpha_c$ = 0.15).
- **Il predittore più forte è la composizione di $D_{cal}$**: quanti ciclisti, e quanto "difficili", contiene. Con 0019 o 0013 in calibrazione P(viol) scende; con 0007, 0001, 0015 sale. La 0000 da sola ha effetto quasi nullo, ma è in calibrazione in soli 4 split (stima molto rumorosa); a $\alpha_c$ = 0.10 e 0.15 la media con 0000 in cal è anzi più alta (0.25 contro 0.13). Con 4 sequenze di calibrazione su 21, il rischio è dominato da *quali* sequenze sono nel pool iniziale.

## Scelte non da spec

| parte | scelta |
|---|---|
| tutte | `rank_table` (rango PACER precalcolato con la funzione invariata) al posto del ciclo per ogni $(n_0, T)$; equivalenza verificata |
| 1 | detection processate una alla volta; una detection tenuta aggiorna il pool dopo il suo passo, quindi le successive dello stesso frame vedono il nuovo $\hat q_t$ |
| 1 | P(viol) anche con F_s delle sole tenute ("thinref"), oltre a quella richiesta su tutte le detection ("all") |
| 2 | valutazione sulle unità dello stream (per thin-10: solo detection tenute), non online |
| 2 | nessuna regola "mai vuoti" (non richiesta); riportata la frazione di insiemi vuoti |
| 2 | burn-in riportato come passi medi dello stream con $\hat q_c=+\infty$ e campioni di classe necessari oltre $D_{cal}$ |
| 2 | nel bootstrap, una classe assente non si valuta per quel seed (non è mai successo per i ciclisti) |
| 3 | seed degli split 20261008; split duplicati scartati e contati a parte; 30 seed per split, anche per lo split fisso (confronto alla pari) |
| 3 | vincolo dei 100 TP per classe valutato sulla variante A (unità baseline) e applicato anche alla variante B |
| 3 | associazione con le sequenze: P(viol) medio con la sequenza in test e in calibrazione, correlazione di Pearson con i ciclisti in $D_{cal}$ |

## Limiti

- **Parte 1**: thin-N online è valido e conservativo qui perché le detection tenute sono più difficili della media. Se il thinning tenesse detection più facili della media (per esempio una regola diversa da "la prima, poi ogni N frame"), la stessa costruzione potrebbe dare un quantile troppo stretto per le non tenute. La garanzia formale riguarda la distribuzione delle tenute, non di tutte le detection: qui regge empiricamente, non per teorema.
- **Parte 2**: il Mondrian per i ciclisti si appoggia su 11 tracce di calibrazione e 25 nello stream (731 detection, 91 con thin-10). La sua garanzia per classe è rotta dallo spostamento tra le poche tracce di calibrazione e quelle di test, non dal margine KL. Con thin-10 la calibrazione dei ciclisti non avviene mai. Il prezzo in size (≈ 1.7-2.3 classi su 3) rende il livello 1 molto meno informativo.
- **Parte 3**: 30 seed per split danno P(viol) con risoluzione 1/30 ≈ 0.033 e un errore standard fino a ≈ 0.09. Il vincolo dei 100 TP per classe esclude gli split senza ciclisti in calibrazione: la distribuzione riguarda solo split "ragionevoli". 30 split su $\binom{21}{4}$ = 5 985 possibili. Le associazioni con le singole sequenze si basano su 2-11 split in calibrazione per sequenza: indicative.
- Valgono i limiti degli Esp. 2/2b: garanzia condizionata alla detection (recall 0.66), tassonomia COCO (ciclista visto come `person`), un solo dominio diurno, lag 0.

## Possibili passi successivi

- **Mondrian a livello di traccia o thin + Mondrian online**, per dare ai ciclisti un'unità coerente con l'informazione effettiva. Con 11 tracce in calibrazione serve comunque più dato: altre sequenze o un dataset con più ciclisti (BDD100K, nuScenes).
- **Calibrazione per sequenza (leave-sequences-out)** o uno split stratificato per "difficoltà", per ridurre la dipendenza dalla composizione di $D_{cal}$ emersa nella Parte 3.
- **Riallineare la tassonomia** (fondere i box `person` e `bicycle` in un ciclista prima della calibrazione): riduce alla radice l'errore che rende i ciclisti l'unica classe problematica.

Collegamenti: [[Claude outputs/pacer-tupac-code/12_multiclass_yolo/Esperimento 2b - Unita statistica e insiemi mai vuoti (YOLO su KITTI)]], [[Claude outputs/pacer-tupac-code/12_multiclass_yolo/Esperimento 2 - Calibrazione classificatore YOLO su KITTI]], [[Spec Implementazione Esperimento YOLO (livello 1 su dati reali)]], [[Idea e Analisi Letteratura|PACER]].

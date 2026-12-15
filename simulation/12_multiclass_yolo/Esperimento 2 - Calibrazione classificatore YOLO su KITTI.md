# Esperimento 2 — Calibrazione del classificatore (livello 1) su YOLO reale, KITTI tracking

Replica su dati reali dell'[[Esperimento 1 - Calibrazione classificatore multi-classe (sintetico)]], seguendo la [[Spec Implementazione Esperimento YOLO (livello 1 su dati reali)]]. Teoria: [[Estensione multi-classe (YOLO + Mondrian-TUPAC) - Idea e Collegamento a PACER]] §13, `paper_multiclass_pacer.tex` (Def. 2, Prop. 2-3, Teorema 3). Sessione 2026-10-07.

**Codice**: `Claude outputs/pacer-tupac-code/12_multiclass_yolo/` — `exp1_yolo_explore.py` (conteggi GT), `exp1_yolo_extract.py` (inferenza, confidenze, matching), `exp1_yolo_calibrate.py` (stream e metodi), `exp1_yolo_cmd.py` (diagnostica CMD), `exp1_yolo_report.py` (figure), `diag_violations.py` (quando avvengono le violazioni). Stimatore: `00_common/calibration/quantile_tupac.py` **invariato** (`quantile_from_sorted_pool(bound="kl")`, $h(t)=1/(t(t+1))$). **Dati**: `results/exp1_yolo_*.csv|json`. Il CSV grezzo di tutti i box (`exp1_yolo_raw_dets.csv.gz`, 72 MB, 1.37 M box) è tenuto solo in `~/pacer/12_multiclass_yolo/results/` (WSL): si rigenera con `python exp1_yolo_extract.py --infer`.

## In breve

1. **YOLOv8n sbaglia la classe nel 2.7% dei box rilevati, quasi tutto ciclista→pedone** (80.6% dei ciclisti), con confidenza praticamente nulla sulla classe giusta ($\kappa(\text{ciclista})\approx 0.003$): errore confidente, non rilevabile dallo score. Pedoni e veicoli sono quasi perfetti (0.15% e 0.05%). Con 2 classi (utente vulnerabile / veicolo) l'errore è 0.05%.
2. **Le confidenze sono fortemente sotto-confidenti** (ECE top-label 0.33): accuratezza ≈ 0.96 già a confidenza 0.2-0.5. Fidarsi della confidenza come probabilità (non calibrato) dà miscov 0.86-1.0.
3. **PACER-LAC mantiene la garanzia con 2 classi (P(viol)=0 per ogni $\alpha_c$), non con 3 classi** (P(viol)=0.42/0.15/0.105 per $\alpha_c$=0.05/0.10/0.15, sopra $\delta_c=0.1$). **PACER-APS non la mantiene in nessuna variante** (0.50-0.65). La miscov media resta sempre sotto $\alpha_c$.
4. **Causa: eterogeneità tra sequenze** (non la sola correlazione tra frame). Gli errori sui ciclisti sono concentrati in poche sequenze (0000, 0013): quando arrivano tardi nello stream il quantile, calibrato sulle sequenze "facili" già viste, scende sotto il quantile di popolazione. CMD è rifiutata ovunque (anche nel caso che non viola); il test di omogeneità tra sequenze separa invece i casi (χ² 116 dove PACER tiene, 1494-2721 dove viola).
5. **Insiemi "piccoli" ma non per i motivi giusti**: con LAC la size media è < 1 perché PACER restituisce **insiemi vuoti** (1-13%) e **sacrifica i ciclisti** (miscov per ciclista 0.83-0.88): sono il 3% dello stream e la copertura è marginale.

## Setup

**Dataset**: KITTI tracking, 21 sequenze di training (`0000`-`0020`), camera `image_02`, 8008 frame a 10 Hz (`data_tracking_image_2.zip`, `data_tracking_label_2.zip`; copiati in `~/data/kitti_tracking/`). Le sequenze di test KITTI non hanno etichette e non sono usate.

**Istanze GT** (frame × box) e tracce, mappate sulle classi $\mathcal C$:

| | pedone | ciclista | veicolo (Car+Van+Truck) |
|---|---|---|---|
| istanze | 11 470 | 1 938 | 31 790 (27 300+3 301+1 189) |
| tracce | 167 | **37** | 649 |
| sequenze in cui compaiono | 15 | 11 | 20 |

Esclusi: 676 `Person` (in KITTI tracking è l'analogo di `Person_sitting`), 595 `Tram`, 793 `Misc`; 18 039 regioni `DontCare`. I ciclisti sono 1938 istanze ma solo 37 tracce, concentrate in 4 sequenze (0013, 0015, 0016, 0019 = 70%): per questo si è fatta anche la variante a 2 classi.

**Modello**: YOLOv8n (COCO, 80 classi, `yolov8n.pt`, Ultralytics 8.4.174, torch 2.14.1+cu130 su GTX 1650 Max-Q). Licenza AGPL-3.0.

**Varianti di classi**:
- **A (principale, da spec)**: pedone ← `person`; ciclista ← `bicycle`, `motorcycle`; veicolo ← `car`, `bus`, `truck`.
- **B (aggiunta, 2 classi)**: utente vulnerabile (vru) ← `person`, `bicycle`, `motorcycle`; veicolo ← `car`, `bus`, `truck`. GT: Pedestrian e Cyclist → vru.

### Scelte (tutte dichiarate anche nei docstring)

| scelta | valore | da spec? |
|---|---|---|
| inferenza | `conf=0.001`, `iou=0.7`, `agnostic_nms=True`, `max_det=300`, `imgsz=640`, fp32 | sì (tranne max_det/imgsz = default) |
| vettore di confidenze | forward hook sul modulo `Detect` (output grezzo `[1, 84, N]`), NMS di Ultralytics riapplicata con `return_idxs=True`, sigmoidi delle colonne sopravvissute | sì |
| verifica hook | su 1 366 355 box: max $\kappa$ = `boxes.conf` (diff. max 0.0), argmax = `boxes.cls` (0 discordanze), box identici | sì |
| collasso 80 → $\mathcal C$ | **max** delle confidenze COCO mappate (non somma: le sigmoidi non sommano a 1; in media $\sum_c\kappa_c=0.64$) | sì |
| soglia operativa di detection | **TAU_DET = 0.25** su $\max_c\kappa(c\mid x)$ (default Ultralytics); sensibilità 0.05-0.50 riportata | **no** |
| matching | ungherese uno-a-uno, massimizza la somma degli IoU; IoU ≥ 0.5 | sì |
| regola ciclista | GT `Cyclist`: ammessi anche box `person`/`bicycle`/`motorcycle` con IoU ≥ 0.3 | sì |
| box di altra classe su un Cyclist | ammesso con IoU ≥ 0.5 (errore di classe reale) | **no** |
| regioni ignorate | box non associato ignorato se coperto ≥ 50% da `DontCare` o con IoU ≥ 0.5 con `Person`/`Tram`/`Misc` | **no** (spec: solo DontCare, senza soglia) |
| filtro difficoltà GT | nessuno (recall "facile" — occluded ≤ 1, truncated ≤ 0.3, altezza ≥ 25 px — solo riportata) | **no** |
| ECE | 15 bin uguali; top-label e one-vs-rest per classe | **no** |
| split | per **sequenza**: calibrazione 0001, 0015, 0016, 0017; test le altre 17 | per sequenza sì, scelta delle sequenze no |
| stream | sequenze di test in ordine temporale (dentro il frame: indice di detection, cioè confidenza decrescente), ordine tra sequenze permutato con `default_rng(seed)`, **seed 0-199** | ≥ 100 seed sì; ordine nel frame no |
| lag | 0 (etichetta vera rivelata dopo ogni passo); quantile PACER aggiornato a **ogni** passo (sintetico: ogni 5) | lag 0 sì |
| $F_s$ per P(viol) | CDF empirica dello score vero su **tutti** i 29 755 TP delle 21 sequenze ("pool"); controllo: bootstrap delle 21 sequenze con reinserimento, uno per seed ("boot") | opzione della spec |
| APS | deterministico (non randomizzato) sulle confidenze rinormalizzate $\bar\kappa=\kappa/\sum\kappa$ | sì |

Nota implementativa: il rango scelto da `quantile_from_sorted_pool` dipende solo da $(s,\alpha,\delta)$, non dai valori del pool; lo si ottiene chiamando la funzione invariata su un pool fittizio $[1..s]$ e si legge la statistica d'ordine corrispondente (equivalenza verificata su 300 casi con ties: 0 discordanze).

## Risultati — detection e classificazione di YOLO (PASSO 2)

**Detection** (TAU_DET = 0.25): 46 135 box, **29 755 TP**, 11 162 FP, 5 218 ignorati. **Precisione 0.727**, **recall 0.658** (pedone 0.629, ciclista 0.506, veicolo 0.678; sui GT "facili" 0.774). Falsi positivi e negativi **non sono coperti** dalla garanzia (vale dato l'oggetto rilevato): vanno riportati a parte.

| TAU_DET | TP | FP | precisione | recall | errore di classe A | errore B | ECE top-label A |
|---|---|---|---|---|---|---|---|
| 0.05 | 36 076 | 76 708 | 0.320 | 0.798 | 0.0320 | 0.0028 | 0.432 |
| 0.10 | 34 216 | 38 291 | 0.472 | 0.757 | 0.0300 | 0.0015 | 0.400 |
| **0.25** | 29 755 | 11 162 | 0.727 | 0.658 | **0.0273** | **0.0005** | 0.333 |
| 0.50 | 22 482 | 2 563 | 0.898 | 0.497 | 0.0234 | 0.0003 | 0.249 |

**Matrice di confusione, variante A** (TP, righe = classe vera, colonne = argmax di $\kappa$):

| vera \ argmax | pedone | ciclista | veicolo | errore |
|---|---|---|---|---|
| pedone (7 215) | 7 204 | 8 | 3 | 0.15% |
| ciclista (981) | **791** | 190 | 0 | **80.6%** |
| veicolo (21 559) | 8 | 3 | 21 548 | 0.05% |

Variante B: 3 vru→veicolo, 11 veicolo→vru su 29 755 (errore 0.05%).

**Da dove viene l'errore ciclista→pedone.** 791 dei 981 ciclisti associati sono box COCO `person` (il 48% con IoU < 0.5, ammessi dalla regola IoU ≥ 0.3): YOLO, addestrato su COCO, separa la persona dalla bicicletta, e il box `person` ha $\kappa(\text{bicycle}),\kappa(\text{motorcycle})\approx 0$ (media 0.003, massimo 0.072). Il box `bicycle`, quando c'è, resta senza GT (FP o ignorato). È l'errore che la spec chiede di misurare, ma è in parte un artefatto della tassonomia COCO, non solo del modello. L'errore dipende fortemente dalla traccia: alcune tracce sono sempre corrette (0002/4, 0012/0), la maggior parte è sbagliata al 90-100%.

**Calibrazione delle confidenze**: ECE top-label 0.333 (A), 0.360 (B); per classe: veicolo 0.257, pedone 0.074, ciclista 0.029 (basso solo perché quasi tutta la massa è nel bin $\kappa\approx 0$). YOLO è **sotto-confidente** (opposto del detector sintetico dell'Esp. 1).

![[exp1_yolo_reliability_A.png]]

## Risultati — calibrazione online (PASSO 3)

$n_0$ = 5 929 TP di calibrazione (2 353 pedoni, 250 ciclisti, 3 326 veicoli), stream T = 23 826 TP (4 862 / 731 / 18 233), 200 permutazioni, $\delta_c = 0.1$. Celle: **P(viol) pool / P(viol) boot / miscov / size** (size = classi medie nell'insieme; miscov = frazione di istanti con classe vera fuori dall'insieme, media sui seed).

**Variante A (3 classi), LAC**

| $\alpha_c$ | PACER | statico | non calibrato | argmax (miscov) |
|---|---|---|---|---|
| 0.05 | **0.420**/0.425/0.039/0.99 | 1.000/0.455/0.051/0.97 | 1.000/1.000/1.000/0.00 | 0.027 |
| 0.10 | **0.150**/0.300/0.083/0.94 | 0.000/0.370/0.096/0.93 | 1.000/1.000/0.958/0.04 | 0.027 |
| 0.15 | **0.105**/0.275/0.130/0.89 | 1.000/0.565/0.154/0.87 | 1.000/1.000/0.863/0.14 | 0.027 |

**Variante B (2 classi), LAC**

| $\alpha_c$ | PACER | statico | non calibrato | argmax (miscov) |
|---|---|---|---|---|
| 0.05 | **0.000**/0.005/0.039/0.96 | 0.000/0.415/0.049/0.95 | 1.000/1.000/1.000/0.00 | 0.0006 |
| 0.10 | **0.000**/0.050/0.083/0.92 | 0.000/0.365/0.097/0.90 | 1.000/1.000/0.958/0.04 | 0.0006 |
| 0.15 | **0.000**/0.080/0.132/0.87 | 1.000/0.770/0.157/0.84 | 1.000/1.000/0.862/0.14 | 0.0006 |

**APS (confidenze rinormalizzate)**

| | $\alpha_c$=0.05 | 0.10 | 0.15 |
|---|---|---|---|
| A, PACER | 0.510/0.440/0.037/1.74 | 0.590/0.505/0.081/1.58 | 0.605/0.510/0.126/1.45 |
| A, statico | 0.000/0.235/0.041/1.73 | 0.000/0.240/0.083/1.57 | 0.000/0.225/0.125/1.45 |
| B, PACER | 0.500/0.455/0.031/0.97 | 0.630/0.520/0.071/0.93 | 0.645/0.540/0.112/0.89 |
| B, statico | 0.000/0.020/0.024/0.98 | 0.000/0.065/0.057/0.94 | 0.000/0.060/0.087/0.91 |

Non calibrato APS: miscov 0.996-1.000 ovunque (soglia nominale $s\le 1-\alpha_c$, ma gli score APS veri sono ≈ 0.9999).

Con split fisso, statico e non calibrato hanno un quantile fisso: nella colonna "pool" il loro P(viol) è 0 o 1 (deterministico); la variabilità è solo nella colonna "boot". La miscov massima di PACER-LAC sui 200 seed è 0.050 / 0.095 / 0.144 (A) e 0.041 / 0.087 / 0.139 (B): **anche nei seed con violazione la copertura realizzata resta sotto $\alpha_c$**.

**Distribuzione delle size** (frazione di istanti con 0/1/2/3 classi):

![[exp2_yolo_sizedist.png]]

| | PACER-LAC A, $\alpha_c$=0.05 | 0.10 | 0.15 | PACER-APS A, 0.05 | 0.10 | 0.15 |
|---|---|---|---|---|---|---|
| vuoto | 0.013 | 0.059 | 0.108 | 0.032 | 0.075 | 0.118 |
| 1 classe | 0.983 | 0.941 | 0.892 | 0.197 | 0.272 | 0.316 |
| 2 classi | 0.003 | 0.000 | 0.000 | 0.771 | 0.654 | 0.566 |
| 3 classi | 0.0005 | 0 | 0 | 0 | 0 | 0 |

**Miscov per classe vera (variante A)** — la copertura è marginale, non per classe:

| $\alpha_c$ | metodo | LAC: pedone | ciclista | veicolo | APS: pedone | ciclista | veicolo |
|---|---|---|---|---|---|---|---|
| 0.05 | PACER | 0.011 | **0.834** | 0.014 | 0.072 | 0.222 | 0.021 |
| 0.05 | statico | 0.027 | 0.854 | 0.025 | 0.084 | 0.224 | 0.022 |
| 0.10 | PACER | 0.057 | **0.868** | 0.059 | 0.176 | 0.301 | 0.047 |
| 0.15 | PACER | 0.101 | **0.878** | 0.108 | 0.264 | 0.358 | 0.080 |
| — | argmax | 0.002 | 0.851 | 0.001 | 0.002 | 0.851 | 0.001 |

Nella variante B (LAC) la miscov per classe è bilanciata (PACER, $\alpha_c$=0.05: vru 0.040, veicolo 0.039).

![[exp2_yolo_perclass_miscov.png]]

### Quando e perché PACER viola

Per A-LAC, $\alpha_c$=0.05, la prima violazione avviene a metà stream (mediana t = 5 710 su 23 826; 10-90%: 4 969-13 516), non all'inizio. La posizione media nello stream delle 3 sequenze di test più "difficili" è 0.59 nei seed con violazione e 0.38 in quelli senza. Meccanismo: il pool (calibrazione + prefisso dello stream) assorbe sequenze facili e il quantile scende; quando arriva una sequenza con molti errori confidenti (0000, 0013) $F_s(\hat q_t)$ è già sotto $1-\alpha_c$. Stesso schema per A-APS (mediana t = 7 117) e B-APS (8 080).

![[exp2_yolo_quantile_path.png]]

La quota di score oltre il quantile di popolazione $q_{pop}(0.95)$ varia per sequenza da 0.017 (0001) a 0.265 (0000) in A-LAC, da 0.025 a 0.099 in B-LAC:

![[exp2_yolo_tail_per_seq.png]]

## Risultati — diagnostica CMD (PASSO 4)

Stream di test con l'ordine del seed 0 (23 826 score), soglie dalle sequenze di calibrazione, 300 permutazioni. Test adattati da `04_cmd_atc/experiment_verify_cmd_atc.py` (A, B, C) più tre aggiunte dichiarate: **A2** (nullo scambiabile: permutazione delle singole detection; il nullo di ATC, A1, permuta l'ordine delle unità indipendenti, qui le sequenze, e non ha potenza contro la dipendenza *dentro* una sequenza, perché lo stream osservato è esso stesso una di quelle permutazioni), **C2** (Ville al livello operativo, soglia = quantile 0.90 di D_cal, $\hat p$=0.9, alternativa q=0.7), **D** (χ² di omogeneità tra le 21 sequenze della quota di score > $q_{pop}(1-\alpha)$).

| test | A-LAC | B-LAC | A-APS | B-APS |
|---|---|---|---|---|
| A: R² osservato (continuo) | 0.125 | 0.127 | 0.024 | 0.026 |
| A1: p perm. sequenze (min su 4 soglie) | 0.033 | 0.067 | 0.000 | 0.000 |
| A2: p perm. detection (R² nullo, 95° pct ≈ 0.0005) | 0.000 | 0.000 | 0.000 | 0.000 |
| B: autocorr. lag 1 (banda ±0.013) | +0.295 | +0.302 | +0.086 | +0.050 |
| C1: Ville mediana, P(sup M ≥ 10) (nominale ≤ 0.1) | 0.721 | 0.717 | 0.145 | 0.164 |
| C2: Ville livello 0.90 | 0.250 | 0.317 | 0.129 | 0.077 |
| D: χ², $\alpha$=0.05 (20 gdl) | **1514** | **116** | 1494 | 2721 |
| D: χ², $\alpha$=0.10 | 936 | 225 | 2113 | 4264 |
| **P(viol) PACER, $\alpha_c$=0.05** | **0.42** | **0.00** | **0.51** | **0.50** |

Lettura (evidenza **non dimostrativa**: CMD è un'assunzione, il test può solo non rifiutarla):

- **CMD è rifiutata in tutti e quattro i casi**, compreso B-LAC dove PACER non viola: A2 con p < 1/300, autocorrelazione fuori banda a tutti i lag, Ville C1 ≈ 7 volte il nominale sugli score LAC. È la dipendenza attesa a 10 Hz (lo stesso oggetto in frame consecutivi ha score quasi uguali). Coerente con CMD condizione sufficiente, non necessaria.
- **Il test CMD da solo non separa i casi che violano.** B-LAC è dipendente quanto A-LAC (R², lag-1, Ville praticamente uguali). Ciò che li separa è il **test D**: l'eterogeneità della coda tra sequenze è 13× più piccola in B-LAC (χ² 116) che in A-LAC (1514) e negli APS (1494-2721), che sono esattamente i casi con P(viol) > $\delta_c$. Con 4 punti è un'indicazione, non una dimostrazione.
- Nella variante A l'autocorrelazione risale ai lag 4-5 (0.15, 0.21): probabilmente un effetto dell'ordine dentro il frame (≈ 4-5 detection per frame, ordinate per confidenza).
- Per APS il $\hat p$=0.5 di C1 è sbagliato sullo stream (P(x=1) = 0.59-0.62): C1 non è interpretabile, vale C2.

## Criteri di accettazione (spec §11)

1. **PACER-LAC P(viol) ≤ $\delta_c$ per ogni $\alpha_c$: NON soddisfatto in A** (0.420, 0.150, 0.105), **soddisfatto in B** (0.000 pool, ≤ 0.080 boot). PACER-APS non soddisfatto (0.50-0.65). Il superamento è accompagnato dal rifiuto di CMD, ma CMD è rifiutata anche in B-LAC: la spiegazione più specifica è l'eterogeneità tra sequenze (test D).
2. **Statico e non calibrato mostrano le violazioni attese: soddisfatto.** Non calibrato P(viol) = 1 ovunque, miscov 0.86-1.0 (con YOLO per sotto-confidenza, nel sintetico per sovra-confidenza). Statico: P(viol) boot 0.37-0.77 (LAC), miscov > $\alpha_c$ a 0.05 e 0.15 (0.051, 0.154, 0.157).
3. **Size media < 2 su 3 classi per almeno un $\alpha_c$: soddisfatto, ma va qualificato.** Con LAC la size è 0.89-0.99 per ogni $\alpha_c$ perché l'errore di YOLO (2.7%) è sotto $\alpha_c$, coerente con la regola dell'Esp. 1 ("informativo solo se errore < $\alpha_c$"). Però la size < 1 deriva da **insiemi vuoti** (1-11% con PACER) e dal **sacrificio dei ciclisti** (miscov per ciclista 0.83-0.88). Con APS size 1.45-1.74 e ciclisti coperti meglio (miscov 0.22-0.36).
4. **Scelte dichiarate: soddisfatto** (tabella sopra e docstring).

## Confronto con l'esperimento sintetico

| | Esp. 1 (sintetico) | Esp. 2 (YOLO/KITTI) |
|---|---|---|
| tasso di errore | imposto (0-30%), uniforme sulle classi | 2.7% (A), concentrato al 97% su ciclista→pedone (791 errori su 813); 0.05% (B) |
| confidenze | sovra-confidenti | **sotto-confidenti** (ECE 0.33) |
| PACER-LAC sotto la dipendenza | P(viol) = 0 sotto CMD; 0.20 con `ar1` | 0 in B, 0.105-0.42 in A |
| cosa rompe la garanzia | raffiche di confusione (`ar1`) | errori concentrati in poche **sequenze** |
| size PACER-LAC, $\alpha_c$=0.05 | 1.51 (conf 0) - 2.96 (conf 0.3) | 0.99 (errore 2.7% < $\alpha_c$) |
| statico | P(viol) 0.37-0.49 | P(viol) boot 0.37-0.77 |
| LAC vs APS | stessa validità, LAC più efficiente | LAC più efficiente e più valido; APS degenere (score ≈ 0.9999) |

Il punto in cui il livello 1 diventa informativo segue la regola dell'Esp. 1: con errore 2.7% bastano $\alpha_c$ ≥ 0.05 per avere singoletti. Ma il sintetico aveva confusione indipendente dalla classe; sul reale la confusione è concentrata su una classe rara, e la copertura marginale la nasconde.

## Limiti

- **Garanzia condizionata all'oggetto rilevato**: recall 0.658 e precisione 0.727 (TAU_DET = 0.25) non sono coperte. I ciclisti hanno anche la recall più bassa (0.506).
- **Pochi ciclisti indipendenti**: 37 tracce (36 con almeno un TP), 11 sequenze. La miscov per ciclista dipende da poche tracce, quasi tutte sbagliate per intero o corrette per intero.
- **Unità statistica**: PACER conta ogni detection come un campione; con errori raggruppati per traccia e sequenza l'informazione effettiva è dell'ordine delle sequenze (21) e delle tracce (~850). Il margine KL calcolato con $n\approx 6\,000$ è troppo stretto per l'eterogeneità tra sequenze.
- **Split fisso**: una sola scelta delle sequenze di calibrazione; P(viol) di statico/non calibrato nella colonna "pool" è degenere (0/1). Non è stata studiata la sensibilità alla scelta di D_cal.
- **$F_s$ di riferimento**: con sequenze eterogenee la "vera" $F_s$ non è ben definita; "pool" (tutti i TP) e "boot" (bootstrap per sequenza) danno conclusioni qualitativamente uguali per PACER-LAC.
- **Tassonomia COCO vs KITTI**: l'errore ciclista→pedone è in parte strutturale (COCO etichetta il ciclista come `person` + `bicycle`); un detector addestrato su KITTI avrebbe un altro profilo di errore.
- **APS** sulle sigmoidi rinormalizzate è degenere: la quasi totalità della massa va a una classe, gli score sono ≈ 0.9999 e il quantile dipende da confidenze residue dell'ordine di 1e-5.
- **Dominio**: KITTI è diurno e senza meteo avverso; nessuno shift di dominio testato. Lag fisso a 0 (il caso lag > 0 non è stato fatto).
- Scelte non da spec (TAU_DET, ordine nel frame, regole di ignore, nessun filtro di difficoltà) potrebbero cambiare i numeri; la sensibilità è stata misurata solo per TAU_DET (sull'errore di classe, non sulla calibrazione).

## Possibili passi successivi

- **PACER Mondrian per classe** (quantile per classe vera), per la copertura condizionata dei ciclisti.
- **PACER a blocchi** (unità = sequenza o traccia), per allineare il margine all'informazione effettiva.
- **Insiemi mai vuoti** (aggiungere l'argmax se l'insieme è vuoto): conserva la copertura, va valutato l'effetto sulla size.
- Ripetere con un detector addestrato su KITTI o su BDD100K/nuScenes (più ciclisti) e con lag > 0.

Collegamenti: [[Idea e Analisi Letteratura|PACER]], [[Dimostrazione TUPAC sotto dipendenza a martingala (CMD)]], [[Esperimento 1 - Calibrazione classificatore multi-classe (sintetico)]].

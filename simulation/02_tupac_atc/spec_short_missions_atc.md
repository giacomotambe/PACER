# Spec — Missioni brevi indipendenti su ATC (stride=1, chunking temporale)

## 0. Motivazione

Lo sweep sullo stride (§4.5 report TUPAC-MPC / §10.4 SFM) ha mostrato che stride=1 (massima sovrapposizione) introduce una forte autocorrelazione seriale dello score (ρ≈0.88 su ATC) ma **non** degrada la copertura aggregata — perché misurata su uno stream **lungo e continuo** (migliaia di eventi), dove la legge dei grandi numeri assorbe la dipendenza locale. Un vero deployment robotico però non è quasi mai un unico stream lungo: è una sequenza di **missioni brevi e indipendenti** (il caveat "flusso a orizzonte sconosciuto... proxy simulato, non una vera missione robotica continua", §5 report). Questo esperimento rompe deliberatamente la condizione favorevole del lungo stream: stessa dipendenza seriale (stride=1), ma calibrazione+test rifatte da zero, in modo indipendente, su blocchi temporali via via più corti (32→1 minuto). L'ipotesi è che il meccanismo di degrado non sia l'autocorrelazione in sé, ma la rottura della "legge dei grandi numeri" quando ogni episodio riparte da zero con pochissimi dati.

## 1. Dati

Dataset ATC (Brščić et al. 2013), **tutte le giornate disponibili**. Verificato nell'archivio dell'utente (`atc-tracking-part1.7z`, Downloads): **10 giornate** (non 11 — nessun "part2" trovato):

`20121024, 20121028, 20121031, 20121104, 20121107, 20121111, 20121114, 20121118, 20121121, 20121125`

Di queste, 3 (20121024, 20121031, 20121114) sono già preprocessate in `data_raw/`; le altre 7 sono nell'archivio grezzo (CSV nativi, ~29.4 Hz, mm) e vanno preprocessate con la stessa pipeline già usata (downsample → 2.5 Hz, mm→m, riformattazione `frame_id ped_id x y`) — **prerequisito prima della fase di codice**, non incluso in questa spec.

Solo ATC: nessun sito ETH/UCY in questo esperimento.

## 2. Split

20% training / 40% calibrazione / 40% test, stratificato per pedone **per giornata** (stesso meccanismo di `data/split.py::stratified_split`, fractions diverse dal default 33/33/33 usato altrove). Tutte e 10 le giornate contribuiscono a ciascuno split.

**Decisione aperta (da confermare)**: il 20% di training implica allenare un predittore *dedicato*, solo su ATC, invece di riusare `results/predictor.pt` (allenato sul mix a 11 siti). Ipotesi di default: training dedicato, perché l'utente ha esplicitamente allocato una quota di training — ma è l'opzione più costosa; se i tempi non lo permettono, il fallback è riusare il predittore già allenato e usare comunque lo split 20/40/40 solo per definire quali pedoni finiscono in cal/test (il 20% di training resterebbe inutilizzato).

## 3. Stride

stride=1 in tutte le fasi (training, calibrazione, test) — massima sovrapposizione, coerente con la richiesta esplicita.

## 4. La "spezzettatura" — cuore dell'esperimento

Sequenza di durate di blocco $T \in \{32, 16, 8, 4, 2, 1\}$ minuti (dimezzamento ad ogni passo, 6 livelli).

Per ogni livello $T$, per ogni giornata, si partiziona l'**asse temporale assoluto** di quella giornata (non i pedoni) in blocchi contigui non sovrapposti di durata $T$; un blocco finale più corto di $T$ viene scartato. Per ogni blocco $i$ di ogni giornata:

- $D_{cal}^{(i)}$ = finestre (8:12, stride=1) dei pedoni assegnati a *calibrazione* il cui `start_frame` cade nel blocco $i$.
- stream di test$^{(i)}$ = finestre dei pedoni assegnati a *test* il cui `start_frame` cade nello stesso blocco $i$.
- Si esegue l'intera procedura di calibrazione online **da zero** su questa coppia (warm start su $D_{cal}^{(i)}$, poi update online sullo stream$^{(i)}$) — nessuno stato (pool ordinate, contatore $s$) viene portato dal blocco $i-1$: è la formalizzazione esplicita di "come se i blocchi fossero indipendenti, con informazione nuova".

Le metriche si aggregano su **tutti** i blocchi di tutte le giornate a quel livello $T$ (media, ma soprattutto dispersione tra blocchi — §6). Completato un livello, si dimezza $T$ e si ripete.

Scala attesa (indicativa, da verificare in fase di codice): una giornata ATC dura ~11h ≈ 660 min ⇒ a $T=32$min, ~20 blocchi/giorno (~200 sui 10 giorni); a $T=1$min, ~660 blocchi/giorno (~6600 totali) — verosimilmente serve un tetto/sottocampionamento sui blocchi a $T$ piccolo per restare eseguibile.

$\alpha=0.1$, $\delta=0.1$, $H=12$ invariati. $h(t)$: default *heavy_tail* (nessun parametro di moda da stimare) — la variante *peaked* richiederebbe una moda per blocchi così corti e disomogenei, complicazione rimandata a un'eventuale estensione.

## 5. Cosa mi aspetto

- **A $T$ grandi (32, 16 min)**: blocchi ancora abbastanza popolati (centro commerciale affollato) — comportamento vicino a quanto già osservato nello sweep stride: copertura vicina al target implicito, area moderata, per tutti e tre i metodi.
- **A $T$ piccoli (2, 1 min)**: $n_0$ per blocco può scendere a poche unità/decine di eventi, specie nelle fasce orarie meno affollate. Attese tre cose distinte:
  1. **Statico per-blocco fortemente instabile**: quantile stimato su pochissimi dati ⇒ alta varianza *tra* blocchi (alcuni sotto-coprono vistosamente, altri sono artificiosamente larghi) — l'effetto principale atteso non è un calo della copertura *media*, ma un aumento netto della sua **dispersione** tra blocchi.
  2. **TUC (Hoeffding) sempre più vacuo**: il termine di correzione scala come $O(1/\sqrt{n_0})$ — con $n_0$ a una cifra il quantile tende a saturare, dando copertura ~100% ma area enorme (inefficienza estrema), già evidente a 8-4 min, drastica a 1 min.
  3. **TUPAC (Teor. 2.3)**: dovrebbe restare valido per costruzione (pensato per $n$ piccolo/crescente) — copertura media attesa vicina/sopra il target implicito su tutti i livelli, ma area in crescita marcata sotto $T\approx$4-2 min, con dispersione tra blocchi comunque minore dello statico (è il punto centrale della tesi che l'intero report supporta).
- **Casi degeneri**: a $T=1$min in fasce orarie poco affollate, $D_{cal}^{(i)}$ potrebbe avere 0-1 finestre — da gestire esplicitamente (skip del blocco) e riportare come frazione a parte, non silenziosamente ignorare.
- **Lettura d'insieme attesa**: la copertura *media* aggregata su tutti i blocchi potrebbe restare relativamente vicina al target anche a $T$ piccolo (mediata su migliaia di blocchi), **ma** la coda della distribuzione blocco-per-blocco (frazione di blocchi con sotto-copertura marcata) dovrebbe crescere sistematicamente al calare di $T$, in modo più marcato per lo statico che per TUPAC. La metrica interessante qui non è la media ma la coda — a differenza dello sweep sullo stride (dove bastava la copertura aggregata), qui l'aggregato rischia di mascherare il fenomeno che l'esperimento è pensato per mettere in luce.

## 6. Metriche da riportare (per livello $T$)

- Copertura media aggregata (TUPAC/TUC/statico), come finora.
- **Percentili della copertura per-blocco** (p5, p50, p95) — la metrica chiave.
- Area mediana (TUPAC/statico) e sua variabilità tra blocchi.
- $n_0$ medio/mediano/minimo per blocco.
- Frazione di blocchi degeneri (es. $D_{cal}^{(i)}$ con <5 finestre), esclusi e riportati a parte.
- Autocorrelazione lag-1 dentro blocco (per confermare che stride=1 produce la stessa dipendenza forte già misurata in §4.5, indipendentemente da $T$).

## 7. Fuori scope (per ora)

Nessun codice in questa fase. Solo ATC (non ETH/UCY). $\alpha$, $\delta$, $H$ invariati. Solo $h$=heavy_tail.

## 8. Prerequisiti prima del codice

- Preprocessare le 7 giornate ATC aggiuntive (§1) con la pipeline AWK già usata.
- Decidere il tetto di sottocampionamento sui blocchi a $T$ piccolo (§4).
- Confermare la decisione aperta su training dedicato vs riuso del predittore (§2).

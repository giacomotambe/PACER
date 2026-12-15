# Spec — Implementazione MPC Uniciclo con vincolo rigido sull'area dei pedoni

## 0. Obiettivo

Primo utilizzo delle regioni di confidenza calibrate con TUPAC (Teor. 2.3, stessa pipeline di calibrazione/predittore SFM-SFM) come **vincolo rigido di sicurezza** di un pianificatore, non solo come oggetto di verifica statistica (report SFM-SFM, nota CMD). Un robot a cinematica uniciclo pianifica online (MPC a orizzonte ricedente) una missione punto A → punto B attraverso un'area popolata da pedoni simulati con SFM; ad ogni ciclo di ripianificazione il vincolo "non entrare nell'ellisse di Mahalanobis calibrata di nessun pedone, a nessun passo dell'orizzonte" è imposto come vincolo **duro** del programma di ottimizzazione (non un termine di penalità soft nel costo).

## 1. Modello del robot

Cinematica uniciclo standard, stato $x=(p_x,p_y,\theta)$, controllo $u=(v,\omega)$:

$$p_x' = p_x + v\cos\theta\,dt,\quad p_y' = p_y + v\sin\theta\,dt,\quad \theta' = \theta + \omega\,dt$$

$dt = dt_{out}=0.4$s (stesso passo di uscita SFM/TUPAC, §protocollo 8:12). Vincoli sui comandi: $v\in[0,v_{max}]$, $\omega\in[-\omega_{max},\omega_{max}]$ ($v_{max}=1.6$ m/s, $\omega_{max}=2.0$ rad/s — ordine di grandezza di un differenziale da interno). Robot trattato come **punto** (nessun raggio di ingombro esplicito nel vincolo — vedi §5 Limiti).

## 2. Predizione pedoni e vincolo rigido

Ad ogni ciclo di controllo, per ciascun pedone tracciato con storico sufficiente (8 posizioni, protocollo 8:12) si richiama il predittore Social-STGCNN già allenato per lo scenario (`results/predictor_open_field.pt`, riuso — nessun riallenamento) esattamente come `predict_window()` in `calibration/online_loop.py`: un solo forward pass produce $(\mu_k,\Sigma_k)_{k=1}^{H}$, media e covarianza della posizione futura del pedone a $k$ passi.

Il vincolo rigido, per ogni pedone $j$ tra i $K$ più vicini e ogni passo $k=1,\dots,N$ dell'orizzonte MPC ($N\le H$):

$$(p_k - \mu_{j,k})^\top \Sigma_{j,k}^{-1} (p_k - \mu_{j,k}) \;\ge\; q_{tupac}(k)^2$$

dove $p_k$ è la posizione del robot pianificata al passo $k$ (funzione della sequenza di controlli, tramite il rollout cinematico §1), e $q_{tupac}(k)$ è il **raggio di Mahalanobis calibrato con TUPAC** (Teor. 2.3, stessa `calibration/quantile_tupac.py`) per l'offset $k$, così che l'ellisse $\{y:(y-\mu_{j,k})^\top\Sigma_{j,k}^{-1}(y-\mu_{j,k})\le q_{tupac}(k)^2\}$ contenga la vera posizione futura del pedone con probabilità $\ge 1-\alpha$ uniformemente nel tempo con probabilità $\ge1-\delta$ (stessa garanzia della nota CMD/report SFM-SFM). "Rigido" = vincolo di disuguaglianza imposto esattamente al risolutore (SLSQP, vincoli non lineari), non un termine soft nel costo: **nessuna traiettoria pianificata può intersecare l'ellisse**, per costruzione, se il risolutore converge.

$q_{tupac}(k)$ è precalcolato **una volta sola prima della missione** (non aggiornato online durante la missione stessa — vedi §5): calibrazione a caldo (warm start, $s=n_0$, nessun evento di test ancora osservato) su un pool $D_{cal}$ indipendente generato con lo stesso motore SFM/scenario, stessa formula di `quantile_tupac.py` (bound="kl", $h$=heavy_tail). È il raggio più conservativo disponibile "al momento del deployment", prima di qualunque esperienza online — scelta deliberatamente prudente per un vincolo di sicurezza.

## 3. Programma di ottimizzazione (NMPC, single-shooting)

Variabili: $u=(v_0,\omega_0,\dots,v_{N-1},\omega_{N-1})\in\mathbb{R}^{2N}$. Costo:

$$J(u) = w_{goal}\lVert p_N - p_B\rVert^2 + w_{stage}\sum_{k=1}^{N}\lVert p_k-p_B\rVert^2 + w_{u}\sum_{i}(v_i^2+\omega_i^2) + w_{\Delta u}\sum_i \lVert u_i-u_{i-1}\rVert^2$$

Vincoli: box su $(v_i,\omega_i)$ (§1) + vincolo rigido §2 per ciascuno dei $K\le6$ pedoni più vicini (entro un raggio di cutoff, per limitare il numero di vincoli). Risolto con `scipy.optimize.minimize(method="SLSQP")`, warm start = soluzione del ciclo precedente traslata di un passo (ricezione a orizzonte scorrevole). In caso di non convergenza/infeasibilità il robot esegue un arresto di sicurezza ($v=\omega=0$) per quel ciclo e ritenta al ciclo successivo (stato/pedoni comunque aggiornati) — evento loggato esplicitamente, mai ignorato silenziosamente.

## 4. Scenario di simulazione

Scenario `open_field` (stesso motore `sfm/model.py`, riuso identico dei parametri SFM di `config.yaml`), area quadrata 18×18 m, $n_{peds}=10$ pedoni **fissi in numero** con obiettivi rigenerati appena raggiunti (popolazione persistente, come `simulate_open_field_continuous`, qui riscritta per essere avanzata a passi esterni interlacciati col ciclo MPC) — nessuna reazione dei pedoni al robot (vedi §5). Il robot parte da $A=(1,1)$ e punta a $B=(17,17)$ (diagonale, attraversa necessariamente l'area centrale dove i pedoni si muovono). Missione terminata quando il robot è entro 0.5 m da $B$ o dopo un tetto di passi.

## 5. Limiti dichiarati

- **Pedoni non reagiscono al robot**: il motore SFM non include il robot come agente nelle forze di repulsione — è il caso peggiore/più conservativo per la sicurezza del robot (nessun aiuto implicito dai pedoni che si scansano), ma non è realistico quanto un'interazione bidirezionale; lasciato per estensione futura.
- **Robot puntiforme**: nessun raggio di ingombro esplicito sommato al vincolo — un margine fisico andrebbe aggiunto inflazionando l'ellisse (Minkowski) o sottraendo un termine di raggio euclideo conservativo, non implementato qui.
- **$q_{tupac}(k)$ fissato prima della missione** (warm start, $s=n_0$), non aggiornato online durante la corsa: coerente con "vincolo di sicurezza al deployment", ma non sfrutta il restringimento dell'intervallo che l'aggiornamento online porterebbe con l'esperienza — una scelta conservativa esplicita, non un limite tecnico (l'aggiornamento online è disponibile in `calibration/online_loop.py` e potrebbe essere collegato in un'estensione).
- Predittore riusato (`predictor_open_field.pt`, allenato su scenario open_field senza robot in scena): coerente con l'assenza del robot nel motore SFM (§ punto 1), ma il predittore non ha mai visto un "ostacolo che pianifica" nei dati di training.
- $K\le6$ pedoni più vicini entro un raggio di cutoff come vincoli attivi (non tutti i pedoni in scena): approssimazione per contenere il costo del risolutore, ragionevole perché i pedoni lontani non possono intersecare l'orizzonte di pianificazione (pochi secondi) del robot.

## 6. Metriche di verifica riportate

- Margine minimo del vincolo pianificato (dovrebbe essere sempre $\ge0$, altrimenti il risolutore ha violato il vincolo "rigido" — segnalerebbe un bug).
- Distanza euclidea minima realizzata robot↔pedoni (posizioni vere, non predette) durante l'intera missione — verifica di sicurezza reale, indipendente dal vincolo pianificato.
- Frazione di cicli con arresto di sicurezza (fallback SLSQP).
- Esito missione (raggiunta/non raggiunta) e tempo impiegato.

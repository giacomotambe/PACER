"""
Controllo della dipendenza tra traiettorie (§3 della spec).

Scelta implementativa (non univocamente specificata dalla spec, documentata
qui e nel report): la soglia k_dep e' applicata a livello di FINESTRA/COPPIA
(pedone primario, ciascun vicino presente nella finestra) — non a livello di
intero run. Una finestra passa il filtro k_dep se, per OGNI vicino presente
in TUTTI gli istanti osservati, la distanza dal pedone primario supera
r_ij + k_dep*B in OGNI istante osservato (lettura diretta della formula §3).

- k_dep grande: solo finestre con vicini "lontani" (poca/nessuna interazione
  di forza sociale col primario nella finestra osservata) restano nel pool —
  dipendenza minima. E' il regime usato per training/D_cal (§4: sempre a
  dipendenza minima, k_dep_baseline).
- k_dep -> 0: nessun filtro efficace (soglia -> r_ij), quindi anche incontri
  ravvicinati/fortemente interagenti restano nel pool — dipendenza massima:
  pedoni il cui moto e' stato osservabilmente accoppiato dalla forza di
  repulsione sociale (§2) finiscono nello stream di test, rompendo l'IID
  richiesta dal flusso Z_1,Z_2,... (nota, §12.6) in modo controllato e
  quantificabile — e' esattamente l'esperimento di §5.

La manopola alternativa rho (§3, "eventualmente combinabile") non e'
implementata qui — fuori scope, vedi report §... — ma l'interfaccia (una
funzione filter_windows_by_kdep) e' pronta ad accogliere un filtro analogo.
"""
import numpy as np


def passes_kdep(obs_abs, primary_idx, radius, B, k_dep):
    """obs_abs: (T,N,2) posizioni assolute osservate di tutti i nodi della
    finestra. Ritorna True se OGNI vicino soddisfa d(primary,vicino) >
    2*radius + k_dep*B in TUTTI gli istanti osservati."""
    T, N, _ = obs_abs.shape
    if N <= 1:
        return True
    threshold = 2 * radius + k_dep * B
    primary_pos = obs_abs[:, primary_idx, :]              # (T,2)
    for n in range(N):
        if n == primary_idx:
            continue
        d = np.linalg.norm(obs_abs[:, n, :] - primary_pos, axis=1)  # (T,)
        if np.any(d <= threshold):
            return False
    return True


def filter_windows_by_kdep(windows, radius, B, k_dep):
    return [w for w in windows if passes_kdep(w["obs_abs"], w["primary_idx"], radius, B, k_dep)]

"""Percorsi comuni della simulazione: un solo posto che dice dove stanno le
librerie condivise, le configurazioni, i modelli e i dati.

Gli script nascono da due progetti unici (SFM e ATC), poi divisi in cartelle
numerate: ogni script usa la propria cartella per i risultati e prende da qui
tutto cio' che sta altrove. Importare questo modulo aggiunge le librerie
condivise a sys.path.

ATTENZIONE: i due progetti chiamavano "predictor.pt" due modelli DIVERSI.
PREDICTOR_ATC e' allenato su ATC + ETH/UCY, PREDICTOR_SFM su corridoio SFM."""
import os
import sys

SIM = os.path.dirname(os.path.abspath(__file__))
COMMON = os.path.join(SIM, "00_common")
SFM = os.path.join(SIM, "01_tupac_sfm")

# --- configurazioni
CONFIG_SFM = os.path.join(COMMON, "config.yaml")
CONFIG_ATC = os.path.join(COMMON, "config_atc.yaml")

# --- modelli (fra parentesi lo script che li produce)
PREDICTOR_SFM = os.path.join(SFM, "results", "predictor.pt")                        # 01/experiment/dependency_sweep.py
PREDICTOR_DENSITY = os.path.join(SFM, "results", "predictor_density_sweep.pt")      # 01/experiment/density_sweep.py
PREDICTOR_OPEN_SWEEP = os.path.join(SFM, "results", "predictor_open_field_sweep.pt")  # 01/experiment/dependency_sweep_scenario.py
PREDICTOR_OPEN = os.path.join(SFM, "results", "predictor_open_field.pt")            # 01/experiment/scenario_comparison.py
PREDICTOR_ATC = os.path.join(SIM, "model_checkpoint", "predictor.pt")

# --- dati
DATA_RAW = os.path.join(SIM, "data_raw_atc")                 # atc_*.txt e siti ETH/UCY
SCORES_ATC = os.path.join(DATA_RAW, "scores.npz")            # score ufficiali ATC + ETH/UCY
CACHE_SFM = os.path.join(SIM, "03_cmd_sfm", "extra_independent_run_ablation",
                         "precompute_cache.pkl")             # block_experiment.py

# la prima voce ha la precedenza; la cartella dello script resta sempre davanti
_LIBRERIE = [os.path.join(COMMON, d) for d in
             ("sfm", "predictor", "calibration", "evaluation", "visualization", "data")]
_LIBRERIE += [os.path.join(SIM, "05_windowing", "data"),
              os.path.join(SIM, "10_betting_integration")]
for _p in reversed(_LIBRERIE):
    if _p not in sys.path:
        sys.path.insert(1, _p)


def cartella_di(file):
    """Cartella dello script; crea results/ e figures/ e ci si sposta, per gli
    script che usano percorsi relativi."""
    qui = os.path.dirname(os.path.abspath(file))
    for d in ("results", "figures"):
        os.makedirs(os.path.join(qui, d), exist_ok=True)
    os.chdir(qui)
    return qui

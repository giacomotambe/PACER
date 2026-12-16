"""ADE/FDE del predittore puro (§6 spec, ultimo punto) su test a dipendenza
minima — indipendente dalla calibrazione."""
import os
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "01_tupac_sfm"))   # sweep SFM


def ade_fde(Mu_test, Truth_test):
    err = np.linalg.norm(Mu_test - Truth_test, axis=-1)   # (n,H)
    ade = err.mean()
    fde = err[:, -1].mean()
    ade_per_k = err.mean(axis=0)
    return ade, fde, ade_per_k


if __name__ == "__main__":
    data = np.load(os.path.join(ROOT, "results/ade_fde_baseline.npz"))
    ade, fde, ade_per_k = ade_fde(data["Mu"], data["Truth"])
    print(f"ADE (Social-STGCNN, test dipendenza minima) = {ade:.4f} m")
    print(f"FDE = {fde:.4f} m")

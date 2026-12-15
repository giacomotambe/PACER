"""PASSO 1 -- conteggio istanze GT KITTI tracking (21 sequenze di training).
Istanza = (frame, box). Traccia = (sequenza, track_id). Mappatura su C (spec §3):
Pedestrian -> pedone; Cyclist -> ciclista; Car/Van/Truck -> veicolo.
Esclusi: Person_sitting, Tram, Misc, DontCare (quest'ultimo solo come regione da ignorare).
"""
import os
import pandas as pd

LABEL_DIR = os.path.expanduser("~/data/kitti_tracking/data_tracking_label_2/training/label_02")
COLS = ["frame", "track_id", "type", "truncated", "occluded", "alpha", "x1", "y1", "x2", "y2",
        "h", "w", "l", "x", "y", "z", "rot_y"]
KITTI_TO_C = {"Pedestrian": "pedone", "Cyclist": "ciclista", "Car": "veicolo", "Van": "veicolo", "Truck": "veicolo"}


def load_labels():
    dfs = []
    for f in sorted(os.listdir(LABEL_DIR)):
        d = pd.read_csv(os.path.join(LABEL_DIR, f), sep=" ", header=None, names=COLS)
        d["seq"] = f[:4]
        dfs.append(d)
    return pd.concat(dfs, ignore_index=True)


if __name__ == "__main__":
    df = load_labels()
    print("Tipi KITTI (istanze):"); print(df["type"].value_counts().to_string(), "\n")
    df["cls"] = df["type"].map(KITTI_TO_C)
    g = df.dropna(subset=["cls"])
    inst = g.pivot_table(index="seq", columns="cls", values="frame", aggfunc="count", fill_value=0)
    trk = g.drop_duplicates(["seq", "track_id"]).pivot_table(index="seq", columns="cls", values="frame",
                                                            aggfunc="count", fill_value=0)
    order = ["pedone", "ciclista", "veicolo"]
    inst, trk = inst.reindex(columns=order, fill_value=0), trk.reindex(columns=order, fill_value=0)
    tab = pd.concat({"istanze": inst, "tracce": trk}, axis=1)
    tab.loc["TOT"] = tab.sum()
    print(tab.to_string())
    # istanze "facili" (stile KITTI: occluded<=1, truncated<=0.3, altezza box >= 25 px)
    e = g[(g.occluded <= 1) & (g.truncated <= 0.3) & ((g.y2 - g.y1) >= 25)]
    print("\nIstanze con occluded<=1, truncated<=0.3, h_box>=25px:")
    print(e["cls"].value_counts().reindex(order).to_string())
    tab.to_csv(os.path.join(os.path.dirname(__file__), "results", "exp1_yolo_gt_counts.csv"))

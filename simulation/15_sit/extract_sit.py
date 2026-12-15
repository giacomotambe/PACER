"""Estrazione delle traiettorie da SiT (rev. 2026-11-12).

Legge dai zip delle scene SOLO label_3d/*.txt e ego_trajectory/*.txt (pochi KB per
frame), senza estrarre LiDAR e immagini. Formato SiT (verificato su Crossroad_1):
  label_3d/<f>.txt     : classe  classe:id  h w l  x y z  yaw   (frame del LiDAR, 10 Hz)
  ego_trajectory/<f>.txt: 16 valori, matrice 4x4 riga per riga = posa del robot
200 frame per scena = 20 s. Output per scena: data/<scena>.npz con
  frames (F,), ids (M,), cls (M,), pos_local (F, M, 3) NaN se assente, ego (F, 4, 4)
I zip ancora in download (.partial) sono saltati. Uso:
  python -I extract_sit.py <cartella GT> [scena ...]
"""
import os
import re
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")
SCENES = ["Cafe_street", "Three-way_Intersection", "Three_way_Intersection", "Outdoor_Alley", "Crossroad", "Subway_Entrance",
          "Courtyard", "Hallway", "Corridor", "Cafeteria", "Lobby"]


def fnum(name):
    return int(re.findall(r"(\d+)\.txt$", name)[0])


def extract(zpath, out):
    z = zipfile.ZipFile(zpath)
    names = z.namelist()
    lab = sorted((n for n in names if n.startswith("label_3d/") and n.endswith(".txt")), key=fnum)
    ego = {fnum(n): n for n in names if n.startswith("ego_trajectory/") and n.endswith(".txt")}
    frames = [fnum(n) for n in lab]
    rows = []
    for fi, n in enumerate(lab):
        for line in z.read(n).decode(errors="replace").splitlines():
            p = line.split()
            if len(p) < 9:
                continue
            rows.append((fi, p[0], p[1], float(p[5]), float(p[6]), float(p[7])))
    keys = sorted({r[2] for r in rows})
    kid = {k: i for i, k in enumerate(keys)}
    cls = [""] * len(keys)
    pos = np.full((len(frames), len(keys), 3), np.nan)
    for fi, c, k, x, y, zz in rows:
        pos[fi, kid[k]] = (x, y, zz)
        cls[kid[k]] = c
    E = np.full((len(frames), 4, 4), np.nan)
    for fi, f in enumerate(frames):
        if f in ego:
            v = [float(t) for t in re.split(r"[,\s]+", z.read(ego[f]).decode().strip()) if t]
            if len(v) == 16:
                E[fi] = np.array(v).reshape(4, 4)
    np.savez_compressed(out, frames=np.array(frames), ids=np.array(keys), cls=np.array(cls), pos_local=pos, ego=E)
    return len(frames), len(keys), sum(c == "Pedestrian" for c in cls)


def main():
    root = sys.argv[1]
    only = set(sys.argv[2:])
    os.makedirs(OUT, exist_ok=True)
    for sc in sorted(os.listdir(root)):
        d = os.path.join(root, sc)
        if not os.path.isdir(d) or sc not in SCENES:
            continue
        for f in sorted(os.listdir(d)):
            if not f.endswith(".zip"):
                continue
            name = f[:-4]
            if only and name not in only:
                continue
            out = os.path.join(OUT, name + ".npz")
            if os.path.exists(out):
                continue
            try:
                nf, nk, npd = extract(os.path.join(d, f), out)
                print(f"{name}: {nf} frame, {nk} oggetti, {npd} pedoni", flush=True)
            except Exception as e:      # zip incompleto o corrotto
                print(f"{name}: SALTATO ({type(e).__name__}: {e})", flush=True)


if __name__ == "__main__":
    main()

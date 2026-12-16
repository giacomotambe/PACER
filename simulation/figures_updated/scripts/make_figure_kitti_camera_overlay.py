"""Equivalente KITTI della mappa ATC: non esiste una planimetria top-down per
KITTI (nessun occupancy grid), quindi l'equivalente naturale e' il frame
camera reale della sequenza, con i 3 pedoni scelti per la figura di
overlay evidenziati (stessi colori/ID), usando i bounding box 2D nativi
del file label_02 (nessuna proiezione 3D->2D necessaria, i bbox sono gia'
in pixel immagine)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PACER_ROOT = os.environ.get("PACER_ROOT") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # simulation/
IMG_PATH = os.path.join(PACER_ROOT, "figures_updated", "_kitti_camera_frame_tmp.png")

SEQ, FRAME = "0015", 50
targets = [5, 8, 14]
colors = ["#1f77b4", "#d62728", "#2ca02c"]

# bbox (l,t,r,b) per i 3 pedoni, dal file label_02 0015.txt, frame 50
bboxes = {
    5:  (527.002814, 156.587064, 550.336148, 206.960170),
    8:  (414.098249, 159.564219, 436.764916, 214.610423),
    14: (351.828869, 167.735499, 377.495536, 219.757675),
}

img = Image.open(IMG_PATH)
fig, ax = plt.subplots(figsize=(11, 4.2))
ax.imshow(img)

for i, pid in enumerate(targets):
    c = colors[i % len(colors)]
    l, t, r, b = bboxes[pid]
    rect = patches.Rectangle((l, t), r - l, b - t, linewidth=2.4,
                              edgecolor=c, facecolor="none", zorder=3)
    ax.add_patch(rect)
    y_off = t - 10 - (i % 2) * 24
    ax.text((l + r) / 2, y_off, f"pedestrian {i+1}", color="white", fontsize=10,
            ha="center", va="bottom", zorder=4,
            bbox=dict(facecolor=c, edgecolor="none", pad=1.8, alpha=0.9))

ax.set_title(f"Real KITTI camera frame (sequence {SEQ}, frame {FRAME}): "
             f"the 3 pedestrians shown in the trajectory figure", fontsize=13)
ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
out_path = os.path.join(HERE, "kitti_camera_frame_overlay.png")
fig.savefig(out_path, dpi=170, bbox_inches="tight")
plt.close(fig)
print("saved", out_path)

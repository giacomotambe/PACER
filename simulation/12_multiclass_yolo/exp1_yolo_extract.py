"""
Esperimento 2 (livello 1 su dati reali) -- PASSO 2: estrazione confidenze YOLO + associazione GT.
Spec: notes/PACER/Specifiche implemntazione/Spec Implementazione Esperimento YOLO (livello 1 su dati reali).md

Fase A (--infer): YOLOv8n (COCO, 80 classi) su KITTI tracking, 21 sequenze di training, camera image_02.
  predict(conf=0.001, iou=0.7, agnostic_nms=True, max_det=300, imgsz=640, batch 1, fp32).
  Forward hook sul modulo Detect: si cattura l'output grezzo [1, 4+80, N_anchor] (box xywh + 80 sigmoidi),
  si riapplica la NMS di Ultralytics con gli stessi parametri e return_idxs=True, e si leggono le 80 sigmoidi
  delle colonne sopravvissute. Verifica: per ogni box max(kappa80)==boxes.conf, argmax==boxes.cls, box uguali.
  Output: results/exp1_yolo_raw_dets.csv.gz (tutti i box, con le confidenze delle 6 classi COCO mappate).

Fase B (--match): collasso 80 -> C, filtro di detection, matching ungherese, metriche descrittive.

SCELTE (dichiarate; quelle non fissate dalla spec sono marcate [NON SPEC]):
  * Collasso: kappa(c|x) = MAX delle confidenze COCO mappate su c (spec §4.3; non somma: le sigmoidi non sommano a 1).
      Variante A (3 classi): pedone<-person; ciclista<-bicycle,motorcycle; veicolo<-car,bus,truck.
      Variante B (2 classi) [NON SPEC, concordata]: vru<-person,bicycle,motorcycle; veicolo<-car,bus,truck.
  * GT: Pedestrian->pedone, Cyclist->ciclista, Car/Van/Truck->veicolo. In KITTI tracking l'etichetta "Person"
      e' l'analogo di "Person_sitting" della spec: esclusa.
  * [NON SPEC] Soglia operativa di detection TAU_DET=0.25 (default Ultralytics) su max_c kappa(c|x): i box sotto
      soglia non sono "oggetti rilevati". conf=0.001 serve solo a non perdere box in estrazione; la sensibilita'
      a TAU_DET in {0.05,0.10,0.25,0.50} e' riportata.
  * Matching: ungherese uno-a-uno che massimizza la somma degli IoU. Coppia ammessa se IoU>=0.5, oppure
      (spec §3, regola ciclista) se GT=Cyclist, IoU>=0.3 e classe COCO del box in {person,bicycle,motorcycle}.
      [NON SPEC] Un box di altra classe (es. car) con IoU>=0.5 su un Cyclist e' ammesso: e' un errore di classe reale.
  * Regioni ignorate: [NON SPEC] un box non associato e' ignorato (ne' FP ne' FN) se l'intersezione con una
      regione DontCare copre >=50% dell'area del box, oppure se ha IoU>=0.5 con un GT di classe esclusa
      (Person, Tram, Misc).
  * [NON SPEC] Nessun filtro di difficolta' sul GT (troncati/occlusi inclusi); recall riportata anche sul
      sottoinsieme "facile" (occluded<=1, truncated<=0.3, altezza>=25px).
  * ECE: 15 bin uguali; top-label (max kappa vs argmax corretto) e one-vs-rest per classe (kappa_c vs 1[S=c]).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.expanduser("~/pacer/.ultralytics"))

DATA = os.path.expanduser("~/data/kitti_tracking")
IMG_DIR = os.path.join(DATA, "data_tracking_image_2/training/image_02")
LBL_DIR = os.path.join(DATA, "data_tracking_label_2/training/label_02")
WEIGHTS = os.path.expanduser("~/pacer/weights/yolov8n.pt")
RAW_CSV = os.path.join(RES, "exp1_yolo_raw_dets.csv.gz")

CONF, IOU_NMS, MAX_DET, IMGSZ = 0.001, 0.7, 300, 640
TAU_DET = 0.25
TAU_SWEEP = (0.05, 0.10, 0.25, 0.50)
IOU_MATCH, IOU_CYC, DC_COVER, IOU_EXCL = 0.5, 0.3, 0.5, 0.5
N_BINS = 15

COCO_KEEP = {"person": 0, "bicycle": 1, "car": 2, "motorcycle": 3, "bus": 5, "truck": 7}
CYC_COCO = {0, 1, 3}
VARIANTS = {
    "A": {"classes": ["pedone", "ciclista", "veicolo"],
          "map": {"pedone": ["person"], "ciclista": ["bicycle", "motorcycle"], "veicolo": ["car", "bus", "truck"]},
          "gt": {"Pedestrian": "pedone", "Cyclist": "ciclista", "Car": "veicolo", "Van": "veicolo", "Truck": "veicolo"}},
    "B": {"classes": ["vru", "veicolo"],
          "map": {"vru": ["person", "bicycle", "motorcycle"], "veicolo": ["car", "bus", "truck"]},
          "gt": {"Pedestrian": "vru", "Cyclist": "vru", "Car": "veicolo", "Van": "veicolo", "Truck": "veicolo"}},
}
GT_TYPES = ["Pedestrian", "Cyclist", "Car", "Van", "Truck"]
EXCL_TYPES = ["Person", "Tram", "Misc"]
LCOLS = ["frame", "track_id", "type", "truncated", "occluded", "alpha", "x1", "y1", "x2", "y2",
         "h", "w", "l", "x", "y", "z", "rot_y"]
SEQS = [f"{i:04d}" for i in range(21)]


# ---------------------------------------------------------------- fase A
def run_inference():
    import torch
    from ultralytics import YOLO
    from ultralytics.utils import nms, ops

    model = YOLO(WEIGHTS)
    model.predict(np.zeros((375, 1242, 3), np.uint8), conf=CONF, iou=IOU_NMS, agnostic_nms=True,
                  max_det=MAX_DET, imgsz=IMGSZ, device=0, verbose=False)  # warm-up: crea il predictor
    detect = model.predictor.model.model.model[-1]
    cap = {}

    def hook(mod, inp, out):
        cap["raw"] = (out[0] if isinstance(out, (tuple, list)) else out).detach()
    detect.register_forward_hook(hook)
    pre = model.predictor.model.register_forward_pre_hook(lambda m, i: cap.__setitem__("shape", i[0].shape[2:]))

    rows, chk = [], dict(n_img=0, n_box=0, n_box_mismatch=0, max_dconf=0.0, n_cls_mismatch=0, max_dxyxy=0.0)
    keep_idx = list(COCO_KEEP.values())
    for seq in SEQS:
        frames = sorted(os.listdir(os.path.join(IMG_DIR, seq)))
        for fn in frames:
            r = model.predict(os.path.join(IMG_DIR, seq, fn), conf=CONF, iou=IOU_NMS, agnostic_nms=True,
                              max_det=MAX_DET, imgsz=IMGSZ, device=0, verbose=False)[0]
            raw = cap["raw"]  # [1, 84, N]
            out, keepi = nms.non_max_suppression(raw, CONF, IOU_NMS, None, True, max_det=MAX_DET, return_idxs=True)
            idx = keepi[0].view(-1)
            kap = raw[0, 4:, idx].T.float()  # [n, 80] sigmoidi dei box sopravvissuti
            xyxy = ops.scale_boxes(cap["shape"], out[0][:, :4].clone(), r.orig_shape)
            chk["n_img"] += 1
            n = len(r.boxes)
            if kap.shape[0] != n:
                chk["n_box_mismatch"] += 1
                continue
            chk["n_box"] += n
            if n:
                kmax, kcls = kap.max(1)
                chk["max_dconf"] = max(chk["max_dconf"], float((kmax - r.boxes.conf).abs().max()))
                chk["n_cls_mismatch"] += int((kcls != r.boxes.cls.long()).sum())
                chk["max_dxyxy"] = max(chk["max_dxyxy"], float((xyxy - r.boxes.xyxy).abs().max()))
            b = r.boxes.xyxy.cpu().numpy()
            k = kap.cpu().numpy()
            kk = k[:, keep_idx]
            other = np.delete(k, keep_idx, axis=1).max(1) if n else np.zeros(0)
            fr = int(fn[:-4])
            for j in range(n):
                rows.append((seq, fr, j, *b[j], int(k[j].argmax()), float(k[j].max()), *kk[j], other[j]))
        print(f"  seq {seq}: {len(frames)} frame, box cumulati {len(rows)}", flush=True)
    pre.remove()
    cols = ["seq", "frame", "det", "x1", "y1", "x2", "y2", "coco_cls", "coco_conf"] + \
           [f"k_{c}" for c in COCO_KEEP] + ["k_other_max"]
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(RAW_CSV, index=False, float_format="%.6g")
    chk["ok"] = bool(chk["n_box_mismatch"] == 0 and chk["n_cls_mismatch"] == 0 and chk["max_dconf"] < 1e-5)
    json.dump(chk, open(os.path.join(RES, "exp1_yolo_hook_check.json"), "w"), indent=2)
    print("verifica hook:", chk)


# ---------------------------------------------------------------- fase B
def load_gt():
    dfs = []
    for s in SEQS:
        d = pd.read_csv(os.path.join(LBL_DIR, f"{s}.txt"), sep=" ", header=None, names=LCOLS)
        d["seq"] = s
        dfs.append(d)
    return pd.concat(dfs, ignore_index=True)


def iou_mat(a, b):
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9), inter / (aa[:, None] + 1e-9)


def collapse(df):
    for v, spec in VARIANTS.items():
        for c in spec["classes"]:
            df[f"k{v}_{c}"] = df[[f"k_{n}" for n in spec["map"][c]]].max(1)
    return df


def match(raw, gt, tau):
    """Ritorna (detections, gt_status): detections con stato TP/FP/IGN, GT validi con flag matched."""
    from scipy.optimize import linear_sum_assignment
    det = raw[raw[[f"kA_{c}" for c in VARIANTS["A"]["classes"]]].max(1) >= tau].copy()
    det["status"], det["gt_row"], det["iou"] = "FP", -1, 0.0
    gt = gt.copy(); gt["matched"] = False
    gtv = gt[gt.type.isin(GT_TYPES)]
    gti = gt[gt.type.isin(EXCL_TYPES + ["DontCare"])]
    dg, vg, ig = det.groupby(["seq", "frame"]).groups, gtv.groupby(["seq", "frame"]).groups, gti.groupby(["seq", "frame"]).groups
    status, gtrow, ious = det["status"].to_numpy(object), det["gt_row"].to_numpy(), det["iou"].to_numpy()
    pos = {i: p for p, i in enumerate(det.index)}
    matched = set()
    B = det[["x1", "y1", "x2", "y2"]].to_numpy(); cc = det["coco_cls"].to_numpy()
    G = gt[["x1", "y1", "x2", "y2"]].to_numpy(); T = gt["type"].to_numpy()
    gpos = {i: p for p, i in enumerate(gt.index)}
    for key, didx in dg.items():
        dp = np.array([pos[i] for i in didx])
        free = np.ones(len(dp), bool)
        if key in vg:
            gp = np.array([gpos[i] for i in vg[key]])
            iou, _ = iou_mat(B[dp], G[gp])
            ok = iou >= IOU_MATCH
            cyc = (T[gp] == "Cyclist")[None, :] & np.isin(cc[dp], list(CYC_COCO))[:, None] & (iou >= IOU_CYC)
            ok |= cyc
            if ok.any():
                r, c = linear_sum_assignment(np.where(ok, -iou, 1e6))
                for a, b in zip(r, c):
                    if ok[a, b]:
                        status[dp[a]] = "TP"; gtrow[dp[a]] = gt.index[gp[b]]; ious[dp[a]] = iou[a, b]
                        free[a] = False; matched.add(gt.index[gp[b]])
        if key in ig and free.any():
            gp = np.array([gpos[i] for i in ig[key]])
            iou, cover = iou_mat(B[dp[free]], G[gp])
            isdc = T[gp] == "DontCare"
            ign = ((cover >= DC_COVER) & isdc[None, :]).any(1) | ((iou >= IOU_EXCL) & ~isdc[None, :]).any(1)
            status[dp[free][ign]] = "IGN"
    det["status"], det["gt_row"], det["iou"] = status, gtrow, ious
    gt.loc[list(matched), "matched"] = True
    tp = det.status == "TP"
    det["gt_type"] = None; det["track_id"] = -1
    det.loc[tp, "gt_type"] = gt.loc[det.loc[tp, "gt_row"], "type"].to_numpy()
    det.loc[tp, "track_id"] = gt.loc[det.loc[tp, "gt_row"], "track_id"].to_numpy()
    for v, spec in VARIANTS.items():
        det[f"true{v}"] = det["gt_type"].map(spec["gt"])
        K = det[[f"k{v}_{c}" for c in spec["classes"]]].to_numpy()
        det[f"pred{v}"] = np.array(spec["classes"])[K.argmax(1)]
    return det, gt[gt.type.isin(GT_TYPES)]


def ece(conf, correct, nb=N_BINS):
    edges = np.linspace(0, 1, nb + 1)
    b = np.clip(np.digitize(conf, edges[1:-1]), 0, nb - 1)
    out, e = [], 0.0
    for i in range(nb):
        m = b == i
        if m.any():
            out.append((edges[i], edges[i + 1], int(m.sum()), float(conf[m].mean()), float(correct[m].mean())))
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return e, out


def describe(det, gtv, tau, verbose=True, figs=False):
    summ = {"tau_det": tau}
    tp, fp, ign = (det.status == "TP").sum(), (det.status == "FP").sum(), (det.status == "IGN").sum()
    summ.update(n_det=int(len(det)), TP=int(tp), FP=int(fp), IGN=int(ign), precision=float(tp / max(tp + fp, 1)))
    easy = (gtv.occluded <= 1) & (gtv.truncated <= 0.3) & ((gtv.y2 - gtv.y1) >= 25)
    rec = {}
    for name, m in [("tutti", np.ones(len(gtv), bool)), ("facili", easy.to_numpy())]:
        g = gtv[m]
        rec[name] = {cls: float(g[g.type.map(VARIANTS["A"]["gt"]) == cls].matched.mean())
                     for cls in VARIANTS["A"]["classes"]}
        rec[name]["totale"] = float(g.matched.mean())
    summ["recall"] = rec
    T = det[det.status == "TP"]
    for v, spec in VARIANTS.items():
        C = spec["classes"]
        cm = pd.crosstab(pd.Categorical(T[f"true{v}"], C), pd.Categorical(T[f"pred{v}"], C), dropna=False)
        cm.index.name, cm.columns.name = "vera", "argmax"
        K = T[[f"k{v}_{c}" for c in C]].to_numpy(); S = pd.Categorical(T[f"true{v}"], C).codes
        err = float((K.argmax(1) != S).mean())
        e_top, bins_top = ece(K.max(1), (K.argmax(1) == S).astype(float))
        e_cls = {c: ece(K[:, i], (S == i).astype(float)) for i, c in enumerate(C)}
        summ[v] = {"n_TP": int(len(T)), "class_error": float(err),
                   "class_error_per_true": {c: float((K.argmax(1) != S)[S == i].mean()) for i, c in enumerate(C)},
                   "n_per_true": {c: int((S == i).sum()) for i, c in enumerate(C)},
                   "confusion": cm.to_dict(), "ECE_toplabel": float(e_top),
                   "ECE_per_class": {c: float(e_cls[c][0]) for c in C},
                   "mean_sum_kappa": float(K.sum(1).mean())}
        if verbose:
            print(f"\n[variante {v}] TP={len(T)} errore di classe={err:.4f}  ECE top-label={e_top:.4f}  "
                  f"ECE per classe=" + ", ".join(f"{c}:{e_cls[c][0]:.4f}" for c in C) +
                  f"  media sum(kappa)={K.sum(1).mean():.3f}")
            print(cm.to_string())
            print("errore per classe vera:", {c: round(x, 4) for c, x in summ[v]["class_error_per_true"].items()})
        if figs:
            reliability_fig(v, C, K, S, bins_top, e_top, e_cls)
    if verbose:
        print(f"\nTAU_DET={tau}: det={len(det)} TP={tp} FP={fp} IGN={ign} precisione={summ['precision']:.4f}")
        print("recall tutti:", {k: round(x, 4) for k, x in rec["tutti"].items()})
        print("recall facili:", {k: round(x, 4) for k, x in rec["facili"].items()})
    return summ


def reliability_fig(v, C, K, S, bins_top, e_top, e_cls):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(C) + 1, figsize=(3.6 * (len(C) + 1), 3.6), sharey=True)
    def panel(ax, bins, title):
        lo = np.array([b[0] for b in bins]); hi = np.array([b[1] for b in bins])
        acc = np.array([b[4] for b in bins]); cnt = np.array([b[2] for b in bins])
        ax.bar(lo, acc, width=hi - lo, align="edge", color="#4C72B0", edgecolor="white", alpha=.85, label="freq. osservata")
        ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="calibrazione perfetta")
        for l, h, a, n in zip(lo, hi, acc, cnt):
            ax.text((l + h) / 2, min(a + .02, .97), f"{n}", ha="center", fontsize=6, rotation=90)
        ax.set_title(title, fontsize=9); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("confidenza")
    panel(axs[0], bins_top, f"top-label (max $\\kappa$)\nECE={e_top:.3f}")
    axs[0].set_ylabel("frazione corretta / S=c"); axs[0].legend(fontsize=7, loc="upper left")
    for i, c in enumerate(C):
        panel(axs[i + 1], e_cls[c][1], f"$\\kappa$({c}) vs 1[S={c}]\nECE={e_cls[c][0]:.3f}")
    fig.suptitle(f"YOLOv8n su KITTI tracking, variante {v} (TP, TAU_DET={TAU_DET})", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"exp1_yolo_reliability_{v}.png"), dpi=150); plt.close(fig)


def run_match():
    os.makedirs(FIG, exist_ok=True)
    raw = collapse(pd.read_csv(RAW_CSV, dtype={"seq": str}))
    gt = load_gt()
    summs = {}
    for tau in TAU_SWEEP:
        det, gtv = match(raw, gt, tau)
        main = tau == TAU_DET
        if main:
            print("=" * 30, f"TAU_DET={tau} (principale)", "=" * 30)
        summs[tau] = describe(det, gtv, tau, verbose=main, figs=main)
        if main:
            keep = ["seq", "frame", "det", "track_id", "status", "gt_type", "iou", "x1", "y1", "x2", "y2",
                    "coco_cls", "coco_conf"] + [c for c in det.columns if c.startswith(("kA_", "kB_"))] + \
                   ["trueA", "predA", "trueB", "predB"]
            det[keep].sort_values(["seq", "frame", "det"]).to_csv(
                os.path.join(RES, "exp1_yolo_detections.csv"), index=False, float_format="%.6g")
    print("\nSensibilita' a TAU_DET:")
    print(f"{'tau':>5s} {'det':>7s} {'TP':>6s} {'FP':>6s} {'prec':>6s} {'rec':>6s} {'errA':>6s} {'errB':>6s} {'ECEtopA':>8s}")
    for tau, s in summs.items():
        print(f"{tau:5.2f} {s['n_det']:7d} {s['TP']:6d} {s['FP']:6d} {s['precision']:6.3f} "
              f"{s['recall']['tutti']['totale']:6.3f} {s['A']['class_error']:6.4f} {s['B']['class_error']:6.4f} "
              f"{s['A']['ECE_toplabel']:8.4f}")
    json.dump({str(k): v for k, v in summs.items()}, open(os.path.join(RES, "exp1_yolo_extract_summary.json"), "w"),
              indent=2, default=str)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--infer", action="store_true"); ap.add_argument("--match", action="store_true")
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    if a.infer or not os.path.exists(RAW_CSV):
        run_inference()
    if a.match or not a.infer:
        run_match()

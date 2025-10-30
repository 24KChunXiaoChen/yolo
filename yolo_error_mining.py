"""
simple_error_vis.py

极简版说明：
- 类别：0 -> fire (red), 1 -> smoke (gray)
- 仅当图片存在问题（任意：FP 或 FN 或 localization issue）时才输出可视化图
- 可视化规则（简化）：
    - GT 框：单实线（类别颜色）
    - Pred 框：单虚线（类别颜色，短虚线以便看得清）
- 不再区分 FP/FN/loc，统一标记为“有问题待查看”
- 简洁、易读，便于快速观察检测与标注差距
- 运行前请安装依赖： ultralytics, opencv-python, matplotlib, numpy
"""

import os
import glob
from pathlib import Path
import numpy as np
import cv2
from ultralytics import YOLO
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ---------- config ----------
MODEL_PATH = r"C:\Users\Administrator\Desktop\ai\ultralytics\train\test\error_mining\test.pt"
IMAGES_DIR = r"C:\Users\Administrator\Desktop\ai\ultralytics\train\test\error_mining\datasets\Images"
LABELS_DIR = r"C:\Users\Administrator\Desktop\ai\ultralytics\train\test\error_mining\datasets\labels"
OUT_DIR = r"C:\Users\Administrator\Desktop\ai\ultralytics\train\test\error_mining\datasets\output"

CONF_THRES = 0.25
IOU_THRES = 0.5
LOCALIZATION_IoU_THRES = 0.7

# class mapping: 0->fire, 1->smoke
CLASS_MAP = {0: "fire", 1: "smoke"}
CLASS_COLOR = {"fire": (1.0, 0.0, 0.0), "smoke": (0.5, 0.5, 0.5)}  # matplotlib RGB (0-1)

os.makedirs(OUT_DIR, exist_ok=True)

# ---------- helpers ----------
def load_yolo_label(txt_path, img_w, img_h):
    if not os.path.exists(txt_path):
        return np.zeros((0,4)), []
    boxes, classes = [], []
    with open(txt_path, 'r', encoding='utf-8') as f:
        for ln in f:
            s = ln.strip()
            if not s: continue
            p = s.split()
            if len(p) < 5: continue
            cls = int(float(p[0])); cx, cy, w, h = map(float, p[1:5])
            x1 = max(0, (cx - w/2) * img_w); y1 = max(0, (cy - h/2) * img_h)
            x2 = min(img_w, (cx + w/2) * img_w); y2 = min(img_h, (cy + h/2) * img_h)
            boxes.append([x1,y1,x2,y2]); classes.append(cls)
    return (np.array(boxes, dtype=float) if boxes else np.zeros((0,4)), classes)

def xyxy_iou(a, b):
    xA = max(a[0], b[0]); yA = max(a[1], b[1])
    xB = min(a[2], b[2]); yB = min(a[3], b[3])
    interW = max(0, xB-xA); interH = max(0, yB-yA)
    inter = interW * interH
    areaA = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    areaB = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    union = areaA + areaB - inter
    return 0.0 if union <= 0 else inter/union

def simple_match(gt_boxes, gt_classes, pred_boxes, pred_classes, iou_thresh=IOU_THRES):
    # 贪婪按 IoU 匹配（考虑类别）
    pairs = []
    for gi,g in enumerate(gt_boxes):
        for pi,p in enumerate(pred_boxes):
            if gt_classes and pred_classes and gt_classes[gi] != pred_classes[pi]:
                continue
            iou = xyxy_iou(g, p)
            if iou >= 0.0:
                pairs.append((gi, pi, iou))
    pairs.sort(key=lambda x: x[2], reverse=True)
    gt_used, pred_used = set(), set(); matches = []
    for gi,pi,iou in pairs:
        if gi in gt_used or pi in pred_used: continue
        if iou >= iou_thresh:
            matches.append((gi, pi, iou))
            gt_used.add(gi); pred_used.add(pi)
    unmatched_gt = [i for i in range(len(gt_boxes)) if i not in gt_used]
    unmatched_pred = [i for i in range(len(pred_boxes)) if i not in pred_used]
    return matches, unmatched_gt, unmatched_pred

# ---------- minimal visualization ----------
def save_if_issue(img_path, gt_boxes, gt_classes, pred_boxes, pred_classes, matches, unmatched_gt, unmatched_pred, out_dir=OUT_DIR):
    # 只要存在任意问题（FP/FN/local）就保存：简化逻辑
    has_issue = len(unmatched_gt) > 0 or len(unmatched_pred) > 0 or any(m[2] < LOCALIZATION_IoU_THRES for m in matches)
    if not has_issue:
        return False
    img = cv2.imread(img_path)
    if img is None:
        print("read fail:", img_path); return False

    fig, ax = plt.subplots(1,1, figsize=(10,7))
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.axis('off')

    # 绘制 GT：单实线（类别颜色）
    for box, cls in zip(gt_boxes, gt_classes):
        x1,y1,x2,y2 = box
        cname = CLASS_MAP.get(cls, str(cls))
        color = CLASS_COLOR.get(cname, (1,0,0))
        rect = patches.Rectangle((x1,y1), x2-x1, y2-y1, linewidth=2, edgecolor=color, facecolor='none', linestyle='-')
        ax.add_patch(rect)

    # 绘制 Pred：单虚线（类别颜色，短虚线）
    dash_style = (0, (4,3))  # 短虚线，便于观察
    for box, cls in zip(pred_boxes, pred_classes):
        x1,y1,x2,y2 = box
        cname = CLASS_MAP.get(cls, str(cls))
        color = CLASS_COLOR.get(cname, (1,0,0))
        rect = patches.Rectangle((x1,y1), x2-x1, y2-y1, linewidth=2, edgecolor=color, facecolor='none', linestyle=dash_style)
        ax.add_patch(rect)

    save_folder = Path(out_dir) / "issues"
    save_folder.mkdir(parents=True, exist_ok=True)
    save_path = save_folder / (Path(img_path).stem + ".png")
    plt.title(Path(img_path).name, fontsize=10)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return True

# ---------- main ----------
def run():
    model = YOLO(MODEL_PATH)
    images = sorted(glob.glob(os.path.join(IMAGES_DIR, "*.*")))
    images = [p for p in images if Path(p).suffix.lower() in ('.jpg', '.jpeg', '.png')]
    print(f"Found {len(images)} images")

    saved = 0
    for img_path in images:
        img = cv2.imread(img_path)
        if img is None:
            print("skip read fail:", img_path); continue
        h,w = img.shape[:2]
        base = Path(img_path).stem
        gt_path = os.path.join(LABELS_DIR, base + ".txt")
        gt_boxes, gt_classes = load_yolo_label(gt_path, w, h)

        # inference (single)
        res = model.predict(source=img_path, conf=CONF_THRES, verbose=False)
        r = res[0] if isinstance(res, (list,tuple)) else res
        if getattr(r, 'boxes', None) is None or len(r.boxes) == 0:
            pred_boxes = np.zeros((0,4)); pred_classes = []
        else:
            pred_boxes = r.boxes.xyxy.cpu().numpy()
            pred_classes = r.boxes.cls.cpu().numpy().astype(int).tolist()

        matches, unmatched_gt, unmatched_pred = simple_match(gt_boxes, gt_classes, pred_boxes, pred_classes, iou_thresh=IOU_THRES)
        if save_if_issue(img_path, gt_boxes, gt_classes, pred_boxes, pred_classes, matches, unmatched_gt, unmatched_pred):
            saved += 1
            print(f"SAVED: {base} (GT:{len(gt_boxes)} Pred:{len(pred_boxes)} TP:{len(matches)} FP:{len(unmatched_pred)} FN:{len(unmatched_gt)})")
        else:
            print(f"OK: {base}")

    print(f"Done. saved {saved} problematic images to {Path(OUT_DIR)/'issues'}")

if __name__ == "__main__":
    run()

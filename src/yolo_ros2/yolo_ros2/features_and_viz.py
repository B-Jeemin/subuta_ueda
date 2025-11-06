# -*- coding: utf-8 -*-
"""
features_and_viz — 色特徴抽出/可視化ユーティリティ
- Lab抽出（KP近傍パッチ中央値）
- スケルトン描画・ラベル描画
- 変更点：
  * id_color_from_id に LRU キャッシュを追加（微小高速化）
"""

import numpy as np
import cv2
from functools import lru_cache

# ====== 定数（COCO-17）======
KP_NUM = 17
KP_CONF_THR = 0.3
PATCH_COEFF = 0.01
PATCH_MIN = 3
PATCH_MAX = 31

# Lab EMA
LAB_ALPHA = 0.3
USE_MEDIAN_AB = True

# 合成スコア正規化（参考値）
AB_NORM   = 15.0

# 可視化（エッジ定義）
SKELETON_EDGES = [
    (0,1),(0,2),(1,3),(2,4),
    (5,7),(7,9),(6,8),(8,10),
    (11,13),(13,15),(12,14),(14,16),
    (5,6),(11,12),(5,11),(6,12)
]

# KP重み（必要なら距離計算に利用）
KP_WEIGHTS = np.array([
    0.8, 0.6, 0.6, 0.5, 0.5,
    1.2, 1.2, 1.0, 1.0, 0.9, 0.9,
    1.2, 1.2, 1.0, 1.0, 0.9, 0.9
], dtype=float)


def iou_xyxy(boxA, boxB):
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    inter = max(0.0, xB - xA) * max(0.0, yB - yA)
    areaA = max(1.0, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    areaB = max(1.0, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))
    return inter / (areaA + areaB - inter + 1e-6)


def safe_patch_bounds(x, y, half, w, h):
    x1, x2 = max(0, x - half), min(w, x + half + 1)
    y1, y2 = max(0, y - half), min(h, y + half + 1)
    return x1, x2, y1, y2


def ab_from_lab_patch(lab_img, x, y, patch_size, use_median=True):
    """Lab画像(uint8, HxWx3)から (L*, a*, b*) のパッチ代表値を返す."""
    H, W = lab_img.shape[:2]
    if not (0 <= x < W and 0 <= y < H):
        return 0.0, 0.0, 0.0
    half = patch_size // 2
    x1, x2, y1, y2 = safe_patch_bounds(x, y, half, W, H)
    patch = lab_img[y1:y2, x1:x2]
    if patch.size == 0:
        return 0.0, 0.0, 0.0
    L = patch[:, :, 0].astype(np.float32)
    a = patch[:, :, 1].astype(np.float32)
    b = patch[:, :, 2].astype(np.float32)
    if use_median:
        return float(np.median(L)), float(np.median(a)), float(np.median(b))
    else:
        return float(L.mean()), float(a.mean()), float(b.mean())


def masked_ab_distance(f1, m1, f2, m2, weights=None):
    """可視KP交差のみで a*,b* のL2距離を重み平均."""
    vis = m1 & m2
    if not np.any(vis):
        return np.inf, 0
    w = np.ones((KP_NUM,), dtype=float) if weights is None else weights
    sub1 = f1[vis][:, 1:3]
    sub2 = f2[vis][:, 1:3]
    dists = np.sqrt(np.sum((sub1 - sub2) ** 2, axis=1))
    wv = w[vis]
    mean_dist = float(np.sum(dists * wv) / np.sum(wv))
    return mean_dist, int(np.count_nonzero(vis))


@lru_cache(maxsize=512)
def id_color_from_id(_id: int):
    """表示用の安定色：idから決定（LRUキャッシュ）"""
    rng = np.random.default_rng(int(_id) + 12345)
    r, g, b = rng.integers(60, 220, size=3).tolist()
    return (int(b), int(g), int(r))  # BGR


def draw_label_with_bg(img, text, box_tl, box_color,
                       font=cv2.FONT_HERSHEY_SIMPLEX, font_scale=0.5, thickness=1,
                       pad=3, alpha=0.7):
    x1, y1 = int(box_tl[0]), int(box_tl[1])
    (tw, th), bl = cv2.getTextSize(text, font, font_scale, thickness)
    tx, ty = x1, y1 - 4
    rect_x1 = tx - pad
    rect_y1 = ty - th - bl - pad
    if rect_y1 < 0:
        rect_y1 = y1 + pad
    rect_x2 = rect_x1 + tw + 2 * pad
    rect_y2 = rect_y1 + th + bl + 2 * pad
    H, W = img.shape[:2]
    rect_x1 = max(0, min(rect_x1, max(0, W - (tw + 2 * pad))))
    rect_x2 = min(W - 1, rect_x1 + tw + 2 * pad)
    rect_y1 = max(0, rect_y1)
    rect_y2 = min(H - 1, rect_y2)
    roi = img[rect_y1:rect_y2, rect_x1:rect_x2]
    if roi.size > 0:
        overlay = roi.copy()
        cv2.rectangle(overlay, (0, 0), (overlay.shape[1]-1, overlay.shape[0]-1), box_color, -1)
        cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)
    lum = 0.299 * box_color[2] + 0.587 * box_color[1] + 0.114 * box_color[0]
    text_color = (0, 0, 0) if lum > 160 else (255, 255, 255)
    cv2.putText(img, text, (rect_x1 + pad, rect_y2 - bl - pad),
                font, font_scale, text_color, thickness, cv2.LINE_AA)


def draw_skeleton(img, kps_xy, kps_cf):
    """KP信頼度で点線を描画（YOLOv8 17KP想定）"""
    if kps_xy is None or len(kps_xy) == 0:
        return
    base_colors = [
        (50, 50, 220),(50, 140, 220),(50, 190, 220),(50, 190, 50),
        (220, 50, 50),(180, 50, 220),(140, 0, 140),(220, 220, 50),
        (50, 140, 180),(220, 180, 220),(130, 130, 130),(50, 100, 50),
        (90, 70, 20),(50, 140, 140),(80, 120, 180),(20, 20, 110),(40, 70, 70)
    ]
    pts = {}
    for idx in range(min(len(kps_xy), KP_NUM)):
        xy = kps_xy[idx]; cf = kps_cf[idx] if kps_cf is not None and len(kps_cf) > idx else 1.0
        if cf < KP_CONF_THR: continue
        x, y = int(xy[0]), int(xy[1])
        pts[idx] = (x, y)
        cv2.circle(img, (x, y), 2, base_colors[idx], -1, lineType=cv2.LINE_AA)
    for i, j in SKELETON_EDGES:
        if i in pts and j in pts:
            c1, c2 = base_colors[i], base_colors[j]
            lc = ((c1[0] + c2[0]) // 2, (c1[1] + c2[1]) // 2, (c1[2] + c2[2]) // 2)
            cv2.line(img, pts[i], pts[j], lc, 2, lineType=cv2.LINE_AA)

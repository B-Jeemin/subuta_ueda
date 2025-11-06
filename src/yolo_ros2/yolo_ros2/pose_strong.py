#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
skeleton_pose_unified_id — BoxMOT BoT-SORT/StrongSORT対応・継続描画＋同一gid二重割当て防止
- 既定: BoT-SORT（BoxMOT）
- tracker_backend: "botsort" | "strongsort"
- ReID重みは Path で渡す（BoxMOT側が .suffix を参照するため）
- BoxMOT には GPU が見えるときのみ device="0"、見えないときは "cpu" を渡す
- Ultralytics YOLOv8-Pose で骨格、Lab色特徴でID補強（外観は未使用でもOK）
"""

import os
import time
from pathlib import Path
import numpy as np
import cv2
import torch
import rclpy
from rclpy.node import Node
import message_filters
from ultralytics import YOLO
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from rclpy.qos import (QoSProfile, QoSReliabilityPolicy,
                       QoSHistoryPolicy, QoSDurabilityPolicy)

# ====== 先に環境の粗を除去（BoxMOTのselect_device対策）======
# 不正な 'CUDA_VISIBLE_DEVICES=cuda' が入っていると GPU が0枚扱いになる
if os.environ.get("CUDA_VISIBLE_DEVICES", "").lower() == "cuda":
    os.environ.pop("CUDA_VISIBLE_DEVICES")

# ====== 性能最適化（固定解像度なら有効） ======
torch.backends.cudnn.benchmark = True

# ====== 定数 ======
KP_NUM = 17
KP_CONF_THR = 0.3
PATCH_COEFF = 0.01
PATCH_MIN = 3
PATCH_MAX = 31

# ReID（色）
LAB_ALPHA = 0.3
USE_MEDIAN_AB = True
KP_WEIGHTS = np.array([
    0.8, 0.6, 0.6, 0.5, 0.5,
    1.2, 1.2, 1.0, 1.0, 0.9, 0.9,
    1.2, 1.2, 1.0, 1.0, 0.9, 0.9
], dtype=float)

# 合成スコア正規化・重み（外観は未使用でもOK）
AB_NORM   = 15.0
APP_NORM  = 0.5
W_COLOR   = 0.7
W_APP     = 0.3
UNIFIED_THR = 0.9

# 可視化
SKELETON_EDGES = [
    (0,1),(0,2),(1,3),(2,4),
    (5,7),(7,9),(6,8),(8,10),
    (11,13),(13,15),(12,14),(14,16),
    (5,6),(11,12),(5,11),(6,12)
]

# =========================================================
#  ユーティリティ
# =========================================================
def iou_xyxy(boxA, boxB):
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = max(1, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    areaB = max(1, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))
    return inter / float(areaA + areaB - inter + 1e-6)

def safe_patch_bounds(x, y, half, w, h):
    x1, x2 = max(0, x - half), min(w, x + half + 1)
    y1, y2 = max(0, y - half), min(h, y + half + 1)
    return x1, x2, y1, y2

def ab_from_lab_patch(lab_img, x, y, patch_size, use_median=True):
    """Lab画像(uint8, HxWx3)から (a*, b*) のパッチ代表値を返す."""
    H, W = lab_img.shape[:2]
    if not (0 <= x < W and 0 <= y < H):
        return 0.0, 0.0
    half = patch_size // 2
    x1, x2, y1, y2 = safe_patch_bounds(x, y, half, W, H)
    patch = lab_img[y1:y2, x1:x2]
    if patch.size == 0:
        return 0.0, 0.0
    a = patch[:, :, 1].astype(np.float32)
    b = patch[:, :, 2].astype(np.float32)
    if use_median:
        return float(np.median(a)), float(np.median(b))
    else:
        return float(a.mean()), float(b.mean())

def id_color_from_gid(gid: int):
    """表示用の安定色：gidから決定（グローバル乱数汚染なし）"""
    rng = np.random.default_rng(int(gid) + 12345)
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

# =========================================================
#  Tracker ラッパ（BoxMOT 現行API対応／I/F統一）
# =========================================================
class TrackerWrapper:
    """
    backend="botsort"     -> create_tracker('botsort', ...)
    backend="strongsort"  -> create_tracker('strongsort', ...)
    - update(dets_xyxycfcls, frame_bgr) -> list(dict: {"id":int,"xyxy":(x1,y1,x2,y2)})
    """
    def __init__(self, backend: str, device_hint: str = "auto", half=False, reid_model: str|None=None):
        method = backend.strip().lower()
        if method not in ("botsort", "strongsort"):
            raise ValueError(f"unknown tracker_backend: {backend}")

        # ---- BoxMOT が期待する device 文字列へ正規化 ----
        #  - "0","1",... または "cpu"（"cuda" は NG）
        if device_hint == "auto":
            if torch.cuda.is_available() and torch.cuda.device_count() > 0:
                tracker_device = "0"
            else:
                tracker_device = "cpu"
        else:
            tracker_device = device_hint if device_hint not in ("cuda", "CUDA") else "cpu"

        try:
            from boxmot.tracker_zoo import create_tracker
            cfg_path = None  # BoxMOT 既定設定

            # ReIDモデル（未指定なら軽量既定）
            if reid_model is None and method in ("strongsort", "botsort"):
                reid_model = "osnet_x0_25_msmt17.pt"

            # ★ BoxMOT側は Path を期待（download_model 内で .suffix を使うため）
            reid_model_path = None if reid_model in (None, "", "none", "off") else Path(reid_model)

            self._tracker = create_tracker(
                method, cfg_path, reid_model_path, tracker_device, half, per_class=False,with_cmc=False
            )

            # ReIDモデル搭載時のウォームアップ（あれば）
            if hasattr(self._tracker, "model") and hasattr(self._tracker.model, "warmup"):
                try:
                    self._tracker.model.warmup()
                except Exception:
                    pass
        except Exception as e:
            raise ImportError(f"[TrackerWrapper] 'boxmot' のインポート/初期化に失敗: {e}")

    def update(self, dets_xyxycfcls: np.ndarray, frame_bgr: np.ndarray):
        """
        dets: Mx6 float32 [x1,y1,x2,y2,conf,cls]
        戻り: list[{"id":tid, "xyxy":(x1,y1,x2,y2)}]
        """
        if dets_xyxycfcls is None or len(dets_xyxycfcls) == 0:
            dets = np.zeros((0, 6), dtype=np.float32)
        else:
            dets = dets_xyxycfcls.astype(np.float32, copy=False)

        trks = self._tracker.update(dets, frame_bgr)  # Nx8 [x1,y1,x2,y2,id,conf,cls,ind]
        out = []
        if trks is None or len(trks) == 0:
            return out
        H, W = frame_bgr.shape[:2]
        for row in trks:
            row = np.asarray(row).ravel()
            if row.shape[0] < 5:
                continue
            x1, y1, x2, y2 = map(int, row[:4].tolist())
            tid = int(row[4])
            x1 = max(0, min(x1, W-1)); x2 = max(0, min(x2, W-1))
            y1 = max(0, min(y1, H-1)); y2 = max(0, min(y2, H-1))
            out.append({"id": tid, "xyxy": (x1, y1, x2, y2)})
        return out

# =========================================================
#  ノード本体
# =========================================================
class SkeletonPoseUnifiedID(Node):
    def __init__(self):
        super().__init__('skeleton_pose_unified_id')  # ★ node名は不変

        # ---- パラメータ ----
        self.declare_parameter('pose_weights', 'yolov8n-pose.pt')
        self.declare_parameter('detection_interval', 1)
        self.declare_parameter('color_only', True)
        self.declare_parameter('tracker_backend', 'strongsort')  # "botsort" | "strongsort"
        self.declare_parameter('reid_model', 'osnet_x0_25_msmt17.pt')  # 絶対パス可／"none"で無効

        self.pose_weights = str(self.get_parameter('pose_weights').value)
        self.detection_interval = int(self.get_parameter('detection_interval').value)
        self.color_only_param = bool(self.get_parameter('color_only').value)
        self.tracker_backend = str(self.get_parameter('tracker_backend').value)
        self.reid_model = str(self.get_parameter('reid_model').value)

        self.add_on_set_parameters_callback(self._on_param_set)

        # ---- Device/half の自動判定（YOLO 用）----
        self.bridge = CvBridge()
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            self.device = torch.device('cuda:0')
            self.use_half = True
        else:
            self.device = torch.device('cpu')
            self.use_half = False

        # ---- YOLOv8 Pose ----
        self.pose_model = YOLO(self.pose_weights)
        self.pose_model.to(self.device)
        try:
            if self.use_half:
                self.pose_model.model.half()
        except Exception:
            pass
        try:
            dummy = np.zeros((480, 640, 3), dtype=np.uint8)
            with torch.inference_mode():
                _ = self.pose_model(dummy, conf=0.1, iou=0.5, verbose=False)
        except Exception:
            pass

        # ---- Tracker（BoxMOT）----
        self.tracker = TrackerWrapper(
            self.tracker_backend,
            device_hint="auto",          # GPUが見えたら "0"、無ければ "cpu"
            half=self.use_half,
            reid_model=self.reid_model   # ★ Pathに変換されて渡る
        )

        # ---- 統一IDメモリ ----
        self.gid_feat_ema = {}   # gid -> (17,3) [L,a,b]
        self.gid_mask_ema = {}   # gid -> (17,) bool
        self.gid_app_ema  = {}   # gid -> (D,)（今回は未使用でもOK）
        self.id_map = {}         # track_id -> gid
        self.gid_counter = 1

        # ---- 継続描画キャッシュ ----
        self.gid_last_kps = {}   # gid -> (17,2)
        self.gid_last_kpc = {}   # gid -> (17,)

        # ---- ★ 同一gid二重割当て防止用 ----
        self._used_gids_frame = set()
        self.gid_last_bbox = {}

        # ---- ログ/管理 ----
        self.frame_index = 0
        self.t0 = time.time()

        # ---- QoS ----
        sensor_qos = QoSProfile(
            depth=10,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        viz_qos = QoSProfile(
            depth=1,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
        )

        # ---- Publisher ----
        self.image_pub = self.create_publisher(Image, '/skeleton/annotated_image', viz_qos)

        # ---- Subscribers（自動フォールバック）----
        self._use_color_only = False
        self._ats = None
        self._csub = None
        self._dsub = None
        self._setup_subscribers(sensor_qos)

        # ---- 心拍ログ ----
        self.pub_count = 0
        self.last_beat = time.time()
        self.create_timer(1.0, self._heartbeat)

        # ---- 起動後3秒publish無なら color-only に自動切替 ----
        self._fallback_deadline = time.time() + 3.0
        self._fallback_timer = self.create_timer(0.5, self._maybe_fallback_to_color_only)

        self.get_logger().info(f'[UnifiedID] device={self.device}, half={self.use_half}, '
                               f'pose="{self.pose_weights}", color_only={self.color_only_param}, '
                               f'tracker_backend="{self.tracker_backend}", reid_model="{self.reid_model}"')

    # ====== パラメータ更新 ======
    def _on_param_set(self, params):
        from rcl_interfaces.msg import SetParametersResult
        try:
            for p in params:
                if p.name == 'detection_interval':
                    val = int(p.value); val = max(1, val)
                    self.detection_interval = val
                    self.get_logger().info(f'[UnifiedID] detection_interval -> {val}')
                elif p.name == 'color_only':
                    val = bool(p.value)
                    self.color_only_param = val
                    self._reconfigure_subscribers()
                    self.get_logger().warn(f'[UnifiedID] color_only -> {val}')
                elif p.name == 'pose_weights':
                    w = str(p.value)
                    self.pose_model = YOLO(w).to(self.device)
                    try:
                        if self.use_half:
                            self.pose_model.model.half()
                    except Exception:
                        pass
                    self.pose_weights = w
                    self.get_logger().info(f'[UnifiedID] pose_weights -> {w}')
                elif p.name == 'tracker_backend':
                    bk = str(p.value)
                    self.tracker_backend = bk
                    self.tracker = TrackerWrapper(
                        bk, device_hint="auto", half=self.use_half, reid_model=self.reid_model
                    )
                    self.get_logger().info(f'[UnifiedID] tracker_backend -> {bk}')
                elif p.name == 'reid_model':
                    rm = str(p.value)
                    self.reid_model = rm
                    # トラッカ差し替え（実行中に重み変更）
                    self.tracker = TrackerWrapper(
                        self.tracker_backend, device_hint="auto", half=self.use_half, reid_model=self.reid_model
                    )
                    self.get_logger().info(f'[UnifiedID] reid_model -> {rm}')
            return SetParametersResult(success=True)
        except Exception as e:
            self.get_logger().warn(f'[UnifiedID] set_param error: {e}')
            return SetParametersResult(success=False)

    # ====== サブスク初期化 ======
    def _setup_subscribers(self, sensor_qos):
        if self.color_only_param:
            self._enable_color_only_sub(sensor_qos)
            return
        self._csub = message_filters.Subscriber(self, Image, '/camera/color/image_raw', qos_profile=sensor_qos)
        self._dsub = message_filters.Subscriber(self, Image, '/camera/aligned_depth_to_color/image_raw', qos_profile=sensor_qos)
        self._ats = message_filters.ApproximateTimeSynchronizer([self._csub, self._dsub], queue_size=10, slop=0.5)
        self._ats.registerCallback(self.synced_callback)

    def _enable_color_only_sub(self, sensor_qos):
        self._ats = None
        self._csub = None
        self._dsub = None
        self.create_subscription(Image, '/camera/color/image_raw', self.color_only_cb, sensor_qos)
        self._use_color_only = True
        self.get_logger().warn('[UnifiedID] Fallback enabled: color-only subscription (depth sync disabled)')

    def _reconfigure_subscribers(self):
        sensor_qos = QoSProfile(
            depth=10,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        if self.color_only_param and not self._use_color_only:
            self._enable_color_only_sub(sensor_qos)
        elif (not self.color_only_param) and self._use_color_only:
            self._setup_subscribers(sensor_qos)
            self._use_color_only = False
            self.get_logger().info('[UnifiedID] back to ATS (requires valid depth topic)')

    def _maybe_fallback_to_color_only(self):
        if self.pub_count > 0:
            return
        if time.time() >= self._fallback_deadline and not (self._use_color_only or self.color_only_param):
            sensor_qos = QoSProfile(
                depth=10,
                reliability=QoSReliabilityPolicy.BEST_EFFORT,
                history=QoSHistoryPolicy.KEEP_LAST,
                durability=QoSDurabilityPolicy.VOLATILE,
            )
            self._enable_color_only_sub(sensor_qos)
            self._fallback_timer.cancel()

    # ====== 心拍 ======
    def _heartbeat(self):
        now = time.time()
        fps = self.pub_count / max(1e-6, (now - self.last_beat))
        self.get_logger().info(f'[UnifiedID] heartbeat: published ~{fps:.1f} fps')
        self.pub_count = 0
        self.last_beat = now

    # ====== コールバック ======
    def color_only_cb(self, color_msg: Image):
        self._process_frame(color_msg, None)

    def synced_callback(self, color_msg: Image, depth_msg: Image):
        self._process_frame(color_msg, depth_msg)

    # ====== 1フレーム処理 ======
    def _process_frame(self, color_msg: Image, depth_msg: Image):
        annotated = None
        try:
            self._used_gids_frame.clear()

            frame = self.bridge.imgmsg_to_cv2(color_msg, 'bgr8')
            annotated = frame.copy()
            self.frame_index += 1
            do_detect = (self.frame_index % self.detection_interval == 0)
            lab_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)

            # ---- 検出 or 予測 ----
            if do_detect:
                with torch.inference_mode():
                    res = self.pose_model(frame, conf=0.35, iou=0.5, verbose=False)[0]
                boxes_xyxy = res.boxes.xyxy.cpu().numpy().astype(int) if res.boxes is not None else np.zeros((0, 4), dtype=int)
                confs      = res.boxes.conf.cpu().numpy()         if res.boxes is not None else np.zeros((0,), dtype=float)
                clss       = res.boxes.cls.cpu().numpy()          if res.boxes is not None else np.zeros((0,), dtype=float)

                if res.keypoints is not None:
                    keypoints = res.keypoints.xy.cpu().numpy()
                    kp_confs  = res.keypoints.conf.cpu().numpy()
                else:
                    keypoints = np.zeros((0, 17, 2), dtype=float)
                    kp_confs  = np.zeros((0, 17), dtype=float)

                # BoxMOT 入力: Nx6 [x1,y1,x2,y2,conf,cls]
                if boxes_xyxy.shape[0] > 0:
                    dets = np.concatenate([
                        boxes_xyxy.astype(float),
                        confs.reshape(-1, 1).astype(float),
                        clss.reshape(-1, 1).astype(float)
                    ], axis=1)
                else:
                    dets = np.zeros((0, 6), dtype=float)

                # ---- トラッカ更新 ----
                tracks = self.tracker.update(dets, frame)

                # IoUで検出とtrackを対応付け、KP/信頼度を付与
                self.last_tracks = []
                for tr in tracks:
                    x1, y1, x2, y2 = tr["xyxy"]
                    tid = tr["id"]
                    # もっともIoUが高い検出を割り当て
                    best_iou, best_idx = 0.0, -1
                    for i, box in enumerate(boxes_xyxy):
                        v = iou_xyxy((x1,y1,x2,y2), box)
                        if v > best_iou:
                            best_iou, best_idx = v, i
                    self.last_tracks.append({
                        "id": tid,
                        "xyxy": (x1,y1,x2,y2),
                        "kps_xy": keypoints[best_idx] if best_idx >= 0 else [],
                        "kps_cf": kp_confs[best_idx]  if best_idx >= 0 else [],
                        "det_conf": float(confs[best_idx]) if best_idx >= 0 else 0.0
                    })

            else:
                # 検出スキップ時：空配列で update し、継続トラックを返す
                tracks = self.tracker.update(np.zeros((0,6), dtype=float), frame)
                self.last_tracks = [{"id": tr["id"], "xyxy": tr["xyxy"], "kps_xy": [], "kps_cf": [], "det_conf": 0.0}
                                    for tr in tracks]

            # ---- 各トラック処理（Unified ID割当て＋描画）----
            for tr in self.last_tracks:
                tid = tr["id"]
                x1,y1,x2,y2 = tr["xyxy"]
                kxy_now = tr["kps_xy"]
                kcf_now = tr["kps_cf"]
                det_conf = tr["det_conf"]

                # ---- ID決定 ----
                gid = self.id_map.get(tid, None)

                # 色特徴（観測があれば抽出）
                feat_obs = None
                mask_obs = None
                if len(kxy_now) > 0:
                    h_box = max(1, y2 - y1)
                    patch = int(max(PATCH_MIN, min(PATCH_MAX, h_box * PATCH_COEFF)))
                    if patch % 2 == 0:
                        patch += 1
                    feat_obs = np.zeros((KP_NUM, 3), dtype=np.float32)
                    mask_obs = np.zeros((KP_NUM,), dtype=bool)
                    for idx, (xy, cf) in enumerate(zip(kxy_now, kcf_now)):
                        if idx >= KP_NUM or cf < KP_CONF_THR:
                            continue
                        xk, yk = int(xy[0]), int(xy[1])
                        # Labパッチから a*, b* を抽出（中央値推奨）
                        a_val, b_val = ab_from_lab_patch(lab_frame, xk, yk, patch, use_median=USE_MEDIAN_AB)
                        feat_obs[idx, 1] = a_val
                        feat_obs[idx, 2] = b_val
                        feat_obs[idx, 0] = float(lab_frame[min(max(yk, 0), lab_frame.shape[0]-1),
                                                           min(max(xk, 0), lab_frame.shape[1]-1), 0])
                        mask_obs[idx] = True

                # 新規トラック時の統一IDマッチング（候補取得）
                if gid is None:
                    gid_cand, _, _, _ = self.match_unified(feat_obs, mask_obs, None)  # 外観は使わずNone

                    # 空間ゲート：前回位置から離れすぎなら無効化
                    if gid_cand is not None and gid_cand in self.gid_last_bbox:
                        def _center(box): return ((box[0]+box[2])*0.5, (box[1]+box[3])*0.5)
                        cx, cy = _center((x1,y1,x2,y2))
                        px, py = _center(self.gid_last_bbox[gid_cand])
                        Hf, Wf = annotated.shape[:2]
                        diag = (Wf*Wf + Hf*Hf) ** 0.5 + 1e-6
                        dist_norm = ((cx - px)**2 + (cy - py)**2) ** 0.5 / diag
                        if dist_norm > 0.6:
                            gid_cand = None

                    # フレーム内重複禁止
                    if gid_cand is not None and gid_cand in self._used_gids_frame:
                        gid_cand = None

                    # 最終決定
                    if gid_cand is None:
                        gid = self.gid_counter; self.gid_counter += 1
                    else:
                        gid = gid_cand

                    self.id_map[tid] = gid
                    self._used_gids_frame.add(gid)

                # ---- EMA更新（色のみ） ----
                if feat_obs is not None and mask_obs is not None and np.any(mask_obs):
                    self.update_gid_color(gid, feat_obs, mask_obs)

                # ---- 継続描画キャッシュ更新 ----
                if len(kxy_now) > 0:
                    self.gid_last_kps[gid] = np.array(kxy_now, dtype=float)
                    self.gid_last_kpc[gid] = np.array(kcf_now, dtype=float)

                # ---- 描画 ----
                draw_kxy = kxy_now if len(kxy_now) > 0 else self.gid_last_kps.get(gid, [])
                draw_kcf = kcf_now if len(kcf_now) > 0 else self.gid_last_kpc.get(gid, np.ones((KP_NUM,), dtype=float))
                self.draw_skeleton(annotated, draw_kxy, draw_kcf)
                col = id_color_from_gid(gid)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), col, 2)
                label = f"ID:{gid} conf:{det_conf:.2f}"
                self._draw_label_with_bg(annotated, label, (x1, y1), col)

                # 空間ゲート用に直近BBoxを更新
                self.gid_last_bbox[gid] = (x1, y1, x2, y2)

        except Exception as e:
            # 落ちるよりは動かし続けてログに残す
            self.get_logger().error(f"[UnifiedID] 処理エラー: {e}")

        # ---- 画像 publish ----
        try:
            if annotated is None:
                frame = self.bridge.imgmsg_to_cv2(color_msg, 'bgr8')
                annotated = frame
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            out_msg = self.bridge.cv2_to_imgmsg(rgb, encoding='rgb8')
            out_msg.header = color_msg.header
            self.image_pub.publish(out_msg)
            self.pub_count += 1
        except Exception as e:
            self.get_logger().error(f"[UnifiedID] 画像publishエラー: {e}")

    # ====== 統一マッチング（色＋外観） ======
    def match_unified(self, feat_ab, mask_ab, feat_app):
        if not self.gid_feat_ema and not self.gid_app_ema:
            return None, None, None, None

        best_gid, best_score = None, None
        best_d_ab, best_d_app = None, None

        for gid in set(list(self.gid_feat_ema.keys()) + list(self.gid_app_ema.keys())):
            # 色距離
            d_ab = None
            if feat_ab is not None and mask_ab is not None and gid in self.gid_feat_ema:
                d_ab, n = masked_ab_distance(feat_ab, mask_ab,
                                             self.gid_feat_ema[gid],
                                             self.gid_mask_ema[gid],
                                             weights=KP_WEIGHTS)
                if n == 0:
                    d_ab = None
            # 外観距離（今回は未使用でも将来的拡張用に残す）
            d_app = None
            if (feat_app is not None) and (gid in self.gid_app_ema):
                f1 = feat_app; f2 = self.gid_app_ema[gid]
                n1 = np.linalg.norm(f1) + 1e-6; n2 = np.linalg.norm(f2) + 1e-6
                cos = float(np.dot(f1, f2) / (n1 * n2))
                d_app = 1.0 - cos

            if d_ab is None and d_app is None:
                continue

            nab  = (d_ab  / AB_NORM)  if d_ab  is not None else 1.0
            napp = (d_app / APP_NORM) if d_app is not None else 1.0
            score = W_COLOR * nab + W_APP * napp

            if (best_score is None) or (score < best_score):
                best_score = score
                best_gid = gid
                best_d_ab = d_ab
                best_d_app = d_app

        if best_score is not None and best_score < UNIFIED_THR:
            return best_gid, best_d_ab, best_d_app, best_score
        return None, best_d_ab, best_d_app, best_score

    # ====== EMA 更新 ======
    def update_gid_color(self, gid, feat_obs, mask_obs):
        if gid not in self.gid_feat_ema:
            self.gid_feat_ema[gid] = feat_obs.copy()
            self.gid_mask_ema[gid] = mask_obs.copy()
            return
        prev = self.gid_feat_ema[gid]
        prev_mask = self.gid_mask_ema[gid]
        upd = prev.copy()
        upd[mask_obs] = LAB_ALPHA * feat_obs[mask_obs] + (1.0 - LAB_ALPHA) * prev[mask_obs]
        self.gid_feat_ema[gid] = upd
        self.gid_mask_ema[gid] = prev_mask | mask_obs

    # ====== 可視化（スケルトン） ======
    def draw_skeleton(self, img, kps_xy, kps_cf):
        if kps_xy is None or len(kps_xy) == 0:
            return
        base_colors = [
            (50, 50, 220),(50, 140, 220),(50, 190, 220),(50, 190, 50),
            (220, 50, 50),(180, 50, 220),(140, 0, 140),(220, 220, 50),
            (50, 140, 180),(220, 180, 220),(130, 130, 130),(50, 100, 50),
            (90, 70, 20),(50, 140, 140),(80, 120, 180),(20, 20, 110),(40, 70, 70)
        ]
        pts = {}
        for idx, (xy, cf) in enumerate(zip(kps_xy, kps_cf)):
            if cf < KP_CONF_THR:
                continue
            x, y = int(xy[0]), int(xy[1])
            pts[idx] = (x, y)
            cv2.circle(img, (x, y), 2, base_colors[idx], -1, lineType=cv2.LINE_AA)
        for i, j in SKELETON_EDGES:
            if i in pts and j in pts:
                c1, c2 = base_colors[i], base_colors[j]
                lc = ((c1[0] + c2[0]) // 2, (c1[1] + c2[1]) // 2, (c1[2] + c2[2]) // 2)
                cv2.line(img, pts[i], pts[j], lc, 2, lineType=cv2.LINE_AA)

    def _draw_label_with_bg(self, img, text, box_tl, box_color):
        # ラベル描画（背景半透明）
        x1, y1 = int(box_tl[0]), int(box_tl[1])
        (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        tx, ty = x1, y1 - 4
        pad = 3
        alpha = 0.7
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
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)

# ====== main ======
def main(args=None):
    rclpy.init(args=args)
    node = SkeletonPoseUnifiedID()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()

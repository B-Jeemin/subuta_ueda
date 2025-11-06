#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
node_unified_tid_color_ds — YOLO-Pose + DeepSORT（StrongSORT版の安定化ロジックを移植）
- 追跡連続性は DeepSORT の tid、人物同一性は gid（色Lab + 空間ゲート で再関連付け）
- 検出フレームのみ tid→gid 投票／ロック／デバウンス、色ジャンプcooldown、再入場/全喪失バースト
- 端再入場トリガでバースト延長、継続描画キャッシュ、最新フレームのみ処理ワーカー
"""

import os, time, threading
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
from deep_sort_realtime.deepsort_tracker import DeepSort

# ====== 固定/可調パラメータ ======
KP_NUM = 17
KP_CONF_THR = 0.35       # 低信頼KPを切る（ノイズ抑制）
PATCH_COEFF = 0.01
PATCH_MIN = 3
PATCH_MAX = 31
LAB_ALPHA = 0.30
USE_MEDIAN_AB = True
AB_NORM = 15.0           # Lab距離の正規化（経験値）
EDGE_MARGIN = 8          # 端からの再入場検出用マージン

SKELETON_EDGES = [
    (0,1),(0,2),(1,3),(2,4),
    (5,7),(7,9),(6,8),(8,10),
    (11,13),(13,15),(12,14),(14,16),
    (5,6),(11,12),(5,11),(6,12)
]

torch.backends.cudnn.benchmark = True
try:
    cv2.setNumThreads(2)
except Exception:
    pass


# ====== 小ユーティリティ ======
def iou_xyxy(a, b):
    xA, yA = max(a[0], b[0]), max(a[1], b[1])
    xB, yB = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xB - xA) * max(0.0, yB - yA)
    areaA = max(1.0, (a[2]-a[0])*(a[3]-a[1]))
    areaB = max(1.0, (b[2]-b[0])*(b[3]-b[1]))
    return inter / (areaA + areaB - inter + 1e-6)

def center_of(box):
    return ((box[0]+box[2])*0.5, (box[1]+box[3])*0.5)

def safe_patch_bounds(x, y, half, w, h):
    x1, x2 = max(0, x - half), min(w, x + half + 1)
    y1, y2 = max(0, y - half), min(h, y + half + 1)
    return x1, x2, y1, y2

def ab_from_lab_patch(lab_img, x, y, patch_size, use_median=True):
    """Lab画像から(L*, a*, b*)のパッチ代表値"""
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

def id_color_from_id(_id: int):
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
    if kps_xy is None or len(kps_xy) == 0: return
    base_colors = [
        (50, 50, 220),(50, 140, 220),(50, 190, 220),(50, 190, 50),
        (220, 50, 50),(180, 50, 220),(140, 0, 140),(220, 220, 50),
        (50, 140, 180),(220, 180, 220),(130, 130, 130),(50, 100, 50),
        (90, 70, 20),(50, 140, 140),(80, 120, 180),(20, 20, 110),(40, 70, 70)
    ]
    pts = {}
    for idx, (xy, cf) in enumerate(zip(kps_xy, kps_cf)):
        if cf < KP_CONF_THR: continue
        x, y = int(xy[0]), int(xy[1])
        pts[idx] = (x, y)
        cv2.circle(img, (x, y), 2, base_colors[idx], -1, lineType=cv2.LINE_AA)
    for i, j in SKELETON_EDGES:
        if i in pts and j in pts:
            c1, c2 = base_colors[i], base_colors[j]
            lc = ((c1[0] + c2[0]) // 2, (c1[1] + c2[1]) // 2, (c1[2] + c2[2]) // 2)
            cv2.line(img, pts[i], pts[j], lc, 2, lineType=cv2.LINE_AA)


# ====== 簡易 ReAssociationManager（色 + 空間 + クールダウン + フレーム内重複防止） ======
class ReAssocParams:
    def __init__(self,
                 ab_norm=AB_NORM, color_thr=1.25,
                 iou_gate=0.40, center_gate=0.48,
                 cooldown_frames=14, ttl_frames=150):
        self.ab_norm = float(ab_norm)
        self.color_thr = float(color_thr)
        self.iou_gate = float(iou_gate)
        self.center_gate = float(center_gate)
        self.cooldown_frames = int(cooldown_frames)
        self.ttl_frames = int(ttl_frames)

class ReAssociationManager:
    def __init__(self, params: ReAssocParams):
        self.p = params
        self.tid2gid = {}
        self.gid_last_bbox = {}
        self.gid_last_frame = {}
        self.gid_cooldown_until = {}
        self.gid_counter = 1
        self._used_gids_frame = set()
        self._now_frame_idx = 0

    def start_new_frame(self, frame_idx):
        self._now_frame_idx = frame_idx
        self._used_gids_frame.clear()

    def _spatial_ok(self, bbox, gid_bbox, W, H):
        if gid_bbox is None:
            return True
        if iou_xyxy(bbox, gid_bbox) >= self.p.iou_gate:
            return True
        cx, cy = center_of(bbox); px, py = center_of(gid_bbox)
        diag = (W*W + H*H) ** 0.5 + 1e-6
        dist_norm = (((cx-px)**2 + (cy-py)**2) ** 0.5) / diag
        return dist_norm <= self.p.center_gate

    def claim_gid(self, tid, bbox, feat_ab, mask_ab,
                  gid_color_db, gid_mask_db, image_shape):
        H, W = image_shape[:2]
        # 既存マップ優先（フレーム内重複は回避）
        if tid in self.tid2gid:
            gid = self.tid2gid[tid]
            if gid not in self._used_gids_frame:
                self._used_gids_frame.add(gid)
                self.gid_last_bbox[gid] = bbox
                self.gid_last_frame[gid] = self._now_frame_idx
                return gid

        best_gid, best_score = None, None
        if feat_ab is not None and mask_ab is not None and np.any(mask_ab):
            for gid, ref in gid_color_db.items():
                if gid in self._used_gids_frame:
                    continue
                if self.gid_cooldown_until.get(gid, -1) > self._now_frame_idx:
                    continue
                if not self._spatial_ok(bbox, self.gid_last_bbox.get(gid), W, H):
                    continue
                ref_mask = gid_mask_db.get(gid)
                if ref_mask is None or not np.any(ref_mask & mask_ab):
                    continue
                sub = (feat_ab[ref_mask & mask_ab][:,1:3] - ref[ref_mask & mask_ab][:,1:3])
                d_ab = float(np.sqrt((sub*sub).sum(axis=1)).mean())
                score = d_ab
                if (best_score is None) or (score < best_score):
                    best_score = score; best_gid = gid

        if (best_gid is not None) and (best_score <= self.p.ab_norm * self.p.color_thr):
            gid = best_gid
        else:
            gid = self.gid_counter; self.gid_counter += 1

        self.tid2gid[tid] = gid
        self._used_gids_frame.add(gid)
        self.gid_last_bbox[gid] = bbox
        self.gid_last_frame[gid] = self._now_frame_idx
        return gid

    def cooldown_gid(self, gid):
        self.gid_cooldown_until[gid] = self._now_frame_idx + self.p.cooldown_frames

    def gc(self):
        expire = self._now_frame_idx - self.p.ttl_frames
        for gid, lastf in list(self.gid_last_frame.items()):
            if lastf < expire:
                self.gid_last_frame.pop(gid, None)
                self.gid_last_bbox.pop(gid, None)
                self.gid_cooldown_until.pop(gid, None)


# ====== メインノード ======
class SkeletonPoseUnifiedTIDColorDS(Node):
    def __init__(self):
        super().__init__('skeleton_pose_unified_tid_color_ds')

        # ── ノードパラメータ（launchに依存しない） ──
        self.declare_parameter('pose_weights', 'yolo11n-pose.pt')
        self.declare_parameter('pose_imgsz', 384)
        self.declare_parameter('pose_conf', 0.50)
        self.declare_parameter('max_det', 20)
        self.declare_parameter('detection_interval', 2)

        self.declare_parameter('color_only', True)
        self.declare_parameter('lab_scale', 0.5)
        self.declare_parameter('iou_match_thr', 0.10)
        self.declare_parameter('color_jump_log_thr', 1.5)

        # 再関連付け（色は補助）
        self.declare_parameter('reassoc_color_thr', 1.25)
        self.declare_parameter('reassoc_iou_gate', 0.40)
        self.declare_parameter('reassoc_center_gate', 0.48)
        self.declare_parameter('reassoc_cooldown', 14)
        self.declare_parameter('reassoc_ttl', 150)

        # 継続描画・滞留
        self.declare_parameter('keep_skeleton_frames', 45)

        # 再入場/安定化
        self.declare_parameter('reentry_idle_gap', 18)
        self.declare_parameter('reentry_burst_frames', 22)
        self.declare_parameter('gid_switch_debounce', 3)
        self.declare_parameter('gid_lock_frames', 10)
        self.declare_parameter('tid_forget_after', 150)
        self.declare_parameter('color_thr_strict', 1.20)
        self.declare_parameter('global_idle_gap', 8)
        self.declare_parameter('global_burst_frames', 20)
        self.declare_parameter('display_id_mode', 'tid')  # tid|gid|hybrid

        # 取得
        gp = self.get_parameter
        self.pose_weights = str(gp('pose_weights').value)
        self.pose_imgsz   = int(gp('pose_imgsz').value)
        self.pose_conf    = float(gp('pose_conf').value)
        self.max_det      = int(gp('max_det').value)
        self.detection_interval = int(gp('detection_interval').value)

        self.color_only_param = bool(gp('color_only').value)
        self.lab_scale        = float(gp('lab_scale').value)
        self.iou_match_thr    = float(gp('iou_match_thr').value)
        self.color_jump_log_thr = float(gp('color_jump_log_thr').value)

        self.keep_frames      = int(gp('keep_skeleton_frames').value)

        self.reassoc_params = ReAssocParams(
            ab_norm=AB_NORM,
            color_thr=float(gp('reassoc_color_thr').value),
            iou_gate=float(gp('reassoc_iou_gate').value),
            center_gate=float(gp('reassoc_center_gate').value),
            cooldown_frames=int(gp('reassoc_cooldown').value),
            ttl_frames=int(gp('reassoc_ttl').value),
        )
        self.reassoc = ReAssociationManager(self.reassoc_params)

        self.reentry_idle_gap     = int(gp('reentry_idle_gap').value)
        self.reentry_burst_frames = int(gp('reentry_burst_frames').value)
        self.gid_switch_debounce  = int(gp('gid_switch_debounce').value)
        self.gid_lock_frames      = int(gp('gid_lock_frames').value)
        self.tid_forget_after     = int(gp('tid_forget_after').value)
        self.color_thr_strict     = float(gp('color_thr_strict').value)
        self.global_idle_gap      = int(gp('global_idle_gap').value)
        self.global_burst_frames  = int(gp('global_burst_frames').value)
        self.display_id_mode      = str(gp('display_id_mode').value).lower()

        # ── デバイス/モデル ──
        self.bridge = CvBridge()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_half = (self.device.type == 'cuda')

        self.pose_model = YOLO(self.pose_weights).to(self.device)
        try:
            if self.use_half:
                self.pose_model.model.half()
        except Exception:
            pass
        try:
            with torch.inference_mode():
                _ = self.pose_model(np.zeros((480,640,3), np.uint8),
                                    conf=0.1, iou=0.5, imgsz=self.pose_imgsz, verbose=False)
        except Exception:
            pass

        # ── DeepSORT（軽め設定・粘り少し強化） ──
        self.tracker = DeepSort(
            max_age=60,                # 少し粘る
            max_iou_distance=0.7,
            max_cosine_distance=0.2,
            nn_budget=100,
            embedder='mobilenet',
            half=self.use_half,
            bgr=True,
            n_init=3
        )

        # ── 状態管理 ──
        self.gid_feat_ema = {}     # gid -> (17,3)
        self.gid_mask_ema = {}     # gid -> (17,)
        self.gid_last     = {}     # gid -> {'kxy','kcf','age','bbox'}

        self.tid_last_seen   = {}  # tid -> last_frame_index
        self.tid2gid_hard    = {}  # tid -> gid(確定)
        self.tid2gid_vote    = {}  # tid -> {'cand':gid,'streak':int}
        self.tid_lock_until  = {}  # tid -> frame_index

        self.frame_index = 0
        self.pub_count = 0
        self.reentry_burst_until  = 0
        self.global_burst_until   = 0
        self.global_idle_counter  = 0
        self.prev_frame_had_kps   = True

        # QoS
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
        self.image_pub = self.create_publisher(Image, '/skeleton/annotated_image', viz_qos)

        # サブスク（color-only フォールバックあり）
        self._use_color_only = False
        self._ats = None; self._csub = None; self._dsub = None
        self._setup_subscribers(sensor_qos)

        # 心拍
        self.create_timer(1.0, self._heartbeat)

        # 起動後3秒publish無なら color-only へ
        self._fallback_deadline = time.time() + 3.0
        self._fallback_timer = self.create_timer(0.5, self._maybe_fallback_to_color_only)

        # 最新フレームだけ処理するワーカー
        self._latest_lock = threading.Lock()
        self._latest = None
        self._worker_stop = threading.Event()
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

        self.get_logger().info('[UnifiedTIDColor-DS] ready')

    # ── 購読設定 ──
    def _setup_subscribers(self, sensor_qos):
        if self.color_only_param:
            self._enable_color_only_sub(sensor_qos); return
        self._csub = message_filters.Subscriber(self, Image, '/camera/color/image_raw', qos_profile=sensor_qos)
        self._dsub = message_filters.Subscriber(self, Image, '/camera/aligned_depth_to_color/image_raw', qos_profile=sensor_qos)
        self._ats = message_filters.ApproximateTimeSynchronizer([self._csub, self._dsub], queue_size=10, slop=0.5)
        self._ats.registerCallback(self._synced_cb)

    def _enable_color_only_sub(self, sensor_qos):
        self._ats = None; self._csub = None; self._dsub = None
        self.create_subscription(Image, '/camera/color/image_raw', self._color_cb, sensor_qos)
        self._use_color_only = True
        self.get_logger().warn('[UnifiedTIDColor-DS] color-only subscription enabled')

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

    def _maybe_fallback_to_color_only(self):
        if self.pub_count > 0: return
        if time.time() >= self._fallback_deadline and not (self._use_color_only or self.color_only_param):
            sensor_qos = QoSProfile(
                depth=10,
                reliability=QoSReliabilityPolicy.BEST_EFFORT,
                history=QoSHistoryPolicy.KEEP_LAST,
                durability=QoSDurabilityPolicy.VOLATILE,
            )
            self._enable_color_only_sub(sensor_qos)
            self._fallback_timer.cancel()

    def _heartbeat(self):
        fps = self.pub_count
        self.get_logger().info(f'[UnifiedTIDColor-DS] ~{fps:.1f} fps')
        self.pub_count = 0

    # ── 最新1枚受信 → ワーカーに渡す ──
    def _color_cb(self, msg: Image):
        img = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        with self._latest_lock:
            self._latest = {'img': img, 'hdr': msg.header}

    def _synced_cb(self, color_msg: Image, depth_msg: Image):
        self._color_cb(color_msg)  # depth未使用

    # ── ワーカー（最新1枚だけ処理） ──
    def _worker_loop(self):
        while not self._worker_stop.is_set():
            pack = None
            with self._latest_lock:
                if self._latest is not None:
                    pack = self._latest
                    self._latest = None
            if pack is None:
                time.sleep(0.002); continue
            self._process_frame(pack['img'], pack['hdr'])

    # ── 検出＋DeepSORT更新＋対応付け ──
    def _detect_and_match_tracks(self, frame):
        with torch.inference_mode():
            res = self.pose_model(
                frame, conf=self.pose_conf, iou=0.5,
                imgsz=self.pose_imgsz, max_det=self.max_det, verbose=False
            )[0]

        boxes_xyxy = res.boxes.xyxy.cpu().numpy().astype(int) if res.boxes is not None else np.zeros((0, 4), dtype=int)
        confs      = res.boxes.conf.cpu().numpy() if res.boxes is not None else np.zeros((0,), dtype=float)

        if res.keypoints is not None:
            keypoints = res.keypoints.xy.cpu().numpy()
            kp_confs  = res.keypoints.conf.cpu().numpy()
        else:
            keypoints = np.zeros((0, KP_NUM, 2), dtype=float)
            kp_confs  = np.zeros((0, KP_NUM), dtype=float)

        # DeepSORT update (tlwh, conf, class)
        dets = [([x1, y1, x2 - x1, y2 - y1], float(confs[i]), 'person', [])
                for i, (x1, y1, x2, y2) in enumerate(boxes_xyxy)]
        tracks = self.tracker.update_tracks(dets, frame=frame)

        # IoU→中心距離で検出とトラックの対応を付け、KPを渡す
        used_det = set()
        H, W = frame.shape[:2]
        diag = (W*W + H*H) ** 0.5 + 1e-6

        # 1) IoU優先
        for tr in tracks:
            if not tr.is_confirmed(): continue
            tb = tr.to_ltrb()
            best, bi = 0.0, -1
            for i, box in enumerate(boxes_xyxy):
                if i in used_det: continue
                v = iou_xyxy(tb, box)
                if v > best:
                    best, bi = v, i
            if bi >= 0 and best >= self.iou_match_thr:
                used_det.add(bi)
                tr.kps_xy = keypoints[bi]; tr.kps_cf = kp_confs[bi]
                tr.det_conf = float(confs[bi])

        # 2) IoUで付かない→中心距離
        for tr in tracks:
            if not tr.is_confirmed(): continue
            if hasattr(tr, 'kps_xy') and len(getattr(tr, 'kps_xy')) > 0: continue
            tb = tr.to_ltrb()
            tcx, tcy = center_of(tb)
            best_d, bi = 1e9, -1
            for i, box in enumerate(boxes_xyxy):
                if i in used_det: continue
                cx, cy = center_of(box)
                d = (((tcx-cx)**2 + (tcy-cy)**2) ** 0.5) / diag
                if d < best_d:
                    best_d, bi = d, i
            if bi >= 0:
                used_det.add(bi)
                tr.kps_xy = keypoints[bi]; tr.kps_cf = kp_confs[bi]
                tr.det_conf = float(confs[bi])

        return tracks

    # ── 色EMA更新 ──
    def _update_gid_color(self, gid, feat_obs, mask_obs):
        if gid not in self.gid_feat_ema:
            self.gid_feat_ema[gid] = feat_obs.copy()
            self.gid_mask_ema[gid] = mask_obs.copy(); return
        prev = self.gid_feat_ema[gid]; prev_mask = self.gid_mask_ema[gid]
        upd = prev.copy()
        upd[mask_obs] = LAB_ALPHA * feat_obs[mask_obs] + (1.0 - LAB_ALPHA) * prev[mask_obs]
        self.gid_feat_ema[gid] = upd
        self.gid_mask_ema[gid] = prev_mask | mask_obs

    # ── 1フレーム処理 ──
    def _process_frame(self, frame_bgr, header):
        annotated = frame_bgr.copy()
        did_detect = False
        frame_had_kps = False
        try:
            self.frame_index += 1
            self.reassoc.start_new_frame(self.frame_index)

            # Lab（縮小）で高速抽出
            lab_small = cv2.cvtColor(
                cv2.resize(annotated, None, fx=self.lab_scale, fy=self.lab_scale, interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2LAB
            )

            # 検出or追跡（バースト含む）
            do_detect = (
                self.frame_index <= 3
                or self.frame_index % self.detection_interval == 0
                or self.frame_index <= self.reentry_burst_until
                or self.frame_index <= self.global_burst_until
                or (self.prev_frame_had_kps is False)
            )

            if do_detect:
                tracks = self._detect_and_match_tracks(annotated)
                did_detect = True
            else:
                tracks = self.tracker.update_tracks([], frame=annotated)
                # 追跡のみでゼロなら検出
                if all((not tr.is_confirmed()) for tr in tracks) or len(tracks) == 0:
                    tracks = self._detect_and_match_tracks(annotated)
                    did_detect = True

            # グローバル喪失/復帰のカウントとバースト
            conf_trks = [tr for tr in tracks if tr.is_confirmed()]
            if len(conf_trks) == 0:
                self.global_idle_counter += 1
                if self.global_idle_counter == self.global_idle_gap:
                    self.global_burst_until = self.frame_index + self.global_burst_frames
            else:
                self.global_idle_counter = 0

            seen_gids = set()

            for tr in conf_trks:
                tid = tr.track_id
                x1, y1, x2, y2 = tr.to_ltrb().astype(int).tolist()
                kxy_now = getattr(tr, 'kps_xy', [])
                kcf_now = getattr(tr, 'kps_cf', [])
                det_conf = float(getattr(tr, 'det_conf', 0.0))

                if len(kxy_now) > 0:
                    frame_had_kps = True

                # 再入場検知（tidの空白）
                last_seen = self.tid_last_seen.get(tid, None)
                is_reentry = (last_seen is not None) and ((self.frame_index - last_seen) >= self.reentry_idle_gap)
                self.tid_last_seen[tid] = self.frame_index

                if is_reentry:
                    self.reentry_burst_until = max(self.reentry_burst_until,
                                                   self.frame_index + self.reentry_burst_frames)
                    # 端からの再入場ならさらに延長
                    H, W = annotated.shape[:2]
                    if (x1 <= EDGE_MARGIN) or (y1 <= EDGE_MARGIN) or (x2 >= W-1-EDGE_MARGIN) or (y2 >= H-1-EDGE_MARGIN):
                        self.reentry_burst_until = max(self.reentry_burst_until,
                                                       self.frame_index + self.reentry_burst_frames + 2)
                        self.get_logger().info(f"[ReEntry] edge-trigger burst extend tid={tid} fr={self.frame_index}")

                # 色観測抽出
                feat_obs = None; mask_obs = None
                if len(kxy_now) > 0:
                    h_box = max(1, int((y2 - y1) * self.lab_scale))
                    patch = int(max(PATCH_MIN, min(PATCH_MAX, h_box * PATCH_COEFF)))
                    if patch % 2 == 0: patch += 1
                    feat_obs = np.zeros((KP_NUM, 3), dtype=np.float32)
                    mask_obs = np.zeros((KP_NUM,), dtype=bool)
                    for idx, (xy, cf) in enumerate(zip(kxy_now, kcf_now)):
                        if idx >= KP_NUM or cf < KP_CONF_THR: continue
                        xk = int(xy[0] * self.lab_scale); yk = int(xy[1] * self.lab_scale)
                        L, a, b = ab_from_lab_patch(lab_small, xk, yk, patch, use_median=USE_MEDIAN_AB)
                        feat_obs[idx, 0] = L; feat_obs[idx, 1] = a; feat_obs[idx, 2] = b
                        mask_obs[idx] = True

                # 色+空間で gid 候補
                gid = self.reassoc.claim_gid(
                    tid=tid, bbox=(x1, y1, x2, y2),
                    feat_ab=feat_obs, mask_ab=mask_obs,
                    gid_color_db=self.gid_feat_ema, gid_mask_db=self.gid_mask_ema,
                    image_shape=annotated.shape
                )

                # 再入場時：色距離しきい強化→超過で cooldown
                if is_reentry and gid in self.gid_feat_ema and feat_obs is not None and mask_obs is not None and np.any(mask_obs):
                    ref = self.gid_feat_ema[gid]; refmask = self.gid_mask_ema[gid]
                    vis = refmask & mask_obs
                    if np.any(vis):
                        sub = (feat_obs[vis][:,1:3] - ref[vis][:,1:3])
                        d_ab = float(np.sqrt((sub*sub).sum(axis=1)).mean())
                        if d_ab > AB_NORM * (self.color_thr_strict * 1.15):
                            self.reassoc.cooldown_gid(gid)

                # ★ 投票は検出フレームのみ（追跡のみでIDを揺らさない）
                hard = self.tid2gid_hard.get(tid)
                if did_detect:
                    if tid in self.tid_lock_until and self.frame_index < self.tid_lock_until[tid]:
                        pass
                    else:
                        vote = self.tid2gid_vote.get(tid, {'cand': None, 'streak': 0})
                        vote = {'cand': gid, 'streak': (vote['streak'] + 1) if vote['cand'] == gid else 1}
                        self.tid2gid_vote[tid] = vote
                        if hard is None:
                            if vote['streak'] >= self.gid_switch_debounce:
                                self.tid2gid_hard[tid] = gid
                                self.tid_lock_until[tid] = self.frame_index + self.gid_lock_frames
                        else:
                            if hard != gid and vote['streak'] >= self.gid_switch_debounce:
                                self.tid2gid_hard[tid] = gid
                                self.tid_lock_until[tid] = self.frame_index + self.gid_lock_frames

                gid_draw = self.tid2gid_hard.get(tid, gid)
                seen_gids.add(gid_draw)

                # 色ジャンプ→cooldown & EMA抑制
                skip_ema = False
                if feat_obs is not None and mask_obs is not None and np.any(mask_obs):
                    if gid_draw in self.gid_feat_ema:
                        ref = self.gid_feat_ema[gid_draw]; refmask = self.gid_mask_ema[gid_draw]
                        vis = refmask & mask_obs
                        if np.any(vis):
                            sub = (feat_obs[vis][:,1:3] - ref[vis][:,1:3])
                            d_ab = float(np.sqrt((sub*sub).sum(axis=1)).mean())
                            if d_ab > AB_NORM * self.color_jump_log_thr:
                                self.get_logger().warn(f'[UnifiedTIDColor-DS] gid={gid_draw} color jump d_ab={d_ab:.2f}')
                                self.reassoc.cooldown_gid(gid_draw)
                                skip_ema = True
                    if not skip_ema:
                        self._update_gid_color(gid_draw, feat_obs, mask_obs)

                # 継続描画キャッシュ
                if len(kxy_now) > 0:
                    self.gid_last[gid_draw] = {'kxy': np.array(kxy_now, float),
                                               'kcf': np.array(kcf_now, float),
                                               'age': 0, 'bbox': (x1, y1, x2, y2)}
                else:
                    if gid_draw in self.gid_last:
                        self.gid_last[gid_draw]['bbox'] = (x1, y1, x2, y2)

                # 描画（骨格を維持）
                if len(kxy_now) == 0 and gid_draw in self.gid_last:
                    self.gid_last[gid_draw]['age'] = min(self.keep_frames, self.gid_last[gid_draw]['age'] + 1)
                    draw_kxy = self.gid_last[gid_draw]['kxy']
                    draw_kcf = self.gid_last[gid_draw]['kcf']
                else:
                    draw_kxy, draw_kcf = kxy_now, kcf_now

                draw_skeleton(annotated, draw_kxy, draw_kcf)
                color_id = gid_draw if self.display_id_mode in ('gid','hybrid') else tid
                col = id_color_from_id(color_id)
                cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
                if self.display_id_mode == 'gid':
                    label = f"gid:{gid_draw} (tid:{tid}) conf:{det_conf:.2f}"
                elif self.display_id_mode == 'hybrid':
                    label = f"tid:{tid} (gid:{gid_draw}) conf:{det_conf:.2f}"
                else:
                    label = f"tid:{tid} (gid:{gid_draw}) conf:{det_conf:.2f}"
                draw_label_with_bg(annotated, label, (int(x1), int(y1)), col)

            # 見えない gid の寿命管理
            for gidk in list(self.gid_last.keys()):
                if gidk not in seen_gids:
                    self.gid_last[gidk]['age'] += 1
                    if self.gid_last[gidk]['age'] > self.keep_frames:
                        self.gid_last.pop(gidk, None)

            # Re-assoc GC
            self.reassoc.gc()

            # 古い tid→gid を忘却
            forget = []
            for tid_k, fidx in self.tid_last_seen.items():
                if (self.frame_index - fidx) > self.tid_forget_after:
                    forget.append(tid_k)
            for t in forget:
                self.tid_last_seen.pop(t, None)
                self.tid2gid_hard.pop(t, None)
                self.tid2gid_vote.pop(t, None)
                self.tid_lock_until.pop(t, None)

            self.prev_frame_had_kps = frame_had_kps

        except Exception as e:
            self.get_logger().error(f"[UnifiedTIDColor-DS] 処理エラー: {e}")

        # publish
        try:
            out = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
            out.header = header
            self.image_pub.publish(out); self.pub_count += 1
        except Exception as e:
            self.get_logger().error(f"[UnifiedTIDColor-DS] 画像publishエラー: {e}")

    # ── 終了処理 ──
    def destroy_node(self):
        try:
            self._worker_stop.set()
            if hasattr(self, '_worker') and self._worker.is_alive():
                self._worker.join(timeout=1.5)
        except Exception:
            pass
        super().destroy_node()


# ====== main ======
def main(args=None):
    rclpy.init(args=args)
    node = SkeletonPoseUnifiedTIDColorDS()
    try:
        rclpy.spin(node)
    finally:
        try:
            node.destroy_node()
        finally:
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == '__main__':
    main()

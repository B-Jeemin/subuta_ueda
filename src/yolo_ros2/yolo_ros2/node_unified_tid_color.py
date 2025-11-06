#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
node_unified_tid_color_wheelchair_boost — YOLO11-Pose + BoxMOT + Color(EMA) + 上半身/再推論ブースト
- 表示は常に **id (= gid)** のみ（bbox 色も id に紐づく）
- 車椅子など座位で keypoints が欠損しやすいケースに対して：
  (A) 上半身だけでも描画・維持（下半身欠損を許容）
  (B) そのフレームで keypoints が取れなかったトラックに限り、bbox 近傍を高解像度・低しきい値で **再推論** して救済
  (C) （任意）pose_imgsz をやや大きめ既定に
リアルタイム性を保つため、(B) は失敗時のみの部分的・単発再推論です。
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

from yolo_ros2.tracker_wrapper import TrackerWrapper
from yolo_ros2.features_and_viz import (
    KP_NUM, KP_CONF_THR, PATCH_COEFF, PATCH_MIN, PATCH_MAX,
    LAB_ALPHA, USE_MEDIAN_AB, AB_NORM,
    iou_xyxy, ab_from_lab_patch, draw_skeleton, draw_label_with_bg, id_color_from_id
)
from yolo_ros2.reassoc_manager import ReAssociationManager, ReAssocParams

# BoxMOT の select_device 対策
if os.environ.get("CUDA_VISIBLE_DEVICES", "").lower() == "cuda":
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)

torch.backends.cudnn.benchmark = True
try:
    cv2.setNumThreads(2)
except Exception:
    pass

# ───────── 上半身 idx（COCO-17）─────────
UPPER_KP_IDXS = [0, 5, 6, 7, 8, 9, 10, 11, 12]  # nose, shoulders, elbows, wrists, hips


class SkeletonPoseUnifiedTIDColor(Node):
    def __init__(self):
        super().__init__('skeleton_pose_core')

        # ───────── パラメータ宣言 ─────────
        # 推論・トラッカ
        self.declare_parameter('pose_weights', 'yolo11s-pose.pt')  # ★ やや大型既定
        self.declare_parameter('pose_imgsz', 480)                  # ★ 既定アップ
        self.declare_parameter('pose_conf', 0.25)                  # ★ やや低め（座位救済）
        self.declare_parameter('max_det', 20)
        self.declare_parameter('detection_interval', 1)            # 毎フレ検出
        self.declare_parameter('tracker_backend', 'strongsort')
        self.declare_parameter('reid_model', 'osnet_x0_25_msmt17.pt')

        # 代表ハイパラ
        self.declare_parameter('tracker_max_age', 30)
        self.declare_parameter('tracker_n_init', 3)
        self.declare_parameter('tracker_max_cosine_distance', 0.20)
        self.declare_parameter('tracker_nn_budget', 100)

        # 入力と色処理
        self.declare_parameter('color_only', True)
        self.declare_parameter('lab_scale', 0.5)

        # 対応付け
        self.declare_parameter('iou_match_thr', 0.10)
        self.declare_parameter('color_jump_log_thr', 1.5)

        # Re-assoc（色は補助）
        self.declare_parameter('reassoc_color_thr', 1.25)
        self.declare_parameter('reassoc_iou_gate', 0.40)
        self.declare_parameter('reassoc_center_gate', 0.48)
        self.declare_parameter('reassoc_cooldown', 14)
        self.declare_parameter('reassoc_ttl', 150)

        # 継続描画・滞留
        self.declare_parameter('keep_skeleton_frames', 45)
        self.declare_parameter('drop_old_frames', True)

        # 再入場/安定化
        self.declare_parameter('reentry_idle_gap', 18)
        self.declare_parameter('reentry_burst_frames', 22)
        self.declare_parameter('gid_switch_debounce', 3)
        self.declare_parameter('gid_lock_frames', 10)
        self.declare_parameter('tid_forget_after', 150)
        self.declare_parameter('color_thr_strict', 1.20)
        self.declare_parameter('global_idle_gap', 8)
        self.declare_parameter('global_burst_frames', 20)
        self.declare_parameter('tracker_hard_reset_on_reentry', True)
        self.declare_parameter('display_id_mode', 'gid')  # 互換のため残す（出力は常に id のみ）

        # ★ 座位・車椅子向けブースト設定
        self.declare_parameter('upper_min_kps', 5)             # 上半身で描画許容する最小KP数
        self.declare_parameter('refine_on_fail', True)         # 失敗時の局所再推論
        self.declare_parameter('refine_expand', 1.25)          # bbox 拡大率（再推論時）
        self.declare_parameter('refine_imgsz', 640)            # 再推論の解像度
        self.declare_parameter('refine_conf', 0.12)            # 再推論の conf しきい値

        # ───────── パラメータ取得 ─────────
        gp = self.get_parameter
        self.pose_weights = str(gp('pose_weights').value)
        self.pose_imgsz   = int(gp('pose_imgsz').value)
        self.pose_conf    = float(gp('pose_conf').value)
        self.max_det      = int(gp('max_det').value)
        self.detection_interval = int(gp('detection_interval').value)
        self.tracker_backend    = str(gp('tracker_backend').value)
        self.reid_model         = str(gp('reid_model').value)

        self.trk_max_age    = int(gp('tracker_max_age').value)
        self.trk_n_init     = int(gp('tracker_n_init').value)
        self.trk_max_cd     = float(gp('tracker_max_cosine_distance').value)
        self.trk_nn_budget  = int(gp('tracker_nn_budget').value)

        self.color_only_param = bool(gp('color_only').value)
        self.lab_scale        = float(gp('lab_scale').value)

        self.iou_match_thr       = float(gp('iou_match_thr').value)
        self.color_jump_log_thr  = float(gp('color_jump_log_thr').value)

        self.keep_frames     = int(gp('keep_skeleton_frames').value)
        self.drop_old_frames = bool(gp('drop_old_frames').value)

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
        self.tracker_hard_reset   = bool(gp('tracker_hard_reset_on_reentry').value)
        self.display_id_mode      = str(gp('display_id_mode').value).lower()

        self.upper_min_kps  = int(gp('upper_min_kps').value)
        self.refine_on_fail = bool(gp('refine_on_fail').value)
        self.refine_expand  = float(gp('refine_expand').value)
        self.refine_imgsz   = int(gp('refine_imgsz').value)
        self.refine_conf    = float(gp('refine_conf').value)

        self.add_on_set_parameters_callback(self._on_param_set)

        # ───────── デバイス ─────────
        self.bridge = CvBridge()
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            self.device = torch.device('cuda:0'); self.use_half = True
        else:
            self.device = torch.device('cpu');    self.use_half = False

        # ───────── モデル ─────────
        self.pose_model = YOLO(self.pose_weights).to(self.device)
        try:
            if self.use_half:
                self.pose_model.model.half()
        except Exception:
            pass
        try:
            dummy = np.zeros((480, 640, 3), dtype=np.uint8)
            with torch.inference_mode():
                _ = self.pose_model(dummy, conf=0.1, iou=0.5, imgsz=384, verbose=False)
        except Exception:
            pass

        # ───────── Tracker ─────────
        self._init_tracker()

        # ───────── 状態管理 ─────────
        self.gid_feat_ema = {}
        self.gid_mask_ema = {}
        self.gid_last     = {}

        self.tid_last_seen   = {}
        self.tid2gid_hard    = {}
        self.tid2gid_vote    = {}
        self.tid_lock_until  = {}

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

        # 購読
        self._use_color_only = False
        self._ats = None; self._csub = None; self._dsub = None
        self._setup_subscribers(sensor_qos)

        # 心拍
        self.create_timer(1.0, self._heartbeat)

        # 起動後3秒publish無なら color-only へフォールバック
        self._fallback_deadline = time.time() + 3.0
        self._fallback_timer = self.create_timer(0.5, self._maybe_fallback_to_color_only)

        # 最新フレームのみ処理するワーカー
        self._latest_lock = threading.Lock()
        self._latest = None
        self._worker_stop = threading.Event()
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

        self.get_logger().info(
            f'[UnifiedTIDColor] device={self.device}, half={self.use_half}, '
            f'pose="{self.pose_weights}", imgsz={self.pose_imgsz}, conf={self.pose_conf}, '
            f'max_det={self.max_det}, lab_scale={self.lab_scale}, keep_frames={self.keep_frames}, '
            f'color_only={self.color_only_param}, tracker="{self.tracker_backend}", '
            f'reid_model="{self.reid_model}", display="{self.display_id_mode}", '
            f'trk(max_age={self.trk_max_age}, n_init={self.trk_n_init}, '
            f'max_cd={self.trk_max_cd}, nn_budget={self.trk_nn_budget})'
        )

    # ───────── Tracker 初期化/再初期化 ─────────
    def _init_tracker(self):
        self.tracker = TrackerWrapper(
            self.tracker_backend, device_hint="auto",
            half=self.use_half, reid_model=self.reid_model,
            params={
                "max_age": self.trk_max_age,
                "n_init": self.trk_n_init,
                "max_cosine_distance": self.trk_max_cd,
                "nn_budget": self.trk_nn_budget,
            }
        )

    # ───────── パラメータ更新 ─────────
    def _on_param_set(self, params):
        from rcl_interfaces.msg import SetParametersResult
        try:
            need_rebuild_tracker = False
            for p in params:
                n = p.name
                if n == 'pose_weights':
                    w = str(p.value)
                    self.pose_model = YOLO(w).to(self.device)
                    try:
                        if self.use_half: self.pose_model.model.half()
                    except Exception: pass
                    self.pose_weights = w
                elif n == 'pose_imgsz': self.pose_imgsz = int(p.value)
                elif n == 'pose_conf':  self.pose_conf  = float(p.value)
                elif n == 'max_det':    self.max_det    = int(p.value)
                elif n == 'detection_interval':
                    self.detection_interval = max(1, int(p.value))
                elif n == 'tracker_backend':
                    self.tracker_backend = str(p.value); need_rebuild_tracker = True
                elif n == 'reid_model':
                    self.reid_model = str(p.value); need_rebuild_tracker = True
                # トラッカ・ハイパラ
                elif n == 'tracker_max_age': self.trk_max_age = int(p.value); self.tracker.set_params(max_age=self.trk_max_age)
                elif n == 'tracker_n_init': self.trk_n_init = int(p.value); self.tracker.set_params(n_init=self.trk_n_init)
                elif n == 'tracker_max_cosine_distance': self.trk_max_cd = float(p.value); self.tracker.set_params(max_cosine_distance=self.trk_max_cd)
                elif n == 'tracker_nn_budget': self.trk_nn_budget = int(p.value); self.tracker.set_params(nn_budget=self.trk_nn_budget)

                elif n == 'color_only':
                    self.color_only_param = bool(p.value); self._reconfigure_subscribers()
                elif n == 'lab_scale': self.lab_scale = float(p.value)
                elif n == 'iou_match_thr': self.iou_match_thr = float(p.value)
                elif n == 'color_jump_log_thr': self.color_jump_log_thr = float(p.value)
                elif n == 'keep_skeleton_frames': self.keep_frames = int(p.value)
                # 再入場/ID安定化
                elif n == 'reentry_idle_gap': self.reentry_idle_gap = int(p.value)
                elif n == 'reentry_burst_frames': self.reentry_burst_frames = int(p.value)
                elif n == 'gid_switch_debounce': self.gid_switch_debounce = int(p.value)
                elif n == 'gid_lock_frames': self.gid_lock_frames = int(p.value)
                elif n == 'tid_forget_after': self.tid_forget_after = int(p.value)
                elif n == 'color_thr_strict': self.color_thr_strict = float(p.value)
                elif n == 'global_idle_gap': self.global_idle_gap = int(p.value)
                elif n == 'global_burst_frames': self.global_burst_frames = int(p.value)
                elif n == 'tracker_hard_reset_on_reentry': self.tracker_hard_reset = bool(p.value)
                elif n == 'display_id_mode': self.display_id_mode = str(p.value).lower()

                # 座位ブースト
                elif n == 'upper_min_kps': self.upper_min_kps = int(p.value)
                elif n == 'refine_on_fail': self.refine_on_fail = bool(p.value)
                elif n == 'refine_expand': self.refine_expand = float(p.value)
                elif n == 'refine_imgsz': self.refine_imgsz = int(p.value)
                elif n == 'refine_conf':  self.refine_conf = float(p.value)

            if need_rebuild_tracker:
                self._init_tracker()

            return SetParametersResult(success=True)
        except Exception as e:
            self.get_logger().warn(f'[UnifiedTIDColor] set_param error: {e}')
            return SetParametersResult(success=False)

    # ───────── 購読設定 ─────────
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
        self.get_logger().warn('[UnifiedTIDColor] Fallback enabled: color-only subscription')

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
            self.get_logger().info('[UnifiedTIDColor] back to ATS (requires valid depth topic)')

    # ───────── フォールバック & 心拍 ─────────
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
        self.get_logger().info(f'[UnifiedTIDColor] heartbeat: published ~{fps:.1f} fps')
        self.pub_count = 0

    # ───────── 最新1枚受信 ─────────
    def _color_cb(self, msg: Image):
        img = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        with self._latest_lock:
            self._latest = {'img': img, 'hdr': msg.header}

    def _synced_cb(self, color_msg: Image, depth_msg: Image):
        self._color_cb(color_msg)  # depth は未使用（本ノードでは色のみでKP抽出）

    # ───────── ワーカー（最新1枚だけ処理） ─────────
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

    # ───────── 検出＋対応付け ─────────
    def _detect_and_match_tracks(self, frame, lab_small):
        with torch.inference_mode():
            res = self.pose_model(
                frame, conf=self.pose_conf, iou=0.5,
                imgsz=self.pose_imgsz, max_det=self.max_det, verbose=False
            )[0]

        boxes_xyxy = res.boxes.xyxy.cpu().numpy().astype(int) if res.boxes is not None else np.zeros((0, 4), dtype=int)
        confs      = res.boxes.conf.cpu().numpy() if res.boxes is not None else np.zeros((0,), dtype=float)
        clss       = res.boxes.cls.cpu().numpy()  if res.boxes is not None else np.zeros((0,), dtype=float)

        if res.keypoints is not None:
            keypoints = res.keypoints.xy.cpu().numpy()
            kp_confs  = res.keypoints.conf.cpu().numpy()
        else:
            keypoints = np.zeros((0, KP_NUM, 2), dtype=float)
            kp_confs  = np.zeros((0, KP_NUM), dtype=float)

        dets = (np.concatenate([boxes_xyxy.astype(float),
                                confs.reshape(-1, 1).astype(float),
                                clss.reshape(-1, 1).astype(float)], axis=1)
                if boxes_xyxy.shape[0] > 0 else np.zeros((0, 6), dtype=float))

        tracks = self.tracker.update(dets, frame)

        last_tracks = []
        H, W = frame.shape[:2]
        for tr in tracks:
            x1, y1, x2, y2 = tr["xyxy"]; tid = tr["id"]
            best_iou, best_idx = 0.0, -1
            for i, box in enumerate(boxes_xyxy):
                v = iou_xyxy((x1, y1, x2, y2), box)
                if v > best_iou: best_iou, best_idx = v, i
            if best_iou < self.iou_match_thr and boxes_xyxy.shape[0] > 0:
                cx, cy = 0.5*(x1+x2), 0.5*(y1+y2)
                best_idx, best_d = -1, 1e12
                for i, (bx1, by1, bx2, by2) in enumerate(boxes_xyxy):
                    bcx, bcy = 0.5*(bx1+bx2), 0.5*(by1+by2)
                    d = (bcx - cx)**2 + (bcy - cy)**2
                    if d < best_d: best_d, best_idx = d, i

            # 既定（一次推論）のKP
            kxy = keypoints[best_idx] if best_idx >= 0 else []
            kcf = kp_confs[best_idx]  if best_idx >= 0 else []

            # ── 失敗トラックに限り、局所再推論で救済（上半身重視）
            need_refine = (self.refine_on_fail and (len(kxy) == 0 or np.count_nonzero((kcf if len(kcf)>0 else []) > KP_CONF_THR) < self.upper_min_kps))
            if need_refine:
                # bbox を少し拡張して切り出し
                bw, bh = (x2 - x1), (y2 - y1)
                cx, cy = 0.5*(x1 + x2), 0.5*(y1 + y2)
                ew, eh = bw * self.refine_expand, bh * self.refine_expand
                rx1 = max(0, int(cx - 0.5*ew)); ry1 = max(0, int(cy - 0.5*eh))
                rx2 = min(W-1, int(cx + 0.5*ew)); ry2 = min(H-1, int(cy + 0.5*eh))
                if rx2 > rx1 and ry2 > ry1:
                    crop = frame[ry1:ry2, rx1:rx2]
                    with torch.inference_mode():
                        r2 = self.pose_model(crop, conf=self.refine_conf, iou=0.5,
                                             imgsz=self.refine_imgsz, max_det=4, verbose=False)[0]
                    b2 = r2.boxes.xyxy.cpu().numpy().astype(int) if r2.boxes is not None else np.zeros((0,4), int)
                    c2 = r2.boxes.conf.cpu().numpy() if r2.boxes is not None else np.zeros((0,), float)
                    if r2.keypoints is not None:
                        k2 = r2.keypoints.xy.cpu().numpy()
                        kc2= r2.keypoints.conf.cpu().numpy()
                    else:
                        k2 = np.zeros((0, KP_NUM, 2), float)
                        kc2= np.zeros((0, KP_NUM), float)
                    # もっとも重なりが大きい box を選択
                    sel = -1; best = 0.0
                    for i, (bx1,by1,bx2,by2) in enumerate(b2):
                        iou = iou_xyxy((x1,y1,x2,y2), (bx1+rx1,by1+ry1,bx2+rx1,by2+ry1))
                        if iou > best:
                            best = iou; sel = i
                    if sel >= 0:
                        kxy = k2[sel].copy();
                        kxy[:,:,0] += rx1; kxy[:,:,1] += ry1  # ROI→グローバル座標
                        kcf = kc2[sel].copy()

            last_tracks.append({
                "id": tid,
                "xyxy": (x1, y1, x2, y2),
                "kps_xy": kxy if isinstance(kxy, np.ndarray) and kxy.size>0 else [],
                "kps_cf": kcf if isinstance(kcf, np.ndarray) and kcf.size>0 else [],
                "det_conf": float(confs[best_idx]) if best_idx >= 0 else 0.0
            })

        return last_tracks

    # ───────── 色EMA更新 ─────────
    def update_gid_color(self, gid, feat_obs, mask_obs):
        if gid not in self.gid_feat_ema:
            self.gid_feat_ema[gid] = feat_obs.copy()
            self.gid_mask_ema[gid] = mask_obs.copy(); return
        prev = self.gid_feat_ema[gid]; prev_mask = self.gid_mask_ema[gid]
        upd = prev.copy()
        upd[mask_obs] = LAB_ALPHA * feat_obs[mask_obs] + (1.0 - LAB_ALPHA) * prev[mask_obs]
        self.gid_feat_ema[gid] = upd
        self.gid_mask_ema[gid] = prev_mask | mask_obs

    # ───────── 1フレーム処理 ─────────
    def _process_frame(self, frame_bgr, header):
        annotated = frame_bgr.copy()
        did_detect = False
        frame_had_kps = False
        try:
            self.frame_index += 1

            # ReAssoc: フレーム先頭で呼ぶ
            self.reassoc.start_new_frame(self.frame_index)

            # Lab は縮小してから（高速化）
            lab_small = cv2.cvtColor(
                cv2.resize(annotated, None, fx=self.lab_scale, fy=self.lab_scale, interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2LAB
            )

            # 検出 or 追跡
            do_detect = (
                self.frame_index <= 3
                or self.frame_index % self.detection_interval == 0
                or self.frame_index <= self.reentry_burst_until
                or self.frame_index <= self.global_burst_until
                or (self.prev_frame_had_kps is False)
            )

            if do_detect:
                self.last_tracks = self._detect_and_match_tracks(annotated, lab_small)
                did_detect = True
            else:
                tracks = self.tracker.update(np.zeros((0, 6), dtype=float), annotated)
                if len(tracks) == 0:
                    self.last_tracks = self._detect_and_match_tracks(annotated, lab_small)
                    did_detect = True
                else:
                    self.last_tracks = [{"id": tr["id"], "xyxy": tr["xyxy"],
                                         "kps_xy": [], "kps_cf": [], "det_conf": 0.0} for tr in tracks]

            # グローバル落失/回復のカウントとバースト
            if len(self.last_tracks) == 0:
                self.global_idle_counter += 1
                if self.global_idle_counter == self.global_idle_gap:
                    self.global_burst_until = self.frame_index + self.global_burst_frames
            else:
                self.global_idle_counter = 0

            seen_gids = set()

            # 各トラック処理
            for tr in self.last_tracks:
                tid = tr["id"]
                x1, y1, x2, y2 = tr["xyxy"]
                kxy_now, kcf_now = tr["kps_xy"], tr["kps_cf"]
                det_conf = tr["det_conf"]

                # 上半身だけでも「あった」とみなす
                upper_ok = False
                if isinstance(kcf_now, np.ndarray) and kcf_now.size>0:
                    cnt = 0
                    for idx in UPPER_KP_IDXS:
                        if idx < kcf_now.shape[0] and kcf_now[idx] > KP_CONF_THR:
                            cnt += 1
                    upper_ok = cnt >= self.upper_min_kps
                if len(kxy_now) > 0 and (upper_ok or np.count_nonzero(kcf_now > KP_CONF_THR) > 0):
                    frame_had_kps = True

                # 再入場検知
                last_seen = self.tid_last_seen.get(tid, None)
                is_reentry = (last_seen is not None) and ((self.frame_index - last_seen) >= self.reentry_idle_gap)
                self.tid_last_seen[tid] = self.frame_index

                if is_reentry:
                    self.reentry_burst_until = max(self.reentry_burst_until,
                                                   self.frame_index + self.reentry_burst_frames)
                    if self.tracker_hard_reset:
                        self._init_tracker()

                # 色特徴（観測があれば抽出）
                feat_obs = None; mask_obs = None
                if isinstance(kxy_now, np.ndarray) and kxy_now.size>0:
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

                # Re-assoc
                gid = self.reassoc.claim_gid(
                    tid=tid, bbox=(x1, y1, x2, y2),
                    feat_ab=feat_obs, mask_ab=mask_obs,
                    gid_color_db=self.gid_feat_ema, gid_mask_db=self.gid_mask_ema,
                    image_shape=annotated.shape
                )

                # 再入場時：色距離の厳格化
                if is_reentry and gid in self.gid_feat_ema:
                    try:
                        if feat_obs is not None and mask_obs is not None and np.any(mask_obs):
                            ref = self.gid_feat_ema[gid]; refmask = self.gid_mask_ema[gid]
                            vis = refmask & mask_obs
                            if np.any(vis):
                                sub = (feat_obs[vis][:, 1:3] - ref[vis][:, 1:3])
                                d_ab = float(np.sqrt((sub * sub).sum(axis=1)).mean())
                                if d_ab > AB_NORM * (self.color_thr_strict * 1.15):
                                    self.reassoc.cooldown_gid(gid)
                    except Exception:
                        pass

                # ★ tid→gid の投票は “検出があったフレームのみ”
                hard = self.tid2gid_hard.get(tid)
                if did_detect:
                    if tid in self.tid_lock_until and self.frame_index < self.tid_lock_until[tid]:
                        pass
                    else:
                        if hard is None:
                            vote = self.tid2gid_vote.get(tid, {'cand': None, 'streak': 0})
                            vote = {'cand': gid, 'streak': (vote['streak'] + 1) if vote['cand'] == gid else 1}
                            self.tid2gid_vote[tid] = vote
                            if vote['streak'] >= self.gid_switch_debounce:
                                self.tid2gid_hard[tid] = gid
                                self.tid_lock_until[tid] = self.frame_index + self.gid_lock_frames
                        else:
                            if hard != gid:
                                vote = self.tid2gid_vote.get(tid, {'cand': None, 'streak': 0})
                                vote = {'cand': gid, 'streak': (vote['streak'] + 1) if vote['cand'] == gid else 1}
                                self.tid2gid_vote[tid] = vote
                                if vote['streak'] >= self.gid_switch_debounce:
                                    self.tid2gid_hard[tid] = gid
                                    self.tid_lock_until[tid] = self.frame_index + self.gid_lock_frames

                # ── 表示IDは常に gid を id として描画
                gid_draw = self.tid2gid_hard.get(tid, gid)
                label_id = f"id:{gid_draw}"
                color_id = gid_draw

                seen_gids.add(gid_draw)

                # 色EMA更新（ジャンプ抑制）
                skip_ema = False
                if feat_obs is not None and mask_obs is not None and np.any(mask_obs):
                    if gid_draw in self.gid_feat_ema:
                        ref = self.gid_feat_ema[gid_draw]; refmask = self.gid_mask_ema[gid_draw]
                        vis = refmask & mask_obs
                        if np.any(vis):
                            sub = (feat_obs[vis][:, 1:3] - ref[vis][:, 1:3])
                            d_ab = float(np.sqrt((sub * sub).sum(axis=1)).mean())
                            if d_ab > AB_NORM * self.color_jump_log_thr:
                                self.get_logger().warn(f'[UnifiedTIDColor] gid={gid_draw} color jump d_ab={d_ab:.2f}')
                                self.reassoc.cooldown_gid(gid_draw)
                                skip_ema = True
                    if not skip_ema:
                        self.update_gid_color(gid_draw, feat_obs, mask_obs)

                # 継続描画キャッシュ
                if isinstance(kxy_now, np.ndarray) and kxy_now.size>0:
                    self.gid_last[gid_draw] = {'kxy': np.array(kxy_now, float),
                                               'kcf': np.array(kcf_now, float),
                                               'age': 0, 'bbox': (x1, y1, x2, y2)}
                else:
                    if gid_draw in self.gid_last:
                        self.gid_last[gid_draw]['bbox'] = (x1, y1, x2, y2)

                # 描画
                if (not isinstance(kxy_now, np.ndarray) or kxy_now.size==0) and gid_draw in self.gid_last:
                    self.gid_last[gid_draw]['age'] = min(self.keep_frames, self.gid_last[gid_draw]['age'] + 1)
                    draw_kxy = self.gid_last[gid_draw]['kxy']
                    draw_kcf = self.gid_last[gid_draw]['kcf']
                else:
                    draw_kxy, draw_kcf = kxy_now, kcf_now

                draw_skeleton(annotated, draw_kxy, draw_kcf)
                col = id_color_from_id(color_id)
                cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
                # ★ conf は出さない（id のみ）
                draw_label_with_bg(annotated, f"{label_id}", (int(x1), int(y1)), col)

            # 見えない gid の寿命管理
            for gidk in list(self.gid_last.keys()):
                if gidk not in seen_gids:
                    self.gid_last[gidk]['age'] += 1
                    if self.gid_last[gidk]['age'] > self.keep_frames:
                        del self.gid_last[gidk]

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

            # 次フレ用
            self.prev_frame_had_kps = frame_had_kps

        except Exception as e:
            self.get_logger().error(f"[UnifiedTIDColor] 処理エラー: {e}")

        # publish
        try:
            out = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
            out.header = header
            self.image_pub.publish(out); self.pub_count += 1
        except Exception as e:
            self.get_logger().error(f"[UnifiedTIDColor] 画像publishエラー: {e}")

    # ───────── 終了処理 ─────────
    def destroy_node(self):
        try:
            self._worker_stop.set()
            if hasattr(self, '_worker') and self._worker.is_alive():
                self._worker.join(timeout=1.5)
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = SkeletonPoseUnifiedTIDColor()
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

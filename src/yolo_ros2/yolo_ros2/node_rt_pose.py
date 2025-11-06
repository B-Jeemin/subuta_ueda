#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
node_rt_pose — RT最適化 + Lab/Depth再同一化 + 深度補助検出（フェールセーフ版）
- 表示: id(=gid) のみ。右側に深度[m]を任意で併記（デフォルトON）
- 再同一化: Lab色 + 深度(KP/BB中央値) + 空間(IoU/中心距離)
- 検出補助: 深度マップから遠距離領域を抽出 → ROI毎に第2パス推論(高imgsz/低conf) → NMS統合
- フェールセーフ: 深度同期が崩れても「色のみ」で処理継続し /skeleton/annotated_image を必ず出す
依存: ultralytics, boxmot, OpenCV, rclpy, cv_bridge, numpy
"""

import os, time, threading
import numpy as np
import cv2
import torch

import rclpy
from rclpy.node import Node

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
from yolo_ros2.reassoc_rt_3d import ReAssociation3D, ReAssoc3DParams

# BoxMOT の select_device 対策
if os.environ.get("CUDA_VISIBLE_DEVICES", "").lower() == "cuda":
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)

torch.backends.cudnn.benchmark = True
try:
    cv2.setNumThreads(2)
except Exception:
    pass


class PoseTrackRT3D(Node):
    def __init__(self):
        super().__init__('pose_track_rt3d')

        # ───────── YOLO & Tracker 基本 ─────────
        self.declare_parameter('pose_weights', 'yolo11n-pose.pt')
        self.declare_parameter('pose_imgsz', 384)
        self.declare_parameter('pose_conf', 0.30)
        self.declare_parameter('max_det', 20)
        self.declare_parameter('detection_interval', 2)

        self.declare_parameter('tracker_backend', 'strongsort')  # strongsort | botsort
        self.declare_parameter('reid_model', 'osnet_x0_25_msmt17.pt')
        self.declare_parameter('tracker_max_age', 30)
        self.declare_parameter('tracker_n_init', 3)
        self.declare_parameter('tracker_max_cosine_distance', 0.20)
        self.declare_parameter('tracker_nn_budget', 100)

        # ───────── 入力/前処理 ─────────
        self.declare_parameter('use_depth', True)
        self.declare_parameter('lab_scale', 0.5)
        self.declare_parameter('depth_patch', 5)
        self.declare_parameter('depth_valid_min', 0.1)
        self.declare_parameter('depth_valid_max', 6.0)
        self.declare_parameter('depth_median_bbox', True)

        # ───────── マッチング/ゲート ─────────
        self.declare_parameter('iou_match_thr', 0.10)
        self.declare_parameter('center_gate', 0.48)
        self.declare_parameter('depth_gate_m', 0.60)
        self.declare_parameter('depth_kp_gate_m', 0.80)
        self.declare_parameter('reassoc_color_thr', 1.25)
        self.declare_parameter('score_depth_w', 1.0)
        self.declare_parameter('score_color_w', 1.0)

        # ───────── 再入場/安定化 ─────────
        self.declare_parameter('reentry_idle_gap', 18)
        self.declare_parameter('reentry_burst_frames', 22)
        self.declare_parameter('gid_switch_debounce', 3)
        self.declare_parameter('gid_lock_frames', 10)
        self.declare_parameter('tid_forget_after', 150)
        self.declare_parameter('color_jump_log_thr', 1.5)
        self.declare_parameter('global_idle_gap', 8)
        self.declare_parameter('global_burst_frames', 20)
        self.declare_parameter('tracker_hard_reset_on_reentry', True)

        # 表示（常に gid で運用）
        self.declare_parameter('display_id_mode', 'gid')
        self.declare_parameter('show_depth_on_label', True)
        self.declare_parameter('depth_label_mode', 'bbox')  # 'bbox' | 'kp'

        # ───────── 深度補助検出（第2パス） ─────────
        self.declare_parameter('far_depth_thresh_m', 2.5)
        self.declare_parameter('pose_imgsz_far', 512)
        self.declare_parameter('pose_conf_far', 0.15)
        self.declare_parameter('far_roi_expand', 0.15)
        self.declare_parameter('far_roi_min_area', 800)
        self.declare_parameter('far_roi_max_area', 120000)
        self.declare_parameter('far_max_rois', 6)
        self.declare_parameter('far_mask_downscale', 2)
        self.declare_parameter('far_mask_min_contour', 60)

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

        self.use_depth      = bool(gp('use_depth').value)
        self.lab_scale      = float(gp('lab_scale').value)
        self.depth_patch    = int(gp('depth_patch').value)
        self.depth_valid_min= float(gp('depth_valid_min').value)
        self.depth_valid_max= float(gp('depth_valid_max').value)
        self.depth_median_bbox = bool(gp('depth_median_bbox').value)

        self.iou_match_thr  = float(gp('iou_match_thr').value)
        self.center_gate    = float(gp('center_gate').value)
        self.depth_gate_m   = float(gp('depth_gate_m').value)
        self.depth_kp_gate_m= float(gp('depth_kp_gate_m').value)
        self.color_thr      = float(gp('reassoc_color_thr').value)
        self.score_dw       = float(gp('score_depth_w').value)
        self.score_cw       = float(gp('score_color_w').value)

        self.display_id_mode    = 'gid'  # 強制運用
        self.show_depth_label   = bool(gp('show_depth_on_label').value)
        self.depth_label_mode   = str(gp('depth_label_mode').value).lower()

        self.far_depth_thresh_m = float(gp('far_depth_thresh_m').value)
        self.pose_imgsz_far     = int(gp('pose_imgsz_far').value)
        self.pose_conf_far      = float(gp('pose_conf_far').value)
        self.far_roi_expand     = float(gp('far_roi_expand').value)
        self.far_roi_min_area   = int(gp('far_roi_min_area').value)
        self.far_roi_max_area   = int(gp('far_roi_max_area').value)
        self.far_max_rois       = int(gp('far_max_rois').value)
        self.far_mask_downscale = int(gp('far_mask_downscale').value)
        self.far_mask_min_contour = int(gp('far_mask_min_contour').value)

        # ───────── ReAssoc ─────────
        self.reassoc = ReAssociation3D(ReAssoc3DParams(
            ab_norm=AB_NORM,
            color_thr=self.color_thr,
            iou_gate=self.iou_match_thr,
            center_gate=self.center_gate,
            depth_gate=self.depth_gate_m,
            depth_kp_gate=self.depth_kp_gate_m,
            score_depth_w=self.score_dw,
            score_color_w=self.score_cw,
            ttl_frames=180,
            cooldown_frames=14,
        ))

        # ───────── デバイス/モデル/トラッカ ─────────
        self.bridge = CvBridge()
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            self.device = torch.device('cuda:0'); self.use_half = True
        else:
            self.device = torch.device('cpu');    self.use_half = False

        self.pose_model = YOLO(self.pose_weights).to(self.device)
        try:
            if self.use_half:
                self.pose_model.model.half()
        except Exception:
            pass

        self._init_tracker()

        # ───────── 状態DB ─────────
        self.gid_feat_ema = {}     # gid -> (17,3) Lab
        self.gid_mask_ema = {}     # gid -> (17,)
        self.gid_depth_kp = {}     # gid -> (17,) 深度[m] EMA
        self.gid_depth_bbox = {}   # gid -> float  bbox中央値[m] EMA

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

        # ───────── QoS & 出力パブリッシャ ─────────
        sensor_qos = QoSProfile(
            depth=10,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        viz_qos = QoSProfile(depth=10,
                             reliability=QoSReliabilityPolicy.RELIABLE,
                             history=QoSHistoryPolicy.KEEP_LAST,
                             durability=QoSDurabilityPolicy.VOLATILE)
        self.image_pub = self.create_publisher(Image, '/skeleton/annotated_image', viz_qos)

        # ───────── フェールセーフ購読（色は必須・深度は任意使用） ─────────
        self._last_color = None
        self._last_color_hdr = None
        self._last_depth = None
        self._last_depth_time = 0.0
        self._depth_max_age = 0.25  # s

        def _cb_color(msg: Image):
            try:
                img = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            except Exception as e:
                self.get_logger().warning(f'cv_bridge color error: {e}')
                return
            self._last_color = img
            self._last_color_hdr = msg.header
            self._process_gate()  # 色が来たら即処理

        def _cb_depth(msg: Image):
            try:
                dep = self.bridge.imgmsg_to_cv2(msg)  # 16UC1(mm) or 32FC1(m)
            except Exception as e:
                self.get_logger().warning(f'cv_bridge depth error: {e}')
                return
            self._last_depth = dep
            self._last_depth_time = time.monotonic()

        self.create_subscription(Image, '/camera/color/image_raw', _cb_color, sensor_qos)
        self.create_subscription(Image, '/camera/aligned_depth_to_color/image_raw', _cb_depth, sensor_qos)

        # パラメータ更新コールバック（動的反映）
        self.add_on_set_parameters_callback(self._on_param_set)
        self.tracker_hard_reset_on_reentry = bool(gp('tracker_hard_reset_on_reentry').value)

        # 心拍
        self.create_timer(1.0, self._heartbeat)

        self.get_logger().info(
            f'[RT3D+] device={self.device}, half={self.use_half}, pose="{self.pose_weights}", '
            f'imgsz={self.pose_imgsz}, conf={self.pose_conf}, depth={self.use_depth}, '
            f'tracker={self.tracker_backend} / depth-assisted detect=ON')

    # ---- gate ----
    def _process_gate(self):
        if self._last_color is None or self._last_color_hdr is None:
            return
        depth_in = None
        if self.use_depth and self._last_depth is not None:
            if (time.monotonic() - self._last_depth_time) <= self._depth_max_age:
                depth_in = self._last_depth
        try:
            self._process_frame(self._last_color, depth_in, self._last_color_hdr)
        except Exception as e:
            self.get_logger().error(f"[RT3D+] process_gate error: {e}")

    # ───────── tracker ─────────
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

    # ───────── param set ─────────
    def _on_param_set(self, params):
        from rcl_interfaces.msg import SetParametersResult
        try:
            need_rebuild = False
            for p in params:
                n = p.name; v = p.value
                if n == 'pose_weights':
                    self.pose_weights = str(v)
                    self.pose_model = YOLO(self.pose_weights).to(self.device)
                    try:
                        if self.use_half: self.pose_model.model.half()
                    except Exception: pass
                elif n == 'pose_imgsz': self.pose_imgsz = int(v)
                elif n == 'pose_conf':  self.pose_conf  = float(v)
                elif n == 'max_det':    self.max_det    = int(v)
                elif n == 'detection_interval': self.detection_interval = max(1, int(v))
                elif n == 'tracker_backend': self.tracker_backend = str(v); need_rebuild = True
                elif n == 'reid_model': self.reid_model = str(v); need_rebuild = True
                elif n == 'tracker_max_age': self.trk_max_age = int(v); self.tracker.set_params(max_age=self.trk_max_age)
                elif n == 'tracker_n_init': self.trk_n_init = int(v); self.tracker.set_params(n_init=self.trk_n_init)
                elif n == 'tracker_max_cosine_distance': self.trk_max_cd = float(v); self.tracker.set_params(max_cosine_distance=self.trk_max_cd)
                elif n == 'tracker_nn_budget': self.trk_nn_budget = int(v); self.tracker.set_params(nn_budget=self.trk_nn_budget)

                elif n == 'use_depth': self.use_depth = bool(v)
                elif n == 'lab_scale': self.lab_scale = float(v)
                elif n == 'depth_patch': self.depth_patch = int(v)
                elif n == 'depth_valid_min': self.depth_valid_min = float(v)
                elif n == 'depth_valid_max': self.depth_valid_max = float(v)
                elif n == 'depth_median_bbox': self.depth_median_bbox = bool(v)

                elif n == 'iou_match_thr': self.iou_match_thr = float(v); self.reassoc.p.iou_gate = self.iou_match_thr
                elif n == 'center_gate': self.center_gate = float(v); self.reassoc.p.center_gate = self.center_gate
                elif n == 'depth_gate_m': self.depth_gate_m = float(v); self.reassoc.p.depth_gate = self.depth_gate_m
                elif n == 'depth_kp_gate_m': self.depth_kp_gate_m = float(v); self.reassoc.p.depth_kp_gate = self.depth_kp_gate_m
                elif n == 'reassoc_color_thr': self.color_thr = float(v); self.reassoc.p.color_thr = self.color_thr
                elif n == 'score_depth_w': self.score_dw = float(v); self.reassoc.p.score_depth_w = self.score_dw
                elif n == 'score_color_w': self.score_cw = float(v); self.reassoc.p.score_color_w = self.score_cw

                elif n == 'display_id_mode': pass  # 強制gid
                elif n == 'show_depth_on_label': self.show_depth_label = bool(v)
                elif n == 'depth_label_mode': self.depth_label_mode = str(v).lower()

                elif n == 'far_depth_thresh_m': self.far_depth_thresh_m = float(v)
                elif n == 'pose_imgsz_far': self.pose_imgsz_far = int(v)
                elif n == 'pose_conf_far':  self.pose_conf_far  = float(v)
                elif n == 'far_roi_expand': self.far_roi_expand = float(v)
                elif n == 'far_roi_min_area': self.far_roi_min_area = int(v)
                elif n == 'far_roi_max_area': self.far_roi_max_area = int(v)
                elif n == 'far_max_rois': self.far_max_rois = int(v)
                elif n == 'far_mask_downscale': self.far_mask_downscale = int(v)
                elif n == 'far_mask_min_contour': self.far_mask_min_contour = int(v)

                elif n == 'tracker_hard_reset_on_reentry':
                    self.tracker_hard_reset_on_reentry = bool(v)

            if need_rebuild:
                self._init_tracker()
            return SetParametersResult(success=True)
        except Exception as e:
            self.get_logger().warn(f'[RT3D+] set_param error: {e}')
            return SetParametersResult(success=False)

    # ───────── 心拍 ─────────
    def _heartbeat(self):
        fps = self.pub_count
        self.get_logger().info(f'[RT3D+] heartbeat: published ~{fps:.1f} fps')
        self.pub_count = 0

    # ───────── utils: depth ─────────
    @staticmethod
    def _depth_to_meters(arr):
        if arr is None:
            return None
        if arr.dtype == np.uint16:
            m = arr.astype(np.float32) * 0.001
            m[arr == 0] = np.nan
            return m
        m = arr.astype(np.float32)
        m[~np.isfinite(m)] = np.nan
        return m

    @staticmethod
    def _median_ignore_nan(x):
        x = x[np.isfinite(x)]
        return float(np.median(x)) if x.size else np.nan

    def _depth_kp_patch(self, depth_m, x, y, patch):
        if depth_m is None:
            return np.nan
        h, w = depth_m.shape
        half = patch // 2
        x1, x2 = max(0, x-half), min(w, x+half+1)
        y1, y2 = max(0, y-half), min(h, y+half+1)
        if x1 >= x2 or y1 >= y2:
            return np.nan
        return self._median_ignore_nan(depth_m[y1:y2, x1:x2])

    # ───────── 第1パス: 全体検出 ─────────
    def _yolo_infer_full(self, frame, conf, imgsz):
        with torch.inference_mode():
            res = self.pose_model(frame, conf=conf, iou=0.5, imgsz=imgsz, max_det=self.max_det, verbose=False)[0]
        return res

    # ───────── 第2パス: 深度補助ROI検出 ─────────
    def _depth_assisted_rois(self, depth_m, frame_shape):
        if depth_m is None or not self.use_depth:
            return []
        H, W = frame_shape[:2]
        mask = np.where(np.isfinite(depth_m) & (depth_m >= self.far_depth_thresh_m), 255, 0).astype(np.uint8)
        ds = max(1, self.far_mask_downscale)
        mask_small = cv2.resize(mask, (W//ds, H//ds), interpolation=cv2.INTER_NEAREST) if ds > 1 else mask
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
        mask_small = cv2.morphologyEx(mask_small, cv2.MORPH_OPEN, k, iterations=1)
        mask_small = cv2.morphologyEx(mask_small, cv2.MORPH_CLOSE, k, iterations=1)
        cnts, _ = cv2.findContours(mask_small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rois = []
        for c in cnts:
            if cv2.arcLength(c, True) < self.far_mask_min_contour:
                continue
            x, y, w, h = cv2.boundingRect(c)
            x1 = int(x * ds); y1 = int(y * ds)
            x2 = int(min(W, (x + w) * ds)); y2 = int(min(H, (y + h) * ds))
            dx = int((x2 - x1) * self.far_roi_expand)
            dy = int((y2 - y1) * self.far_roi_expand)
            x1 = max(0, x1 - dx); y1 = max(0, y1 - dy)
            x2 = min(W, x2 + dx); y2 = min(H, y2 + dy)
            area = (x2 - x1) * (y2 - y1)
            if area < self.far_roi_min_area or area > self.far_roi_max_area:
                continue
            rois.append((x1, y1, x2, y2))
        rois = sorted(rois, key=lambda r: (r[2]-r[0])*(r[3]-r[1]), reverse=True)[:self.far_max_rois]
        return rois

    @staticmethod
    def _nms_xyxy(boxes, scores, iou_thr=0.5):
        if boxes.size == 0:
            return np.zeros((0,), dtype=np.int32)
        x1, y1, x2, y2 = boxes[:,0], boxes[:,1], boxes[:,2], boxes[:,3]
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
            inds = np.where(ovr <= iou_thr)[0]
            order = order[inds + 1]
        return np.array(keep, dtype=np.int32)

    def _infer_on_rois_and_merge(self, frame, rois, base_res):
        if not rois:
            if base_res.boxes is not None and len(base_res.boxes) > 0:
                return {
                    'xyxy': base_res.boxes.xyxy.cpu().numpy(),
                    'conf': base_res.boxes.conf.cpu().numpy(),
                    'kps_xy': base_res.keypoints.xy.cpu().numpy() if base_res.keypoints is not None else np.zeros((0, KP_NUM, 2)),
                    'kps_cf': base_res.keypoints.conf.cpu().numpy() if base_res.keypoints is not None else np.zeros((0, KP_NUM)),
                }
            else:
                return {'xyxy': np.zeros((0,4)), 'conf': np.zeros((0,)), 'kps_xy': np.zeros((0, KP_NUM, 2)), 'kps_cf': np.zeros((0, KP_NUM))}
        boxes_full = base_res.boxes
        kps_full   = base_res.keypoints
        merged_xyxy = boxes_full.xyxy.cpu().numpy() if boxes_full is not None else np.zeros((0,4))
        merged_conf = boxes_full.conf.cpu().numpy() if boxes_full is not None else np.zeros((0,))
        merged_kps  = kps_full.xy.cpu().numpy() if kps_full   is not None else np.zeros((0, KP_NUM, 2))
        merged_kpc  = kps_full.conf.cpu().numpy() if kps_full  is not None else np.zeros((0, KP_NUM))
        new_boxes = []; new_confs = []; new_kps = []; new_kpc = []
        with torch.inference_mode():
            for (x1,y1,x2,y2) in rois:
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                res_roi = self.pose_model(crop, conf=self.pose_conf_far, iou=0.5,
                                          imgsz=self.pose_imgsz_far, max_det=self.max_det,
                                          verbose=False)[0]
                if res_roi.boxes is None or len(res_roi.boxes) == 0:
                    continue
                b = res_roi.boxes
                k = res_roi.keypoints
                b_xyxy = b.xyxy.cpu().numpy(); b_conf = b.conf.cpu().numpy()
                b_xyxy[:, [0,2]] += x1; b_xyxy[:, [1,3]] += y1
                new_boxes.append(b_xyxy); new_confs.append(b_conf)
                if k is not None:
                    kk = k.xy.cpu().numpy(); kk[...,0] += x1; kk[...,1] += y1
                    new_kps.append(kk); new_kpc.append(k.conf.cpu().numpy())
                else:
                    new_kps.append(np.zeros((len(b_xyxy), KP_NUM, 2)))
                    new_kpc.append(np.zeros((len(b_xyxy), KP_NUM)))
        if new_boxes:
            new_boxes = np.concatenate(new_boxes, axis=0)
            new_confs = np.concatenate(new_confs, axis=0)
            new_kps   = np.concatenate(new_kps,   axis=0)
            new_kpc   = np.concatenate(new_kpc,   axis=0)
            all_boxes = np.vstack([merged_xyxy, new_boxes]) if merged_xyxy.size else new_boxes
            all_confs = np.concatenate([merged_conf, new_confs]) if merged_conf.size else new_confs
            keep = self._nms_xyxy(all_boxes, all_confs, iou_thr=0.5)
            all_kps = np.vstack([merged_kps, new_kps]) if merged_kps.size else new_kps
            all_kpc = np.vstack([merged_kpc, new_kpc]) if merged_kpc.size else new_kpc
            return {'xyxy': all_boxes[keep], 'conf': all_confs[keep], 'kps_xy': all_kps[keep], 'kps_cf': all_kpc[keep]}
        else:
            if base_res.boxes is not None and len(base_res.boxes) > 0:
                return {
                    'xyxy': base_res.boxes.xyxy.cpu().numpy(),
                    'conf': base_res.boxes.conf.cpu().numpy(),
                    'kps_xy': base_res.keypoints.xy.cpu().numpy() if base_res.keypoints is not None else np.zeros((0, KP_NUM, 2)),
                    'kps_cf': base_res.keypoints.conf.cpu().numpy() if base_res.keypoints is not None else np.zeros((0, KP_NUM)),
                }
            else:
                return {'xyxy': np.zeros((0,4)), 'conf': np.zeros((0,)), 'kps_xy': np.zeros((0, KP_NUM, 2)), 'kps_cf': np.zeros((0, KP_NUM))}

    # ───────── 検出+対応付け ─────────
    def _detect_and_match_tracks(self, frame, depth_m):
        res_full = self._yolo_infer_full(frame, conf=self.pose_conf, imgsz=self.pose_imgsz)
        rois = self._depth_assisted_rois(depth_m, frame.shape) if self.use_depth else []
        merged = self._infer_on_rois_and_merge(frame, rois, res_full)
        boxes_xyxy = merged['xyxy'].astype(int) if merged['xyxy'].size else np.zeros((0,4), int)
        confs      = merged['conf'].astype(float) if merged['conf'].size else np.zeros((0,), float)
        keypoints  = merged['kps_xy'].astype(float) if merged['kps_xy'].size else np.zeros((0, KP_NUM, 2), float)
        kp_confs   = merged['kps_cf'].astype(float) if merged['kps_cf'].size else np.zeros((0, KP_NUM), float)
        if boxes_xyxy.shape[0] > 0:
            dets = np.concatenate([boxes_xyxy.astype(float),
                                   confs.reshape(-1,1).astype(float),
                                   np.zeros((boxes_xyxy.shape[0],1), float)], axis=1)
        else:
            dets = np.zeros((0,6), float)
        tracks = self.tracker.update(dets, frame)
        last_tracks = []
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
            last_tracks.append({
                'id': tid,
                'xyxy': (x1, y1, x2, y2),
                'kps_xy': keypoints[best_idx] if best_idx >= 0 else [],
                'kps_cf': kp_confs[best_idx]  if best_idx >= 0 else [],
                'det_conf': float(confs[best_idx]) if best_idx >= 0 else 0.0
            })
        return last_tracks

    # ───────── 色/深度 EMA 更新 ─────────
    def _update_gid_color(self, gid, feat_obs, mask_obs):
        if gid not in self.gid_feat_ema:
            self.gid_feat_ema[gid] = feat_obs.copy()
            self.gid_mask_ema[gid] = mask_obs.copy(); return
        prev = self.gid_feat_ema[gid]; prev_mask = self.gid_mask_ema[gid]
        upd = prev.copy()
        upd[mask_obs] = LAB_ALPHA * feat_obs[mask_obs] + (1.0 - LAB_ALPHA) * prev[mask_obs]
        self.gid_feat_ema[gid] = upd
        self.gid_mask_ema[gid] = prev_mask | mask_obs

    def _update_gid_depth(self, gid, kp_depths, bbox_depth):
        if gid not in self.gid_depth_kp:
            self.gid_depth_kp[gid] = np.full((KP_NUM,), np.nan, dtype=np.float32)
        prev = self.gid_depth_kp[gid]
        for i in range(KP_NUM):
            d_new = kp_depths[i]
            d_old = prev[i]
            if np.isfinite(d_new):
                prev[i] = (0.3 * d_new + 0.7 * d_old) if np.isfinite(d_old) else d_new
        self.gid_depth_kp[gid] = prev
        if gid not in self.gid_depth_bbox or not np.isfinite(self.gid_depth_bbox[gid]):
            self.gid_depth_bbox[gid] = bbox_depth
        else:
            if np.isfinite(bbox_depth):
                self.gid_depth_bbox[gid] = 0.3 * bbox_depth + 0.7 * self.gid_depth_bbox[gid]

    # ───────── 1フレーム処理 ─────────
    def _process_frame(self, frame_bgr, depth_raw, header):
        annotated = frame_bgr.copy()
        did_detect = False
        frame_had_kps = False
        try:
            self.frame_index += 1
            self.reassoc.start_new_frame(self.frame_index)

            lab_small = cv2.cvtColor(
                cv2.resize(annotated, None, fx=self.lab_scale, fy=self.lab_scale, interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2LAB
            )
            depth_m = self._depth_to_meters(depth_raw) if (self.use_depth and depth_raw is not None) else None

            do_detect = (
                self.frame_index <= 3
                or self.frame_index % self.detection_interval == 0
                or self.frame_index <= self.reentry_burst_until
                or self.frame_index <= self.global_burst_until
                or (self.prev_frame_had_kps is False)
            )
            if do_detect:
                self.last_tracks = self._detect_and_match_tracks(annotated, depth_m); did_detect = True
            else:
                tracks = self.tracker.update(np.zeros((0,6), float), annotated)
                if len(tracks) == 0:
                    self.last_tracks = self._detect_and_match_tracks(annotated, depth_m); did_detect = True
                else:
                    self.last_tracks = [{"id":tr["id"], "xyxy":tr["xyxy"],
                                         "kps_xy":[], "kps_cf":[], "det_conf":0.0} for tr in tracks]

            if len(self.last_tracks) == 0:
                self.global_idle_counter += 1
                if self.global_idle_counter == self.global_idle_gap:
                    self.global_burst_until = self.frame_index + self.global_burst_frames
            else:
                self.global_idle_counter = 0

            for tr in self.last_tracks:
                tid = tr['id']; (x1,y1,x2,y2) = tr['xyxy']
                kxy_now, kcf_now = tr['kps_xy'], tr['kps_cf']
                det_conf = tr['det_conf']
                if len(kxy_now) > 0:
                    frame_had_kps = True

                last_seen = self.tid_last_seen.get(tid)
                is_reentry = (last_seen is not None) and ((self.frame_index - last_seen) >= self.reentry_idle_gap)
                self.tid_last_seen[tid] = self.frame_index
                if is_reentry:
                    self.reentry_burst_until = max(self.reentry_burst_until, self.frame_index + self.reentry_burst_frames)
                    if self.tracker_hard_reset_on_reentry:
                        self._init_tracker()

                # 色特徴観測
                feat_obs = None; mask_obs = None
                if len(kxy_now) > 0:
                    h_box = max(1, int((y2-y1) * self.lab_scale))
                    patch = int(max(PATCH_MIN, min(PATCH_MAX, h_box * PATCH_COEFF)))
                    if patch % 2 == 0: patch += 1
                    feat_obs = np.zeros((KP_NUM,3), np.float32)
                    mask_obs = np.zeros((KP_NUM,), bool)
                    for idx,(xy,cf) in enumerate(zip(kxy_now, kcf_now)):
                        if idx >= KP_NUM or cf < KP_CONF_THR: continue
                        xk = int(xy[0] * self.lab_scale); yk = int(xy[1] * self.lab_scale)
                        L,a,b = ab_from_lab_patch(lab_small, xk, yk, patch, use_median=USE_MEDIAN_AB)
                        feat_obs[idx] = (L,a,b); mask_obs[idx] = True

                # 深度観測
                kp_depths = np.full((KP_NUM,), np.nan, np.float32)
                bbox_depth = np.nan
                if depth_m is not None:
                    if len(kxy_now) > 0:
                        for idx,(xy,cf) in enumerate(zip(kxy_now, kcf_now)):
                            if idx >= KP_NUM or cf < KP_CONF_THR: continue
                            dx, dy = int(xy[0]), int(xy[1])
                            d = self._depth_kp_patch(depth_m, dx, dy, max(3, self.depth_patch|1))
                            if self.depth_valid_min <= d <= self.depth_valid_max:
                                kp_depths[idx] = d
                    if self.depth_median_bbox:
                        x1i,y1i,x2i,y2i = max(0,int(x1)), max(0,int(y1)), int(x2), int(y2)
                        x1i, y1i = min(x1i, depth_m.shape[1]-1), min(y1i, depth_m.shape[0]-1)
                        x2i, y2i = max(x1i+1, min(x2i, depth_m.shape[1])), max(y1i+1, min(y2i, depth_m.shape[0]))
                        roi = depth_m[y1i:y2i, x1i:x2i]
                        bbox_depth = self._median_ignore_nan(roi)
                        if not (self.depth_valid_min <= bbox_depth <= self.depth_valid_max):
                            bbox_depth = np.nan

                # gid 付与
                gid = self.reassoc.claim_gid(
                    tid=tid, bbox=(x1,y1,x2,y2),
                    feat_ab=feat_obs, mask_ab=mask_obs,
                    gid_color_db=self.gid_feat_ema, gid_mask_db=self.gid_mask_ema,
                    kp_depth=kp_depths, bbox_depth=bbox_depth,
                    gid_depth_kp_db=self.gid_depth_kp, gid_depth_bbox_db=self.gid_depth_bbox,
                    image_shape=annotated.shape
                )

                # 色ジャンプ検知
                if feat_obs is not None and mask_obs is not None and np.any(mask_obs):
                    if gid in self.gid_feat_ema:
                        ref = self.gid_feat_ema[gid]; refmask = self.gid_mask_ema[gid]
                        vis = refmask & mask_obs
                        if np.any(vis):
                            sub = (feat_obs[vis][:,1:3] - ref[vis][:,1:3])
                            d_ab = float(np.sqrt((sub*sub).sum(axis=1)).mean())
                            if d_ab > AB_NORM * self.color_jump_log_thr:
                                self.get_logger().warn(f'[RT3D+] gid={gid} color jump d_ab={d_ab:.2f}')
                                self.reassoc.cooldown_gid(gid)

                # EMA更新
                if feat_obs is not None and mask_obs is not None and np.any(mask_obs):
                    self._update_gid_color(gid, feat_obs, mask_obs)
                if depth_m is not None:
                    self._update_gid_depth(gid, kp_depths, bbox_depth)

                # tid→gid 投票（検出があったフレームのみ）
                if did_detect:
                    if tid in self.tid_lock_until and self.frame_index < self.tid_lock_until[tid]:
                        pass
                    else:
                        vote = self.tid2gid_vote.get(tid, {'cand': None, 'streak': 0})
                        vote = {'cand': gid, 'streak': (vote['streak'] + 1) if vote['cand'] == gid else 1}
                        self.tid2gid_vote[tid] = vote
                        if vote['streak'] >= self.gid_switch_debounce:
                            self.tid2gid_hard[tid] = gid
                            self.tid_lock_until[tid] = self.frame_index + self.gid_lock_frames

                gid_draw = self.tid2gid_hard.get(tid, gid)

                # 描画（id=gid、必要なら深度併記）
                draw_skeleton(annotated, kxy_now, kcf_now)
                col = id_color_from_id(gid_draw)
                cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)

                depth_text = ""
                if self.show_depth_label:
                    if self.depth_label_mode == 'kp':
                        dlist = [kp_depths[i] for i in range(KP_NUM) if np.isfinite(kp_depths[i])]
                        if len(dlist) > 0:
                            depth_text = f" z:{np.median(dlist):.2f}m"
                    else:
                        if np.isfinite(bbox_depth):
                            depth_text = f" z:{bbox_depth:.2f}m"

                label_id = f"id:{gid_draw}{depth_text}"
                draw_label_with_bg(annotated, label_id, (int(x1), int(y1)), col)

            # GC/忘却
            self.reassoc.gc()
            forget = [tid_k for tid_k,fidx in self.tid_last_seen.items() if (self.frame_index - fidx) > self.tid_forget_after]
            for t in forget:
                self.tid_last_seen.pop(t, None)
                self.tid2gid_hard.pop(t, None)
                self.tid2gid_vote.pop(t, None)
                self.tid_lock_until.pop(t, None)

            self.prev_frame_had_kps = frame_had_kps

        except Exception as e:
            self.get_logger().error(f"[RT3D+] frame error: {e}")

        try:
            out = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
            out.header = header
            self.image_pub.publish(out); self.pub_count += 1
        except Exception as e:
            self.get_logger().error(f"[RT3D+] publish error: {e}")


def main(args=None):
    rclpy.init(args=args)
    node = PoseTrackRT3D()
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

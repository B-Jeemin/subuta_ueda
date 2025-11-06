#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
node_detect_track_depth.py — YOLO11(通常検出) + Strong/BoT-SORT + 深度あり
- RealSense の /camera/aligned_depth_to_color/image_raw を購読
- YOLO標準描画(res.plot)の“中身（Boxes）”を第1パス+深度ROI結合で上書き→全検出が標準描画に出る
- ラベルはYOLO標準（class + conf）を維持しつつ、右隣に "id:3 z:1.23m" を追記
- 深度補助検出（遠距離ROIで第2パス）で recall 改善
- 出力: /detected/annotated_image
"""

import os
import numpy as np
import cv2
import torch

import rclpy
from rclpy.node import Node
import message_filters
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy, QoSDurabilityPolicy

from ultralytics import YOLO
from ultralytics.engine.results import Boxes  # ★ 追加：Boxes を直接扱う
from yolo_ros2.tracker_wrapper import TrackerWrapper


def _depth_to_meters(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint16:  # mm → m
        m = arr.astype(np.float32) * 0.001
        m[arr == 0] = np.nan
        return m
    m = arr.astype(np.float32)
    m[~np.isfinite(m)] = np.nan
    return m


def _nms_xyxy(boxes, scores, iou_thr=0.5):
    if boxes.size == 0:
        return np.array([], dtype=int)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)  # ★ +1 を外して連続座標系に統一
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(ovr <= iou_thr)[0]
        order = order[inds + 1]
    return np.array(keep, dtype=int)


class DetectTrackDepthNode(Node):
    def __init__(self):
        super().__init__('detect_track_depth_node')
        # ---- パラメータ ----
        self.declare_parameter('yolo_weights', 'yolo11n.pt')
        self.declare_parameter('imgsz', 640)
        self.declare_parameter('conf', 0.25)
        self.declare_parameter('max_det', 100)
        self.declare_parameter('tracker_backend', 'strongsort')
        self.declare_parameter('reid_model', 'osnet_x0_25_msmt17.pt')
        self.declare_parameter('topic_color', '/camera/color/image_raw')
        self.declare_parameter('topic_depth', '/camera/aligned_depth_to_color/image_raw')
        self.declare_parameter('topic_out', '/detected/annotated_image')

        # 深度併記（id の後ろに z を付けたいとき True）
        self.declare_parameter('show_depth_on_label', True)

        # 深度補助検出（ROI 二段目推論）
        self.declare_parameter('enable_depth_assist', True)
        self.declare_parameter('far_depth_thresh_m', 2.5)
        self.declare_parameter('roi_imgsz', 960)
        self.declare_parameter('roi_conf', 0.15)
        self.declare_parameter('roi_expand', 0.15)
        self.declare_parameter('roi_min_area', 800)
        self.declare_parameter('roi_max_area', 120000)
        self.declare_parameter('roi_max_num', 6)
        self.declare_parameter('roi_min_perimeter', 60)

        # ---- モデル/デバイス ----
        weights = self.get_parameter('yolo_weights').value
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.model = YOLO(weights).to(self.device)

        # ---- トラッカ ----
        self.tracker = TrackerWrapper(
            backend=self.get_parameter('tracker_backend').value,
            device_hint='auto',
            reid_model=self.get_parameter('reid_model').value,
        )

        # ---- I/O ----
        self.bridge = CvBridge()
        qos = QoSProfile(depth=10,
                         reliability=QoSReliabilityPolicy.BEST_EFFORT,
                         history=QoSHistoryPolicy.KEEP_LAST,
                         durability=QoSDurabilityPolicy.VOLATILE)
        self.pub = self.create_publisher(Image, self.get_parameter('topic_out').value, qos)
        self.sub_color = message_filters.Subscriber(self, Image, self.get_parameter('topic_color').value, qos_profile=qos)
        self.sub_depth = message_filters.Subscriber(self, Image, self.get_parameter('topic_depth').value, qos_profile=qos)
        self.sync = message_filters.ApproximateTimeSynchronizer([self.sub_color, self.sub_depth], queue_size=10, slop=0.5)
        self.sync.registerCallback(self._cb)

        self.get_logger().info(f"[DetectTrackDepth] device={self.device}, weights={weights}")

    # ---- 深度から遠距離ROI抽出 ----
    def _rois_from_depth(self, depth_m: np.ndarray, H: int, W: int):
        if depth_m is None or not np.any(np.isfinite(depth_m)):
            return []
        thr = float(self.get_parameter('far_depth_thresh_m').value)
        mask = (np.isfinite(depth_m) & (depth_m >= thr)).astype(np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=1)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rois = []
        min_peri = int(self.get_parameter('roi_min_perimeter').value)
        min_area = int(self.get_parameter('roi_min_area').value)
        max_area = int(self.get_parameter('roi_max_area').value)
        expand = float(self.get_parameter('roi_expand').value)
        for c in cnts:
            if cv2.arcLength(c, True) < min_peri:
                continue
            x, y, w, h = cv2.boundingRect(c)
            x1, y1, x2, y2 = x, y, x + w, y + h
            dx = int(w * expand); dy = int(h * expand)
            x1 = max(0, x1 - dx); y1 = max(0, y1 - dy)
            x2 = min(W, x2 + dx); y2 = min(H, y2 + dy)
            area = (x2 - x1) * (y2 - y1)
            if area < min_area or area > max_area:
                continue
            rois.append((x1, y1, x2, y2))
        rois = sorted(rois, key=lambda r: (r[2]-r[0])*(r[3]-r[1]), reverse=True)
        rois = rois[: int(self.get_parameter('roi_max_num').value)]
        return rois

    @staticmethod
    def _iou(a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
        inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, inter_x2 - inter_x1), max(0, inter_y2 - inter_y1)
        inter = iw * ih
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        union = area_a + area_b - inter + 1e-6
        return inter / union

    def _cb(self, color_msg: Image, depth_msg: Image):
        frame = self.bridge.imgmsg_to_cv2(color_msg, 'bgr8')
        depth = self.bridge.imgmsg_to_cv2(depth_msg)
        depth_m = _depth_to_meters(depth)
        H, W = frame.shape[:2]

        imgsz = int(self.get_parameter('imgsz').value)
        conf = float(self.get_parameter('conf').value)
        max_det = int(self.get_parameter('max_det').value)

        # ---- 第1パス: 全体 ----
        with torch.inference_mode():
            res_full = self.model(frame, imgsz=imgsz, conf=conf, iou=0.5, max_det=max_det, verbose=False)[0]

        # 必ず Boxes は来る前提で安全に取り出し
        if res_full.boxes is not None and len(res_full.boxes):
            base = res_full.boxes
            xyxy_base = base.xyxy.cpu().numpy()
            conf_base = base.conf.cpu().numpy()
            cls_base  = base.cls.cpu().numpy()
        else:
            xyxy_base = np.zeros((0, 4), dtype=np.float32)
            conf_base = np.zeros((0,), dtype=np.float32)
            cls_base  = np.zeros((0,), dtype=np.float32)

        # ---- 第2パス: 深度補助 ROI ----
        rois = self._rois_from_depth(depth_m, H, W) if bool(self.get_parameter('enable_depth_assist').value) else []

        boxes_add, confs_add, cls_add = [], [], []
        if rois:
            roi_imgsz = int(self.get_parameter('roi_imgsz').value)
            roi_conf = float(self.get_parameter('roi_conf').value)
            with torch.inference_mode():
                for (x1, y1, x2, y2) in rois:
                    crop = frame[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue
                    r = self.model(crop, imgsz=roi_imgsz, conf=roi_conf, iou=0.5, max_det=max_det, verbose=False)[0]
                    if r.boxes is None or len(r.boxes) == 0:
                        continue
                    b = r.boxes.xyxy.cpu().numpy()
                    b[:, [0, 2]] += x1
                    b[:, [1, 3]] += y1
                    boxes_add.append(b)
                    confs_add.append(r.boxes.conf.cpu().numpy())
                    cls_add.append(r.boxes.cls.cpu().numpy())
            if boxes_add:
                boxes_add = np.concatenate(boxes_add, axis=0).astype(np.float32)
                confs_add = np.concatenate(confs_add, axis=0).astype(np.float32)
                cls_add   = np.concatenate(cls_add,   axis=0).astype(np.float32)

        # ---- 結合 + NMS（ここからがポイント）----
        all_boxes = xyxy_base
        all_confs = conf_base
        all_cls   = cls_base
        if isinstance(boxes_add, np.ndarray) and boxes_add.size:
            if all_boxes.size:
                all_boxes = np.vstack([all_boxes, boxes_add])
                all_confs = np.concatenate([all_confs, confs_add])
                all_cls   = np.concatenate([all_cls,   cls_add])
            else:
                all_boxes, all_confs, all_cls = boxes_add, confs_add, cls_add

        keep = _nms_xyxy(all_boxes, all_confs, iou_thr=0.5) if all_boxes.size else np.array([], dtype=int)
        all_boxes = all_boxes[keep] if keep.size else np.zeros((0, 4), dtype=np.float32)
        all_confs = all_confs[keep] if keep.size else np.zeros((0,), dtype=np.float32)
        all_cls   = all_cls[keep]   if keep.size else np.zeros((0,), dtype=np.float32)

        # ---- ★ res_full.boxes を“結合結果”で上書きしてから YOLO標準描画へ ----
        # Ultralyticsの Boxes の data は [x1,y1,x2,y2,conf,cls] の列で保持される
        # device/shape を res_full に合わせて作り直す
        if all_boxes.size:
            data_np = np.concatenate([
                all_boxes.astype(np.float32),
                all_confs[:, None].astype(np.float32),
                all_cls[:, None].astype(np.float32),
            ], axis=1)
            device = res_full.boxes.data.device if (res_full.boxes is not None and hasattr(res_full.boxes, "data")) else self.device
            data_t = torch.from_numpy(data_np).to(device)
            res_full.boxes = Boxes(data=data_t, orig_shape=res_full.orig_shape)
        else:
            # 空の Boxes をセット（描画は何も出ない）
            res_full.boxes = Boxes(data=torch.zeros((0, 6), device=self.device), orig_shape=res_full.orig_shape)

        # ---- トラッキング（all_* を入力）----
        dets = np.zeros((0, 6), dtype=float)
        if all_boxes.size:
            dets = np.concatenate([all_boxes.astype(float),
                                   all_confs[:, None].astype(float),
                                   all_cls[:,  None].astype(float)], axis=1)
        tracks = self.tracker.update(dets, frame)

        # ---- 可視化：YOLO標準描画（全検出） + 「id[: z]」追記 ----
        annotated = res_full.plot()  # ここで深度ROI由来も含めた全検出が描かれる

        show_depth = bool(self.get_parameter('show_depth_on_label').value)
        names = self.model.names  # ★ 正規のクラス名テーブル

        # YOLOの標準ラベルの“右隣”に追記するイメージで、ID/Zのみを追加
        for tr in tracks:
            tid = int(tr['id'])
            x1, y1, x2, y2 = map(int, tr['xyxy'])

            # 最も近い検出からクラス/スコア推定（描画のため）
            best_iou, best_idx = 0.0, -1
            for i, b in enumerate(all_boxes):
                iou = self._iou((x1, y1, x2, y2), b)
                if iou > best_iou:
                    best_iou, best_idx = iou, i

            if best_idx >= 0:
                cls_id = int(all_cls[best_idx])
                conf_val = float(all_confs[best_idx])
                cls_name = names[cls_id] if isinstance(names, (list, tuple)) and 0 <= cls_id < len(names) else str(cls_id)

                label = f"{cls_name} {conf_val:.2f} id:{tid}"
                if show_depth:
                    roi = depth_m[max(0, y1):min(y2, depth_m.shape[0]),
                                  max(0, x1):min(x2, depth_m.shape[1])]
                    if roi.size:
                        dm = roi[np.isfinite(roi)]
                        if dm.size:
                            z = float(np.median(dm))
                            label = f"{label} z:{z:.2f}m"

                # 標準ラベルの位置付近に“追記”（視認性のため黒縁→白字）
                org = (x1, max(15, y1 - 6))
                cv2.putText(annotated, label, org,
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(annotated, label, org,
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        out = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
        out.header = color_msg.header
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = DetectTrackDepthNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

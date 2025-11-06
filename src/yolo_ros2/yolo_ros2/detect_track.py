#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
node_detect_track.py — YOLO11(通常検出) + Strong/BoT-SORT（深度なし）
- YOLO11で人・椅子などを検出
- StrongSORT/BoT-SORTでID追跡
- 描画はYOLO標準 (ultralyticsのres.plot())
- ラベル: class conf id:N （例: "person 0.87 id:3"）
"""

import numpy as np
import cv2
import torch
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy, QoSDurabilityPolicy
from ultralytics import YOLO
from yolo_ros2.tracker_wrapper import TrackerWrapper


class DetectTrackNode(Node):
    def __init__(self):
        super().__init__('detect_track_node')

        # ---- パラメータ ----
        self.declare_parameter('yolo_weights', 'yolo11n.pt')
        self.declare_parameter('imgsz', 640)
        self.declare_parameter('conf', 0.25)
        self.declare_parameter('max_det', 100)
        self.declare_parameter('tracker_backend', 'strongsort')
        self.declare_parameter('reid_model', 'osnet_x0_25_msmt17.pt')
        self.declare_parameter('topic_in', '/camera/color/image_raw')
        self.declare_parameter('topic_out', '/skeleton/annotated_image')

        # ---- モデル ----
        weights = self.get_parameter('yolo_weights').value
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.model = YOLO(weights).to(self.device)

        # ---- トラッカー ----
        self.tracker = TrackerWrapper(
            backend=self.get_parameter('tracker_backend').value,
            device_hint='auto',
            reid_model=self.get_parameter('reid_model').value,
        )

        # ---- QoS ----
        self.bridge = CvBridge()
        sub_qos = QoSProfile(
            depth=10,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        pub_qos = QoSProfile(
            depth=10,
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
        )

        topic_in = self.get_parameter('topic_in').value
        topic_out = self.get_parameter('topic_out').value
        self.create_subscription(Image, topic_in, self._cb, sub_qos)
        self.pub = self.create_publisher(Image, topic_out, pub_qos)

        self.get_logger().info(f"[DetectTrack] device={self.device}, weights={weights}")

    def _cb(self, msg: Image):
        frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        imgsz = int(self.get_parameter('imgsz').value)
        conf = float(self.get_parameter('conf').value)
        max_det = int(self.get_parameter('max_det').value)

        with torch.inference_mode():
            res = self.model(frame, imgsz=imgsz, conf=conf, iou=0.5, max_det=max_det, verbose=False)[0]

        # dets: (x1,y1,x2,y2,conf,cls)
        dets = np.zeros((0, 6), dtype=float)
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy()
            dets = np.concatenate([xyxy, confs[:, None], clss[:, None]], axis=1)

        tracks = self.tracker.update(dets, frame)

        # YOLO標準描画
        annotated = res.plot()

        # idを信頼度(conf)の隣に追記
        for tr in tracks:
            tid = int(tr['id'])
            x1, y1, x2, y2 = map(int, tr['xyxy'])
            # 対応する検出と最も近いboxのconf/classを取得
            best_iou, best_idx = 0, -1
            for i, b in enumerate(dets):
                iou = self._iou((x1, y1, x2, y2), b[:4])
                if iou > best_iou:
                    best_iou, best_idx = iou, i
            if best_idx >= 0:
                cls_id = int(dets[best_idx, 5])
                conf_val = dets[best_idx, 4]
                name = res.names.get(cls_id, str(cls_id))
                label = f"{name} {conf_val:.2f} id:{tid}"
                cv2.putText(annotated, label, (x1, max(15, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

        out = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
        out.header = msg.header
        self.pub.publish(out)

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


def main(args=None):
    rclpy.init(args=args)
    node = DetectTrackNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

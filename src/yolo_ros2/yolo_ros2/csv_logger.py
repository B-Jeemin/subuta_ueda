#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Skeleton CSV/Video Logger:
- /skeleton/annotated_image を受信して AVI へ保存
- /skeleton/tracking_metrics_csv, /skeleton/kp_color_features_csv を受信して CSV へ追記
- 画像トピックはセンサ系に合わせて QoS=BEST_EFFORT に統一（Core 側と一致させる）
"""

import os
import cv2
import rclpy
from rclpy.node import Node
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import String
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy, QoSDurabilityPolicy

class SkeletonCsvVideoLogger(Node):
    def __init__(self):
        super().__init__('skeleton_logger')

        # ---- パラメータ ----
        self.declare_parameter('video_path', 'output.avi')
        self.declare_parameter('metrics_path', 'tracking_metrics.csv')
        self.declare_parameter('color_path', 'kp_color_features.csv')
        self.declare_parameter('fps', 30.0)

        self.video_path = self.get_parameter('video_path').get_parameter_value().string_value
        self.metrics_path = self.get_parameter('metrics_path').get_parameter_value().string_value
        self.color_path = self.get_parameter('color_path').get_parameter_value().string_value
        self.fps = float(self.get_parameter('fps').get_parameter_value().double_value)

        # ---- VideoWriter（遅延初期化）----
        self.bridge = CvBridge()
        self.writer = None
        self.fourcc = cv2.VideoWriter_fourcc(*'XVID')  # mp4にしたい場合は 'mp4v' などへ変更

        # ---- QoS 設定 ----
        # 画像はセンサ系：BEST_EFFORT/KEEP_LAST 少キュー。Core側と一致させるのが重要。
        image_qos = QoSProfile(
            depth=10,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        # CSVは信頼配送でOK（小サイズ/低頻度）
        text_qos = QoSProfile(depth=10)  # 既定: RELIABLE

        # ---- サブスクライブ ----
        self.create_subscription(Image, '/skeleton/annotated_image', self.on_image, image_qos)
        self.create_subscription(String, '/skeleton/tracking_metrics_csv', self.on_metrics, text_qos)
        self.create_subscription(String, '/skeleton/kp_color_features_csv', self.on_colorfeat, text_qos)

        # ---- 出力先準備 ----
        self._ensure_parent_dir(self.video_path)
        self._ensure_parent_dir(self.metrics_path)
        self._ensure_parent_dir(self.color_path)

        self.get_logger().info('[Logger] started: writing CSV & AVI')

    # ---------- ヘルパ ----------
    def _ensure_parent_dir(self, path):
        d = os.path.dirname(os.path.abspath(path))
        if d and not os.path.exists(d):
            os.makedirs(d, exist_ok=True)

    # ---------- コールバック ----------
    def on_image(self, msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            h, w = frame.shape[:2]
            if self.writer is None:
                self.writer = cv2.VideoWriter(self.video_path, self.fourcc, self.fps, (w, h))
                if not self.writer.isOpened():
                    self.get_logger().error(f'VideoWriter open failed: {self.video_path}')
                    self.writer = None
                    return
            self.writer.write(frame)
        except Exception as e:
            self.get_logger().warn(f'video write error: {e}')

    def on_metrics(self, msg: String):
        try:
            with open(self.metrics_path, 'a', encoding='utf-8') as f:
                f.write(msg.data.rstrip('\n') + '\n')
        except Exception as e:
            self.get_logger().warn(f'metrics write error: {e}')

    def on_colorfeat(self, msg: String):
        try:
            with open(self.color_path, 'a', encoding='utf-8') as f:
                f.write(msg.data.rstrip('\n') + '\n')
        except Exception as e:
            self.get_logger().warn(f'colorfeat write error: {e}')

    # ---------- 終了処理 ----------
    def destroy_node(self):
        try:
            if self.writer is not None:
                self.writer.release()
        except Exception:
            pass
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = SkeletonCsvVideoLogger()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()

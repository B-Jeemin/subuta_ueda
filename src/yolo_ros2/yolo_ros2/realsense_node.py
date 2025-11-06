#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import threading
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy, QoSDurabilityPolicy
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import pyrealsense2 as rs

class RealSenseNode(Node):
    def __init__(self):
        super().__init__('diy_realsense')
        self.bridge = CvBridge()

        # ========= パラメータ（↑↓の効果を簡潔に） =========
        # 解像度とFPS：↑=画質・滑らかさ↑/CPU・帯域・サイズ↑
        self.declare_parameter('width', 640)
        self.declare_parameter('height', 480)
        self.declare_parameter('fps', 30)
        # 深度→カラー整列：Trueで彩色/距離対応が容易に（CPU↑）
        self.declare_parameter('align_depth_to_color', True)
        # フィルタ：デシメ（間引き）/空間/時間/ホールフィル（各ONでノイズ↓/遅延やや↑）
        self.declare_parameter('enable_decimation', False)
        self.declare_parameter('decimation_magnitude', 2)   # ↑=縮小率↑→ノイズ↓/解像感↓
        self.declare_parameter('enable_spatial', False)
        self.declare_parameter('spatial_magnitude', 2)      # ↑=平滑強/エッジ消失↑
        self.declare_parameter('spatial_alpha', 0.5)        # ↑=平滑強/遅延↑
        self.declare_parameter('spatial_delta', 20)         # ↑=穴埋め強/偽埋め↑
        self.declare_parameter('enable_temporal', False)
        self.declare_parameter('temporal_alpha', 0.4)       # ↑=履歴依存↑/遅延↑
        self.declare_parameter('temporal_delta', 20)        # ↑=外れ値除去強/追従↓
        self.declare_parameter('enable_hole_filling', False)
        # エミッタ：Trueで投光（屋内で深度安定/消費↑・眩しさ注意）
        self.declare_parameter('enable_emitter', True)
        # frame_id の接頭辞
        self.declare_parameter('frame_prefix', 'camera')

        # パラメータ取得
        self.w = int(self.get_parameter('width').value)
        self.h = int(self.get_parameter('height').value)
        self.fps = int(self.get_parameter('fps').value)
        self.align_depth = bool(self.get_parameter('align_depth_to_color').value)
        self.enable_dec = bool(self.get_parameter('enable_decimation').value)
        self.dec_mag = int(self.get_parameter('decimation_magnitude').value)
        self.enable_spa = bool(self.get_parameter('enable_spatial').value)
        self.spa_mag = int(self.get_parameter('spatial_magnitude').value)
        self.spa_alpha = float(self.get_parameter('spatial_alpha').value)
        self.spa_delta = int(self.get_parameter('spatial_delta').value)
        self.enable_tmp = bool(self.get_parameter('enable_temporal').value)
        self.tmp_alpha = float(self.get_parameter('temporal_alpha').value)
        self.tmp_delta = int(self.get_parameter('temporal_delta').value)
        self.enable_hole = bool(self.get_parameter('enable_hole_filling').value)
        self.enable_emitter = bool(self.get_parameter('enable_emitter').value)
        self.frame_prefix = str(self.get_parameter('frame_prefix').value)

        # ========= RealSense パイプライン =========
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, self.w, self.h, rs.format.bgr8, self.fps)
        cfg.enable_stream(rs.stream.depth, self.w, self.h, rs.format.z16, self.fps)
        self.profile = self.pipeline.start(cfg)

        # オプション設定（失敗は無視）
        try:
            sensor = self.profile.get_device().first_depth_sensor()
            if sensor.supports(rs.option.emitter_enabled):
                sensor.set_option(rs.option.emitter_enabled, 1.0 if self.enable_emitter else 0.0)
        except Exception:
            pass

        # 整列とフィルタ
        self.align = rs.align(rs.stream.color) if self.align_depth else None
        self.dec_filter = rs.decimation_filter() if self.enable_dec else None
        if self.dec_filter:
            self.dec_filter.set_option(rs.option.filter_magnitude, float(self.dec_mag))
        self.spa_filter = rs.spatial_filter() if self.enable_spa else None
        if self.spa_filter:
            self.spa_filter.set_option(rs.option.filter_magnitude, float(self.spa_mag))
            self.spa_filter.set_option(rs.option.filter_smooth_alpha, float(self.spa_alpha))
            self.spa_filter.set_option(rs.option.filter_smooth_delta, float(self.spa_delta))
        self.tmp_filter = rs.temporal_filter() if self.enable_tmp else None
        if self.tmp_filter:
            self.tmp_filter.set_option(rs.option.filter_smooth_alpha, float(self.tmp_alpha))
            self.tmp_filter.set_option(rs.option.filter_smooth_delta, float(self.tmp_delta))
        self.hole_filter = rs.hole_filling_filter() if self.enable_hole else None

        # ========= Publisher（センサQoS） =========
        sensor_qos = QoSProfile(
            depth=5,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,  # ↑=遅延↓/欠落許容, ↓=信頼性↑/遅延↑
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        self.pub_color = self.create_publisher(Image, f'{self.frame_prefix}/color/image_raw', sensor_qos)
        self.pub_depth = self.create_publisher(Image, f'{self.frame_prefix}/depth/image_raw', sensor_qos)
        self.pub_ci_color = self.create_publisher(CameraInfo, f'{self.frame_prefix}/color/camera_info', 10)
        self.pub_ci_depth = self.create_publisher(CameraInfo, f'{self.frame_prefix}/depth/camera_info', 10)

        # 初回に intrinsics を準備（整列ONなら整列後プロファイルを使用）
        self.ci_color = None
        self.ci_depth = None

        # 専用スレッドで取りこぼし低減
        self._run = True
        self.th = threading.Thread(target=self.capture_loop, daemon=True)
        self.th.start()
        self.get_logger().info(f'Started: {self.w}x{self.h}@{self.fps}, align={self.align_depth}')

    def intrinsics_to_ci(self, intr, frame_id):
        # RealSense intrinsics → CameraInfo
        ci = CameraInfo()
        ci.width = intr.width
        ci.height = intr.height
        ci.distortion_model = 'plumb_bob'
        # D: [k1,k2,p1,p2,k3]
        D = [0.0]*5
        if len(intr.coeffs) >= 5:
            D = [float(intr.coeffs[0]), float(intr.coeffs[1]),
                 float(intr.coeffs[2]), float(intr.coeffs[3]),
                 float(intr.coeffs[4])]
        ci.d = D
        fx, fy = float(intr.fx), float(intr.fy)
        cx, cy = float(intr.ppx), float(intr.ppy)
        ci.k = [fx, 0.0, cx,
                0.0, fy, cy,
                0.0, 0.0, 1.0]
        ci.r = [1.0,0.0,0.0,
                0.0,1.0,0.0,
                0.0,0.0,1.0]
        ci.p = [fx,0.0,cx,0.0,
                0.0,fy,cy,0.0,
                0.0,0.0,1.0,0.0]
        ci.header.frame_id = frame_id
        return ci

    def capture_loop(self):
        # 連続取得→整列→フィルタ→ROSメッセージ化
        while self._run and rclpy.ok():
            try:
                frames = self.pipeline.wait_for_frames()
                if self.align:
                    frames = self.align.process(frames)

                color_frame = frames.get_color_frame()
                depth_frame = frames.get_depth_frame()
                if not color_frame or not depth_frame:
                    continue

                # 初回のみ intrinsics→CameraInfo 作成
                if self.ci_color is None:
                    c_intr = color_frame.profile.as_video_stream_profile().intrinsics
                    self.ci_color = self.intrinsics_to_ci(c_intr, f'{self.frame_prefix}_color_optical_frame')
                if self.ci_depth is None:
                    d_intr = depth_frame.profile.as_video_stream_profile().intrinsics
                    # 整列ONなら深度のintrinsicsはカラー系に一致
                    fid = f'{self.frame_prefix}_aligned_depth_to_color_frame' if self.align_depth \
                          else f'{self.frame_prefix}_depth_optical_frame'
                    self.ci_depth = self.intrinsics_to_ci(d_intr, fid)

                # フィルタ（順序は一般的な例）
                if self.dec_filter:
                    depth_frame = self.dec_filter.process(depth_frame)
                if self.spa_filter:
                    depth_frame = self.spa_filter.process(depth_frame)
                if self.tmp_filter:
                    depth_frame = self.tmp_filter.process(depth_frame)
                if self.hole_filter:
                    depth_frame = self.hole_filter.process(depth_frame)

                # numpy 変換
                color_image = np.asanyarray(color_frame.get_data())            # BGR8
                depth_image = np.asanyarray(depth_frame.as_frame().get_data()) # uint16

                # ROS メッセージ化（stampはROS時刻を使用）
                stamp = self.get_clock().now().to_msg()
                color_msg = self.bridge.cv2_to_imgmsg(color_image, encoding='bgr8')
                color_msg.header.stamp = stamp
                color_msg.header.frame_id = f'{self.frame_prefix}_color_optical_frame'

                depth_msg = self.bridge.cv2_to_imgmsg(depth_image, encoding='16UC1')
                depth_msg.header.stamp = stamp
                depth_msg.header.frame_id = (f'{self.frame_prefix}_aligned_depth_to_color_frame'
                                             if self.align_depth else f'{self.frame_prefix}_depth_optical_frame')

                # CameraInfo にも時刻付与
                ci_c = self.ci_color
                ci_d = self.ci_depth
                ci_c.header.stamp = stamp
                ci_d.header.stamp = stamp

                # Publish
                self.pub_color.publish(color_msg)
                self.pub_depth.publish(depth_msg)
                self.pub_ci_color.publish(ci_c)
                self.pub_ci_depth.publish(ci_d)

            except Exception as e:
                self.get_logger().warn(f'capture_loop error: {e}')
                time.sleep(0.005)  # 連続リトライでCPU飽和を避ける

    def destroy_node(self):
        # 安全終了
        try:
            self._run = False
            if hasattr(self, 'th') and self.th.is_alive():
                self.th.join(timeout=1.0)
        except Exception:
            pass
        try:
            self.pipeline.stop()
        except Exception:
            pass
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = RealSenseNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()

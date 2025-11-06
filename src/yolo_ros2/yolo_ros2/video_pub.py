#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VideoPublisher — 正確な等間隔送出＋軽量補正【安定化版】
- デッドライン方式でドリフト/遅延を抑制、間に合わない時は軽くスキップ（実時間優先）
- EOF時はノードのみ停止（rclpy.shutdownはmain側で安全に）
- 画質補正は既定OFF（安定化重視）。必要ならパラメータでON。
- 重要: QoSはカメラ系に合わせ BEST_EFFORT + KEEP_LAST(1)
"""

import os
import time
import threading
import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy, QoSDurabilityPolicy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

CAND_FILENAMES = ["video.avi", "video.mp4", "video.mov", "video.mkv"]

def find_default_video():
    """カレント/ホームVideos以下を軽くスキャン（無ければNone）"""
    for name in CAND_FILENAMES:
        p = os.path.abspath(os.path.join(os.getcwd(), name))
        if os.path.isfile(p):
            return p
    home = os.path.expanduser("~")
    for name in CAND_FILENAMES:
        p = os.path.join(home, "Videos", name)
        if os.path.isfile(p):
            return p
    return None


class VideoPublisher(Node):
    def __init__(self):
        super().__init__('video_publisher')

        # ── パラメータ宣言（launchに依存せずここで完結） ──
        self.declare_parameter('video_path', 'kousa1.avi')                 # 未指定なら既定の探索
        self.declare_parameter('topic', '/camera/color/image_raw')
        self.declare_parameter('loop', False)
        self.declare_parameter('fps', 10.0)                      # 0.0=ソースfps、推論負荷に応じて10〜15推奨
        self.declare_parameter('resize_width', 960)
        self.declare_parameter('resize_height', 540)

        # 画質補正（安定化のため既定OFF）
        self.declare_parameter('enhance', False)
        self.declare_parameter('sharp_amount', 0.12)             # 0.0〜0.3目安
        self.declare_parameter('gauss_sigma', 1.0)
        self.declare_parameter('clahe_clip', 1.5)
        self.declare_parameter('clahe_grid', 8)

        # 実時間優先（遅延が膨らむのを防ぐ）
        self.declare_parameter('realtime_drop', True)

        # ── 取得 ──
        gp = self.get_parameter
        p = (gp('video_path').value or '').strip()
        self.topic = str(gp('topic').value)
        self.loop = bool(gp('loop').value)
        self.req_fps = float(gp('fps').value)
        self.rw = int(gp('resize_width').value)
        self.rh = int(gp('resize_height').value)

        self.enhance = bool(gp('enhance').value)
        self.sharp_amount = float(gp('sharp_amount').value)
        self.gauss_sigma = float(gp('gauss_sigma').value)
        self.clahe_clip = float(gp('clahe_clip').value)
        self.clahe_grid = int(gp('clahe_grid').value)
        self.realtime_drop = bool(gp('realtime_drop').value)

        # ── 動画パス解決 ──
        if p == '':
            p = find_default_video()
            if not p:
                raise FileNotFoundError(
                    "video_path が未指定で既定の場所にも見つかりません。"
                    f"候補: {', '.join(CAND_FILENAMES)} または --ros-args --param video_path:=<絶対パス> を指定"
                )
        self.video_path = os.path.abspath(os.path.expanduser(p))
        if not os.path.isfile(self.video_path):
            raise FileNotFoundError(self.video_path)

        # ── OpenCV 読み込み ──
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            raise RuntimeError(f'cannot open: {self.video_path}')

        src_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.fps = float(src_fps) if self.req_fps <= 0.0 else float(self.req_fps)
        self.period = 1.0 / max(1e-3, self.fps)

        # ── Publisher / QoS ──
        qos = QoSProfile(
            depth=1,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        self.pub = self.create_publisher(Image, self.topic, qos)
        self.bridge = CvBridge()

        # ── デッドライン駆動スレッド ──
        self._stop = False
        self._th = threading.Thread(target=self._deadline_loop, daemon=True)
        self._th.start()

        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.get_logger().info(
            f'[VideoPublisher] "{self.video_path}" {w}x{h}@{src_fps:.2f} -> {self.topic} '
            f'(send @ {self.fps:.2f} fps, resize={self.rw}x{self.rh}, enhance={self.enhance})'
        )

    # ── 内部：軽量補正 ──
    def _enhance_frame(self, frame):
        if not self.enhance:
            return frame
        out = frame
        # 軽いアンシャープ
        if self.sharp_amount > 1e-6:
            blurred = cv2.GaussianBlur(out, (0, 0), max(self.gauss_sigma, 0.1))
            out = cv2.addWeighted(out, 1.0 + self.sharp_amount, blurred, -self.sharp_amount, 0)
        # 明部の暴れ対策にCLAHEは控えめ
        if self.clahe_clip > 0.0:
            ycrcb = cv2.cvtColor(out, cv2.COLOR_BGR2YCrCb)
            y, cr, cb = cv2.split(ycrcb)
            grid = max(2, int(self.clahe_grid))
            clahe = cv2.createCLAHE(clipLimit=float(self.clahe_clip), tileGridSize=(grid, grid))
            y = clahe.apply(y)
            out = cv2.cvtColor(cv2.merge([y, cr, cb]), cv2.COLOR_YCrCb2BGR)
        return out

    # ── 送出ループ（等間隔） ──
    def _deadline_loop(self):
        next_deadline = time.monotonic()
        while not self._stop and rclpy.ok():
            now = time.monotonic()
            if now < next_deadline:
                time.sleep(min(0.002, next_deadline - now))
                continue

            ok, frame = self.cap.read()
            if not ok:
                if self.loop:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = self.cap.read()
                    if not ok:
                        self.get_logger().warn('[VideoPublisher] EOF(loop failed)')
                        break
                else:
                    self.get_logger().info('[VideoPublisher] EOF — stop publishing.')
                    break

            # リサイズ（拡大はLANCZOS4、縮小はAREA）
            if self.rw > 0 or self.rh > 0:
                src_h, src_w = frame.shape[:2]
                dst_w = self.rw if self.rw > 0 else int(src_w * (self.rh / src_h))
                dst_h = self.rh if self.rh > 0 else int(src_h * (self.rw / src_w))
                if dst_w > 0 and dst_h > 0 and (dst_w != src_w or dst_h != src_h):
                    interp = cv2.INTER_LANCZOS4 if (dst_w > src_w or dst_h > src_h) else cv2.INTER_AREA
                    frame = cv2.resize(frame, (dst_w, dst_h), interpolation=interp)

            frame = self._enhance_frame(frame)

            # Publish（bgr8）
            try:
                msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
                msg.header.stamp = self.get_clock().now().to_msg()
                msg.header.frame_id = 'video'
                self.pub.publish(msg)
            except Exception as e:
                self.get_logger().error(f'[VideoPublisher] publish error: {e}')

            # 次デッドライン
            next_deadline += self.period
            if self.realtime_drop:
                now2 = time.monotonic()
                # 1.5フレ以上遅れていたら実時間に再同期（遅延の雪だるま防止）
                if now2 - next_deadline > self.period * 1.5:
                    next_deadline = now2

        self._stop = True

    # ── 終了処理 ──
    def destroy_node(self):
        self._stop = True
        try:
            if hasattr(self, '_th') and self._th.is_alive():
                self._th.join(timeout=1.5)
        except Exception:
            pass
        try:
            if hasattr(self, 'cap') and self.cap is not None:
                self.cap.release()
        except Exception:
            pass
        super().destroy_node()


def main():
    rclpy.init()
    node = VideoPublisher()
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

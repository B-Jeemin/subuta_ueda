#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PacedRecorderAVI — 等速CFRレコーダ（AVI/OpenCV）
- 最新フレーム保持 + ライタースレッドのデッドライン駆動でCFR保証
- 高精度タイマ（monotonic_ns）＋2フレ遅延で再同期（ドリフト抑制）
- 出力は一時ファイル(.tmp)→原子リネーム（未完ファイル防止）
- フレーム未到着ウォッチドッグ＆ディスク空き容量チェック
- すべての設定は Node パラメータで変更可能（launch不要）
"""

import os
import time
import threading
import signal
import datetime as dt
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy, QoSDurabilityPolicy
)
from sensor_msgs.msg import Image
from cv_bridge import CvBridge


def _now_str():
    return dt.datetime.now().strftime("%Y%m%d-%H%M%S")


class PacedRecorderAVI(Node):
    def __init__(self):
        super().__init__('paced_recorder_avi')

        # ── パラメータ宣言 ──
        self.declare_parameter('topic', '/skeleton/annotated_image')  # 監視トピック
        self.declare_parameter('outfile', 'detect_off1.avi')          # 出力ファイル（.avi）
        self.declare_parameter('out_fps', 10.0)                       # CFRの出力fps
        self.declare_parameter('fourcc', 'XVID')                      # 'XVID' or 'MJPG' 等
        self.declare_parameter('resize_w', 0)                         # 0=無効
        self.declare_parameter('resize_h', 0)
        self.declare_parameter('reliable_qos', True)                  # ★ 既定でRELIABLEに変更
        self.declare_parameter('stamp_overlay', False)                # 左上に時刻描画
        self.declare_parameter('warmup_timeout', 15.0)                # ★ 初期フレーム待ちを15秒に延長
        self.declare_parameter('max_repeat_no_frame_sec', 0.0)        # ★ 0=無制限（断続でも停止しない）
        self.declare_parameter('log_no_frame_every', 1.0)             # 未到着警告周期
        self.declare_parameter('segment_seconds', 0)                  # >0で時間分割
        self.declare_parameter('min_free_mb', 0)                      # >0で空き容量監視
        self.declare_parameter('bgr_contiguous', True)                # BGR連続化

        # ── 取得 ──
        gp = self.get_parameter
        self.topic          = str(gp('topic').value)
        self.outfile        = str(gp('outfile').value)
        self.out_fps        = float(gp('out_fps').value)
        self.fourcc_str     = str(gp('fourcc').value)
        self.resize_w       = int(gp('resize_w').value)
        self.resize_h       = int(gp('resize_h').value)
        self.reliable_qos   = bool(gp('reliable_qos').value)
        self.stamp_overlay  = bool(gp('stamp_overlay').value)
        self.warmup_to      = float(gp('warmup_timeout').value)
        self.max_repeat     = float(gp('max_repeat_no_frame_sec').value)
        self.log_gap        = float(gp('log_no_frame_every').value)
        self.segment_sec    = int(gp('segment_seconds').value)
        self.min_free_mb    = int(gp('min_free_mb').value)
        self.bgr_contiguous = bool(gp('bgr_contiguous').value)

        # 出力ディレクトリ確保
        self._ensure_outdir(self.outfile)

        # ── QoS ──
        qos = QoSProfile(
            depth=(10 if self.reliable_qos else 1),
            reliability=(QoSReliabilityPolicy.RELIABLE if self.reliable_qos
                         else QoSReliabilityPolicy.BEST_EFFORT),
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
        )

        # ── 受信 ──
        self.bridge = CvBridge()
        self.sub = self.create_subscription(Image, self.topic, self._on_image, qos)

        # 共有資源
        self._lock = threading.Lock()
        self._latest = None               # 最新フレーム（BGR）
        self._shape  = None               # (h, w)
        self._got_first = threading.Event()
        self._last_arrival_ns = 0

        # 書き込み系
        self._writer_thread = None
        self._stop_flag = threading.Event()
        self._period_ns = int(1e9 / max(1e-6, self.out_fps))
        self._segment_start_ns = 0

        # OpenCV writer
        self._cv_writer = None
        self._current_tmp = None
        self._current_final = None

        # 統計
        self._wrote_frames = 0

        # シグナル安全停止
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        self.get_logger().info(
            f"[PacedRecorderAVI] topic={self.topic} -> {self.outfile} "
            f"AVI(fourcc={self.fourcc_str}) {self.out_fps:.3f}fps "
            f"resize=({self.resize_w}x{self.resize_h if self.resize_h else ''}) "
            f"segment={self.segment_sec}s reliable={self.reliable_qos}"
        )

        # ライタースレッド開始
        self._writer_thread = threading.Thread(target=self._writer_loop, daemon=True)
        self._writer_thread.start()

    # ───────────────── 基本ユーティリティ ─────────────────
    def _signal_handler(self, signum, frame):
        self.get_logger().info(f"[PacedRecorderAVI] signal {signum} received -> stopping")
        self._stop_flag.set()

    def _ensure_outdir(self, path: str):
        d = os.path.dirname(os.path.abspath(path))
        if d and not os.path.exists(d):
            os.makedirs(d, exist_ok=True)

    def _temp_path(self, base_path: str) -> str:
        root, ext = os.path.splitext(base_path)
        return f"{root}.tmp{ext}"

    def _rotate_name(self, base_path: str, idx: int) -> str:
        root, ext = os.path.splitext(base_path)
        return f"{root}_{_now_str()}-{idx:03d}{ext}"

    def _enough_disk(self, path: str) -> bool:
        if self.min_free_mb <= 0:
            return True
        try:
            st = os.statvfs(os.path.dirname(os.path.abspath(path)) or '.')
            free_mb = st.f_bavail * st.f_frsize / (1024*1024)
            if free_mb < self.min_free_mb:
                self.get_logger().error(
                    f"[PacedRecorderAVI] low disk: {free_mb:.1f}MB < {self.min_free_mb}MB"
                )
                return False
        except Exception as e:
            self.get_logger().warn(f"[PacedRecorderAVI] disk check failed: {e}")
        return True

    # ───────────────── サブスク（最新だけ保持） ─────────────────
    def _on_image(self, msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().warn(f"[PacedRecorderAVI] cv_bridge error: {e}")
            return

        if self.resize_w > 0 and self.resize_h > 0:
            frame = cv2.resize(frame, (self.resize_w, self.resize_h), interpolation=cv2.INTER_AREA)

        if self.bgr_contiguous and not frame.flags['C_CONTIGUOUS']:
            frame = np.ascontiguousarray(frame)

        with self._lock:
            self._latest = frame
            self._shape  = frame.shape[:2]  # (h, w)
            self._last_arrival_ns = time.monotonic_ns()
        self._got_first.set()

    # ───────────────── 出力シンク（OpenCV/AVI） ─────────────────
    def _open_opencv(self, wh, fps, path):
        w, h = wh
        fourcc = cv2.VideoWriter_fourcc(*self.fourcc_str)
        self._cv_writer = cv2.VideoWriter(path, fourcc, float(fps), (w, h))
        ok = self._cv_writer.isOpened()
        if ok:
            self.get_logger().info(f"[PacedRecorderAVI] OpenCV -> {path} {w}x{h}@{fps:.2f} fourcc={self.fourcc_str}")
        else:
            self.get_logger().error(f"[PacedRecorderAVI] OpenCV open failed: {path}")
        return ok

    def _close_sink(self):
        if self._cv_writer is not None:
            try:
                self._cv_writer.release()
            except Exception:
                pass
            self._cv_writer = None

        # 一時→本名（原子リネーム）
        try:
            if self._current_tmp and os.path.exists(self._current_tmp):
                os.replace(self._current_tmp, self._current_final)
        except Exception as e:
            self.get_logger().error(f"[PacedRecorderAVI] rename failed: {e}")
        finally:
            self._current_tmp = None
            self._current_final = None

    def _open_sink(self, wh, fps, path_for_segment: str) -> bool:
        self._current_final = path_for_segment
        self._current_tmp   = self._temp_path(path_for_segment)

        if not self._enough_disk(self._current_tmp):
            return False
        return self._open_opencv(wh, fps, self._current_tmp)

    def _maybe_overlay_stamp(self, frame):
        if not self.stamp_overlay:
            return frame
        txt = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        img = frame.copy()
        cv2.rectangle(img, (4, 4), (320, 36), (0, 0, 0), -1)
        cv2.putText(img, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)
        return img

    # ───────────────── ライタースレッド（CFR） ─────────────────
    def _writer_loop(self):
        # 初期フレーム待ち
        if not self._got_first.wait(timeout=self.warmup_to):
            self.get_logger().error("[PacedRecorderAVI] no frames arrived; stop.")
            return

        with self._lock:
            h, w = self._shape if self._shape else (None, None)
            last = self._latest.copy() if self._latest is not None else None
            self._last_arrival_ns = time.monotonic_ns()

        if h is None or last is None:
            self.get_logger().error("[PacedRecorderAVI] failed to get first frame")
            return

        # セグメント名初期化
        seg_idx = 0
        now_ns = time.monotonic_ns()
        self._segment_start_ns = now_ns
        path_for_segment = self._rotate_name(self.outfile, seg_idx) if self.segment_sec > 0 else self.outfile
        if not self._open_sink((w, h), self.out_fps, path_for_segment):
            return

        next_deadline = time.monotonic_ns()
        wrote = 0
        last_no_frame_log_ns = 0

        while not self._stop_flag.is_set():
            now_ns = time.monotonic_ns()
            if now_ns < next_deadline:
                time.sleep(min(0.002, (next_deadline - now_ns) / 1e9))
                continue

            # セグメント切替
            if self.segment_sec > 0 and (now_ns - self._segment_start_ns) >= self.segment_sec * 1e9:
                self._close_sink()
                seg_idx += 1
                self._segment_start_ns = now_ns
                path_for_segment = self._rotate_name(self.outfile, seg_idx)
                if not self._open_sink((w, h), self.out_fps, path_for_segment):
                    break

            # 最新フレーム取得（無ければ直前lastを繰返し）
            with self._lock:
                frame = self._latest.copy() if self._latest is not None else None
                last_arrival_ns = self._last_arrival_ns

            if frame is not None:
                last = frame
            else:
                # 未到着ウォッチドッグ
                elapsed_no_arrival = (now_ns - last_arrival_ns) / 1e9
                if self.max_repeat > 0 and elapsed_no_arrival > self.max_repeat:
                    self.get_logger().error(f"[PacedRecorderAVI] no frames for {elapsed_no_arrival:.2f}s (> {self.max_repeat}s). stopping.")
                    break
                if (now_ns - last_no_frame_log_ns) / 1e9 >= max(0.2, self.log_gap):
                    self.get_logger().warn(f"[PacedRecorderAVI] frame not arriving; repeating last ({elapsed_no_arrival:.2f}s)")
                    last_no_frame_log_ns = now_ns

            out = self._maybe_overlay_stamp(last)

            # 書き込み
            try:
                self._cv_writer.write(out)
            except Exception as e:
                self.get_logger().error(f"[PacedRecorderAVI] write error: {e}")
                break

            wrote += 1
            self._wrote_frames = wrote

            # 次デッドライン更新（2フレ以上遅延なら再同期）
            next_deadline += self._period_ns
            now2 = time.monotonic_ns()
            if now2 - next_deadline > 2 * self._period_ns:
                next_deadline = now2

        self._close_sink()
        self.get_logger().info(f"[PacedRecorderAVI] stop; wrote_frames={wrote}")

    # ───────────────── 終了処理 ─────────────────
    def destroy_node(self):
        try:
            self._stop_flag.set()
            if self._writer_thread is not None and self._writer_thread.is_alive():
                self._writer_thread.join(timeout=3.0)
            self._close_sink()
        finally:
            super().destroy_node()


def main():
    rclpy.init()
    node = PacedRecorderAVI()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

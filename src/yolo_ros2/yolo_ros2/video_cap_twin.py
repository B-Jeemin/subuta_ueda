#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PacedRecorderAVI — 等速CFRレコーダ（AVI/OpenCV）
- fourcc: 失敗時 MJPG フォールバック
- .tmp で書いてから replace（原子リネーム）
- フレームが来なくても一定時間は直近フレームを繰返し、越えたら停止
"""

import os
import time
import threading
import signal
import datetime as dt
from typing import List, Tuple, Optional, Any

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


def _as_list(v: Any, n: int, cast=None) -> List[Any]:
    if isinstance(v, (list, tuple)):
        arr = list(v)
        if cast:
            arr = [cast(x) for x in arr]
        if len(arr) >= n:
            return arr[:n]
        pad = arr[-1] if arr else (cast(0) if cast else 0)
        return arr + [pad] * (n - len(arr))
    return [cast(v) if cast else v] * n


class _Stream:
    def __init__(self, idx: int):
        self.idx = idx
        self.lock = threading.Lock()
        self.latest = None
        self.shape: Optional[Tuple[int, int]] = None
        self.got_first = threading.Event()
        self.last_arrival_ns = 0

        self.cv_writer = None
        self.current_tmp = None
        self.current_final = None
        self.segment_start_ns = 0
        self.wrote_frames = 0

        self.stop_flag = threading.Event()
        self.thread: Optional[threading.Thread] = None


class PacedRecorderAVI(Node):
    def __init__(self):
        super().__init__('video_file_rec')

        # ── 単一値（後方互換）──
        self.declare_parameter('topic', '/skeleton/annotated_image')
        self.declare_parameter('outfile', 'strong_rt3.avi')
        self.declare_parameter('out_fps', 10.0)
        self.declare_parameter('fourcc', 'MJPG')
        self.declare_parameter('resize_w', 0)
        self.declare_parameter('resize_h', 0)
        self.declare_parameter('reliable_qos', False)
        self.declare_parameter('stamp_overlay', False)
        self.declare_parameter('warmup_timeout', 5.0)
        self.declare_parameter('max_repeat_no_frame_sec', 5.0)
        self.declare_parameter('log_no_frame_every', 1.0)
        self.declare_parameter('segment_seconds', 0)
        self.declare_parameter('min_free_mb', 0)
        self.declare_parameter('bgr_contiguous', True)

        # ── 配列版 ──
        self.declare_parameter('topics', None)
        self.declare_parameter('outfiles', None)

        gp = self.get_parameter
        topics_param = gp('topics').value
        outfiles_param = gp('outfiles').value

        if topics_param is None or outfiles_param is None:
            self.topics = [str(gp('topic').value)]
            self.outfiles = [str(gp('outfile').value)]
        else:
            self.topics = list(topics_param)
            self.outfiles = list(outfiles_param)

        if len(self.topics) != len(self.outfiles):
            raise ValueError("topics と outfiles の要素数は一致させてください")

        n = len(self.topics)

        self.out_fps        = _as_list(gp('out_fps').value, n, float)
        self.fourcc_str     = _as_list(gp('fourcc').value, n, str)
        self.resize_w       = _as_list(gp('resize_w').value, n, int)
        self.resize_h       = _as_list(gp('resize_h').value, n, int)
        self.reliable_qos   = _as_list(gp('reliable_qos').value, n, bool)
        self.stamp_overlay  = _as_list(gp('stamp_overlay').value, n, bool)
        self.warmup_to      = _as_list(gp('warmup_timeout').value, n, float)
        self.max_repeat     = _as_list(gp('max_repeat_no_frame_sec').value, n, float)
        self.log_gap        = _as_list(gp('log_no_frame_every').value, n, float)
        self.segment_sec    = _as_list(gp('segment_seconds').value, n, int)
        self.min_free_mb    = _as_list(gp('min_free_mb').value, n, int)
        self.bgr_contiguous = _as_list(gp('bgr_contiguous').value, n, bool)

        for p in self.outfiles:
            self._ensure_outdir(p)

        self.bridge = CvBridge()
        self.streams: List[_Stream] = []
        for i in range(n):
            self.streams.append(self._setup_stream(i))

        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        for i in range(n):
            self.get_logger().info(
                f"[PacedRecorderAVI] [{i}] topic={self.topics[i]} -> {self.outfiles[i]} "
                f"AVI(fourcc={self.fourcc_str[i]}) {self.out_fps[i]:.3f}fps "
                f"resize=({self.resize_w[i]}x{self.resize_h[i]}) "
                f"segment={self.segment_sec[i]}s reliable={self.reliable_qos[i]}"
            )

        for i, st in enumerate(self.streams):
            th = threading.Thread(target=self._writer_loop, args=(i,), daemon=True)
            st.thread = th
            th.start()

    def _signal_handler(self, signum, frame):
        self.get_logger().info(f"[PacedRecorderAVI] signal {signum} received -> stopping")
        for st in self.streams:
            st.stop_flag.set()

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

    def _enough_disk(self, path: str, min_free_mb: int) -> bool:
        if min_free_mb <= 0:
            return True
        try:
            st = os.statvfs(os.path.dirname(os.path.abspath(path)) or '.')
            free_mb = st.f_bavail * st.f_frsize / (1024*1024)  # ← 正しいフィールド名
            if free_mb < min_free_mb:
                self.get_logger().error(
                    f"[PacedRecorderAVI] low disk: {free_mb:.1f}MB < {min_free_mb}MB"
                )
                return False
        except Exception as e:
            self.get_logger().warning(f"[PacedRecorderAVI] disk check failed: {e}")
        return True

    def _setup_stream(self, i: int) -> _Stream:
        st = _Stream(i)
        qos = QoSProfile(
            depth=(10 if self.reliable_qos[i] else 1),
            reliability=(QoSReliabilityPolicy.RELIABLE if self.reliable_qos[i]
                         else QoSReliabilityPolicy.BEST_EFFORT),
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
        )

        def _cb(msg: Image, idx=i):
            self._on_image(idx, msg)

        self.create_subscription(Image, self.topics[i], _cb, qos)
        return st

    def _on_image(self, idx: int, msg: Image):
        st = self.streams[idx]
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().warning(f"[PacedRecorderAVI][{idx}] cv_bridge error: {e}")
            return

        if self.resize_w[idx] > 0 and self.resize_h[idx] > 0:
            frame = cv2.resize(frame, (self.resize_w[idx], self.resize_h[idx]), interpolation=cv2.INTER_AREA)

        if self.bgr_contiguous[idx] and not frame.flags['C_CONTIGUOUS']:
            frame = np.ascontiguousarray(frame)

        with st.lock:
            st.latest = frame
            st.shape = frame.shape[:2]
            st.last_arrival_ns = time.monotonic_ns()
        st.got_first.set()

    def _open_opencv(self, wh, fps, path, fourcc, idx, st: _Stream):
        w, h = wh
        code = cv2.VideoWriter_fourcc(*fourcc)
        st.cv_writer = cv2.VideoWriter(path, code, float(fps), (w, h))
        ok = st.cv_writer.isOpened()
        if not ok and fourcc != 'MJPG':
            self.get_logger().warning(f"[PacedRecorderAVI][{idx}] fourcc={fourcc} failed; fallback to MJPG")
            code = cv2.VideoWriter_fourcc(*'MJPG')
            st.cv_writer = cv2.VideoWriter(path, code, float(fps), (w, h))
            ok = st.cv_writer.isOpened()
        if ok:
            self.get_logger().info(f"[PacedRecorderAVI][{idx}] OpenCV -> {path} {w}x{h}@{fps:.2f} fourcc={'MJPG' if fourcc!='MJPG' else 'MJPG'}")
        else:
            self.get_logger().error(f"[PacedRecorderAVI][{idx}] OpenCV open failed: {path}")
        return ok

    def _close_sink(self, idx: int, st: _Stream):
        if st.cv_writer is not None:
            try:
                st.cv_writer.release()
            except Exception:
                pass
            st.cv_writer = None
        try:
            if st.current_tmp and os.path.exists(st.current_tmp):
                os.replace(st.current_tmp, st.current_final)
        except Exception as e:
            self.get_logger().error(f"[PacedRecorderAVI][{idx}] rename failed: {e}")
        finally:
            st.current_tmp = None
            st.current_final = None

    def _open_sink(self, idx: int, st: _Stream, wh: Tuple[int, int], fps: float, path_for_segment: str) -> bool:
        st.current_final = path_for_segment
        st.current_tmp = self._temp_path(path_for_segment)
        if not self._enough_disk(st.current_tmp, self.min_free_mb[idx]):
            return False
        return self._open_opencv(wh, fps, st.current_tmp, self.fourcc_str[idx], idx, st)

    def _maybe_overlay_stamp(self, idx: int, frame):
        if not self.stamp_overlay[idx]:
            return frame
        txt = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        img = frame.copy()
        cv2.rectangle(img, (4, 4), (320, 36), (0, 0, 0), -1)
        cv2.putText(img, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        return img

    def _writer_loop(self, idx: int):
        st = self.streams[idx]
        fps = max(1e-6, float(self.out_fps[idx]))
        period_ns = int(1e9 / fps)

        if not st.got_first.wait(timeout=float(self.warmup_to[idx])):
            self.get_logger().error(f"[PacedRecorderAVI][{idx}] no frames arrived; stop this stream.")
            return

        with st.lock:
            h, w = st.shape if st.shape else (None, None)
            last = st.latest.copy() if st.latest is not None else None
            st.last_arrival_ns = time.monotonic_ns()

        if h is None or last is None:
            self.get_logger().error(f"[PacedRecorderAVI][{idx}] failed to get first frame")
            return

        seg_idx = 0
        now_ns = time.monotonic_ns()
        st.segment_start_ns = now_ns
        base_out = self.outfiles[idx]
        # 要望: 形式は AVI 固定
        if not base_out.lower().endswith('.avi'):
            base_out = base_out + '.avi'
        path_for_segment = self._rotate_name(base_out, seg_idx) if self.segment_sec[idx] > 0 else base_out
        if not self._open_sink(idx, st, (w, h), fps, path_for_segment):
            return

        next_deadline = time.monotonic_ns()
        wrote = 0
        last_no_frame_log_ns = 0

        while not st.stop_flag.is_set():
            now_ns = time.monotonic_ns()
            if now_ns < next_deadline:
                time.sleep(min(0.002, (next_deadline - now_ns) / 1e9))
                continue

            if self.segment_sec[idx] > 0 and (now_ns - st.segment_start_ns) >= self.segment_sec[idx] * 1e9:
                self._close_sink(idx, st)
                seg_idx += 1
                st.segment_start_ns = now_ns
                path_for_segment = self._rotate_name(base_out, seg_idx)
                if not self._open_sink(idx, st, (w, h), fps, path_for_segment):
                    break

            with st.lock:
                frame = st.latest.copy() if st.latest is not None else None
                last_arrival_ns = st.last_arrival_ns

            if frame is not None:
                last = frame
            else:
                elapsed = (now_ns - last_arrival_ns) / 1e9
                if self.max_repeat[idx] > 0 and elapsed > self.max_repeat[idx]:
                    self.get_logger().error(
                        f"[PacedRecorderAVI][{idx}] no frames for {elapsed:.2f}s (> {self.max_repeat[idx]}s). stopping this stream."
                    )
                    break
                if (now_ns - last_no_frame_log_ns) / 1e9 >= max(0.2, self.log_gap[idx]):
                    self.get_logger().warning(
                        f"[PacedRecorderAVI][{idx}] frame not arriving; repeating last ({elapsed:.2f}s)"
                    )
                    last_no_frame_log_ns = now_ns

            out = self._maybe_overlay_stamp(idx, last)

            try:
                st.cv_writer.write(out)
            except Exception as e:
                self.get_logger().error(f"[PacedRecorderAVI][{idx}] write error: {e}")
                break

            wrote += 1
            st.wrote_frames = wrote

            next_deadline += period_ns
            now2 = time.monotonic_ns()
            if now2 - next_deadline > 2 * period_ns:
                next_deadline = now2

        self._close_sink(idx, st)
        self.get_logger().info(f"[PacedRecorderAVI][{idx}] stop; wrote_frames={wrote}")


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

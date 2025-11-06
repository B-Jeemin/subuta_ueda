#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OC-SORT + YOLOv8-Pose（外観ReIDで単一ID表示）
- 入力: /camera/color/image_raw（color-only）
- 出力: /skeleton/annotated_image（bgr8）
"""

import numpy as np
import cv2
import torch
import rclpy
from rclpy.node import Node
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy, QoSDurabilityPolicy
from ultralytics import YOLO
from ocsort.ocsort import OCSort
from deep_sort_realtime.deepsort_tracker import DeepSort

SKELETON_EDGES = [
    (0,1),(0,2),(1,3),(2,4),
    (5,7),(7,9),(6,8),(8,10),
    (11,13),(13,15),(12,14),(14,16),
    (5,6),(11,12),(5,11),(6,12)
]
KP_CONF_THR = 0.2
MIN_IOU_FOR_KP_ATTACH = 0.1

def iou_xyxy(a, b):
    xA, yA = max(a[0], b[0]), max(a[1], b[1])
    xB, yB = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = max(1, (a[2]-a[0])*(a[3]-a[1]))
    areaB = max(1, (b[2]-b[0])*(b[3]-b[1]))
    return inter / float(areaA + areaB - inter + 1e-6)

def id_color_from_gid(gid: int):
    rng = np.random.default_rng(int(gid) + 777)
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
    if rect_y1 < 0: rect_y1 = y1 + pad
    rect_x2 = rect_x1 + tw + 2*pad
    rect_y2 = rect_y1 + th + bl + 2*pad
    H, W = img.shape[:2]
    rect_x1 = max(0, min(rect_x1, W - (tw + 2*pad)))
    rect_x2 = min(W - 1, rect_x1 + tw + 2*pad)
    rect_y1 = max(0, rect_y1); rect_y2 = min(H - 1, rect_y2)
    roi = img[rect_y1:rect_y2, rect_x1:rect_x2]
    if roi.size > 0:
        overlay = roi.copy()
        cv2.rectangle(overlay, (0,0), (overlay.shape[1]-1, overlay.shape[0]-1), box_color, -1)
        cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)
    lum = 0.299*box_color[2] + 0.587*box_color[1] + 0.114*box_color[0]
    text_color = (0,0,0) if lum > 160 else (255,255,255)
    cv2.putText(img, text, (rect_x1 + pad, rect_y2 - bl - pad), font, font_scale, text_color, thickness, cv2.LINE_AA)

def _extract_keypoints(res):
    if (res.keypoints is None) or (len(res.keypoints) == 0):
        return (np.zeros((0,17,2), dtype=float), np.zeros((0,17), dtype=float))
    if hasattr(res.keypoints, 'data') and res.keypoints.data is not None:
        kpd = res.keypoints.data.detach().cpu().numpy()
        return (kpd[..., :2], kpd[..., 2] if kpd.shape[2] >= 3 else np.ones((kpd.shape[0], kpd.shape[1]), dtype=float))
    xy = res.keypoints.xy.detach().cpu().numpy()
    cf = res.keypoints.conf.detach().cpu().numpy() if hasattr(res.keypoints, 'conf') and res.keypoints.conf is not None else np.ones((xy.shape[0], xy.shape[1]), dtype=float)
    return (xy, cf)

def _guess_tid_from_row(row: np.ndarray) -> int:
    m = row.shape[0]
    if m < 5: return 0
    candidates = []
    for c in range(4, m):
        v = float(row[c])
        if np.isfinite(v) and abs(v - round(v)) < 1e-6 and v >= 0:
            candidates.append((c, v))
    if not candidates: return int(round(float(row[-1])))
    big = [c for c in candidates if c[1] > 1.0]
    return int(round((big[0][1] if big else candidates[-1][1])))

class OCSortAdapter:
    def __init__(self, **kwargs):
        self.trk = OCSort(**kwargs)
    def update(self, dets: np.ndarray, frame_bgr: np.ndarray):
        dets = np.asarray(dets)
        if dets.size == 0:
            dets6_np = dets.reshape(0, 6).astype(np.float32)
        else:
            if dets.shape[1] == 5:
                dets6_np = np.concatenate([dets, np.zeros((dets.shape[0],1), dtype=dets.dtype)], axis=1)
            elif dets.shape[1] >= 6:
                dets6_np = dets[:, :6]
            else:
                dets6_np = np.zeros((0,6), dtype=np.float32)
        dets6_t = torch.from_numpy(dets6_np.astype(np.float32))
        trials = (
            (self.trk.update, (dets6_t, frame_bgr), {}),
            (self.trk.update, (dets6_t,), {}),
            (self.trk.update, (dets6_np, frame_bgr), {}),
            (self.trk.update, (dets6_np,), {}),
            (self.trk.update, (dets6_t[:, :5], frame_bgr), {}),
            (self.trk.update, (dets6_t[:, :5],), {}),
            (self.trk.update, (dets6_np[:, :5], frame_bgr), {}),
            (self.trk.update, (dets6_np[:, :5],), {}),
        )
        for fn, a, kw in trials:
            try: return fn(*a, **kw)
            except Exception: continue
        return []

class AppearanceEmbedder:
    def __init__(self, half=True, bgr=True):
        self.ds = DeepSort(embedder='mobilenet', half=half, bgr=bgr)
    def __call__(self, crop_bgr: np.ndarray):
        if crop_bgr is None or crop_bgr.size == 0: return None
        if crop_bgr.shape[0] < 16 or crop_bgr.shape[1] < 16: return None
        for path in ['extract_features', '_get_features']:
            fn = getattr(self.ds, path, None)
            if callable(fn):
                try:
                    feats = fn([crop_bgr])
                    if feats and feats[0] is not None:
                        f = np.asarray(feats[0], dtype=np.float32).reshape(-1)
                        if np.isfinite(f).all() and np.linalg.norm(f) > 0:
                            return f
                except Exception:
                    pass
        emb = getattr(self.ds, 'embedder', None)
        if emb is not None:
            for m in ['predict', '__call__']:
                fn = getattr(emb, m, None)
                if callable(fn):
                    try:
                        f = fn(crop_bgr); f = np.asarray(f, dtype=np.float32).reshape(-1)
                        if np.isfinite(f).all() and np.linalg.norm(f) > 0:
                            return f
                    except Exception:
                        pass
        return None

APP_ALPHA = 0.3
APP_NORM  = 0.5
REID_THR  = 0.9

class SkeletonPoseOCSortUnified(Node):
    def __init__(self):
        super().__init__('skeleton_pose_unified_id')

        # パラメータ（色のみ運用）
        self.declare_parameter('detection_interval', 1)
        self.declare_parameter('imgsz', 480)
        self.declare_parameter('conf_thr', 0.35)
        self.declare_parameter('iou_thr', 0.5)
        self.declare_parameter('reid_thr', REID_THR)
        self.declare_parameter('app_alpha', APP_ALPHA)

        self.detection_interval = int(self.get_parameter('detection_interval').value)
        self.imgsz = int(self.get_parameter('imgsz').value)
        self.conf_thr = float(self.get_parameter('conf_thr').value)
        self.iou_thr = float(self.get_parameter('iou_thr').value)
        self.reid_thr = float(self.get_parameter('reid_thr').value)
        self.app_alpha = float(self.get_parameter('app_alpha').value)

        # QoS（低遅延）
        sensor_qos = QoSProfile(
            depth=1, reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST, durability=QoSDurabilityPolicy.VOLATILE,
        )
        self.bridge = CvBridge()
        self.create_subscription(Image, '/camera/color/image_raw', self.color_only_cb, sensor_qos)
        self.image_pub = self.create_publisher(Image, '/skeleton/annotated_image', sensor_qos)

        # YOLO Pose
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.pose_model = YOLO('yolov8n-pose.pt').to(self.device)
        self.use_half = (self.device.type == 'cuda')

        # トラッカ & 埋め込み
        self.ocsort = OCSortAdapter()
        try:
            self.embedder = AppearanceEmbedder(half=self.use_half, bgr=True)
            self.get_logger().info('[UnifiedID] embedder ready (mobilenet)')
        except Exception as e:
            self.embedder = None
            self.get_logger().warn(f'[UnifiedID] embedder init failed: {e}')

        # ReID メモリ
        self.gid_counter = 1
        self.gid_app_ema = {}     # gid -> appearance vec
        self.tid_prev_gid = {}    # tid -> last gid
        self.frame_index = 0
        self.last_conf_by_tid = {}

        self.get_logger().info(f'[UnifiedID] OC-SORT ready, imgsz={self.imgsz}, conf={self.conf_thr}, iou={self.iou_thr}, half={self.use_half}')

    # ---- ROS callbacks ----
    def color_only_cb(self, color_msg: Image):
        frame = self.bridge.imgmsg_to_cv2(color_msg, 'bgr8')
        annotated = self._process_frame(frame)
        out = self.bridge.cv2_to_imgmsg(annotated, 'bgr8')
        out.header = color_msg.header
        self.image_pub.publish(out)

    # ---- per-frame ----
    def _process_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        annotated = frame_bgr.copy()
        self.frame_index += 1
        do_detect = (self.frame_index % self.detection_interval == 0)

        boxes_xyxy = np.zeros((0,4), dtype=int)
        confs = np.zeros((0,), dtype=float)
        kps_xy = np.zeros((0,17,2), dtype=float)
        kps_cf = np.zeros((0,17), dtype=float)

        if do_detect:
            pred_kwargs = dict(imgsz=self.imgsz, conf=self.conf_thr, iou=self.iou_thr, verbose=False)
            if self.use_half:
                pred_kwargs['half'] = True
            try:
                res = self.pose_model(frame_bgr, **pred_kwargs)[0]
            except TypeError:
                pred_kwargs.pop('half', None)
                res = self.pose_model(frame_bgr, **pred_kwargs)[0]

            if res.boxes is not None and len(res.boxes) > 0:
                boxes_xyxy = res.boxes.xyxy.detach().cpu().numpy().astype(int)
                confs = res.boxes.conf.detach().cpu().numpy().astype(float)
            kps_xy, kps_cf = _extract_keypoints(res)

        if boxes_xyxy.shape[0] > 0:
            dets5 = np.concatenate([boxes_xyxy.astype(float), confs.reshape(-1,1)], axis=1)
            dets6 = np.concatenate([dets5, np.zeros((dets5.shape[0],1), dtype=float)], axis=1)
        else:
            dets6 = np.zeros((0,6), dtype=float)

        raw_tracks = self.ocsort.update(dets6, frame_bgr)

        # 出力正規化
        track_objs = []
        arr = np.asarray(raw_tracks)
        if arr.size > 0:
            if arr.ndim == 1: arr = arr.reshape(1, -1)
            for row in arr:
                row = np.asarray(row).astype(float)
                if row.shape[0] < 5: continue
                x1,y1,x2,y2 = map(int, row[:4])
                tid = _guess_tid_from_row(row)
                track_objs.append({'tid': tid, 'box': [x1,y1,x2,y2]})

        cv2.putText(annotated, f"OCSORT ON | det:{boxes_xyxy.shape[0]} trk:{len(track_objs)}",
                    (8,18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30,220,30), 1, cv2.LINE_AA)

        H, W = frame_bgr.shape[:2]
        for tr in track_objs:
            tid = tr['tid']
            x1,y1,x2,y2 = tr['box']

            # IoU対応でKP/信頼度付与
            best_idx, best_iou_val = -1, 0.0
            for i, box in enumerate(boxes_xyxy):
                v = iou_xyxy([x1,y1,x2,y2], box)
                if v > best_iou_val:
                    best_iou_val, best_idx = v, i
            if best_idx >= 0 and best_idx < kps_xy.shape[0] and best_iou_val >= MIN_IOU_FOR_KP_ATTACH:
                tr['kps_xy'] = kps_xy[best_idx]
                tr['kps_cf'] = kps_cf[best_idx]
                tr['conf'] = float(confs[best_idx])
                self.last_conf_by_tid[tid] = tr['conf']
            else:
                tr['kps_xy'] = None; tr['kps_cf'] = None
                tr['conf'] = float(self.last_conf_by_tid.get(tid, 0.0))

            # 外観 ReID
            x1c, y1c = max(0, x1), max(0, y1)
            x2c, y2c = min(W, x2), min(H, y2)
            crop = frame_bgr[y1c:y2c, x1c:x2c] if (x2c-x1c>=16 and y2c-y1c>=32) else None
            app = None
            if self.embedder is not None and crop is not None:
                try: app = self.embedder(crop)
                except Exception: app = None
            gid = self._assign_gid(app, tid)
            tr['gid'] = gid

            # 骨格
            if tr['kps_xy'] is not None and tr['kps_cf'] is not None:
                self._draw_skeleton(annotated, tr['kps_xy'], tr['kps_cf'])

            # ラベル
            col = id_color_from_gid(gid)
            cv2.rectangle(annotated, (x1,y1), (x2,y2), col, 2)
            draw_label_with_bg(annotated, f"ID:{gid} person {tr['conf']:.2f}", (x1,y1),
                               col, font_scale=0.5, thickness=1, pad=3, alpha=0.7)

        return annotated

    # ReID: 外観のみ（EMA + 閾値）
    def _assign_gid(self, app_vec, tid):
        # 観測が取れなかったら、既知tidのgidをそのまま
        if app_vec is None:
            gid = self.tid_prev_gid.get(tid)
            if gid is None:
                gid = self.gid_counter; self.gid_counter += 1
                self.gid_app_ema[gid] = None
            self.tid_prev_gid[tid] = gid
            return gid

        # まだ誰もいなければ gid=1
        if not self.gid_app_ema:
            gid = self.gid_counter; self.gid_counter += 1
            self.gid_app_ema[gid] = app_vec.astype(np.float32).copy()
            self.tid_prev_gid[tid] = gid
            return gid

        # 既存との距離（1-cos）で最良gidを探索
        best_gid, best_score = None, None
        for gid, ref in self.gid_app_ema.items():
            if ref is None: continue
            n1 = np.linalg.norm(app_vec)+1e-6
            n2 = np.linalg.norm(ref)+1e-6
            cos = float(np.dot(app_vec, ref)/(n1*n2))
            d = 1.0 - cos
            score = d/APP_NORM
            if (best_score is None) or (score < best_score):
                best_score, best_gid = score, gid

        if (best_score is not None) and (best_score < self.reid_thr):
            # 既存 gid にマージ（EMA更新）
            self.gid_app_ema[best_gid] = self.app_alpha*app_vec.astype(np.float32) + \
                                         (1.0-self.app_alpha)*self.gid_app_ema[best_gid]
            gid = best_gid
        else:
            gid = self.gid_counter; self.gid_counter += 1
            self.gid_app_ema[gid] = app_vec.astype(np.float32).copy()

        self.tid_prev_gid[tid] = gid
        return gid

    def _draw_skeleton(self, img, kps_xy, kps_cf):
        base_colors = [
            (50, 50, 220),(50, 140, 220),(50, 190, 220),(50, 190, 50),
            (220, 50, 50),(180, 50, 220),(140, 0, 140),(220, 220, 50),
            (50, 140, 180),(220, 180, 220),(130, 130, 130),(50, 100, 50),
            (90, 70, 20),(50, 140, 140),(80, 120, 180),(20, 20, 110),(40, 70, 70)
        ]
        pts = {}
        for idx, xy in enumerate(kps_xy):
            cf = float(kps_cf[idx]) if kps_cf is not None and len(kps_cf) > idx else 1.0
            if cf < KP_CONF_THR: continue
            x, y = int(xy[0]), int(xy[1])
            pts[idx] = (x, y)
            cv2.circle(img, (x, y), 2, base_colors[idx], -1)
        for i, j in SKELETON_EDGES:
            if i in pts and j in pts:
                c1, c2 = base_colors[i], base_colors[j]
                lc = ((c1[0]+c2[0])//2, (c1[1]+c2[1])//2, (c1[2]+c2[2])//2)
                cv2.line(img, pts[i], pts[j], lc, 2)

def main(args=None):
    rclpy.init(args=args)
    node = SkeletonPoseOCSortUnified()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try: node.destroy_node()
        except Exception: pass
        try: rclpy.shutdown()
        except Exception: pass

if __name__ == '__main__':
    main()

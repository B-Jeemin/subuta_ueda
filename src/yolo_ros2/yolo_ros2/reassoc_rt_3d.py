# -*- coding: utf-8 -*-
"""
reassoc_manager_3d — Lab + Depth + 空間/時間で tid→安定 gid の再同一化
- depth: bbox中央値・KP深度ベクトルの両方を参照（無効時は色と空間のみ）
- スコア: color_dist_norm * w_c + depth_diff_norm * w_d
- ゲート: IoU/中心距離 + 深度ゲート（|Δz| < gate, KP深度でもチェック）
"""
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, Set
import numpy as np


def iou_xyxy(a, b):
    xA, yA = max(a[0], b[0]), max(a[1], b[1])
    xB, yB = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xB - xA) * max(0.0, yB - yA)
    areaA = max(1.0, (a[2]-a[0])*(a[3]-a[1]))
    areaB = max(1.0, (b[2]-b[0])*(b[3]-b[1]))
    return inter / (areaA + areaB - inter + 1e-6)


@dataclass
class ReAssoc3DParams:
    ab_norm: float = 15.0
    color_thr: float = 1.25
    iou_gate: float = 0.10
    center_gate: float = 0.48
    depth_gate: float = 0.60          # m (bbox)
    depth_kp_gate: float = 0.80       # m (KP)
    score_depth_w: float = 1.0
    score_color_w: float = 1.0
    cooldown_frames: int = 14
    ttl_frames: int = 180


class ReAssociation3D:
    def __init__(self, params: ReAssoc3DParams):
        self.p = params
        self.tid2gid: Dict[int,int] = {}
        self.gid_last_bbox: Dict[int,Tuple[float,float,float,float]] = {}
        self.gid_last_frame: Dict[int,int] = {}
        self.gid_cooldown_until: Dict[int,int] = {}
        self.gid_counter: int = 1
        self._used_gids_frame: Set[int] = set()
        self._now_frame_idx: int = 0

    def start_new_frame(self, frame_idx:int):
        self._now_frame_idx = frame_idx
        self._used_gids_frame.clear()

    def _spatial_ok(self, bbox, gid_bbox, W, H):
        if gid_bbox is None:
            return True
        iou = iou_xyxy(bbox, gid_bbox)
        if iou >= self.p.iou_gate:
            return True
        cx = 0.5*(bbox[0]+bbox[2]); cy = 0.5*(bbox[1]+bbox[3])
        px = 0.5*(gid_bbox[0]+gid_bbox[2]); py = 0.5*(gid_bbox[1]+gid_bbox[3])
        diag = (W*W + H*H)**0.5 + 1e-6
        dist_norm = ((cx-px)**2 + (cy-py)**2)**0.5 / diag
        return dist_norm <= self.p.center_gate

    def _depth_ok(self, bbox_depth, gid_bbox_depth, kp_depth, gid_kp_depth):
        if np.isfinite(bbox_depth) and np.isfinite(gid_bbox_depth):
            if abs(bbox_depth - gid_bbox_depth) > self.p.depth_gate:
                return False
        if kp_depth is not None and gid_kp_depth is not None:
            m1 = np.isfinite(kp_depth); m2 = np.isfinite(gid_kp_depth)
            vis = m1 & m2
            if np.any(vis):
                dz = np.abs(kp_depth[vis] - gid_kp_depth[vis])
                if np.nanmedian(dz) > self.p.depth_kp_gate:
                    return False
        return True

    def _score(self, d_ab_mean, bbox_depth, gid_bbox_depth):
        color_norm = (d_ab_mean) / (1e-6 +  self.p.ab_norm)
        depth_norm = 0.0
        if np.isfinite(bbox_depth) and np.isfinite(gid_bbox_depth):
            depth_norm = abs(bbox_depth - gid_bbox_depth) / max(self.p.depth_gate, 1e-3)
        return self.p.score_color_w * color_norm + self.p.score_depth_w * depth_norm

    def claim_gid(self,
                  tid:int, bbox:Tuple[float,float,float,float],
                  feat_ab: Optional[np.ndarray], mask_ab: Optional[np.ndarray],
                  gid_color_db: Dict[int, np.ndarray], gid_mask_db: Dict[int, np.ndarray],
                  kp_depth: Optional[np.ndarray], bbox_depth: float,
                  gid_depth_kp_db: Dict[int, np.ndarray], gid_depth_bbox_db: Dict[int, float],
                  image_shape: Tuple[int,int]):
        H, W = image_shape[:2]
        if tid in self.tid2gid:
            gid = self.tid2gid[tid]
            if gid not in self._used_gids_frame:
                self._used_gids_frame.add(gid)
                self.gid_last_bbox[gid] = bbox
                self.gid_last_frame[gid] = self._now_frame_idx
                return gid
        best_gid, best_score = None, None
        for gid, ref in gid_color_db.items():
            if gid in self._used_gids_frame: continue
            if self.gid_cooldown_until.get(gid, -1) > self._now_frame_idx: continue
            if not self._spatial_ok(bbox, self.gid_last_bbox.get(gid), W, H): continue
            refmask = gid_mask_db.get(gid)
            if feat_ab is None or mask_ab is None or not np.any(mask_ab):
                gid_bd = gid_depth_bbox_db.get(gid, np.nan)
                if not self._depth_ok(bbox_depth, gid_bd, kp_depth, gid_depth_kp_db.get(gid)):
                    continue
                dmean = self.p.ab_norm
                score = self._score(dmean, bbox_depth, gid_bd)
            else:
                if refmask is None or not np.any(refmask & mask_ab):
                    continue
                vis = refmask & mask_ab
                sub = (feat_ab[vis][:,1:3] - ref[vis][:,1:3])
                d_ab = float(np.sqrt((sub*sub).sum(axis=1)).mean()) if sub.size else self.p.ab_norm
                if d_ab > self.p.ab_norm * self.p.color_thr:
                    continue
                gid_bd = gid_depth_bbox_db.get(gid, np.nan)
                if not self._depth_ok(bbox_depth, gid_bd, kp_depth, gid_depth_kp_db.get(gid)):
                    continue
                score = self._score(d_ab, bbox_depth, gid_bd)
            if (best_score is None) or (score < best_score):
                best_score, best_gid = score, gid
        gid = best_gid if best_gid is not None else (max(self.tid2gid.values(), default=0) + 1 if len(self.tid2gid) else 1)
        self.tid2gid[tid] = gid
        self._used_gids_frame.add(gid)
        self.gid_last_bbox[gid] = bbox
        self.gid_last_frame[gid] = self._now_frame_idx
        if gid not in gid_depth_bbox_db and np.isfinite(bbox_depth):
            gid_depth_bbox_db[gid] = bbox_depth
        return gid

    def cooldown_gid(self, gid:int):
        self.gid_cooldown_until[gid] = self._now_frame_idx + self.p.cooldown_frames

    def gc(self):
        expire = self._now_frame_idx - self.p.ttl_frames
        for gid, lastf in list(self.gid_last_frame.items()):
            if lastf < expire:
                self.gid_last_frame.pop(gid, None)
                self.gid_last_bbox.pop(gid, None)
                self.gid_cooldown_until.pop(gid, None)

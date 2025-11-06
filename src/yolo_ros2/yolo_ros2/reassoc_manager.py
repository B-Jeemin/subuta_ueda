# -*- coding: utf-8 -*-
"""
reassoc_manager — 色(Lab)+空間+時間で Strong/BoT-SORTのtid を安定ID(gid)に再関連付け
- tidはトラッカのIDとして保持しつつ、UI/可視化は安定gidを表示
- 二重割当て防止（同一フレームで同gidを複数tidへ付けない）
- 空間ゲート（IoU/中心距離）とカラー距離閾値、クールダウンで誤吸着抑制
- 変更点：start_new_frame(frame_idx) をフレーム先頭で必ず呼ぶ前提
"""

from dataclasses import dataclass
import numpy as np
from typing import Dict, Tuple, Optional, Set


@dataclass
class ReAssocParams:
    ab_norm: float = 15.0          # Lab距離の正規化スケール
    color_thr: float = 1.1         # 再割当て許容の距離閾値（ab_norm×color_thr）
    iou_gate: float = 0.3          # 近接判断のIoU下限
    center_gate: float = 0.55      # 画面対角正規化の中心距離上限
    cooldown_frames: int = 8       # 再割当て後のクールダウン
    ttl_frames: int = 90           # gid状態の保持期間


def iou_xyxy(a, b):
    xA, yA = max(a[0], b[0]), max(a[1], b[1])
    xB, yB = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xB - xA) * max(0.0, yB - yA)
    areaA = max(1.0, (a[2]-a[0])*(a[3]-a[1]))
    areaB = max(1.0, (b[2]-b[0])*(b[3]-b[1]))
    return inter / (areaA + areaB - inter + 1e-6)


class ReAssociationManager:
    def __init__(self, params: ReAssocParams):
        self.p = params
        self.tid2gid: Dict[int, int] = {}
        self.gid_last_bbox: Dict[int, Tuple[float,float,float,float]] = {}
        self.gid_last_frame: Dict[int, int] = {}
        self.gid_cooldown_until: Dict[int, int] = {}
        self.gid_counter: int = 1

        # フレーム内重複防止
        self._used_gids_frame: Set[int] = set()
        self._now_frame_idx: int = 0

    def start_new_frame(self, frame_idx: int):
        """フレーム先頭で呼ぶ。重複防止セットをクリア（必須）。"""
        self._now_frame_idx = frame_idx
        self._used_gids_frame.clear()

    def _spatial_ok(self, bbox, gid_bbox, W, H):
        """空間ゲート（IoU優先、ダメなら中心距離をチェック）"""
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

    def claim_gid(self,
                  tid: int,
                  bbox: Tuple[float,float,float,float],
                  feat_ab: Optional[np.ndarray],
                  mask_ab: Optional[np.ndarray],
                  gid_color_db: Dict[int, np.ndarray],
                  gid_mask_db: Dict[int, np.ndarray],
                  image_shape: Tuple[int,int]) -> int:
        """
        そのフレームの tid に対応する gid を返す（再割当て補助）。
        - gid_color_db/mask_db は EMAされた色特徴（外から渡す）
        - ★ フレーム内の gid 重複割当は禁止（_used_gids_frame で制御）
        """
        H, W = image_shape[:2]

        # 既にマップ済みなら、そのgidを返す（同一フレーム二重使用は不可）
        if tid in self.tid2gid:
            gid = self.tid2gid[tid]
            if gid not in self._used_gids_frame:
                self._used_gids_frame.add(gid)
                self.gid_last_bbox[gid] = bbox
                self.gid_last_frame[gid] = self._now_frame_idx
                return gid
            # 同一フレームで重複使用されそうなら再探索（稀）

        # 新規：色・空間・クールダウンで最良gid候補を探す
        best_gid, best_score = None, None
        if feat_ab is not None and mask_ab is not None and np.any(mask_ab):
            for gid, ref in gid_color_db.items():
                if gid in self._used_gids_frame:
                    continue
                if self.gid_cooldown_until.get(gid, -1) > self._now_frame_idx:
                    continue
                if not self._spatial_ok(bbox, self.gid_last_bbox.get(gid), W, H):
                    continue
                ref_mask = gid_mask_db.get(gid)
                if ref_mask is None or not np.any(ref_mask & mask_ab):
                    continue
                sub = (feat_ab[ref_mask & mask_ab][:,1:3] - ref[ref_mask & mask_ab][:,1:3])
                d_ab = float(np.sqrt((sub*sub).sum(axis=1)).mean())
                score = d_ab
                if (best_score is None) or (score < best_score):
                    best_score = score
                    best_gid = gid

        if (best_gid is not None) and (best_score <= self.p.ab_norm * self.p.color_thr):
            gid = best_gid
        else:
            gid = self.gid_counter
            self.gid_counter += 1

        self.tid2gid[tid] = gid
        self._used_gids_frame.add(gid)
        self.gid_last_bbox[gid] = bbox
        self.gid_last_frame[gid] = self._now_frame_idx
        return gid

    def cooldown_gid(self, gid: int):
        """再割当て直後など、フリップ抑制のために短期クールダウンへ"""
        self.gid_cooldown_until[gid] = self._now_frame_idx + self.p.cooldown_frames

    def gc(self):
        """長時間観測なしの gid を掃除（メモリ保護）"""
        expire = self._now_frame_idx - self.p.ttl_frames
        for gid, lastf in list(self.gid_last_frame.items()):
            if lastf < expire:
                self.gid_last_frame.pop(gid, None)
                self.gid_last_bbox.pop(gid, None)
                self.gid_cooldown_until.pop(gid, None)

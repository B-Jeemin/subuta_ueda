# -*- coding: utf-8 -*-
"""
tracker_wrapper — BoxMOT StrongSORT/BoT-SORT ラッパ
- 版差（create_tracker の引数差）を吸収する後方互換I/F
- update(dets, frame_bgr) -> [{"id":tid, "xyxy":(x1,y1,x2,y2)}]
- 変更点：
  * max_age / n_init / max_cosine_distance / nn_budget などの注入を「できる限り」対応
  * create_tracker の引数差分（with_cmc / per_class 等）を段階的にフォールバック
  * .reset() / .set_params() を追加
  * CPU/GPU 自動選択の安定化、BGRサイズに合わせた安全クリップ
"""

from pathlib import Path
from typing import Optional, Dict, Any
import numpy as np
import torch


class TrackerWrapper:
    """
    backend="botsort"     -> create_tracker('botsort', ...)
    backend="strongsort"  -> create_tracker('strongsort', ...)

    注入可能な代表的ハイパーパラメータ（対応可否は BoxMOT の版に依存）:
      - max_age: int               （トラック生存フレーム）
      - n_init: int                （確定までの連続検出数）
      - max_cosine_distance: float（ReIDマッチの閾値）
      - nn_budget: int             （ReID galleryの上限）
      - with_cmc: bool             （カメラモーション補償）
      - per_class: bool            （クラスごとにトラッカを分ける）
    """

    _DEFAULT_PARAMS = {
        "max_age": 30,
        "n_init": 3,
        "max_cosine_distance": 0.2,
        "nn_budget": 100,
        "with_cmc": False,
        "per_class": False,
    }

    def __init__(
        self,
        backend: str,
        device_hint: str = "auto",
        half: bool = False,
        reid_model: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
    ):
        method = backend.strip().lower()
        if method not in ("botsort", "strongsort"):
            raise ValueError(f"unknown tracker_backend: {backend}")

        self.method = method
        self.half = bool(half)
        self.reid_model = reid_model
        self.params = dict(self._DEFAULT_PARAMS)
        if isinstance(params, dict):
            self.params.update(params)

        # ---- BoxMOT が期待する device 文字列へ正規化 ----
        if device_hint == "auto":
            tracker_device = "0" if (torch.cuda.is_available() and torch.cuda.device_count() > 0) else "cpu"
        else:
            tracker_device = device_hint if str(device_hint).lower() != "cuda" else "cpu"
        self._tracker_device = tracker_device

        # ReIDモデル（未指定なら軽量既定）
        if self.reid_model in (None, "", "none", "off"):
            self.reid_model = "osnet_x0_25_msmt17.pt"

        self._build_tracker()

    # ─────────────────────────────────────────────────────────────
    def _build_tracker(self):
        try:
            from boxmot.tracker_zoo import create_tracker
        except Exception as e:
            raise ImportError(f"[TrackerWrapper] 'boxmot' の import に失敗しました: {e}")

        cfg_path = None
        reid_model_path = Path(self.reid_model) if self.reid_model else None

        def _try_create(**kw):
            return create_tracker(self.method, cfg_path, reid_model_path, self._tracker_device, self.half, **kw)

        # 1) with_cmc, per_class 等を含め試す
        try:
            self._tracker = _try_create(**self._select_supported_kwargs(self.params))
        except TypeError:
            # 2) with_cmc を外す
            p2 = dict(self.params); p2.pop("with_cmc", None)
            try:
                self._tracker = _try_create(**self._select_supported_kwargs(p2))
            except TypeError:
                # 3) per_class も外す
                p3 = dict(p2); p3.pop("per_class", None)
                try:
                    self._tracker = _try_create(**self._select_supported_kwargs(p3))
                except TypeError:
                    # 4) さらに古い版（kwargsなし）
                    from boxmot.tracker_zoo import create_tracker as _ct
                    self._tracker = _ct(self.method, cfg_path, reid_model_path, self._tracker_device, self.half)

        # ReIDモデルのウォームアップ（あれば）
        try:
            if hasattr(self._tracker, "model") and hasattr(self._tracker.model, "warmup"):
                self._tracker.model.warmup()
        except Exception:
            pass

        # 生成後に属性へ直接注入（古い版対策）
        self._apply_runtime_hyperparams(self.params)

    def _select_supported_kwargs(self, candidate_kwargs: Dict[str, Any]) -> Dict[str, Any]:
        supported = {}
        for k in ("max_age", "n_init", "max_cosine_distance", "nn_budget", "with_cmc", "per_class"):
            if k in candidate_kwargs:
                supported[k] = candidate_kwargs[k]
        return supported

    def _apply_runtime_hyperparams(self, hp: Dict[str, Any]):
        trk = getattr(self, "_tracker", None)
        if trk is None:
            return

        # max_age / n_init
        for name in ("max_age", "n_init"):
            if name in hp:
                for attr in (name, f"_{name}", "tracker."+name, "tracker."+f"_{name}"):
                    try:
                        self._set_nested_attr(trk, attr, hp[name])
                        break
                    except Exception:
                        pass

        # max_cosine_distance
        if "max_cosine_distance" in hp:
            val = float(hp["max_cosine_distance"])
            for attr in (
                "metric.matching_threshold",
                "tracker.metric.matching_threshold",
                "metric._max_distance",
                "tracker.metric._max_distance",
            ):
                try:
                    self._set_nested_attr(trk, attr, val)
                    break
                except Exception:
                    pass

        # nn_budget
        if "nn_budget" in hp:
            val = int(hp["nn_budget"])
            for attr in (
                "metric.budget",
                "tracker.metric.budget",
                "model.nn_budget",
                "tracker.model.nn_budget",
            ):
                try:
                    self._set_nested_attr(trk, attr, val)
                    break
                except Exception:
                    pass

    @staticmethod
    def _set_nested_attr(obj, dotted: str, value):
        parts = dotted.split(".")
        cur = obj
        for p in parts[:-1]:
            cur = getattr(cur, p)
        setattr(cur, parts[-1], value)

    # ─────────────────────────────────────────────────────────────
    # 公開API
    # ─────────────────────────────────────────────────────────────
    def update(self, dets_xyxycfcls: np.ndarray, frame_bgr: np.ndarray):
        """
        dets: Mx6 float32 [x1,y1,x2,y2,conf,cls]
        戻り: list[{'id':tid, 'xyxy':(x1,y1,x2,y2)}]
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        if dets_xyxycfcls is None or len(dets_xyxycfcls) == 0:
            dets = np.zeros((0, 6), dtype=np.float32)
        else:
            dets = dets_xyxycfcls.astype(np.float32, copy=False)

        try:
            trks = self._tracker.update(dets, frame_bgr)
        except TypeError:
            trks = self._tracker.update(frame_bgr, dets)

        out = []
        if trks is None or len(trks) == 0:
            return out

        H, W = frame_bgr.shape[:2]
        for row in trks:
            row = np.asarray(row).ravel()
            if row.shape[0] < 5:
                continue
            x1, y1, x2, y2 = row[:4].tolist()
            tid = int(row[4])

            x1 = float(np.nan_to_num(x1, nan=0.0, posinf=W-1.0, neginf=0.0))
            y1 = float(np.nan_to_num(y1, nan=0.0, posinf=H-1.0, neginf=0.0))
            x2 = float(np.nan_to_num(x2, nan=W-1.0, posinf=W-1.0, neginf=0.0))
            y2 = float(np.nan_to_num(y2, nan=H-1.0, posinf=H-1.0, neginf=0.0))

            x1 = max(0.0, min(x1, W - 1.0)); x2 = max(0.0, min(x2, W - 1.0))
            y1 = max(0.0, min(y1, H - 1.0)); y2 = max(0.0, min(y2, H - 1.0))

            out.append({"id": tid, "xyxy": (x1, y1, x2, y2)})
        return out

    def reset(self):
        """トラッカ内部状態を捨てて再生成（幽霊復活抑止・再入場対策用）。"""
        self._build_tracker()

    def set_params(self, **kwargs):
        """
        ランタイムで代表パラメータを差し替えたいときに使用。
        反映可否は BoxMOT の版次第（可能なら即時反映、不可なら次回 reset 時に反映）。
        """
        changed = False
        for k, v in kwargs.items():
            if k in self._DEFAULT_PARAMS or k in ("max_cosine_distance", "nn_budget"):
                self.params[k] = v
                changed = True
        if changed:
            self._apply_runtime_hyperparams(self.params)

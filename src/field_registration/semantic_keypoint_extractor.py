"""
セマンティックキーポイント抽出モジュール（Phase 2 Day 9-10）

セグメンテーションマスクの各ラインクラスから直線を当て嵌め、
ラインの交点を DLT 用の (画像座標, ピッチ座標) 対応点として返す。

主なアドバンテージ:
  - ラインのクラスが既知 → y（または x）のピッチ座標が確定
  - H × V ライン交点でピッチの 2D 座標が完全に決まる
  - RANSAC での y 割り当て探索が不要
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------
# SoccerNet クラス → ピッチ座標マッピング
# -----------------------------------------------------------------
# "H": 水平ライン (pitch_y が固定)
# "V": 垂直ライン (pitch_x が固定)
LINE_CLASS_PITCH_MAP: Dict[int, Tuple[str, float]] = {
    1:  ("H", 0.0),     # Side line top:          y = 0
    2:  ("H", 68.0),    # Side line bottom:        y = 68
    3:  ("V", 0.0),     # Side line left:          x = 0
    4:  ("V", 105.0),   # Side line right:         x = 105
    22: ("V", 52.5),    # Middle line:             x = 52.5
    23: ("V", 16.5),    # Big rect. left main:     x = 16.5
    24: ("V", 88.5),    # Big rect. right main:    x = 88.5
    25: ("H", 13.84),   # Big rect. left top:      y = 13.84
}

# ペナルティスポット: (pitch_x, pitch_y)
SPOT_CLASS_PITCH_MAP: Dict[int, Tuple[float, float]] = {
    18: (11.0,  34.0),   # Left penalty spot
    19: (94.0,  34.0),   # Right penalty spot
}

# 円弧クラス: (pitch_cx, pitch_cy, pitch_r)  ※交点計算では使わない
ARC_CLASS_PITCH_MAP: Dict[int, Tuple[float, float, float]] = {
    15: (52.5, 34.0, 9.15),   # Circle central
    16: (52.5, 34.0, 9.15),   # Circle left
    17: (52.5, 34.0, 9.15),   # Circle right
    20: (16.5, 34.0, 9.15),   # Left penalty arc
    21: (88.5, 34.0, 9.15),   # Right penalty arc
}

# ラインを (a, b, c) で表す: a*x + b*y + c = 0
LineParams = Tuple[float, float, float]
# 対応点ペア: (img_pt, pitch_pt)
CorrespondencePair = Tuple[Tuple[float, float], Tuple[float, float]]


class SemanticKeypointExtractor:
    """
    セグメンテーションマスクから (画像座標, ピッチ座標) 対応点を抽出する。

    アルゴリズム:
      1. 各ラインクラスのマスクから RANSAC で直線パラメータを推定
      2. 水平ライン群 × 垂直ライン群 の交点を計算
      3. 交点の画像座標 + クラスから決まるピッチ座標を対応点として返す
      4. ペナルティスポットは重心を使って1点追加

    使い方:
        extractor = SemanticKeypointExtractor(min_mask_pixels=200)
        pairs = extractor.extract(seg_mask, pitch_flip=False)
        # pairs: List[(img_pt, pitch_pt)]
    """

    def __init__(
        self,
        min_mask_pixels: int = 200,
        ransac_inlier_thresh_px: float = 5.0,
        min_keypoints: int = 4,
    ):
        self.min_mask_pixels = min_mask_pixels
        self.ransac_inlier_thresh_px = ransac_inlier_thresh_px
        self.min_keypoints = min_keypoints

    # ──────────────────────────────────────────────────────────────
    # 公開 API
    # ──────────────────────────────────────────────────────────────

    def extract(
        self,
        seg_mask: np.ndarray,
        pitch_flip: bool = False,
    ) -> List[CorrespondencePair]:
        """
        セグメンテーションマスクから (画像座標, ピッチ座標) 対応点を抽出する。

        Args:
            seg_mask:   クラスマスク (H, W) uint8 [0..25]
            pitch_flip: True の場合、ピッチ x 座標を反転 (105 - x)

        Returns:
            [(img_pt, pitch_pt), ...] のリスト
              img_pt:   (x_px, y_px) 画像座標
              pitch_pt: (x_m,  y_m)  ピッチ座標 [m]
        """
        # Step 1: 各クラスのライン直線パラメータを推定
        h_lines: Dict[int, LineParams] = {}   # cls_id → (a, b, c)
        v_lines: Dict[int, LineParams] = {}

        for cls_id, (coord_type, _coord_val) in LINE_CLASS_PITCH_MAP.items():
            mask = (seg_mask == cls_id).astype(np.uint8)
            if int(mask.sum()) < self.min_mask_pixels:
                continue
            ys, xs = np.where(mask)
            points = np.column_stack([xs, ys]).astype(np.float32)
            params = self._fit_line_ransac(points, self.ransac_inlier_thresh_px)
            if params is None:
                continue
            if coord_type == "H":
                h_lines[cls_id] = params
            else:
                v_lines[cls_id] = params

        logger.debug(
            f"SemanticKeypointExtractor: H-lines={list(h_lines.keys())}"
            f"  V-lines={list(v_lines.keys())}"
        )

        # Step 2: H × V の交点を対応点として収集
        pairs: List[CorrespondencePair] = []
        for h_cls, h_params in h_lines.items():
            pitch_y = LINE_CLASS_PITCH_MAP[h_cls][1]
            for v_cls, v_params in v_lines.items():
                pitch_x_raw = LINE_CLASS_PITCH_MAP[v_cls][1]
                pt_img = self._line_intersect(h_params, v_params)
                if pt_img is None:
                    continue
                # 画像外の交点を除外（マスクサイズの 2 倍マージン）
                h, w = seg_mask.shape
                xi, yi = pt_img
                if not (-w < xi < 2 * w and -h < yi < 2 * h):
                    continue

                pitch_x = (105.0 - pitch_x_raw) if pitch_flip else pitch_x_raw
                pairs.append(((xi, yi), (pitch_x, pitch_y)))

        # Step 3: ペナルティスポット（点特徴）を追加
        for cls_id, (spot_x, spot_y) in SPOT_CLASS_PITCH_MAP.items():
            mask = (seg_mask == cls_id).astype(np.uint8)
            n_px = int(mask.sum())
            if n_px < 10:
                continue
            ys, xs = np.where(mask)
            cx = float(xs.mean())
            cy = float(ys.mean())
            px = (105.0 - spot_x) if pitch_flip else spot_x
            pairs.append(((cx, cy), (px, spot_y)))

        logger.debug(f"SemanticKeypointExtractor: {len(pairs)} 対応点を抽出")
        return pairs

    def extract_line_params(
        self, seg_mask: np.ndarray
    ) -> Dict[int, LineParams]:
        """
        各クラスの直線パラメータを辞書で返す（デバッグ / テスト用）。

        Returns:
            {cls_id: (a, b, c)}
        """
        result: Dict[int, LineParams] = {}
        for cls_id in LINE_CLASS_PITCH_MAP:
            mask = (seg_mask == cls_id).astype(np.uint8)
            if int(mask.sum()) < self.min_mask_pixels:
                continue
            ys, xs = np.where(mask)
            points = np.column_stack([xs, ys]).astype(np.float32)
            params = self._fit_line_ransac(points, self.ransac_inlier_thresh_px)
            if params is not None:
                result[cls_id] = params
        return result

    # ──────────────────────────────────────────────────────────────
    # RANSAC ライン当て嵌め
    # ──────────────────────────────────────────────────────────────

    @staticmethod
    def _fit_line_ransac(
        points: np.ndarray,
        inlier_thresh_px: float = 5.0,
        n_iter: int = 50,
    ) -> Optional[LineParams]:
        """
        RANSAC で直線 a*x + b*y + c = 0 を当て嵌める。

        Args:
            points: (N, 2) float32 の画素座標
            inlier_thresh_px: インライア判定距離 [px]
            n_iter: RANSAC 反復数

        Returns:
            (a, b, c) または None（点が少なすぎる / 失敗時）
        """
        n = len(points)
        if n < 2:
            return None

        best_inliers = -1
        best_params: Optional[LineParams] = None
        rng = np.random.default_rng(42)

        for _ in range(n_iter):
            idx = rng.choice(n, size=2, replace=False)
            p1, p2 = points[idx[0]], points[idx[1]]
            dx = float(p2[0] - p1[0])
            dy = float(p2[1] - p1[1])
            length = np.sqrt(dx * dx + dy * dy)
            if length < 1e-6:
                continue

            # 法線ベクトル (a, b) + 定数 c
            a = dy / length
            b = -dx / length
            c = -(a * float(p1[0]) + b * float(p1[1]))

            dists = np.abs(a * points[:, 0] + b * points[:, 1] + c)
            n_inliers = int((dists < inlier_thresh_px).sum())

            if n_inliers > best_inliers:
                best_inliers = n_inliers
                best_params = (a, b, c)

        return best_params

    # ──────────────────────────────────────────────────────────────
    # 直線交点
    # ──────────────────────────────────────────────────────────────

    @staticmethod
    def _line_intersect(
        params_a: LineParams, params_b: LineParams
    ) -> Optional[Tuple[float, float]]:
        """
        2 直線 a1*x + b1*y + c1 = 0, a2*x + b2*y + c2 = 0 の交点を求める。

        Returns:
            (x, y) または None（平行線 / 数値不安定）
        """
        a1, b1, c1 = params_a
        a2, b2, c2 = params_b
        denom = a1 * b2 - a2 * b1
        if abs(denom) < 1e-9:
            return None
        x = (b1 * c2 - b2 * c1) / denom
        y = (a2 * c1 - a1 * c2) / denom
        if not (np.isfinite(x) and np.isfinite(y)):
            return None
        return (float(x), float(y))

    # ──────────────────────────────────────────────────────────────
    # ユーティリティ
    # ──────────────────────────────────────────────────────────────

    @staticmethod
    def compute_reprojection_error(
        pairs: List[CorrespondencePair],
        H: np.ndarray,
    ) -> float:
        """
        対応点ペアに対して H の再投影誤差（平均 [m]）を計算する。

        Args:
            pairs: [(img_pt, pitch_pt), ...]
            H:     (3, 3) ホモグラフィ行列 (image→pitch)

        Returns:
            平均再投影誤差 [m]（ペアが空の場合は inf）
        """
        if not pairs:
            return float("inf")
        errors = []
        for (xi, yi), (px, py) in pairs:
            p = H @ np.array([xi, yi, 1.0])
            if abs(p[2]) < 1e-9:
                continue
            pred_x = p[0] / p[2]
            pred_y = p[1] / p[2]
            errors.append(np.sqrt((pred_x - px) ** 2 + (pred_y - py) ** 2))
        return float(np.mean(errors)) if errors else float("inf")

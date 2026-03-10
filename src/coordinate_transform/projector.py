"""
座標変換モジュール（Stage 3）
ホモグラフィ行列を用いて画像座標をピッチ座標（メートル）に変換する。
"""
from __future__ import annotations
import logging
from typing import Optional, Tuple, List

import numpy as np

from src.config import ProjectionConfig

logger = logging.getLogger(__name__)


class PitchProjector:
    """
    画像座標 (px) → ピッチ座標 (m) の変換を担当するクラス。

    ピッチ座標系:
        原点 = ピッチ左上角
        X軸 = 長辺方向 (0〜105m)
        Y軸 = 短辺方向 (0〜68m)
    """

    def __init__(self, config: ProjectionConfig):
        self.cfg = config
        self._margin = config.out_of_bounds_margin_m

    def project(
        self,
        foot_px: List[int] | Tuple[int, int],
        H: np.ndarray,
    ) -> Optional[List[float]]:
        """
        画像上の1点をピッチ座標に変換する。

        Args:
            foot_px: 画像座標 (u, v) [pixels]
            H: ホモグラフィ行列 (3×3)

        Returns:
            [X_m, Y_m] のリスト。ピッチ範囲外の場合は None
        """
        u, v = float(foot_px[0]), float(foot_px[1])
        # 射影変換: p' = H @ p （同次座標）
        src = np.array([u, v, 1.0])
        dst = H @ src
        if abs(dst[2]) < 1e-8:
            return None
        x_m = dst[0] / dst[2]
        y_m = dst[1] / dst[2]

        # 有効範囲チェック（マージン付き）
        margin = self._margin
        if (
            -margin <= x_m <= self.cfg.pitch_length_m + margin
            and -margin <= y_m <= self.cfg.pitch_width_m + margin
        ):
            return [round(x_m, 2), round(y_m, 2)]
        return None

    def project_batch(
        self,
        points_px: np.ndarray,
        H: np.ndarray,
    ) -> np.ndarray:
        """
        複数点を一括変換する。

        Args:
            points_px: shape (N, 2) の画像座標配列
            H: ホモグラフィ行列 (3×3)

        Returns:
            shape (N, 2) のピッチ座標配列（範囲外は NaN）
        """
        N = len(points_px)
        if N == 0:
            return np.empty((0, 2))

        # 同次座標に変換して一括射影
        ones = np.ones((N, 1))
        src_h = np.hstack([points_px, ones])  # (N, 3)
        dst_h = (H @ src_h.T).T              # (N, 3)

        # 正規化
        w = dst_h[:, 2:3]
        valid = np.abs(w) > 1e-8
        result = np.full((N, 2), np.nan)
        valid_mask = valid.ravel()
        result[valid_mask] = dst_h[valid_mask, :2] / w[valid_mask]

        # 範囲外を NaN に
        margin = self._margin
        oor = (
            (result[:, 0] < -margin) | (result[:, 0] > self.cfg.pitch_length_m + margin) |
            (result[:, 1] < -margin) | (result[:, 1] > self.cfg.pitch_width_m + margin)
        )
        result[oor] = np.nan

        return result

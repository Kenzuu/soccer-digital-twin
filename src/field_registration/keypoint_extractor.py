"""
キーポイント抽出モジュール（Stage 1B）

ラインセグメントの交点からピッチのキーポイント候補を抽出する。

入力: List[Tuple[float,float,float,float]] = [(x1,y1,x2,y2), ...]
出力: List[Tuple[float,float]] = [(x,y), ...]  （画素座標）
"""
from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

LineSegment = Tuple[float, float, float, float]  # (x1, y1, x2, y2)
Point2D = Tuple[float, float]                    # (x, y)


class KeypointExtractor:
    """ラインセグメントのペア交点からキーポイント候補を抽出するクラス。

    アルゴリズム:
      1. 全ラインペアの交点を計算（無限直線として延長）
      2. フレーム内に収まる交点のみを残す
      3. 線間の角度が min_angle_deg 以上のペアのみ採用（ほぼ平行な線は除外）
      4. 近傍点をクラスタリングして代表点を返す
    """

    def __init__(
        self,
        frame_width: int = 1920,
        frame_height: int = 1080,
        min_angle_deg: float = 15.0,
        cluster_radius_px: float = 20.0,
        margin_px: float = 10.0,
    ):
        self._w = frame_width
        self._h = frame_height
        self._min_angle_deg = min_angle_deg
        self._cluster_radius = cluster_radius_px
        self._margin = margin_px

    # ------------------------------------------------------------------
    # 公開 API
    # ------------------------------------------------------------------

    def extract(
        self,
        segments: List[LineSegment],
        frame_shape: Optional[Tuple[int, int]] = None,
    ) -> List[Point2D]:
        """ラインセグメントリストからキーポイント候補を抽出する。

        Args:
            segments: LineDetector.detect() の出力
            frame_shape: (height, width)。指定時はフレームサイズを更新する。

        Returns:
            クラスタリング済みキーポイントリスト [(x, y), ...]
        """
        if frame_shape is not None:
            self._h, self._w = frame_shape[:2]

        if len(segments) < 2:
            return []

        # 全ペアの交点を計算
        raw_pts: List[Point2D] = []
        n = len(segments)
        for i in range(n):
            for j in range(i + 1, n):
                pt = self._intersect(segments[i], segments[j])
                if pt is not None:
                    raw_pts.append(pt)

        if not raw_pts:
            return []

        # クラスタリングで近傍点を統合
        keypoints = self._cluster(raw_pts)
        logger.debug(
            f"KeypointExtractor: {len(segments)} lines → "
            f"{len(raw_pts)} raw intersections → {len(keypoints)} clustered"
        )
        return keypoints

    # ------------------------------------------------------------------
    # 内部処理
    # ------------------------------------------------------------------

    def _intersect(self, seg_a: LineSegment, seg_b: LineSegment) -> Optional[Point2D]:
        """2本の直線（無限に延長）の交点を求める。

        角度が min_angle_deg 未満（ほぼ平行）の場合は None を返す。
        交点がフレーム外のときも None を返す。
        """
        x1, y1, x2, y2 = seg_a
        x3, y3, x4, y4 = seg_b

        # 方向ベクトル
        dx1, dy1 = x2 - x1, y2 - y1
        dx2, dy2 = x4 - x3, y4 - y3

        # 線間角度チェック（ほぼ平行を除外）
        len1 = np.hypot(dx1, dy1)
        len2 = np.hypot(dx2, dy2)
        if len1 < 1e-6 or len2 < 1e-6:
            return None

        cos_theta = abs(dx1 * dx2 + dy1 * dy2) / (len1 * len2)
        cos_theta = min(1.0, cos_theta)
        angle_deg = np.degrees(np.arccos(cos_theta))
        if angle_deg < self._min_angle_deg:
            return None

        # 交点（クラメールの公式）
        denom = dx1 * dy2 - dy1 * dx2
        if abs(denom) < 1e-6:
            return None

        t = ((x3 - x1) * dy2 - (y3 - y1) * dx2) / denom
        xi = x1 + t * dx1
        yi = y1 + t * dy1

        # フレーム内チェック（マージン込み）
        m = self._margin
        if -m <= xi <= self._w + m and -m <= yi <= self._h + m:
            return (float(xi), float(yi))
        return None

    def _cluster(self, pts: List[Point2D]) -> List[Point2D]:
        """単純グリッドクラスタリングで近傍点を統合し代表点を返す。

        cluster_radius_px の距離内の点を同一クラスタとみなす。
        各クラスタの重心を代表点として返す。
        """
        if not pts:
            return []

        pts_arr = np.array(pts, dtype=np.float32)  # (N, 2)
        n = len(pts_arr)
        assigned = [-1] * n
        clusters: List[List[int]] = []
        cluster_id = 0

        for i in range(n):
            if assigned[i] >= 0:
                continue
            # 未割り当て点を新クラスタとして登録
            assigned[i] = cluster_id
            clusters.append([i])
            for j in range(i + 1, n):
                if assigned[j] >= 0:
                    continue
                dist = np.linalg.norm(pts_arr[i] - pts_arr[j])
                if dist <= self._cluster_radius:
                    assigned[j] = cluster_id
                    clusters[-1].append(j)
            cluster_id += 1

        # 各クラスタの重心
        result: List[Point2D] = []
        for cluster in clusters:
            cx = float(np.mean([pts_arr[k][0] for k in cluster]))
            cy = float(np.mean([pts_arr[k][1] for k in cluster]))
            result.append((cx, cy))

        return result

    # ------------------------------------------------------------------
    # 可視化ユーティリティ
    # ------------------------------------------------------------------

    @staticmethod
    def draw_keypoints(
        frame: np.ndarray,
        keypoints: List[Point2D],
        color: Tuple[int, int, int] = (0, 255, 255),
        radius: int = 6,
        show_index: bool = True,
    ) -> np.ndarray:
        """キーポイントをフレームに描画する。"""
        out = frame.copy()
        for idx, (x, y) in enumerate(keypoints):
            cx, cy = int(round(x)), int(round(y))
            cv2.circle(out, (cx, cy), radius, color, -1)
            cv2.circle(out, (cx, cy), radius + 2, (0, 0, 0), 1)
            if show_index:
                cv2.putText(
                    out, str(idx), (cx + radius + 2, cy - radius),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1,
                )
        return out

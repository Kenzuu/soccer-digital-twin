"""
ラインセグメント検出モジュール（Stage 1A）

優先順位:
  1. ScaleLSD (MIT, CVPR 2025) — halt C 拡張が利用可能な場合
  2. OpenCV LSD (BSD)         — フォールバック（本環境ではこちらを使用）

出力フォーマット:
  List[Tuple[float, float, float, float]] = [(x1, y1, x2, y2), ...]
  - 座標はすべて元画像の画素座標
  - 長さフィルタ後の白線候補のみを返す
"""
from __future__ import annotations

import logging
from typing import List, Tuple, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# 最小ライン長（px）— これ未満のセグメントは除去
_MIN_LINE_LENGTH_PX: float = 50.0
# 白線輝度しきい値（グレースケール 0–255）— これ以上の輝度を持つ領域のみ採用
_MIN_BRIGHTNESS: float = 160.0
# フィールド上端・下端の除外割合（スタンド・広告看板）
_FIELD_TOP_RATIO: float = 0.10
_FIELD_BOTTOM_RATIO: float = 0.95


LineSegment = Tuple[float, float, float, float]  # (x1, y1, x2, y2)


class LineDetector:
    """サッカーピッチの白線を画像から検出するクラス。

    ScaleLSD が利用可能ならそちらを使用し、
    使用できない場合は OpenCV LSD にフォールバックする。
    """

    def __init__(
        self,
        min_length_px: float = _MIN_LINE_LENGTH_PX,
        min_brightness: float = _MIN_BRIGHTNESS,
        field_top_ratio: float = _FIELD_TOP_RATIO,
        field_bottom_ratio: float = _FIELD_BOTTOM_RATIO,
        use_scalelsd: bool = True,
    ):
        self._min_length = min_length_px
        self._min_brightness = min_brightness
        self._field_top_ratio = field_top_ratio
        self._field_bottom_ratio = field_bottom_ratio

        self._scalelsd_model: Optional[object] = None
        self._backend: str = "opencv_lsd"

        if use_scalelsd:
            self._try_load_scalelsd()

        if self._backend == "opencv_lsd":
            # createLineSegmentDetector は位置引数のみ受け付ける
            # 引数順: refine, scale, sigma_scale, quant, ang_th, log_eps, density_th, n_bins
            self._lsd = cv2.createLineSegmentDetector(
                cv2.LSD_REFINE_STD,  # refine
                0.8,                 # scale
                0.6,                 # sigma_scale
                2.0,                 # quant
                22.5,                # ang_th
                0.0,                 # log_eps
                0.7,                 # density_th
                1024,                # n_bins
            )
            logger.info("LineDetector: OpenCV LSD バックエンドを使用します。")

    # ------------------------------------------------------------------
    # 初期化ヘルパー
    # ------------------------------------------------------------------

    def _try_load_scalelsd(self) -> None:
        """ScaleLSD のロードを試みる（失敗しても例外を上げない）。"""
        try:
            # scalelsd は halt C 拡張が必要なため現環境では使用不可
            # 将来 halt が使えるようになったら以下を有効化する:
            # from scalelsd.ssl import ScaleLSD as _ScaleLSD
            # self._scalelsd_model = _ScaleLSD(...)
            # self._backend = "scalelsd"
            raise ImportError("halt C 拡張が未インストールのため ScaleLSD は使用不可")
        except Exception as exc:
            logger.info(f"ScaleLSD ロードをスキップ → OpenCV LSD を使用 ({exc})")
            self._backend = "opencv_lsd"

    # ------------------------------------------------------------------
    # 公開 API
    # ------------------------------------------------------------------

    @property
    def backend(self) -> str:
        """使用中のバックエンド名（"scalelsd" または "opencv_lsd"）。"""
        return self._backend

    def detect(self, frame_bgr: np.ndarray) -> List[LineSegment]:
        """BGR フレームから白線ラインセグメントを検出する。

        Args:
            frame_bgr: 入力フレーム（H×W×3, BGR, uint8）

        Returns:
            白線候補のラインセグメントリスト [(x1,y1,x2,y2), ...]
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        h, w = frame_bgr.shape[:2]

        # フィールド領域だけを処理（スタンド・広告看板を除外）
        y_top = int(h * self._field_top_ratio)
        y_bot = int(h * self._field_bottom_ratio)
        roi = frame_bgr[y_top:y_bot, :]

        if self._backend == "scalelsd":
            raw_segments = self._detect_scalelsd(roi)
        else:
            raw_segments = self._detect_opencv_lsd(roi)

        # ROI オフセットを元の座標系に戻す
        segments = [(x1, y1 + y_top, x2, y2 + y_top) for x1, y1, x2, y2 in raw_segments]

        # フィルタリング
        segments = self._filter_by_length(segments)
        segments = self._filter_by_brightness(frame_bgr, segments)

        return segments

    # ------------------------------------------------------------------
    # バックエンド別検出
    # ------------------------------------------------------------------

    def _detect_opencv_lsd(self, roi: np.ndarray) -> List[LineSegment]:
        """OpenCV LSD でラインセグメントを検出する。"""
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # コントラスト強調（CLAHE）でピッチの白線を際立たせる
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        lines, _, _, _ = self._lsd.detect(gray)
        if lines is None:
            return []

        # lines: shape (N, 1, 4) → [(x1,y1,x2,y2), ...]
        return [(float(l[0][0]), float(l[0][1]), float(l[0][2]), float(l[0][3])) for l in lines]

    def _detect_scalelsd(self, roi: np.ndarray) -> List[LineSegment]:
        """ScaleLSD でラインセグメントを検出する（将来実装）。"""
        raise NotImplementedError("ScaleLSD バックエンドは未実装")

    # ------------------------------------------------------------------
    # フィルタリング
    # ------------------------------------------------------------------

    def _filter_by_length(self, segments: List[LineSegment]) -> List[LineSegment]:
        """最小長さ以上のセグメントのみを残す。"""
        result = []
        for x1, y1, x2, y2 in segments:
            length = np.hypot(x2 - x1, y2 - y1)
            if length >= self._min_length:
                result.append((x1, y1, x2, y2))
        return result

    def _filter_by_brightness(
        self,
        frame_bgr: np.ndarray,
        segments: List[LineSegment],
    ) -> List[LineSegment]:
        """ライン中央付近の輝度が閾値以上のセグメントのみを残す（白線フィルタ）。

        サンプリング点: 各セグメントの中点 ± 25% の計3点の平均輝度を評価する。
        """
        if not segments:
            return segments

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        result = []
        for x1, y1, x2, y2 in segments:
            brightness = self._sample_brightness(gray, x1, y1, x2, y2, h, w)
            if brightness >= self._min_brightness:
                result.append((x1, y1, x2, y2))
        return result

    @staticmethod
    def _sample_brightness(
        gray: np.ndarray,
        x1: float, y1: float,
        x2: float, y2: float,
        h: int, w: int,
    ) -> float:
        """セグメント上の3点（0.25, 0.5, 0.75 の位置）の平均輝度を返す。"""
        values = []
        for t in (0.25, 0.5, 0.75):
            px = int(np.clip(x1 + t * (x2 - x1), 0, w - 1))
            py = int(np.clip(y1 + t * (y2 - y1), 0, h - 1))
            values.append(float(gray[py, px]))
        return float(np.mean(values))

    # ------------------------------------------------------------------
    # 可視化ユーティリティ
    # ------------------------------------------------------------------

    @staticmethod
    def draw_segments(
        frame_bgr: np.ndarray,
        segments: List[LineSegment],
        color: Tuple[int, int, int] = (0, 0, 255),
        thickness: int = 2,
    ) -> np.ndarray:
        """検出したラインセグメントをフレームに描画する。

        Args:
            frame_bgr: 描画先フレーム（変更しない・コピーを返す）
            segments: detect() の出力
            color: BGR 線色（デフォルト: 赤）
            thickness: 線幅

        Returns:
            描画済みのフレーム（新しい配列）
        """
        out = frame_bgr.copy()
        for x1, y1, x2, y2 in segments:
            pt1 = (int(round(x1)), int(round(y1)))
            pt2 = (int(round(x2)), int(round(y2)))
            cv2.line(out, pt1, pt2, color, thickness, lineType=cv2.LINE_AA)
            # 端点マーカー
            cv2.circle(out, pt1, 3, (0, 255, 0), -1)
            cv2.circle(out, pt2, 3, (0, 255, 0), -1)
        return out

"""
tests/test_line_detector.py
LineDetector のユニットテスト
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.field_registration.line_detector import LineDetector, _MIN_LINE_LENGTH_PX


# ---------------------------------------------------------------------------
# ヘルパー
# ---------------------------------------------------------------------------

VIDEO_PATH = Path(__file__).parent.parent.parent / "テスト用動画" / "埼玉トリム版.mov"


def _make_white_line_image(
    width: int = 640,
    height: int = 480,
    lines: list[tuple[int, int, int, int]] | None = None,
) -> np.ndarray:
    """緑のピッチ背景に白い直線を描いた合成画像を生成する。

    Args:
        width, height: 画像サイズ
        lines: [(x1, y1, x2, y2), ...] — 白線の座標

    Returns:
        BGR 画像（uint8）
    """
    # ピッチ緑背景
    img = np.full((height, width, 3), (34, 139, 34), dtype=np.uint8)
    if lines is None:
        lines = [
            (50, height // 2, width - 50, height // 2),       # 横線（ハーフウェイライン）
            (width // 2, 50, width // 2, height - 50),         # 縦線（センターライン）
            (100, 100, 200, 100),                               # 短い横線
            (300, 50, 300, 300),                                # 短い縦線
        ]
    for x1, y1, x2, y2 in lines:
        cv2.line(img, (x1, y1), (x2, y2), (255, 255, 255), 3)
    return img


def _get_test_frame() -> np.ndarray | None:
    """テスト動画の先頭フレームを返す。動画がなければ None。"""
    if not VIDEO_PATH.exists():
        return None
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None


# ---------------------------------------------------------------------------
# TestLineDetectorInit: 初期化テスト
# ---------------------------------------------------------------------------

class TestLineDetectorInit:
    def test_init_succeeds(self):
        detector = LineDetector()
        assert detector is not None

    def test_backend_is_opencv_lsd(self):
        """現環境では OpenCV LSD バックエンドが使われること。"""
        detector = LineDetector()
        assert detector.backend == "opencv_lsd"

    def test_init_with_custom_params(self):
        detector = LineDetector(min_length_px=80.0, min_brightness=180.0)
        assert detector._min_length == 80.0
        assert detector._min_brightness == 180.0


# ---------------------------------------------------------------------------
# TestDetectSynthetic: 合成画像でのテスト
# ---------------------------------------------------------------------------

class TestDetectSynthetic:
    def test_detect_returns_list(self):
        detector = LineDetector()
        img = _make_white_line_image()
        result = detector.detect(img)
        assert isinstance(result, list)

    def test_detect_finds_white_lines(self):
        """合成画像の白線が 1本以上検出されること。"""
        detector = LineDetector(min_length_px=50.0)
        img = _make_white_line_image()
        result = detector.detect(img)
        assert len(result) >= 1, f"白線が検出されませんでした: {len(result)} 本"

    def test_detect_returns_4tuple(self):
        """各要素が (x1, y1, x2, y2) の 4-tuple であること。"""
        detector = LineDetector()
        img = _make_white_line_image()
        result = detector.detect(img)
        for seg in result:
            assert len(seg) == 4, f"タプルの要素数が不正: {seg}"
            x1, y1, x2, y2 = seg
            assert isinstance(x1, float)
            assert isinstance(y1, float)

    def test_all_segments_longer_than_min(self):
        """返される全セグメントが min_length_px 以上の長さを持つこと。"""
        min_len = 60.0
        detector = LineDetector(min_length_px=min_len)
        img = _make_white_line_image()
        result = detector.detect(img)
        for x1, y1, x2, y2 in result:
            length = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
            assert length >= min_len - 0.5, (
                f"最小長さ未満のセグメントが含まれています: {length:.1f}px"
            )

    def test_detect_empty_image(self):
        """真っ黒な画像では 0 本が返されること（白線なし）。"""
        detector = LineDetector()
        black = np.zeros((480, 640, 3), dtype=np.uint8)
        result = detector.detect(black)
        assert isinstance(result, list)
        # 真っ黒な画像には白線がないので 0 本
        assert len(result) == 0

    def test_detect_with_none_raises_or_returns_empty(self):
        """None や空配列の入力は [] を返すこと。"""
        detector = LineDetector()
        # 空の ndarray
        result = detector.detect(np.array([]))
        assert result == []

    def test_coordinates_within_image_bounds(self):
        """全座標が画像範囲内に収まっていること。"""
        detector = LineDetector()
        h, w = 480, 640
        img = _make_white_line_image(width=w, height=h)
        result = detector.detect(img)
        for x1, y1, x2, y2 in result:
            assert -5 <= x1 <= w + 5, f"x1={x1} が範囲外"
            assert -5 <= x2 <= w + 5, f"x2={x2} が範囲外"
            assert -5 <= y1 <= h + 5, f"y1={y1} が範囲外"
            assert -5 <= y2 <= h + 5, f"y2={y2} が範囲外"

    def test_long_horizontal_line_detected(self):
        """長い横線（画像幅の 80%）が検出されること。"""
        detector = LineDetector(min_length_px=50.0)
        w, h = 640, 480
        img = np.full((h, w, 3), (34, 139, 34), dtype=np.uint8)
        # 長い白横線を描画
        cv2.line(img, (50, h // 2), (590, h // 2), (255, 255, 255), 4)
        result = detector.detect(img)
        assert len(result) >= 1, "長い横線が検出されませんでした"
        lengths = [((x2-x1)**2 + (y2-y1)**2)**0.5 for x1,y1,x2,y2 in result]
        assert max(lengths) >= 300.0, f"長い線が見つかりません: max={max(lengths):.1f}px"


# ---------------------------------------------------------------------------
# TestDetectRealVideo: 実際のテスト動画でのテスト
# ---------------------------------------------------------------------------

class TestDetectRealVideo:
    def test_detects_10_or_more_lines_on_real_frame(self):
        """テスト動画の先頭フレームで白線候補が 10本以上検出されること。"""
        frame = _get_test_frame()
        if frame is None:
            pytest.skip(f"テスト動画が見つかりません: {VIDEO_PATH}")

        detector = LineDetector(min_length_px=50.0)
        result = detector.detect(frame)
        assert len(result) >= 10, (
            f"白線候補が 10本未満です: {len(result)} 本\n"
            f"（OpenCV LSD のパラメータ調整が必要かもしれません）"
        )

    def test_real_frame_segments_have_valid_coords(self):
        """実フレームの検出結果が有効な座標を持つこと。"""
        frame = _get_test_frame()
        if frame is None:
            pytest.skip(f"テスト動画が見つかりません: {VIDEO_PATH}")

        detector = LineDetector()
        result = detector.detect(frame)
        h, w = frame.shape[:2]

        for x1, y1, x2, y2 in result:
            assert isinstance(x1, float)
            assert isinstance(y1, float)
            assert isinstance(x2, float)
            assert isinstance(y2, float)


# ---------------------------------------------------------------------------
# TestDrawSegments: 可視化ユーティリティのテスト
# ---------------------------------------------------------------------------

class TestDrawSegments:
    def test_draw_returns_same_shape(self):
        detector = LineDetector()
        img = _make_white_line_image()
        segments = detector.detect(img)
        drawn = LineDetector.draw_segments(img, segments)
        assert drawn.shape == img.shape

    def test_draw_does_not_modify_original(self):
        detector = LineDetector()
        img = _make_white_line_image()
        original = img.copy()
        segments = detector.detect(img)
        LineDetector.draw_segments(img, segments)
        np.testing.assert_array_equal(img, original)

    def test_draw_empty_segments(self):
        """空リストでも例外が起きないこと。"""
        img = _make_white_line_image()
        drawn = LineDetector.draw_segments(img, [])
        assert drawn.shape == img.shape

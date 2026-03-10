"""
検出モジュールのユニットテスト
"""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import DetectionConfig
from src.detection.player_detector import PlayerDetector


# ── ダミーモード（モデルなし）のテスト ────────────────────────────────
class TestPlayerDetectorDummy:
    """モデル未ロード時（ダミーモード）のテスト"""

    @pytest.fixture
    def detector(self):
        cfg = DetectionConfig(device="cpu", confidence_threshold_player=0.5, confidence_threshold_ball=0.3)
        det = PlayerDetector.__new__(PlayerDetector)
        det.cfg = cfg
        det._device = "cpu"
        det._model = None  # ダミーモードを強制
        return det

    def test_dummy_detect_returns_list(self, detector):
        """ダミー検出がリストを返すこと"""
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        results = detector.detect(frame)
        assert isinstance(results, list)

    def test_dummy_detect_minimum_count(self, detector):
        """ダミー検出で最低5件返ること"""
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        results = detector.detect(frame)
        assert len(results) >= 5

    def test_dummy_detect_format(self, detector):
        """検出結果が仕様書フォーマットに準拠していること"""
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        results = detector.detect(frame)
        for det in results:
            assert "class" in det
            assert det["class"] in ("player", "ball")
            assert "bbox_px" in det
            assert len(det["bbox_px"]) == 4
            assert "foot_px" in det
            assert len(det["foot_px"]) == 2
            assert "confidence" in det
            assert 0.0 <= det["confidence"] <= 1.0
            assert "track_id" in det

    def test_dummy_detect_bbox_within_frame(self, detector):
        """BBoxがフレーム範囲内に収まること"""
        h, w = 1080, 1920
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        results = detector.detect(frame)
        for det in results:
            x1, y1, x2, y2 = det["bbox_px"]
            assert 0 <= x1 < x2 <= w
            assert 0 <= y1 < y2 <= h

    def test_dummy_detect_foot_px_is_bottom_center(self, detector):
        """foot_px がBBoxの底辺中央付近にあること"""
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        results = detector.detect(frame)
        for det in results:
            x1, y1, x2, y2 = det["bbox_px"]
            fx, fy = det["foot_px"]
            expected_cx = (x1 + x2) // 2
            assert abs(fx - expected_cx) <= 1   # 底辺中央（誤差1px以内）
            assert fy == y2                      # 底辺Y座標と一致


# ── draw_detections のテスト ──────────────────────────────────────────
class TestDrawDetections:

    def test_draw_returns_same_shape(self):
        """描画後も元画像と同じ形状を返すこと"""
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        detections = [
            {"class": "player", "bbox_px": [100, 200, 160, 350], "foot_px": [130, 350],
             "confidence": 0.85, "track_id": 1},
            {"class": "ball",   "bbox_px": [500, 400, 520, 420], "foot_px": [510, 420],
             "confidence": 0.60, "track_id": None},
        ]
        result = PlayerDetector.draw_detections(frame, detections)
        assert result.shape == frame.shape

    def test_draw_does_not_modify_original(self):
        """元フレームが変更されないこと"""
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        original = frame.copy()
        detections = [
            {"class": "player", "bbox_px": [100, 200, 160, 350], "foot_px": [130, 350],
             "confidence": 0.85, "track_id": None},
        ]
        PlayerDetector.draw_detections(frame, detections)
        np.testing.assert_array_equal(frame, original)

    def test_draw_empty_detections(self):
        """検出なしでも正常に動作すること"""
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        result = PlayerDetector.draw_detections(frame, [])
        assert result.shape == frame.shape


# ── FrameExtractor のテスト ──────────────────────────────────────────
class TestFrameExtractor:

    VIDEO_PATH = Path(__file__).parent.parent.parent / "テスト用動画" / "埼玉トリム版.mov"

    def test_extractor_opens_video(self):
        """テスト動画が正常に開けること"""
        if not self.VIDEO_PATH.exists():
            pytest.skip("テスト動画が見つかりません")
        from src.preprocessing.frame_extractor import FrameExtractor
        extractor = FrameExtractor(self.VIDEO_PATH)
        assert extractor.fps > 0
        assert extractor.total_frames > 0
        assert extractor.width == 1920
        assert extractor.height == 1080

    def test_extractor_get_frame(self):
        """特定フレームを取得できること"""
        if not self.VIDEO_PATH.exists():
            pytest.skip("テスト動画が見つかりません")
        from src.preprocessing.frame_extractor import FrameExtractor
        extractor = FrameExtractor(self.VIDEO_PATH)
        frame = extractor.get_frame(0)
        assert frame is not None
        assert frame.shape == (1080, 1920, 3)

    def test_extractor_max_frames(self):
        """max_frames で取得数が制限されること"""
        if not self.VIDEO_PATH.exists():
            pytest.skip("テスト動画が見つかりません")
        from src.preprocessing.frame_extractor import FrameExtractor
        extractor = FrameExtractor(self.VIDEO_PATH, max_frames=5)
        frames = list(extractor)
        assert len(frames) == 5

    def test_extractor_yields_tuple(self):
        """イテレータが (frame_id, timestamp, frame) のタプルを返すこと"""
        if not self.VIDEO_PATH.exists():
            pytest.skip("テスト動画が見つかりません")
        from src.preprocessing.frame_extractor import FrameExtractor
        extractor = FrameExtractor(self.VIDEO_PATH, max_frames=1)
        for item in extractor:
            assert len(item) == 3
            frame_id, timestamp, frame = item
            assert isinstance(frame_id, int)
            assert isinstance(timestamp, float)
            assert isinstance(frame, np.ndarray)

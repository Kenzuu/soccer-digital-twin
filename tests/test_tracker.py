"""
tests/test_tracker.py
MultiObjectTracker（ByteTrack）のユニットテスト
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pytest

# プロジェクトルートを sys.path に追加
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import TrackingConfig
from src.detection.tracker import MultiObjectTracker, _box_iou


# ---------------------------------------------------------------------------
# ヘルパー
# ---------------------------------------------------------------------------

def _make_detection(
    bbox: list[float],
    cls: str = "player",
    confidence: float = 0.9,
    track_id=None,
) -> dict:
    x1, y1, x2, y2 = bbox
    return {
        "class": cls,
        "bbox_px": [x1, y1, x2, y2],
        "foot_px": [(x1 + x2) / 2, y2],
        "confidence": confidence,
        "track_id": track_id,
        "pitch_m": None,
    }


def _make_frame_detections(n: int = 3, offset: float = 0.0) -> list[dict]:
    """n 人の選手を横に並べたダミー検出リストを生成する。"""
    dets = []
    for i in range(n):
        x1 = 100.0 + i * 150.0 + offset
        y1 = 100.0
        x2 = x1 + 80.0
        y2 = 200.0
        dets.append(_make_detection([x1, y1, x2, y2]))
    return dets


cfg = TrackingConfig()


# ---------------------------------------------------------------------------
# TestBoxIou: IoU ユーティリティ
# ---------------------------------------------------------------------------

class TestBoxIou:
    def test_identical_boxes_iou_is_one(self):
        box = np.array([0.0, 0.0, 100.0, 100.0])
        assert _box_iou(box, box) == pytest.approx(1.0)

    def test_non_overlapping_boxes_iou_is_zero(self):
        a = np.array([0.0, 0.0, 50.0, 50.0])
        b = np.array([100.0, 100.0, 200.0, 200.0])
        assert _box_iou(a, b) == pytest.approx(0.0)

    def test_partial_overlap(self):
        a = np.array([0.0, 0.0, 100.0, 100.0])
        b = np.array([50.0, 0.0, 150.0, 100.0])
        iou = _box_iou(a, b)
        # 重なり面積 = 50×100 = 5000, 合計面積 = 10000+10000-5000 = 15000
        assert iou == pytest.approx(5000.0 / 15000.0, rel=1e-4)


# ---------------------------------------------------------------------------
# TestMultiObjectTrackerInit: 初期化テスト
# ---------------------------------------------------------------------------

class TestMultiObjectTrackerInit:
    def test_init_succeeds(self):
        tracker = MultiObjectTracker(cfg)
        assert tracker is not None

    def test_is_available_when_supervision_present(self):
        """supervision がインストール済みで ByteTrack クラスが存在すれば is_available=True。"""
        try:
            import supervision as sv
            _ = sv.ByteTrack  # クラスの存在を確認
            tracker = MultiObjectTracker(cfg)
            assert tracker.is_available is True
        except (ImportError, AttributeError):
            pytest.skip("supervision.ByteTrack が利用できません")

    def test_update_with_empty_returns_empty(self):
        tracker = MultiObjectTracker(cfg)
        result = tracker.update([])
        assert result == []


# ---------------------------------------------------------------------------
# TestMultiObjectTrackerUpdate: 更新テスト
# ---------------------------------------------------------------------------

class TestMultiObjectTrackerUpdate:
    def test_update_returns_list(self):
        tracker = MultiObjectTracker(cfg)
        dets = _make_frame_detections(3)
        result = tracker.update(dets)
        assert isinstance(result, list)
        assert len(result) == 3

    def test_all_detections_have_track_id(self):
        """更新後は全検出に track_id が付与されていること（None 以外）。"""
        tracker = MultiObjectTracker(cfg)
        dets = _make_frame_detections(3)
        result = tracker.update(dets)
        for det in result:
            assert det["track_id"] is not None, (
                f"track_id が None のまま: {det}"
            )

    def test_track_ids_are_integers(self):
        tracker = MultiObjectTracker(cfg)
        dets = _make_frame_detections(4)
        result = tracker.update(dets)
        for det in result:
            if det["track_id"] is not None:
                assert isinstance(det["track_id"], int)

    def test_track_ids_are_unique_within_frame(self):
        """同一フレーム内の track_id は重複しないこと。"""
        tracker = MultiObjectTracker(cfg)
        dets = _make_frame_detections(5)
        result = tracker.update(dets)
        ids = [det["track_id"] for det in result if det["track_id"] is not None]
        assert len(ids) == len(set(ids)), f"重複する track_id が存在: {ids}"

    def test_original_fields_preserved(self):
        """更新後も class, bbox_px, foot_px, confidence が保持されること。"""
        tracker = MultiObjectTracker(cfg)
        dets = _make_frame_detections(2)
        result = tracker.update(dets)
        for orig, res in zip(dets, result):
            assert res["class"] == orig["class"]
            assert res["bbox_px"] == orig["bbox_px"]
            assert res["foot_px"] == orig["foot_px"]
            assert res["confidence"] == orig["confidence"]

    def test_ids_consistent_across_frames(self):
        """連続フレームで同一オブジェクトに同じ track_id が付与されること。

        ByteTrack が利用可能な場合のみ実行する。
        選手の位置をわずかにずらして（現実的な動き）2フレーム処理し、
        ID が維持されることを確認する。
        """
        tracker = MultiObjectTracker(cfg)

        if not tracker.is_available:
            pytest.skip("ByteTrack が利用できないため ID 継続性テストをスキップ")

        # フレーム 1
        dets1 = _make_frame_detections(3, offset=0.0)
        result1 = tracker.update(dets1)
        ids1 = {det["track_id"] for det in result1 if det["track_id"] is not None}

        # フレーム 2（位置をわずかにずらす = 現実的な移動）
        dets2 = _make_frame_detections(3, offset=5.0)
        result2 = tracker.update(dets2)
        ids2 = {det["track_id"] for det in result2 if det["track_id"] is not None}

        # フレーム 1 で付与された ID がフレーム 2 でも維持されていること
        assert len(ids1 & ids2) >= 1, (
            f"連続フレームで track_id が維持されていません: {ids1} vs {ids2}"
        )

    def test_ball_detection_gets_track_id(self):
        """ボール検出にも track_id が付与されること。"""
        tracker = MultiObjectTracker(cfg)
        ball = [_make_detection([500.0, 300.0, 530.0, 330.0], cls="ball", confidence=0.75)]
        result = tracker.update(ball)
        assert len(result) == 1
        assert result[0]["class"] == "ball"
        assert result[0]["track_id"] is not None

    def test_mixed_player_and_ball(self):
        """選手とボールが混在しても正しく処理されること。"""
        tracker = MultiObjectTracker(cfg)
        dets = _make_frame_detections(3)  # 選手3名
        dets.append(_make_detection([500.0, 400.0, 525.0, 425.0], cls="ball"))
        result = tracker.update(dets)
        assert len(result) == 4
        players = [d for d in result if d["class"] == "player"]
        balls = [d for d in result if d["class"] == "ball"]
        assert len(players) == 3
        assert len(balls) == 1


# ---------------------------------------------------------------------------
# TestMultiObjectTrackerReset: リセットテスト
# ---------------------------------------------------------------------------

class TestMultiObjectTrackerReset:
    def test_reset_does_not_raise(self):
        tracker = MultiObjectTracker(cfg)
        tracker.update(_make_frame_detections(2))
        tracker.reset()  # 例外が起きなければ OK


# ---------------------------------------------------------------------------
# TestFallbackMode: ByteTracker 未使用時のフォールバック
# ---------------------------------------------------------------------------

class TestFallbackMode:
    def test_simple_id_assign_increments(self):
        """フォールバックモードでは連番 ID が付与されること。"""
        tracker = MultiObjectTracker(cfg)
        tracker._available = False  # フォールバックを強制
        tracker._tracker = None

        dets = _make_frame_detections(3)
        result = tracker.update(dets)
        ids = [det["track_id"] for det in result]
        # track_id は正の整数で、かつ重複しない
        assert all(isinstance(i, int) for i in ids)
        assert len(set(ids)) == len(ids)

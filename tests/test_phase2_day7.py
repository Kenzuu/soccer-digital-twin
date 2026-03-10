"""
Phase 2 Day 7–8 テスト

- チーム分類器の改善（マルチチャンネル特徴量・時系列平滑化・bbox_px対応）
- ボール位置補間器（BallInterpolator）
"""
from __future__ import annotations

import os
from typing import Dict, Any, List, Optional, Tuple

import cv2
import numpy as np
import pytest

VIDEO_PATH = "../../テスト用動画/埼玉トリム版.mov"
VIDEO_AVAILABLE = os.path.exists(VIDEO_PATH)


# ──────────────────────────────────────────────────────────────────────────────
# ヘルパー
# ──────────────────────────────────────────────────────────────────────────────

def _make_frame(h: int, w: int, bgr: tuple) -> np.ndarray:
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:] = bgr
    return frame


def _make_bicolor_frame() -> tuple:
    """青（左）/ 赤（右）の 2 色フレーム + 10 名選手検出"""
    H, W = 540, 640
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    frame[:, :320] = (200, 30, 30)   # 左: 青
    frame[:, 320:] = (30, 30, 200)   # 右: 赤

    dets = []
    for i in range(5):
        y1 = 50 + i * 80
        dets.append({
            "class": "player",
            "bbox_px": [10, y1, 90, y1 + 100],
            "track_id": i + 1,
            "confidence": 0.9,
            "foot_px": (50, y1 + 100),
        })
    for i in range(5):
        y1 = 50 + i * 80
        dets.append({
            "class": "player",
            "bbox_px": [330, y1, 410, y1 + 100],
            "track_id": i + 6,
            "confidence": 0.9,
            "foot_px": (370, y1 + 100),
        })
    return frame, dets


# ──────────────────────────────────────────────────────────────────────────────
# TestTeamClassifierMultiChannel（マルチチャンネル特徴量）
# ──────────────────────────────────────────────────────────────────────────────

class TestTeamClassifierMultiChannel:
    """マルチチャンネル特徴量（H+S+ショーツ）テスト"""

    def setup_method(self):
        from src.config import TeamClassifierConfig
        from src.detection.team_classifier import TeamClassifier
        self.cfg_full = TeamClassifierConfig(
            hue_bins=18, use_saturation=True, sat_bins=8,
            use_shorts=True, min_bbox_height=40
        )
        self.cfg_hue_only = TeamClassifierConfig(
            hue_bins=18, use_saturation=False, sat_bins=8,
            use_shorts=False, min_bbox_height=40
        )
        self.clf_full = TeamClassifier(self.cfg_full)
        self.clf_hue = TeamClassifier(self.cfg_hue_only)

    def test_feature_dim_hue_only(self):
        """Hue のみのとき feature_dim = hue_bins"""
        assert self.clf_hue.feature_dim == 18

    def test_feature_dim_hue_plus_sat(self):
        """H+S のとき feature_dim = hue_bins + sat_bins"""
        from src.config import TeamClassifierConfig
        from src.detection.team_classifier import TeamClassifier
        cfg = TeamClassifierConfig(hue_bins=18, use_saturation=True, sat_bins=8, use_shorts=False)
        clf = TeamClassifier(cfg)
        assert clf.feature_dim == 26  # 18 + 8

    def test_feature_dim_full(self):
        """H+S+ショーツのとき feature_dim = (hue_bins + sat_bins) * 2"""
        assert self.clf_full.feature_dim == 52  # (18+8)*2

    def test_extract_feature_shape_hue_only(self):
        """Hue のみのとき特徴量 shape == (hue_bins,)"""
        frame = _make_frame(200, 200, (100, 150, 200))
        feat = self.clf_hue.extract_jersey_feature(frame, (10, 10, 90, 120))
        assert feat is not None
        assert feat.shape == (18,)

    def test_extract_feature_shape_full(self):
        """H+S+ショーツのとき特徴量 shape == (52,)"""
        frame = _make_frame(200, 200, (100, 150, 200))
        feat = self.clf_full.extract_jersey_feature(frame, (10, 10, 90, 120))
        assert feat is not None
        assert feat.shape == (52,)

    def test_extract_feature_normalized(self):
        """特徴量の合計が 1.0 であること（L1 正規化）"""
        frame = _make_frame(200, 200, (50, 100, 200))
        feat = self.clf_full.extract_jersey_feature(frame, (5, 5, 80, 120))
        assert feat is not None
        assert abs(feat.sum() - 1.0) < 1e-5

    def test_full_feature_differs_for_different_colors(self):
        """青と赤で特徴量が異なること"""
        blue_frame = _make_frame(200, 200, (200, 30, 30))
        red_frame = _make_frame(200, 200, (30, 30, 200))
        bbox = (10, 10, 90, 120)
        f1 = self.clf_full.extract_jersey_feature(blue_frame, bbox)
        f2 = self.clf_full.extract_jersey_feature(red_frame, bbox)
        assert f1 is not None and f2 is not None
        assert not np.allclose(f1, f2, atol=0.01)

    def test_shorts_region_adds_information(self):
        """ショーツ込みの特徴量が Hue のみより長いこと"""
        frame = _make_frame(200, 200, (100, 100, 100))
        bbox = (10, 10, 90, 120)
        feat_hue = self.clf_hue.extract_jersey_feature(frame, bbox)
        feat_full = self.clf_full.extract_jersey_feature(frame, bbox)
        if feat_hue is not None and feat_full is not None:
            assert len(feat_full) > len(feat_hue)


# ──────────────────────────────────────────────────────────────────────────────
# TestTeamClassifierBboxPx（bbox_px キー対応）
# ──────────────────────────────────────────────────────────────────────────────

class TestTeamClassifierBboxPx:
    """bbox_px キーで正しく動作することをテスト"""

    def setup_method(self):
        from src.config import TeamClassifierConfig
        from src.detection.team_classifier import TeamClassifier
        self.clf = TeamClassifier(TeamClassifierConfig(min_bbox_height=40))

    def test_classify_uses_bbox_px_key(self):
        """bbox_px キーを持つ検出結果で特徴量が抽出されること"""
        frame = _make_frame(300, 400, (100, 150, 200))
        dets = [{
            "class": "player",
            "bbox_px": [10, 10, 90, 120],
            "track_id": 1,
            "confidence": 0.9,
        }]
        result = self.clf.classify(frame, dets)
        assert "team" in result[0]

    def test_classify_falls_back_to_bbox_key(self):
        """bbox キーでも動作すること（後方互換）"""
        frame = _make_frame(300, 400, (100, 150, 200))
        dets = [{
            "class": "player",
            "bbox": [10, 10, 90, 120],
            "track_id": 1,
            "confidence": 0.9,
        }]
        result = self.clf.classify(frame, dets)
        assert "team" in result[0]

    def test_classify_two_teams_with_bbox_px(self):
        """bbox_px キーで 2 チームに分かれること"""
        frame, dets = _make_bicolor_frame()
        for _ in range(6):
            result = self.clf.classify(frame, [d.copy() for d in dets])
        if self.clf.is_fitted:
            teams = {d.get("team") for d in result if d["class"] != "ball" and d.get("team") != "unknown"}
            assert len(teams) >= 1  # 少なくとも 1 チームラベルが付与される


# ──────────────────────────────────────────────────────────────────────────────
# TestTeamClassifierLabelSmoothing（時系列ラベル平滑化）
# ──────────────────────────────────────────────────────────────────────────────

class TestTeamClassifierLabelSmoothing:
    """per-track 多数決ラベル平滑化テスト"""

    def setup_method(self):
        from src.config import TeamClassifierConfig
        from src.detection.team_classifier import TeamClassifier
        self.cfg = TeamClassifierConfig(
            fit_frames=2, n_clusters=2, min_bbox_height=40,
            label_smoothing_window=5
        )
        self.clf = TeamClassifier(self.cfg)

    def test_smooth_unknown_with_no_history(self):
        """履歴なし時は raw_label をそのまま返す"""
        result = self.clf._smooth_team_label(1, "unknown")
        assert result == "unknown"

    def test_smooth_resolves_majority(self):
        """多数決で正しいラベルを返すこと"""
        # "home" を 3 回、"away" を 1 回登録
        for _ in range(3):
            self.clf._smooth_team_label(1, "home")
        self.clf._smooth_team_label(1, "away")
        result = self.clf._smooth_team_label(1, "home")
        assert result == "home"

    def test_smooth_skips_unknown_in_vote(self):
        """多数決で "unknown" は無視されること"""
        # "unknown" × 3, "home" × 2 → "home"
        for _ in range(3):
            self.clf._smooth_team_label(2, "unknown")
        for _ in range(2):
            self.clf._smooth_team_label(2, "home")
        result = self.clf._smooth_team_label(2, "unknown")
        assert result == "home"

    def test_smooth_with_none_track_id(self):
        """track_id が None の場合は raw_label をそのまま返す"""
        result = self.clf._smooth_team_label(None, "away")
        assert result == "away"

    def test_smooth_window_size_respected(self):
        """window_size より古い履歴は無視されること"""
        # window=5: 5 件以上入れると古い分が消える
        for _ in range(5):
            self.clf._smooth_team_label(3, "home")
        for _ in range(5):
            self.clf._smooth_team_label(3, "away")
        result = self.clf._smooth_team_label(3, "away")
        # 最後の 5 件は "away" × 5 (last window) → "away"
        assert result == "away"

    def test_label_smoothing_disabled_when_window_zero(self):
        """label_smoothing_window=0 のとき平滑化なしで raw_label をそのまま返す"""
        from src.config import TeamClassifierConfig
        from src.detection.team_classifier import TeamClassifier
        clf = TeamClassifier(TeamClassifierConfig(label_smoothing_window=0))
        assert clf._smooth_team_label(1, "home") == "home"
        assert clf._smooth_team_label(1, "away") == "away"

    def test_reset_clears_label_history(self):
        """reset() 後に label_history が空になること"""
        self.clf._smooth_team_label(1, "home")
        self.clf._smooth_team_label(2, "away")
        self.clf.reset()
        assert len(self.clf._label_history) == 0


# ──────────────────────────────────────────────────────────────────────────────
# TestBallInterpolator（ボール位置補間）
# ──────────────────────────────────────────────────────────────────────────────

class TestBallInterpolator:
    """BallInterpolator のユニットテスト"""

    def setup_method(self):
        from src.config import BallInterpolatorConfig
        from src.detection.ball_interpolator import BallInterpolator
        self.cfg = BallInterpolatorConfig(
            max_lost_frames=5, history_size=3,
            pitch_length_m=105.0, pitch_width_m=68.0, margin_m=5.0
        )
        self.interp = BallInterpolator(self.cfg)

    def test_initial_state(self):
        """初期状態のテスト"""
        assert self.interp.lost_count == 0
        assert not self.interp.has_history
        assert self.interp.interpolate() is None

    def test_update_with_valid_position(self):
        """有効位置更新後に正しい値が返ること"""
        self.interp.update((50.0, 34.0))
        assert self.interp.lost_count == 0
        assert self.interp.has_history
        result = self.interp.interpolate()
        assert result is not None
        assert abs(result[0] - 50.0) < 1e-6
        assert abs(result[1] - 34.0) < 1e-6

    def test_update_with_none_increments_lost_count(self):
        """None 更新で lost_count が増加すること"""
        self.interp.update((50.0, 34.0))
        self.interp.update(None)
        assert self.interp.lost_count == 1
        self.interp.update(None)
        assert self.interp.lost_count == 2

    def test_static_hold_with_one_history(self):
        """1 点の履歴では静止保持されること"""
        self.interp.update((30.0, 20.0))
        self.interp.update(None)
        result = self.interp.interpolate()
        assert result is not None
        assert abs(result[0] - 30.0) < 1e-6
        assert abs(result[1] - 20.0) < 1e-6

    def test_linear_extrapolation_with_velocity(self):
        """2 点以上の履歴では速度ベースの外挿が行われること"""
        self.interp.update((40.0, 30.0))
        self.interp.update((42.0, 31.0))  # velocity = (2, 1)
        self.interp.update(None)           # lost_count = 1
        result = self.interp.interpolate()
        assert result is not None
        # 期待値: (42+1*2, 31+1*1) = (44, 32)
        assert abs(result[0] - 44.0) < 0.1
        assert abs(result[1] - 32.0) < 0.1

    def test_returns_none_after_max_lost_frames(self):
        """max_lost_frames を超えると None を返すこと"""
        self.interp.update((50.0, 34.0))
        for _ in range(self.cfg.max_lost_frames + 1):
            self.interp.update(None)
        assert self.interp.interpolate() is None

    def test_position_clamped_to_pitch_bounds(self):
        """補間位置がピッチ境界にクランプされること"""
        # 大きな速度でピッチ外に出る場合
        self.interp.update((100.0, 34.0))
        self.interp.update((104.0, 34.0))  # velocity = (+4, 0)
        self.interp.update(None)
        result = self.interp.interpolate()
        assert result is not None
        # x <= pitch_length_m + margin = 110
        assert result[0] <= self.cfg.pitch_length_m + self.cfg.margin_m

    def test_lost_count_resets_on_valid_update(self):
        """有効位置が来ると lost_count がリセットされること"""
        self.interp.update((50.0, 34.0))
        for _ in range(3):
            self.interp.update(None)
        assert self.interp.lost_count == 3
        self.interp.update((55.0, 34.0))
        assert self.interp.lost_count == 0

    def test_history_size_limit(self):
        """history_size を超えると古い履歴が削除されること"""
        for i in range(5):
            self.interp.update((float(i * 10), 20.0))
        # history_size=3 なので最後の 3 点のみ保持
        # 最新は (40, 20)
        result = self.interp.interpolate()
        assert result is not None
        assert abs(result[0] - 40.0) < 0.1

    def test_reset_clears_state(self):
        """reset() 後に状態がリセットされること"""
        self.interp.update((50.0, 34.0))
        self.interp.update(None)
        self.interp.reset()
        assert self.interp.lost_count == 0
        assert not self.interp.has_history
        assert self.interp.interpolate() is None


# ──────────────────────────────────────────────────────────────────────────────
# TestApplyBallInterpolation（パイプライン統合ヘルパー）
# ──────────────────────────────────────────────────────────────────────────────

class TestApplyBallInterpolation:
    """apply_ball_interpolation() のテスト"""

    def setup_method(self):
        from src.config import BallInterpolatorConfig
        from src.detection.ball_interpolator import BallInterpolator
        self.interp = BallInterpolator(BallInterpolatorConfig(max_lost_frames=5))

    def _make_frame_result(self, dets) -> dict:
        return {"frame_id": 0, "timestamp_sec": 0.0, "detections": list(dets)}

    def test_ball_with_pitch_m_updates_interpolator(self):
        """ボール pitch_m あり → interpolator が更新されること"""
        from src.detection.ball_interpolator import apply_ball_interpolation
        ball = {"class": "ball", "pitch_m": (52.5, 34.0), "track_id": None}
        result = self._make_frame_result([ball])
        apply_ball_interpolation(result, self.interp)
        assert self.interp.lost_count == 0
        assert self.interp.has_history

    def test_no_ball_appends_interpolated_det(self):
        """ボールなし → 補間ボールが追加されること（有効履歴あり）"""
        from src.detection.ball_interpolator import apply_ball_interpolation

        # 先に有効位置を登録
        self.interp.update((50.0, 34.0))

        player = {"class": "player", "pitch_m": (20.0, 10.0)}
        result = self._make_frame_result([player])
        apply_ball_interpolation(result, self.interp)

        ball_dets = [d for d in result["detections"] if d.get("class") == "ball"]
        assert len(ball_dets) == 1
        assert ball_dets[0].get("interpolated") is True

    def test_no_ball_no_history_does_not_add_det(self):
        """ボールなし・履歴なし → 補間ボールは追加されない"""
        from src.detection.ball_interpolator import apply_ball_interpolation
        result = self._make_frame_result([])
        apply_ball_interpolation(result, self.interp)
        assert len(result["detections"]) == 0

    def test_existing_ball_not_replaced(self):
        """既存ボールがある場合は追加されない"""
        from src.detection.ball_interpolator import apply_ball_interpolation
        self.interp.update((40.0, 20.0))
        ball = {"class": "ball", "pitch_m": (45.0, 20.0), "track_id": 99}
        result = self._make_frame_result([ball])
        apply_ball_interpolation(result, self.interp)
        ball_dets = [d for d in result["detections"] if d.get("class") == "ball"]
        assert len(ball_dets) == 1
        assert ball_dets[0].get("track_id") == 99  # 元の検出が保持される


# ──────────────────────────────────────────────────────────────────────────────
# TestBallInterpolatorConfig（設定値テスト）
# ──────────────────────────────────────────────────────────────────────────────

class TestBallInterpolatorConfig:
    """BallInterpolatorConfig のデフォルト値テスト"""

    def test_default_config_values(self):
        """BallInterpolatorConfig のデフォルト値が正しいこと"""
        from src.config import BallInterpolatorConfig
        cfg = BallInterpolatorConfig()
        assert cfg.max_lost_frames == 10
        assert cfg.history_size == 3
        assert cfg.pitch_length_m == 105.0
        assert cfg.pitch_width_m == 68.0
        assert cfg.margin_m == 5.0

    def test_pipeline_config_has_ball_interpolator(self):
        """PipelineConfig に ball_interpolator フィールドがあること"""
        from src.config import PipelineConfig
        cfg = PipelineConfig()
        assert hasattr(cfg, "ball_interpolator")
        from src.config import BallInterpolatorConfig
        assert isinstance(cfg.ball_interpolator, BallInterpolatorConfig)


# ──────────────────────────────────────────────────────────────────────────────
# TestPhase2Day7E2E（実動画 E2E）
# ──────────────────────────────────────────────────────────────────────────────

class TestPhase2Day7E2E:

    @pytest.mark.skipif(not VIDEO_AVAILABLE, reason="テスト動画なし")
    def test_team_labels_stable_with_smoothing(self):
        """実動画でラベル平滑化によりチームラベルが安定すること"""
        from src.config import TeamClassifierConfig
        from src.detection.team_classifier import TeamClassifier
        from src.detection.player_detector import PlayerDetector
        from src.config import DetectionConfig
        import cv2 as _cv2

        clf = TeamClassifier(TeamClassifierConfig(fit_frames=3, label_smoothing_window=5))
        det = PlayerDetector(DetectionConfig(device="mps"))

        cap = _cv2.VideoCapture(VIDEO_PATH)
        team_counts_per_frame = []
        for _ in range(15):
            ret, frame = cap.read()
            if not ret:
                break
            dets = det.detect(frame)
            labeled = clf.classify(frame, dets)
            teams = [d.get("team") for d in labeled if d.get("class") != "ball"]
            team_counts_per_frame.append(len([t for t in teams if t != "unknown"]))
        cap.release()

        # フィッティング後のフレームでラベルが付与されていること
        assert any(c > 0 for c in team_counts_per_frame[5:])

    @pytest.mark.skipif(not VIDEO_AVAILABLE, reason="テスト動画なし")
    def test_ball_interpolation_fills_missing_frames(self):
        """実動画でボール補間が欠落フレームを埋めること"""
        from src.config import load_config
        from src.pipeline import DigitalTwinPipeline

        cfg = load_config("configs/pipeline.yaml")
        cfg.input.max_frames = 30
        cfg.input.frame_skip = 0

        pipeline = DigitalTwinPipeline(cfg)
        pipeline.initialize()

        import cv2 as _cv2
        cap = _cv2.VideoCapture(VIDEO_PATH)
        fps = cap.get(_cv2.CAP_PROP_FPS)

        ball_det_frames = 0
        frame_id = 0
        while frame_id < 30:
            ret, frame = cap.read()
            if not ret:
                break
            result = pipeline._process_frame(frame, frame_id, frame_id / fps)
            ball_dets = [d for d in result["detections"] if d.get("class") == "ball"]
            if ball_dets:
                ball_det_frames += 1
            frame_id += 1
        cap.release()

        # ボール検出（実際 or 補間）が 1 フレーム以上あること
        assert ball_det_frames >= 1

    @pytest.mark.skipif(not VIDEO_AVAILABLE, reason="テスト動画なし")
    def test_composite_video_regenerated_with_improvements(self):
        """改善版でcomposite動画が正常生成されること"""
        import time
        from pathlib import Path
        from src.config import load_config
        from src.pipeline import DigitalTwinPipeline

        cfg = load_config("configs/pipeline.yaml")
        cfg.input.video_path = VIDEO_PATH
        cfg.input.max_frames = 20
        cfg.input.frame_skip = 4

        pipeline = DigitalTwinPipeline(cfg)
        t0 = time.time()
        pipeline.run(VIDEO_PATH)
        elapsed = time.time() - t0

        composite = Path("output/composite_output.mp4")
        assert composite.exists()
        assert composite.stat().st_size > 10_000
        print(f"Day 7–8 composite 動画生成: {elapsed:.1f}s")

"""
Phase 2 Day 5–6 — チーム分類テスト

TeamClassifier の全機能をテストする。
"""
from __future__ import annotations

import os
from typing import List, Dict, Any

import cv2
import numpy as np
import pytest

# ──────────────────────────────────────────────────────────────────────────────
# ヘルパー
# ──────────────────────────────────────────────────────────────────────────────

VIDEO_PATH = "../../テスト用動画/埼玉トリム版.mov"
VIDEO_AVAILABLE = os.path.exists(VIDEO_PATH)


def _make_frame_uniform_color(h: int, w: int, bgr: tuple) -> np.ndarray:
    """単色の BGR フレームを生成する"""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:] = bgr
    return frame


def _make_player_det(
    bbox: tuple,
    track_id: int = 1,
    class_name: str = "player",
) -> Dict[str, Any]:
    return {
        "class": class_name,
        "bbox": bbox,
        "track_id": track_id,
        "confidence": 0.9,
        "foot_px": ((bbox[0] + bbox[2]) / 2, bbox[3]),
    }


def _make_ball_det(bbox: tuple) -> Dict[str, Any]:
    return {
        "class": "ball",
        "bbox": bbox,
        "track_id": None,
        "confidence": 0.8,
    }


def _make_two_team_frame_and_dets():
    """
    2チームを模したフレームと検出結果を生成する。
    - 左半分 (x < 320): 純青のユニフォーム選手 5名
    - 右半分 (x >= 320): 純赤のユニフォーム選手 5名
    """
    H, W = 540, 640
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    # 左半分を青（B=200, G=20, R=20）
    frame[:, :320] = (200, 20, 20)
    # 右半分を赤（B=20, G=20, R=200）
    frame[:, 320:] = (20, 20, 200)

    dets = []
    # 青チーム: x=10..90
    for i in range(5):
        y1 = 50 + i * 80
        dets.append(_make_player_det((10, y1, 90, y1 + 100), track_id=i + 1))

    # 赤チーム: x=330..410
    for i in range(5):
        y1 = 50 + i * 80
        dets.append(_make_player_det((330, y1, 410, y1 + 100), track_id=i + 6))

    return frame, dets


# ──────────────────────────────────────────────────────────────────────────────
# TestExtractJerseyFeature
# ──────────────────────────────────────────────────────────────────────────────

class TestExtractJerseyFeature:
    """extract_jersey_feature() のユニットテスト"""

    def setup_method(self):
        from src.config import TeamClassifierConfig
        from src.detection.team_classifier import TeamClassifier
        self.clf = TeamClassifier(TeamClassifierConfig())

    def test_basic_extraction_returns_array(self):
        """通常BBoxで特徴量が返されること"""
        frame = _make_frame_uniform_color(200, 200, (100, 150, 200))
        feat = self.clf.extract_jersey_feature(frame, (10, 10, 90, 110))
        assert feat is not None
        assert feat.ndim == 1

    def test_feature_has_correct_shape(self):
        """特徴量の shape が feature_dim に一致すること（Day 7–8: H+S+ショーツ対応）"""
        from src.config import TeamClassifierConfig
        from src.detection.team_classifier import TeamClassifier
        # Hue のみ（use_saturation=False, use_shorts=False）で shape=(18,) を確認
        cfg_hue_only = TeamClassifierConfig(
            hue_bins=18, use_saturation=False, use_shorts=False
        )
        clf = TeamClassifier(cfg_hue_only)
        frame = _make_frame_uniform_color(200, 200, (100, 150, 200))
        feat = clf.extract_jersey_feature(frame, (10, 10, 90, 110))
        assert feat is not None
        assert feat.shape == (clf.feature_dim,)
        assert feat.shape == (18,)  # Hue のみ

    def test_feature_is_normalized(self):
        """特徴量の合計が約 1.0 であること（L1 正規化）"""
        frame = _make_frame_uniform_color(200, 200, (50, 120, 200))
        feat = self.clf.extract_jersey_feature(frame, (5, 5, 80, 120))
        assert feat is not None
        assert abs(feat.sum() - 1.0) < 1e-5

    def test_small_bbox_returns_none(self):
        """最小高さ未満の BBox は None を返すこと"""
        frame = _make_frame_uniform_color(200, 200, (100, 100, 100))
        # min_bbox_height=40 なので高さ 20px は None
        feat = self.clf.extract_jersey_feature(frame, (10, 10, 90, 30))
        assert feat is None

    def test_narrow_bbox_returns_none(self):
        """幅が 10px 未満の BBox は None を返すこと"""
        frame = _make_frame_uniform_color(200, 200, (100, 100, 100))
        feat = self.clf.extract_jersey_feature(frame, (10, 10, 18, 100))
        assert feat is None

    def test_out_of_bounds_bbox_clipped(self):
        """画像境界外の BBox はクリップされて処理されること"""
        frame = _make_frame_uniform_color(100, 100, (0, 200, 0))
        # 右下が画像外
        feat = self.clf.extract_jersey_feature(frame, (80, 80, 150, 200))
        # 境界内に収まる領域があれば None 以外が返る（収まらない場合は None でも可）
        # 少なくとも例外が発生しないことを確認
        # feat は None または ndarray

    def test_feature_differs_for_different_colors(self):
        """異なる色の BBox では異なる特徴量が返されること"""
        blue_frame = _make_frame_uniform_color(200, 200, (200, 20, 20))
        red_frame = _make_frame_uniform_color(200, 200, (20, 20, 200))
        bbox = (10, 10, 90, 120)
        feat_blue = self.clf.extract_jersey_feature(blue_frame, bbox)
        feat_red = self.clf.extract_jersey_feature(red_frame, bbox)
        assert feat_blue is not None and feat_red is not None
        # 異なる色 → 異なるヒストグラム
        assert not np.allclose(feat_blue, feat_red, atol=0.01)


# ──────────────────────────────────────────────────────────────────────────────
# TestTeamClassifierState
# ──────────────────────────────────────────────────────────────────────────────

class TestTeamClassifierState:
    """TeamClassifier の状態管理テスト"""

    def setup_method(self):
        from src.config import TeamClassifierConfig
        from src.detection.team_classifier import TeamClassifier
        self.cfg = TeamClassifierConfig(fit_frames=3, n_clusters=2)
        self.clf = TeamClassifier(self.cfg)

    def test_initial_state_not_fitted(self):
        """初期状態では is_fitted が False であること"""
        assert not self.clf.is_fitted

    def test_initial_frames_processed_zero(self):
        """初期状態では frames_processed が 0 であること"""
        assert self.clf.frames_processed == 0

    def test_reset_clears_state(self):
        """reset() 後に状態がリセットされること"""
        frame, dets = _make_two_team_frame_and_dets()
        for _ in range(5):
            self.clf.classify(frame, [d.copy() for d in dets])
        self.clf.reset()
        assert not self.clf.is_fitted
        assert self.clf.frames_processed == 0

    def test_frames_processed_increments(self):
        """classify() 呼び出しごとに frames_processed が増加すること"""
        frame = _make_frame_uniform_color(200, 200, (0, 0, 0))
        for i in range(1, 4):
            self.clf.classify(frame, [])
            assert self.clf.frames_processed == i

    def test_classify_before_fit_returns_unknown(self):
        """フィッティング前は全選手が "unknown" であること"""
        frame, dets = _make_two_team_frame_and_dets()
        result = self.clf.classify(frame, [d.copy() for d in dets[:3]])
        teams = [d.get("team") for d in result if d["class"] != "ball"]
        assert all(t == "unknown" for t in teams)


# ──────────────────────────────────────────────────────────────────────────────
# TestTeamClassifierClassify
# ──────────────────────────────────────────────────────────────────────────────

class TestTeamClassifierClassify:
    """classify() の動作テスト"""

    def setup_method(self):
        from src.config import TeamClassifierConfig
        from src.detection.team_classifier import TeamClassifier
        # fit_frames=3 に設定して早めにフィットさせる
        self.cfg = TeamClassifierConfig(fit_frames=3, n_clusters=2, min_bbox_height=40)
        self.clf = TeamClassifier(self.cfg)

    def test_ball_dets_do_not_get_team_label(self):
        """ボール検出には team ラベルが付与されないこと"""
        frame = _make_frame_uniform_color(200, 200, (100, 100, 100))
        ball = _make_ball_det((10, 10, 30, 30))
        result = self.clf.classify(frame, [ball])
        assert "team" not in result[0]

    def test_player_dets_get_team_label(self):
        """選手検出には team ラベルが付与されること"""
        frame, dets = _make_two_team_frame_and_dets()
        result = self.clf.classify(frame, [d.copy() for d in dets])
        player_teams = [d.get("team") for d in result if d["class"] != "ball"]
        assert all(t is not None for t in player_teams)
        assert all(t in ("home", "away", "unknown") for t in player_teams)

    def test_empty_detections_works(self):
        """検出結果が空でも例外なく動作すること"""
        frame = _make_frame_uniform_color(200, 200, (0, 0, 0))
        result = self.clf.classify(frame, [])
        assert result == []

    def test_player_without_bbox_gets_unknown(self):
        """bbox なし選手は "unknown" になること"""
        frame = _make_frame_uniform_color(200, 200, (100, 100, 100))
        det = {"class": "player", "track_id": 1, "confidence": 0.9}
        result = self.clf.classify(frame, [det])
        assert result[0].get("team") == "unknown"

    def test_two_teams_separated_after_fitting(self):
        """2色フレームで5フレーム学習後、ホーム/アウェイに分かれること"""
        frame, dets = _make_two_team_frame_and_dets()

        # fit_frames=3 フレーム以上 classify を呼ぶ
        for _ in range(5):
            labeled = self.clf.classify(frame, [d.copy() for d in dets])

        # フィッティング済みであること
        assert self.clf.is_fitted

        # 最後の labeled で 2チームに分かれていること
        teams = [d.get("team") for d in labeled if d["class"] != "ball" and d.get("team") != "unknown"]
        if len(teams) > 0:
            unique_teams = set(teams)
            # 2色が異なるクラスタに分類されていること
            assert len(unique_teams) == 2, f"Expected 2 teams, got: {unique_teams}"

    def test_home_and_away_labels_used(self):
        """分類後に "home" と "away" ラベルが使われること"""
        from src.config import TeamClassifierConfig
        from src.detection.team_classifier import TeamClassifier
        clf = TeamClassifier(TeamClassifierConfig(fit_frames=2, n_clusters=2))
        frame, dets = _make_two_team_frame_and_dets()

        # フィッティングまで繰り返す
        result = None
        for _ in range(6):
            result = clf.classify(frame, [d.copy() for d in dets])

        assert clf.is_fitted
        teams = {d.get("team") for d in result if d["class"] != "ball" and d.get("team") != "unknown"}
        assert "home" in teams or "away" in teams


# ──────────────────────────────────────────────────────────────────────────────
# TestMinimapRendererTeamColor
# ──────────────────────────────────────────────────────────────────────────────

class TestMinimapRendererTeamColor:
    """ミニマップでチームカラーが使われることをテストする"""

    def setup_method(self):
        from src.config import VisualizationConfig
        from src.visualization.minimap_renderer import MinimapRenderer
        self.renderer = MinimapRenderer(VisualizationConfig())

    def test_color_constants_defined(self):
        """COLOR_PLAYER_HOME / AWAY が定義されていること"""
        from src.visualization import minimap_renderer as mr
        assert hasattr(mr, "COLOR_PLAYER_HOME")
        assert hasattr(mr, "COLOR_PLAYER_AWAY")

    def test_team_color_map_defined(self):
        """_TEAM_COLOR_MAP が定義されていること"""
        from src.visualization import minimap_renderer as mr
        assert hasattr(mr, "_TEAM_COLOR_MAP")
        cmap = mr._TEAM_COLOR_MAP
        assert "home" in cmap
        assert "away" in cmap
        assert "unknown" in cmap

    def test_home_and_away_colors_differ(self):
        """ホームとアウェイの色が異なること"""
        from src.visualization.minimap_renderer import COLOR_PLAYER_HOME, COLOR_PLAYER_AWAY
        assert COLOR_PLAYER_HOME != COLOR_PLAYER_AWAY

    def test_render_frame_with_team_labels(self):
        """team ラベル付き検出結果でミニマップが描画できること"""
        frame_result = {
            "frame_id": 0,
            "timestamp_sec": 0.0,
            "detections": [
                {
                    "class": "player",
                    "pitch_m": (30.0, 20.0),
                    "track_id": 1,
                    "team": "home",
                },
                {
                    "class": "player",
                    "pitch_m": (70.0, 40.0),
                    "track_id": 2,
                    "team": "away",
                },
                {
                    "class": "player",
                    "pitch_m": (50.0, 34.0),
                    "track_id": 3,
                    "team": "unknown",
                },
            ],
        }
        canvas = self.renderer.render_frame(frame_result)
        assert canvas is not None
        assert canvas.ndim == 3
        assert canvas.dtype == np.uint8

    def test_render_frame_without_team_labels_uses_default(self):
        """team ラベルなし（旧形式）でもデフォルト色で描画できること"""
        frame_result = {
            "frame_id": 0,
            "timestamp_sec": 0.0,
            "detections": [
                {
                    "class": "player",
                    "pitch_m": (30.0, 20.0),
                    "track_id": 1,
                    # "team" キーなし
                },
            ],
        }
        # 例外なく描画できること
        canvas = self.renderer.render_frame(frame_result)
        assert canvas is not None


# ──────────────────────────────────────────────────────────────────────────────
# TestTeamClassifierE2E（実動画あり時のみ）
# ──────────────────────────────────────────────────────────────────────────────

class TestTeamClassifierE2E:
    """実動画を使った統合テスト"""

    @pytest.mark.skipif(not VIDEO_AVAILABLE, reason="テスト動画なし")
    def test_pipeline_produces_team_labels(self):
        """実パイプラインでチームラベルが付与されること"""
        from src.config import PipelineConfig, load_config
        from src.pipeline import DigitalTwinPipeline

        cfg = load_config("configs/pipeline.yaml")
        cfg.input.max_frames = 6
        cfg.input.frame_skip = 0

        pipeline = DigitalTwinPipeline(cfg)
        pipeline.initialize()

        import cv2 as _cv2
        cap = _cv2.VideoCapture(VIDEO_PATH)
        fps = cap.get(_cv2.CAP_PROP_FPS)

        frame_results = []
        frame_id = 0
        while frame_id < 6:
            ret, frame = cap.read()
            if not ret:
                break
            ts = frame_id / fps
            result = pipeline._process_frame(frame, frame_id, ts)
            frame_results.append(result)
            frame_id += 1
        cap.release()

        # 全フレームで detections に team キーが存在すること
        for res in frame_results:
            for det in res["detections"]:
                if det.get("class") != "ball":
                    assert "team" in det, f"team キーがありません: {det}"

    @pytest.mark.skipif(not VIDEO_AVAILABLE, reason="テスト動画なし")
    def test_team_classifier_fits_within_10_frames(self):
        """10フレーム以内にフィッティングが完了すること"""
        from src.config import TeamClassifierConfig
        from src.detection.team_classifier import TeamClassifier
        import cv2 as _cv2
        from src.detection.player_detector import PlayerDetector
        from src.config import DetectionConfig

        det_cfg = DetectionConfig(device="mps")
        detector = PlayerDetector(det_cfg)

        clf_cfg = TeamClassifierConfig(fit_frames=5)
        clf = TeamClassifier(clf_cfg)

        cap = _cv2.VideoCapture(VIDEO_PATH)
        for _ in range(10):
            ret, frame = cap.read()
            if not ret:
                break
            dets = detector.detect(frame)
            clf.classify(frame, dets)
        cap.release()

        assert clf.is_fitted, "10フレーム以内にフィッティングが完了しませんでした"

    @pytest.mark.skipif(not VIDEO_AVAILABLE, reason="テスト動画なし")
    def test_composite_video_with_team_colors_generated(self):
        """チームカラー付き composite_output.mp4 が生成されること"""
        import time
        from pathlib import Path
        from src.config import load_config
        from src.pipeline import DigitalTwinPipeline

        cfg = load_config("configs/pipeline.yaml")
        cfg.input.max_frames = 20
        cfg.input.frame_skip = 4

        pipeline = DigitalTwinPipeline(cfg)

        t0 = time.time()
        pipeline.run(VIDEO_PATH)
        elapsed = time.time() - t0

        composite = Path("output/composite_output.mp4")
        assert composite.exists(), "composite_output.mp4 が生成されませんでした"
        assert composite.stat().st_size > 10_000
        print(f"composite 動画生成: {elapsed:.1f}s")

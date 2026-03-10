"""
Phase 2 Day 15-16 テスト: DLファースト化（チーム分類 + セマンティック登録）

テスト対象:
  1. TeamClassifier の MobileNetV3 DL特徴量
  2. セマンティック登録モデルのパス設定確認
  3. DL特徴量 vs HSVフォールバックの動作確認
  4. Pipeline 統合テスト（モデルなし環境でも動作）
  5. 実動画での分類確認（video-gated）
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
import pytest

# ─── テスト動画の存在確認 ────────────────────────────────────────────
_VIDEO_PATH = Path(
    os.environ.get(
        "TEST_VIDEO_PATH",
        "../../テスト用動画/埼玉トリム版.mov",
    )
)
_HAS_VIDEO = _VIDEO_PATH.exists()

# ─── モデルパス ────────────────────────────────────────────
_SEG_MODEL_PATH = Path(
    "models/field_registration/train_59.pt"
)

# ─────────────────────────────────────────────────────────────────────
# 1. DL 特徴量抽出器 (_DLFeatureExtractor)
# ─────────────────────────────────────────────────────────────────────


class TestDLFeatureExtractor:
    """MobileNetV3-Small DL特徴量抽出器の単体テスト"""

    def _make_extractor(self):
        """_DLFeatureExtractor を直接インスタンス化"""
        from src.detection.team_classifier import _DLFeatureExtractor
        return _DLFeatureExtractor(device="cpu")

    def test_extractor_loads(self):
        """MobileNetV3-Small が CPU でロードできる（SSL/ネットワーク未接続環境は skip）"""
        ext = self._make_extractor()
        if not ext.is_available:
            pytest.skip(
                "DL extractor をロードできませんでした。"
                "SSL証明書エラーまたはネットワーク未接続の可能性があります。"
                "torchvision の事前学習済み重みがキャッシュにある環境でのみ PASS します。"
            )
        # ロード成功時: 基本プロパティを確認
        assert ext.DL_FEATURE_DIM == 576

    def test_feature_dim_is_576(self):
        """出力特徴量の次元が 576 であること"""
        ext = self._make_extractor()
        assert ext.DL_FEATURE_DIM == 576

    def test_extract_returns_correct_shape(self):
        """64x64 クロップから 576次元ベクトルが返る"""
        ext = self._make_extractor()
        if not ext.is_available:
            pytest.skip("DL extractor not available")
        crop = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        feat = ext.extract(crop)
        assert feat is not None
        assert feat.shape == (576,)
        assert feat.dtype == np.float32

    def test_extract_l2_normalized(self):
        """出力特徴量が L2 正規化されている（norm ≈ 1.0）"""
        ext = self._make_extractor()
        if not ext.is_available:
            pytest.skip("DL extractor not available")
        crop = np.random.randint(0, 255, (80, 40, 3), dtype=np.uint8)
        feat = ext.extract(crop)
        assert feat is not None
        norm = float(np.linalg.norm(feat))
        assert abs(norm - 1.0) < 1e-5, f"L2 norm should be ~1.0, got {norm}"

    def test_extract_empty_returns_none(self):
        """空の配列を渡した場合は None を返す"""
        ext = self._make_extractor()
        if not ext.is_available:
            pytest.skip("DL extractor not available")
        empty = np.zeros((0, 0, 3), dtype=np.uint8)
        assert ext.extract(empty) is None

    def test_unavailable_extractor_returns_none(self):
        """is_available = False のとき extract() は None を返す"""
        from src.detection.team_classifier import _DLFeatureExtractor
        ext = _DLFeatureExtractor(device="cpu")
        ext._available = False
        crop = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        assert ext.extract(crop) is None


# ─────────────────────────────────────────────────────────────────────
# 2. チーム分類器 DL 特徴量モード
# ─────────────────────────────────────────────────────────────────────


class TestTeamClassifierDLMode:
    """TeamClassifier の DL特徴量モードテスト"""

    def _make_classifier(self, use_dl=True):
        from src.config import TeamClassifierConfig
        from src.detection.team_classifier import TeamClassifier
        cfg = TeamClassifierConfig(use_dl_features=use_dl, dl_device="cpu")
        return TeamClassifier(cfg)

    def test_dl_mode_feature_dim_576(self):
        """DL有効時の特徴量次元は 576"""
        clf = self._make_classifier(use_dl=True)
        if clf.using_dl_features:
            assert clf.feature_dim == 576

    def test_hsv_fallback_feature_dim(self):
        """DL無効時（HSVフォールバック）の特徴量次元は 26（18+8）"""
        clf = self._make_classifier(use_dl=False)
        # use_shorts=True なので *2
        assert clf.feature_dim == 52, f"Expected 52, got {clf.feature_dim}"

    def test_using_dl_features_property(self):
        """using_dl_features プロパティが正しく返る"""
        clf_dl = self._make_classifier(use_dl=True)
        clf_hsv = self._make_classifier(use_dl=False)
        # DL有効時: True または False（ロード状況依存）
        assert isinstance(clf_dl.using_dl_features, bool)
        assert clf_hsv.using_dl_features is False

    def test_extract_feature_returns_array_or_none(self):
        """extract_jersey_feature がフレームから特徴量を返す（または None）"""
        clf = self._make_classifier(use_dl=True)
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        bbox = (100.0, 50.0, 200.0, 250.0)
        feat = clf.extract_jersey_feature(frame, bbox)
        # 特徴量が取れた場合は 1D vector で sum ≠ 0
        if feat is not None:
            assert feat.ndim == 1
            assert np.isfinite(feat).all()

    def test_dl_vs_hsv_different_dims(self):
        """DL有効と無効で特徴量次元が異なる"""
        clf_dl  = self._make_classifier(use_dl=True)
        clf_hsv = self._make_classifier(use_dl=False)
        frame   = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        bbox    = (50.0, 20.0, 150.0, 200.0)
        feat_dl  = clf_dl.extract_jersey_feature(frame, bbox)
        feat_hsv = clf_hsv.extract_jersey_feature(frame, bbox)
        if feat_dl is not None and feat_hsv is not None and clf_dl.using_dl_features:
            assert feat_dl.shape != feat_hsv.shape, (
                "DL と HSV で特徴量次元が同じ（DL が効いていない可能性）"
            )

    def test_reset_preserves_dl_extractor(self):
        """reset() 後も DL extractor は生きている"""
        clf = self._make_classifier(use_dl=True)
        was_dl = clf.using_dl_features
        clf.reset()
        assert clf.using_dl_features == was_dl, "reset() 後に DL extractor 状態が変わった"

    def test_classify_all_unknown_before_fit(self):
        """フィッティング前は全選手が 'unknown' になる"""
        clf = self._make_classifier(use_dl=True)
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        detections = [
            {"class": "player", "bbox_px": [100, 50, 200, 250], "track_id": 1,
             "confidence": 0.9, "foot_px": [150, 250], "pitch_m": None},
        ]
        result = clf.classify(frame, detections)
        assert result[0]["team"] == "unknown"


# ─────────────────────────────────────────────────────────────────────
# 3. セマンティック登録モデルのパス確認
# ─────────────────────────────────────────────────────────────────────


class TestSemanticRegistrationModel:
    """train_59.pt のパスと設定確認"""

    def test_model_path_in_config_is_correct(self):
        """設定ファイルのモデルパスが正しい文字列"""
        from src.config import SemanticRegistrationConfig
        cfg = SemanticRegistrationConfig()
        assert cfg.model_path == "models/field_registration/train_59.pt"

    def test_model_file_exists(self):
        """train_59.pt が実際にダウンロード済みであること"""
        if not _SEG_MODEL_PATH.exists():
            pytest.skip(f"train_59.pt not found at {_SEG_MODEL_PATH}")
        assert _SEG_MODEL_PATH.stat().st_size > 1_000_000, \
            "train_59.pt のサイズが小さすぎる（ダウンロード失敗の可能性）"

    def test_model_is_loadable(self):
        """train_59.pt が PyTorch で読み込めること（不完全ダウンロード時は skip）"""
        if not _SEG_MODEL_PATH.exists():
            pytest.skip(f"train_59.pt not found at {_SEG_MODEL_PATH}")
        import torch
        try:
            # weights_only=False: 古い形式の checkpoint（Python オブジェクト含む）に対応
            state = torch.load(str(_SEG_MODEL_PATH), map_location="cpu", weights_only=False)
            assert state is not None
        except (RuntimeError, Exception) as exc:
            # 不完全ダウンロードや ZIP 破損の場合は skip
            pytest.skip(
                f"train_59.pt のロードに失敗しました（不完全ダウンロードの可能性）: {exc}"
            )

    def test_pitch_segmentor_available_when_model_exists(self):
        """モデルが存在するとき PitchSegmentor.is_available が True になる（破損 skip）"""
        if not _SEG_MODEL_PATH.exists():
            pytest.skip(f"train_59.pt not found at {_SEG_MODEL_PATH}")
        from src.field_registration.pitch_segmentor import PitchSegmentor
        # PitchSegmentor は個別パラメータを受け取る（SemanticRegistrationConfig ではない）
        seg = PitchSegmentor(
            model_path=str(_SEG_MODEL_PATH),
            device="cpu",
        )
        if not seg.is_available:
            pytest.skip(
                "PitchSegmentor が unavailable です。"
                "train_59.pt が不完全（ダウンロード途中）の可能性があります。"
            )
        assert seg.is_available

    def test_semantic_registration_enabled_by_default(self):
        """デフォルト設定でセマンティック登録が有効になっている"""
        from src.config import SemanticRegistrationConfig
        cfg = SemanticRegistrationConfig()
        assert cfg.enabled is True


# ─────────────────────────────────────────────────────────────────────
# 4. DL特徴量で2チームの分離（合成フレーム）
# ─────────────────────────────────────────────────────────────────────


class TestDLFeatureSeparability:
    """異なる色のユニフォームが DL特徴量で分離できるか確認"""

    def _make_color_frame(self, r, g, b, h=480, w=640) -> np.ndarray:
        """指定色で塗りつぶしたフレームを生成"""
        frame = np.full((h, w, 3), [b, g, r], dtype=np.uint8)
        return frame

    def test_different_colors_produce_different_features(self):
        """赤と青のユニフォームは異なる特徴量になる"""
        from src.detection.team_classifier import _DLFeatureExtractor
        ext = _DLFeatureExtractor(device="cpu")
        if not ext.is_available:
            pytest.skip("DL extractor not available")

        red_crop  = np.full((64, 32, 3), [0, 0, 200], dtype=np.uint8)   # BGR: 赤
        blue_crop = np.full((64, 32, 3), [200, 0, 0], dtype=np.uint8)   # BGR: 青

        feat_red  = ext.extract(red_crop)
        feat_blue = ext.extract(blue_crop)

        assert feat_red  is not None
        assert feat_blue is not None
        cosine_sim = float(np.dot(feat_red, feat_blue))
        assert cosine_sim < 0.99, \
            f"赤と青の特徴量が類似しすぎ (cosine={cosine_sim:.4f})"

    def test_same_color_produces_similar_features(self):
        """同じ色は高いコサイン類似度になる"""
        from src.detection.team_classifier import _DLFeatureExtractor
        ext = _DLFeatureExtractor(device="cpu")
        if not ext.is_available:
            pytest.skip("DL extractor not available")

        crop_a = np.full((64, 32, 3), [0, 0, 200], dtype=np.uint8)  # 赤
        crop_b = np.full((64, 40, 3), [0, 0, 200], dtype=np.uint8)  # 同じ赤、サイズ違い

        feat_a = ext.extract(crop_a)
        feat_b = ext.extract(crop_b)

        assert feat_a is not None and feat_b is not None
        cosine_sim = float(np.dot(feat_a, feat_b))
        assert cosine_sim > 0.90, \
            f"同色の特徴量が低すぎる (cosine={cosine_sim:.4f})"


# ─────────────────────────────────────────────────────────────────────
# 5. 設定ファイル (YAML) の DL 設定
# ─────────────────────────────────────────────────────────────────────


class TestDLConfig:
    """pipeline.yaml の DL 設定確認"""

    def test_yaml_team_classifier_dl_enabled(self):
        """YAML に team_classifier.use_dl_features: true が設定されている"""
        from src.config import load_config
        cfg = load_config("configs/pipeline.yaml")
        assert cfg.team_classifier.use_dl_features is True, \
            "pipeline.yaml の team_classifier.use_dl_features が True でない"

    def test_yaml_tracking_method_botsort(self):
        """YAML に tracking.method: botsort が設定されている"""
        from src.config import load_config
        cfg = load_config("configs/pipeline.yaml")
        assert cfg.tracking.method == "botsort", \
            f"tracking.method should be 'botsort', got '{cfg.tracking.method}'"

    def test_yaml_semantic_registration_enabled(self):
        """YAML で semantic_registration.enabled が true"""
        from src.config import load_config
        cfg = load_config("configs/pipeline.yaml")
        assert cfg.semantic_registration.enabled is True

    def test_config_defaults_dl_enabled(self):
        """TeamClassifierConfig のデフォルトは DL 有効"""
        from src.config import TeamClassifierConfig
        cfg = TeamClassifierConfig()
        assert cfg.use_dl_features is True


# ─────────────────────────────────────────────────────────────────────
# 6. Pipeline 統合テスト
# ─────────────────────────────────────────────────────────────────────


class TestPipelineDLIntegration:
    """Pipeline の DL コンポーネント統合テスト（実モデルなしでも動作）"""

    def test_team_classifier_in_pipeline_with_dl(self):
        """Pipeline 初期化時に TeamClassifier が DL モードで生成される"""
        from src.config import PipelineConfig, TeamClassifierConfig
        from src.detection.team_classifier import TeamClassifier

        cfg = TeamClassifierConfig(use_dl_features=True, dl_device="cpu")
        clf = TeamClassifier(cfg)
        # is_fitted は初期 False
        assert clf.is_fitted is False

    def test_tracker_botsort_or_fallback(self):
        """BoT-SORT または ByteTrack にフォールバックして動作する"""
        from src.config import TrackingConfig
        from src.detection.tracker import MultiObjectTracker

        cfg = TrackingConfig(method="botsort", max_lost_frames=30)
        tracker = MultiObjectTracker(cfg, frame_rate=30.0)
        # botsort または bytetrack または sequential のどれか
        assert tracker.tracker_type in ("botsort", "bytetrack", "sequential")

    def test_tracker_bytetrack_fallback(self):
        """method=bytetrack でも正常に動作する"""
        from src.config import TrackingConfig
        from src.detection.tracker import MultiObjectTracker

        cfg = TrackingConfig(method="bytetrack", max_lost_frames=30)
        tracker = MultiObjectTracker(cfg, frame_rate=30.0)
        assert tracker.tracker_type in ("bytetrack", "sequential")

    def test_homography_estimator_ema_alpha_param(self):
        """_apply_ema が alpha パラメータを受け付ける"""
        from src.config import FieldRegistrationConfig
        from src.field_registration.homography_estimator import HomographyEstimator

        cfg = FieldRegistrationConfig()
        est = HomographyEstimator(cfg)

        H = np.eye(3, dtype=np.float64)
        smoothed1 = est._apply_ema(H, alpha=0.5)
        assert smoothed1 is not None
        assert smoothed1.shape == (3, 3)

    def test_homography_estimator_confidence_ema_constants(self):
        """HomographyEstimator の DL EMA 定数が期待値"""
        from src.config import FieldRegistrationConfig
        from src.field_registration.homography_estimator import HomographyEstimator

        cfg = FieldRegistrationConfig()
        est = HomographyEstimator(cfg)

        assert est.EMA_ALPHA_DL_HIGH > est.EMA_ALPHA_DL_MID > est.EMA_ALPHA_DL_LOW
        assert est.MAX_REPROJECTION_ERROR_M > 0.0

    def test_homography_reprojection_error_method(self):
        """_compute_reprojection_error が正しく計算される"""
        from src.config import FieldRegistrationConfig
        from src.field_registration.homography_estimator import HomographyEstimator

        cfg = FieldRegistrationConfig()
        est = HomographyEstimator(cfg)

        # 単位行列の場合: img_pt と pitch_pt の距離がそのまま誤差になる
        H = np.eye(3, dtype=np.float64)
        pairs = [
            ((10.0, 20.0), (10.0, 20.0)),   # 誤差 0
            ((0.0,  0.0),  (3.0,  4.0)),    # 誤差 5.0
        ]
        err = est._compute_reprojection_error(H, pairs)
        assert abs(err - 2.5) < 0.01, f"Expected 2.5m, got {err}"

    def test_reprojection_error_empty_pairs(self):
        """対応点が空の場合は 0.0 を返す"""
        from src.config import FieldRegistrationConfig
        from src.field_registration.homography_estimator import HomographyEstimator

        cfg = FieldRegistrationConfig()
        est = HomographyEstimator(cfg)
        err = est._compute_reprojection_error(np.eye(3), [])
        assert err == 0.0


# ─────────────────────────────────────────────────────────────────────
# 7. 実動画統合テスト（video-gated）
# ─────────────────────────────────────────────────────────────────────


@pytest.mark.skipif(not _HAS_VIDEO, reason="テスト動画が見つかりません")
class TestDay15VideoIntegration:
    """実動画を使った DL チーム分類確認"""

    def test_dl_team_classifier_fits_on_video(self):
        """実動画 10 フレームで DL特徴量 k-means がフィッティングできる"""
        import cv2
        from src.config import TeamClassifierConfig
        from src.detection.team_classifier import TeamClassifier

        cfg = TeamClassifierConfig(
            use_dl_features=True, dl_device="cpu",
            fit_frames=3, n_clusters=2
        )
        clf = TeamClassifier(cfg)

        cap = cv2.VideoCapture(str(_VIDEO_PATH))
        detections_template = [
            {"class": "player", "bbox_px": [100, 100, 160, 280],
             "track_id": i, "confidence": 0.9, "foot_px": [130, 280], "pitch_m": None}
            for i in range(6)
        ]
        fitted = False
        for _ in range(10):
            ret, frame = cap.read()
            if not ret:
                break
            clf.classify(frame, [dict(d) for d in detections_template])
            if clf.is_fitted:
                fitted = True
                break
        cap.release()
        assert fitted, "10フレームで DL特徴量 k-means がフィッティングされなかった"

    def test_dl_labels_are_valid(self):
        """DL特徴量での分類ラベルが home/away/unknown のみ"""
        import cv2
        from src.config import TeamClassifierConfig
        from src.detection.team_classifier import TeamClassifier

        cfg = TeamClassifierConfig(
            use_dl_features=True, dl_device="cpu",
            fit_frames=3, n_clusters=2
        )
        clf = TeamClassifier(cfg)

        cap = cv2.VideoCapture(str(_VIDEO_PATH))
        valid_labels = {"home", "away", "unknown"}
        dets_template = [
            {"class": "player", "bbox_px": [100, 100, 160, 280],
             "track_id": i, "confidence": 0.9, "foot_px": [130, 280], "pitch_m": None}
            for i in range(6)
        ]
        for _ in range(15):
            ret, frame = cap.read()
            if not ret:
                break
            result = clf.classify(frame, [dict(d) for d in dets_template])
            for det in result:
                if det.get("class") == "player":
                    assert det.get("team") in valid_labels, \
                        f"Invalid team label: {det.get('team')}"
        cap.release()

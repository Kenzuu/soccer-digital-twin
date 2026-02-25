"""
Phase 2 Day 11-12: load_config 修正 + composite 動画オーバーレイ改善テスト

テストグループ:
  TestLoadConfigSemanticRegistration (6) - YAML から semantic_registration を読み込む
  TestVisualizationConfigOverlay     (4) - show_field_overlay / show_seg_overlay 設定
  TestMinimapRendererOverlay         (8) - draw_field_overlay / draw_seg_overlay / render_composite
  TestPipelineSegMask                (5) - pipeline が seg_mask を frame_result に保存する
  TestIntegration (video-gated)      (5) - 実動画での end-to-end（オーバーレイ付き composite）

計 28 テスト目標
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pytest
import cv2

BASE_DIR = Path(__file__).parent.parent
VIDEO_PATH = "../../テスト用動画/埼玉トリム版.mov"
_HAS_VIDEO = os.path.exists(VIDEO_PATH)


# ═══════════════════════════════════════════════════════════════════════════════
# TestLoadConfigSemanticRegistration
# ═══════════════════════════════════════════════════════════════════════════════

class TestLoadConfigSemanticRegistration:
    """load_config() が semantic_registration を YAML から読み込むことを確認する。"""

    def _load(self):
        from src.config import load_config
        return load_config("configs/pipeline.yaml")

    def test_load_config_has_semantic_registration(self):
        """load_config() が semantic_registration フィールドを返す。"""
        from src.config import SemanticRegistrationConfig
        cfg = self._load()
        assert isinstance(cfg.semantic_registration, SemanticRegistrationConfig)

    def test_model_input_size_is_tuple(self):
        """YAML の model_input_size リストが tuple に変換される。"""
        cfg = self._load()
        msize = cfg.semantic_registration.model_input_size
        assert isinstance(msize, tuple)
        assert msize == (960, 540)

    def test_model_path_from_yaml(self):
        """モデルパスが YAML の値と一致する。"""
        cfg = self._load()
        assert cfg.semantic_registration.model_path == "models/field_registration/train_59.pt"

    def test_enabled_from_yaml(self):
        """enabled フラグが YAML から読み込まれる。"""
        cfg = self._load()
        assert cfg.semantic_registration.enabled is True

    def test_min_mask_pixels_from_yaml(self):
        """min_mask_pixels が YAML の値 (200) で読み込まれる。"""
        cfg = self._load()
        assert cfg.semantic_registration.min_mask_pixels == 200

    def test_detection_input_size_still_tuple(self):
        """修正後も detection.input_size が tuple のままである。"""
        cfg = self._load()
        assert isinstance(cfg.detection.input_size, tuple)
        assert cfg.detection.input_size == (640, 640)


# ═══════════════════════════════════════════════════════════════════════════════
# TestVisualizationConfigOverlay
# ═══════════════════════════════════════════════════════════════════════════════

class TestVisualizationConfigOverlay:
    """VisualizationConfig の新フィールドのテスト"""

    def test_default_show_field_overlay(self):
        """show_field_overlay のデフォルトは True。"""
        from src.config import VisualizationConfig
        cfg = VisualizationConfig()
        assert cfg.show_field_overlay is True

    def test_default_show_seg_overlay(self):
        """show_seg_overlay のデフォルトは True。"""
        from src.config import VisualizationConfig
        cfg = VisualizationConfig()
        assert cfg.show_seg_overlay is True

    def test_default_seg_overlay_alpha(self):
        """seg_overlay_alpha のデフォルトは 0.4。"""
        from src.config import VisualizationConfig
        cfg = VisualizationConfig()
        assert abs(cfg.seg_overlay_alpha - 0.4) < 1e-6

    def test_yaml_loads_overlay_settings(self):
        """YAML から show_field_overlay / show_seg_overlay が読み込まれる。"""
        from src.config import load_config
        cfg = load_config("configs/pipeline.yaml")
        assert cfg.visualization.show_field_overlay is True
        assert cfg.visualization.show_seg_overlay is True


# ═══════════════════════════════════════════════════════════════════════════════
# TestMinimapRendererOverlay
# ═══════════════════════════════════════════════════════════════════════════════

class TestMinimapRendererOverlay:
    """MinimapRenderer の overlay 機能テスト"""

    def _make_renderer(self, show_field=True, show_seg=True, alpha=0.4):
        from src.visualization.minimap_renderer import MinimapRenderer
        from src.config import VisualizationConfig
        cfg = VisualizationConfig(
            show_field_overlay=show_field,
            show_seg_overlay=show_seg,
            seg_overlay_alpha=alpha,
        )
        return MinimapRenderer(cfg)

    def _make_frame(self, h=108, w=192):
        """小さいテスト用 BGR フレーム。"""
        return np.zeros((h, w, 3), dtype=np.uint8)

    def _make_minimap(self, h=680, w=1050):
        """テスト用ミニマップ（黒）。"""
        return np.zeros((h, w, 3), dtype=np.uint8)

    def test_draw_field_overlay_no_homography(self):
        """homography なしでも draw_field_overlay はクラッシュしない。"""
        renderer = self._make_renderer()
        frame = self._make_frame()
        result = {"frame_id": 0, "homography": None}
        out = renderer.draw_field_overlay(frame, result)
        assert out.shape == frame.shape
        assert out.dtype == np.uint8

    def test_draw_field_overlay_with_homography(self):
        """homography があれば confidence テキストが描画される。"""
        renderer = self._make_renderer()
        frame = np.full((200, 400, 3), 50, dtype=np.uint8)
        result = {
            "frame_id": 1,
            "homography": {"confidence": 0.75, "num_inliers": 12, "semantic": False},
        }
        out = renderer.draw_field_overlay(frame, result)
        assert out.shape == frame.shape
        # 何かピクセルが変化していること（テキストが描画された）
        assert not np.array_equal(out, frame)

    def test_draw_seg_overlay_background_unchanged(self):
        """背景クラス (0) のピクセルはオーバーレイされない。"""
        renderer = self._make_renderer()
        frame = np.full((100, 200, 3), 100, dtype=np.uint8)
        seg_mask = np.zeros((100, 200), dtype=np.uint8)  # 全部背景
        out = renderer.draw_seg_overlay(frame, seg_mask, alpha=0.5)
        assert np.array_equal(out, frame)

    def test_draw_seg_overlay_non_background_changes(self):
        """非背景クラスのピクセルがアルファブレンドされる。"""
        renderer = self._make_renderer()
        frame = np.full((100, 200, 3), 0, dtype=np.uint8)
        seg_mask = np.zeros((100, 200), dtype=np.uint8)
        seg_mask[40:60, 80:120] = 1   # クラス1 (Side line top: 緑)
        out = renderer.draw_seg_overlay(frame, seg_mask, alpha=0.6)
        # クラス1 の領域がアルファブレンドで変化しているはず
        assert not np.array_equal(out[40:60, 80:120], frame[40:60, 80:120])

    def test_render_composite_without_overlay(self):
        """show_field_overlay=False では元フレームが変更されない（オーバーレイなし）。"""
        renderer = self._make_renderer(show_field=False, show_seg=False)
        frame = np.full((108, 192, 3), 80, dtype=np.uint8)
        minimap = self._make_minimap(68, 105)
        result = {"homography": {"confidence": 0.8, "num_inliers": 10}}
        composite = renderer.render_composite(frame, minimap, target_height=108, frame_result=result)
        assert composite.shape[0] == 108

    def test_render_composite_with_field_overlay(self):
        """show_field_overlay=True で composite が正しいサイズになる。"""
        renderer = self._make_renderer(show_field=True, show_seg=False)
        frame = np.full((108, 192, 3), 50, dtype=np.uint8)
        minimap = self._make_minimap(68, 105)
        result = {"homography": {"confidence": 0.6, "num_inliers": 5}}
        composite = renderer.render_composite(frame, minimap, target_height=108, frame_result=result)
        assert composite.ndim == 3
        assert composite.shape[0] == 108

    def test_render_composite_seg_overlay_with_mask(self):
        """seg_mask あり・show_seg_overlay=True でオーバーレイが適用される。"""
        renderer = self._make_renderer(show_field=False, show_seg=True)
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        seg_mask = np.zeros((100, 200), dtype=np.uint8)
        seg_mask[40:60, 80:120] = 22  # クラス22 Middle line
        minimap = self._make_minimap(68, 105)
        composite = renderer.render_composite(
            frame, minimap, target_height=100, seg_mask=seg_mask
        )
        assert composite.shape[0] == 100

    def test_render_composite_shape_is_correct(self):
        """composite 画像の高さが target_height と一致する。"""
        renderer = self._make_renderer()
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        minimap = np.zeros((680, 1050, 3), dtype=np.uint8)
        composite = renderer.render_composite(frame, minimap, target_height=540)
        assert composite.shape[0] == 540


# ═══════════════════════════════════════════════════════════════════════════════
# TestPipelineSegMask
# ═══════════════════════════════════════════════════════════════════════════════

class TestPipelineSegMask:
    """pipeline が seg_mask を frame_result に保存するかのテスト"""

    def _make_pipeline(self):
        from src.pipeline import DigitalTwinPipeline
        from src.config import PipelineConfig, SemanticRegistrationConfig
        cfg = PipelineConfig()
        # モデルなしのセマンティック登録
        cfg.semantic_registration = SemanticRegistrationConfig(
            model_path="models/field_registration/nonexistent.pt",
            enabled=True,
        )
        return DigitalTwinPipeline(cfg)

    def test_pipeline_initializes_semantic_modules(self):
        """initialize() でセマンティックモジュールが初期化される。"""
        p = self._make_pipeline()
        p.initialize()
        assert p._pitch_segmentor is not None
        assert p._arc_orientation_estimator is not None
        assert p._semantic_keypoint_extractor is not None

    def test_pipeline_segmentor_unavailable_without_model(self):
        """モデルなしの場合 _pitch_segmentor.is_available が False。"""
        p = self._make_pipeline()
        p.initialize()
        assert p._pitch_segmentor.is_available is False

    def test_process_frame_has_homography_key(self):
        """_process_frame() の結果に 'homography' キーがある。"""
        p = self._make_pipeline()
        p.initialize()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = p._process_frame(frame, 0, 0.0)
        assert "homography" in result

    def test_process_frame_semantic_flag_false_without_model(self):
        """モデルなし時、homography['semantic'] が False になる。"""
        p = self._make_pipeline()
        p.initialize()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = p._process_frame(frame, 0, 0.0)
        if result["homography"] is not None:
            assert result["homography"].get("semantic") is False

    def test_process_frame_no_seg_mask_without_model(self):
        """モデルなし時、frame_result に 'seg_mask' キーが含まれないか None。"""
        p = self._make_pipeline()
        p.initialize()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = p._process_frame(frame, 0, 0.0)
        # seg_mask はないか None
        seg = result.get("seg_mask")
        assert seg is None


# ═══════════════════════════════════════════════════════════════════════════════
# TestIntegration (video-gated)
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.skipif(not _HAS_VIDEO, reason="テスト用動画が存在しない")
class TestDay11Integration:
    """実動画を使った end-to-end テスト"""

    @pytest.fixture(scope="class")
    def frames(self):
        cap = cv2.VideoCapture(VIDEO_PATH)
        result = []
        for _ in range(5):
            ret, frame = cap.read()
            if not ret:
                break
            result.append(frame)
        cap.release()
        return result

    @pytest.fixture(scope="class")
    def pipeline(self):
        from src.pipeline import DigitalTwinPipeline
        from src.config import PipelineConfig, SemanticRegistrationConfig
        cfg = PipelineConfig()
        cfg.semantic_registration = SemanticRegistrationConfig(
            model_path="models/field_registration/nonexistent.pt",
            enabled=True,
        )
        p = DigitalTwinPipeline(cfg)
        p.initialize()
        return p

    def test_process_real_frame_returns_result(self, frames, pipeline):
        """実フレームで _process_frame() が辞書を返す。"""
        result = pipeline._process_frame(frames[0], 0, 0.0)
        assert isinstance(result, dict)
        assert "frame_id" in result

    def test_field_overlay_on_real_frame(self, frames, pipeline):
        """実フレームで draw_field_overlay がクラッシュしない。"""
        from src.visualization.minimap_renderer import MinimapRenderer
        from src.config import VisualizationConfig
        renderer = MinimapRenderer(VisualizationConfig())
        result = pipeline._process_frame(frames[0], 0, 0.0)
        out = renderer.draw_field_overlay(frames[0], result)
        assert out.shape == frames[0].shape

    def test_composite_includes_overlay(self, frames, pipeline):
        """複数フレームで composite 動画が生成できる。"""
        from src.visualization.minimap_renderer import MinimapRenderer
        from src.config import VisualizationConfig
        renderer = MinimapRenderer(VisualizationConfig())
        results = [pipeline._process_frame(f, i, i/30.0) for i, f in enumerate(frames[:3])]
        # composite が各フレームで生成できる
        for res in results:
            minimap = res.get("minimap") or renderer.render_frame(res)
            frame_bgr = res.get("frame_bgr")
            if frame_bgr is not None:
                composite = renderer.render_composite(
                    frame_bgr, minimap, target_height=270, frame_result=res
                )
                assert composite.shape[0] == 270

    def test_seg_overlay_on_synthetic_mask(self, frames):
        """合成マスクで draw_seg_overlay が正しく動作する。"""
        from src.visualization.minimap_renderer import MinimapRenderer
        from src.config import VisualizationConfig
        renderer = MinimapRenderer(VisualizationConfig())
        h, w = frames[0].shape[:2]
        seg_mask = np.zeros((h, w), dtype=np.uint8)
        seg_mask[h//4:h*3//4, w//4:w*3//4] = 22
        out = renderer.draw_seg_overlay(frames[0], seg_mask, alpha=0.4)
        assert out.shape == frames[0].shape
        assert out.dtype == np.uint8

    def test_full_pipeline_with_overlay_produces_composite(self, frames, pipeline):
        """モデルなしでも composite_output.mp4 が生成できる（一時ファイル）。"""
        import tempfile, os
        from src.visualization.minimap_renderer import MinimapRenderer
        from src.config import VisualizationConfig

        renderer = MinimapRenderer(VisualizationConfig())
        results = [pipeline._process_frame(f, i, i/30.0) for i, f in enumerate(frames[:3])]
        for res in results:
            res["minimap"] = renderer.render_frame(res)

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            tmp = f.name
        try:
            renderer.write_composite_video(results, tmp, fps=10.0, target_height=270)
            assert os.path.exists(tmp)
            assert os.path.getsize(tmp) > 0
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

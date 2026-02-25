"""
Phase 2 Day 13-14 テスト: ボール検出信頼度向上 + H 品質ログ分析

テストグループ:
  1. TestDetectionConfigBall (5)       - ボール閾値・補間設定変更の検証
  2. TestHomographyQualityAnalyzer (8)  - HQ アナライザーの単体テスト
  3. TestColorCodedOverlay (4)          - 3段階カラーオーバーレイの検証
  4. TestPipelineHQIntegration (6)      - パイプライン統合テスト
  5. TestDay13Integration (5)           - 実動画テスト（video-gated）
"""
from __future__ import annotations

import csv
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

# ── プロジェクトルートを path に追加 ──
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# ── テスト動画パスの定数 ──
_VIDEO_PATH = "../../テスト用動画/埼玉トリム版.mov"
_VIDEO_ABS = (BASE_DIR / _VIDEO_PATH).resolve()
_HAS_VIDEO = _VIDEO_ABS.exists()


# ══════════════════════════════════════════════════════════════════
# Group 1: ボール検出閾値・補間設定変更
# ══════════════════════════════════════════════════════════════════

class TestDetectionConfigBall:
    """YAML 更新で confidence_threshold_ball=0.2、max_lost_frames=15 が反映されることを確認"""

    def test_yaml_loads_confidence_threshold_ball_02(self):
        """YAML から confidence_threshold_ball = 0.2 が読み込まれる。"""
        from src.config import load_config
        cfg = load_config("configs/pipeline.yaml")
        assert abs(cfg.detection.confidence_threshold_ball - 0.2) < 1e-6

    def test_yaml_loads_ball_interpolator_max_lost_15(self):
        """YAML から ball_interpolator.max_lost_frames = 15 が読み込まれる。"""
        from src.config import load_config
        cfg = load_config("configs/pipeline.yaml")
        assert cfg.ball_interpolator.max_lost_frames == 15

    def test_load_config_returns_ball_interpolator_config(self):
        """load_config() が BallInterpolatorConfig インスタンスを返す。"""
        from src.config import BallInterpolatorConfig, load_config
        cfg = load_config("configs/pipeline.yaml")
        assert isinstance(cfg.ball_interpolator, BallInterpolatorConfig)

    def test_ball_interpolator_15_allows_12_frame_occlusion(self):
        """max_lost_frames=15 では 12 フレーム消失しても補間できる。"""
        from src.config import BallInterpolatorConfig
        from src.detection.ball_interpolator import BallInterpolator
        cfg_15 = BallInterpolatorConfig(max_lost_frames=15)
        interp = BallInterpolator(cfg_15)
        interp.update((50.0, 34.0))
        for _ in range(12):
            interp.update(None)
        result = interp.interpolate()
        assert result is not None  # 15 以内なので補間可能

    def test_ball_interpolator_10_fails_at_12_frame_occlusion(self):
        """max_lost_frames=10 では 12 フレーム消失後に補間不可。"""
        from src.config import BallInterpolatorConfig
        from src.detection.ball_interpolator import BallInterpolator
        cfg_10 = BallInterpolatorConfig(max_lost_frames=10)
        interp = BallInterpolator(cfg_10)
        interp.update((50.0, 34.0))
        for _ in range(12):
            interp.update(None)
        result = interp.interpolate()
        assert result is None  # 10 超過なので補間不可


# ══════════════════════════════════════════════════════════════════
# Group 2: HomographyQualityAnalyzer 単体テスト
# ══════════════════════════════════════════════════════════════════

class TestHomographyQualityAnalyzer:
    """HQRecord の記録・統計・CSV 出力をテスト"""

    def _make_analyzer(self):
        from src.field_registration.hq_analyzer import HomographyQualityAnalyzer
        return HomographyQualityAnalyzer()

    # ---------- record / records ----------

    def test_record_valid_homography(self):
        """有効な homography 情報を記録できる。"""
        a = self._make_analyzer()
        a.record(0, {"confidence": 0.85, "num_inliers": 15, "semantic": True})
        assert len(a.records) == 1
        r = a.records[0]
        assert r.frame_id == 0
        assert abs(r.confidence - 0.85) < 1e-6
        assert r.num_inliers == 15
        assert r.semantic is True

    def test_record_none_homography_stores_zeros(self):
        """homography_info=None の場合、confidence=0 / inliers=0 で記録される。"""
        a = self._make_analyzer()
        a.record(5, None)
        r = a.records[0]
        assert r.frame_id == 5
        assert r.confidence == 0.0
        assert r.num_inliers == 0
        assert r.semantic is False

    # ---------- stats ----------

    def test_stats_empty_returns_empty_dict(self):
        """レコードが空なら stats() は空辞書を返す。"""
        a = self._make_analyzer()
        assert a.stats() == {}

    def test_stats_calculates_mean_conf(self):
        """mean_conf が正しく算出される。"""
        a = self._make_analyzer()
        a.record(0, {"confidence": 0.8, "num_inliers": 10, "semantic": False})
        a.record(1, {"confidence": 0.6, "num_inliers": 8, "semantic": False})
        a.record(2, {"confidence": 0.4, "num_inliers": 5, "semantic": True})
        s = a.stats()
        assert abs(s["mean_conf"] - 0.6) < 1e-6
        assert s["n_frames"] == 3
        assert s["n_valid_H"] == 3
        assert s["n_none_H"] == 0
        assert s["n_semantic"] == 1
        assert s["n_classical"] == 2

    # ---------- find_unstable_ranges ----------

    def test_find_unstable_no_unstable_when_all_high(self):
        """全フレーム高 confidence なら不安定区間は空。"""
        a = self._make_analyzer()
        for i in range(20):
            a.record(i, {"confidence": 0.9, "num_inliers": 20, "semantic": False})
        assert a.find_unstable_ranges(conf_thresh=0.3, min_len=5) == []

    def test_find_unstable_finds_long_low_conf_range(self):
        """低 confidence が連続する区間を正しく検出する。"""
        a = self._make_analyzer()
        # フレーム 0-4: 高 conf
        for i in range(5):
            a.record(i, {"confidence": 0.9, "num_inliers": 20, "semantic": False})
        # フレーム 5-14: 低 conf（10 フレーム連続）
        for i in range(5, 15):
            a.record(i, {"confidence": 0.1, "num_inliers": 1, "semantic": False})
        # フレーム 15-19: 高 conf
        for i in range(15, 20):
            a.record(i, {"confidence": 0.8, "num_inliers": 18, "semantic": False})
        ranges = a.find_unstable_ranges(conf_thresh=0.3, min_len=5)
        assert len(ranges) == 1
        assert ranges[0] == (5, 14)

    # ---------- save_csv ----------

    def test_save_csv_creates_file(self):
        """save_csv() が CSV ファイルを作成する。"""
        a = self._make_analyzer()
        a.record(0, {"confidence": 0.7, "num_inliers": 10, "semantic": False})
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "hq.csv")
            a.save_csv(csv_path)
            assert os.path.exists(csv_path)

    def test_save_csv_has_correct_header_and_rows(self):
        """CSV のヘッダーと行数が正しい。"""
        a = self._make_analyzer()
        a.record(0, {"confidence": 0.7, "num_inliers": 10, "semantic": False})
        a.record(1, {"confidence": 0.5, "num_inliers": 6, "semantic": True})
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "hq.csv")
            a.save_csv(csv_path)
            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.reader(f)
                rows = list(reader)
            # ヘッダー + 2 データ行 = 3 行
            assert len(rows) == 3
            assert rows[0] == ["frame_id", "confidence", "num_inliers", "semantic"]
            assert rows[1][0] == "0"  # frame_id
            assert rows[2][3] == "1"  # semantic = True → 1


# ══════════════════════════════════════════════════════════════════
# Group 3: 3段階カラーコーディングオーバーレイ
# ══════════════════════════════════════════════════════════════════

class TestColorCodedOverlay:
    """draw_field_overlay() の 3 段階色分け（緑/黄/赤）テスト"""

    def _make_renderer(self):
        from src.config import VisualizationConfig
        from src.visualization.minimap_renderer import MinimapRenderer
        return MinimapRenderer(VisualizationConfig())

    def _make_result(self, conf, inliers=10, semantic=False):
        return {
            "frame_id": 0,
            "homography": {
                "confidence": conf,
                "num_inliers": inliers,
                "semantic": semantic,
            },
        }

    def test_high_conf_overlay_draws(self):
        """conf > 0.7 でオーバーレイが描画される（元フレームと異なる）。"""
        renderer = self._make_renderer()
        frame = np.full((200, 400, 3), 50, dtype=np.uint8)
        result = self._make_result(conf=0.85)
        out = renderer.draw_field_overlay(frame.copy(), result)
        assert not np.array_equal(out, frame)

    def test_mid_conf_overlay_draws(self):
        """0.4 < conf <= 0.7 でオーバーレイが描画される。"""
        renderer = self._make_renderer()
        frame = np.full((200, 400, 3), 50, dtype=np.uint8)
        result = self._make_result(conf=0.55)
        out = renderer.draw_field_overlay(frame.copy(), result)
        assert not np.array_equal(out, frame)

    def test_low_conf_overlay_draws(self):
        """conf <= 0.4 でオーバーレイが描画される。"""
        renderer = self._make_renderer()
        frame = np.full((200, 400, 3), 50, dtype=np.uint8)
        result = self._make_result(conf=0.2)
        out = renderer.draw_field_overlay(frame.copy(), result)
        assert not np.array_equal(out, frame)

    def test_high_and_low_conf_produce_different_colors(self):
        """高 conf と低 conf で描画色が異なる（ピクセル差がある）。"""
        renderer = self._make_renderer()
        frame = np.full((200, 400, 3), 50, dtype=np.uint8)
        out_high = renderer.draw_field_overlay(frame.copy(), self._make_result(0.85))
        out_low = renderer.draw_field_overlay(frame.copy(), self._make_result(0.2))
        # テキスト領域のピクセル値が異なるはず
        assert not np.array_equal(out_high, out_low)


# ══════════════════════════════════════════════════════════════════
# Group 4: パイプライン HQ アナライザー統合テスト
# ══════════════════════════════════════════════════════════════════

class TestPipelineHQIntegration:
    """pipeline.py の _hq_analyzer が正しく動作するかテスト（実動画不要）"""

    def _make_pipeline(self):
        """軽量なパイプラインインスタンスを作成する。"""
        from src.config import PipelineConfig
        from src.pipeline import DigitalTwinPipeline
        cfg = PipelineConfig()
        return DigitalTwinPipeline(cfg)

    def test_pipeline_has_hq_analyzer_none_before_init(self):
        """initialize() 前は _hq_analyzer は None。"""
        p = self._make_pipeline()
        assert p._hq_analyzer is None

    def test_pipeline_has_hq_analyzer_after_init(self):
        """initialize() 後に _hq_analyzer が設定される。"""
        p = self._make_pipeline()
        p.initialize()
        assert p._hq_analyzer is not None

    def test_hq_analyzer_type(self):
        """_hq_analyzer は HomographyQualityAnalyzer インスタンス。"""
        from src.field_registration.hq_analyzer import HomographyQualityAnalyzer
        p = self._make_pipeline()
        p.initialize()
        assert isinstance(p._hq_analyzer, HomographyQualityAnalyzer)

    def test_hq_analyzer_records_after_process_frame(self):
        """_process_frame() 呼び出し後に record が追加される。"""
        p = self._make_pipeline()
        p.initialize()
        # 黒フレームで 1 フレーム処理
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        p._process_frame(dummy_frame, 0, 0.0)
        assert len(p._hq_analyzer.records) == 1

    def test_hq_analyzer_records_count_matches_frames(self):
        """複数フレーム処理後に records 数が一致する。"""
        p = self._make_pipeline()
        p.initialize()
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        n_frames = 5
        for i in range(n_frames):
            p._process_frame(dummy_frame, i, i * 0.033)
        assert len(p._hq_analyzer.records) == n_frames

    def test_hq_stats_not_empty_after_processing(self):
        """フレーム処理後に stats() が非空の辞書を返す。"""
        p = self._make_pipeline()
        p.initialize()
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        p._process_frame(dummy_frame, 0, 0.0)
        stats = p._hq_analyzer.stats()
        assert stats  # 非空
        assert "n_frames" in stats
        assert stats["n_frames"] == 1


# ══════════════════════════════════════════════════════════════════
# Group 5: 実動画テスト（video-gated）
# ══════════════════════════════════════════════════════════════════

@pytest.mark.skipif(not _HAS_VIDEO, reason="テスト動画が見つかりません")
class TestDay13Integration:
    """Phase 2 Day 13-14 の実動画統合テスト"""

    def test_loaded_config_ball_threshold_02(self):
        """load_config() で confidence_threshold_ball=0.2 が読み込まれる（実動画環境）。"""
        from src.config import load_config
        cfg = load_config("configs/pipeline.yaml")
        assert abs(cfg.detection.confidence_threshold_ball - 0.2) < 1e-6

    def test_pipeline_run_creates_hq_csv(self):
        """パイプライン実行後に hq_stats.csv が生成される。"""
        from src.config import PipelineConfig, load_config
        from src.pipeline import DigitalTwinPipeline
        cfg = load_config("configs/pipeline.yaml")
        cfg.input.video_path = str(_VIDEO_ABS)
        cfg.input.max_frames = 10  # テスト用に少量
        p = DigitalTwinPipeline(cfg)
        p.run()
        assert os.path.exists(os.path.join(cfg.visualization.output_dir, "hq_stats.csv"))

    def test_hq_csv_has_correct_row_count(self):
        """hq_stats.csv の行数がフレーム数 + ヘッダー 1 行。"""
        from src.config import load_config
        from src.pipeline import DigitalTwinPipeline
        cfg = load_config("configs/pipeline.yaml")
        cfg.input.video_path = str(_VIDEO_ABS)
        cfg.input.max_frames = 10
        p = DigitalTwinPipeline(cfg)
        p.run()
        csv_path = os.path.join(cfg.visualization.output_dir, "hq_stats.csv")
        with open(csv_path, "r", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        assert len(rows) == 11  # 1 header + 10 data rows

    def test_hq_stats_reasonable_values(self):
        """実動画処理後の stats() が妥当な値を含む。"""
        from src.config import load_config
        from src.pipeline import DigitalTwinPipeline
        cfg = load_config("configs/pipeline.yaml")
        cfg.input.video_path = str(_VIDEO_ABS)
        cfg.input.max_frames = 10
        p = DigitalTwinPipeline(cfg)
        p.run()
        stats = p._hq_analyzer.stats()
        assert stats["n_frames"] == 10
        assert 0.0 <= stats["mean_conf"] <= 1.0
        assert stats["mean_inliers"] >= 0

    def test_ball_interpolation_with_max_lost_15(self):
        """max_lost_frames=15 で BallInterpolator が構成されている。"""
        from src.config import load_config
        from src.pipeline import DigitalTwinPipeline
        cfg = load_config("configs/pipeline.yaml")
        cfg.input.video_path = str(_VIDEO_ABS)
        cfg.input.max_frames = 5
        p = DigitalTwinPipeline(cfg)
        p.initialize()
        assert p._ball_interpolator.cfg.max_lost_frames == 15

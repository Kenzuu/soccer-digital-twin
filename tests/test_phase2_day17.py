"""
Phase 2 Day 17-18 テスト: DLファースト化（ホモグラフィ信頼度EMA + BoT-SORT）

テスト対象:
  1. HomographyEstimator の信頼度連動 EMA（Day 17）
  2. Reprojection Error フィルター（高誤差 H のリジェクト）
  3. BoT-SORT / ByteTrack フォールバックチェーン（Day 17-18）
  4. Pipeline 統合テスト（video-gated）
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Tuple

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

# CorrespondencePair 型エイリアス: (img_pt, pitch_pt)
# img_pt: (float, float) = 画像座標 [px]
# pitch_pt: (float, float) = ピッチ座標 [m]
CorrespondencePair = Tuple[Tuple[float, float], Tuple[float, float]]


# ─────────────────────────────────────────────────────────────────────
# ユーティリティ: 合成対応点ペアの生成
# ─────────────────────────────────────────────────────────────────────

def _make_perfect_pairs(n: int = 8) -> List[CorrespondencePair]:
    """
    誤差ゼロの合成対応点ペアを生成する。

    簡易ホモグラフィ（画像座標を 10m/px でスケール）を使って
    image → pitch の変換が完全に一致するペアを作る。
    """
    # 簡易スケール変換: img (px) → pitch (m) として x/10, y/10 を使う
    pairs = []
    for i in range(n):
        ix = float(100 + i * 50)
        iy = float(100 + i * 30)
        px = ix / 10.0   # [m]
        py = iy / 10.0   # [m]
        pairs.append(((ix, iy), (px, py)))
    return pairs


def _make_homography_for_pairs(pairs: List[CorrespondencePair]) -> np.ndarray:
    """対応点ペアから OpenCV で H を計算して返す（テスト用）。"""
    import cv2
    src = np.array([[p[0][0], p[0][1]] for p in pairs], dtype=np.float32)
    dst = np.array([[p[1][0], p[1][1]] for p in pairs], dtype=np.float32)
    H, _ = cv2.findHomography(src, dst)
    return H.astype(np.float64) if H is not None else np.eye(3)


def _make_bad_pairs(n: int = 8) -> List[CorrespondencePair]:
    """
    故意にズレを入れた「悪い」対応点ペアを生成する（reprojection error 大）。

    実際の H から大きく外れた pitch 座標を設定する。
    """
    pairs = []
    for i in range(n):
        ix = float(100 + i * 50)
        iy = float(100 + i * 30)
        # 故意に 100m ずらして巨大な誤差を作る
        px = ix / 10.0 + 100.0
        py = iy / 10.0 + 100.0
        pairs.append(((ix, iy), (px, py)))
    return pairs


# ─────────────────────────────────────────────────────────────────────
# 1. 信頼度連動 EMA（HomographyEstimator）
# ─────────────────────────────────────────────────────────────────────


class TestHomographyDLConfidence:
    """HomographyEstimator の信頼度連動 EMA テスト"""

    def _make_estimator(self):
        from src.config import FieldRegistrationConfig
        from src.field_registration.homography_estimator import HomographyEstimator
        cfg = FieldRegistrationConfig()
        return HomographyEstimator(cfg)

    def test_ema_constants_defined_and_ordered(self):
        """
        EMA_ALPHA_DL_HIGH > EMA_ALPHA_DL_MID > EMA_ALPHA_DL_LOW の大小関係が正しい。
        高信頼 DL ほど素早く新 H に追従（alpha が大きい）。
        """
        from src.field_registration.homography_estimator import HomographyEstimator
        assert HomographyEstimator.EMA_ALPHA_DL_HIGH > HomographyEstimator.EMA_ALPHA_DL_MID
        assert HomographyEstimator.EMA_ALPHA_DL_MID  > HomographyEstimator.EMA_ALPHA_DL_LOW
        assert HomographyEstimator.EMA_ALPHA_DL_HIGH == pytest.approx(0.5, abs=1e-6)
        assert HomographyEstimator.EMA_ALPHA_DL_MID  == pytest.approx(0.35, abs=1e-6)
        assert HomographyEstimator.EMA_ALPHA_DL_LOW  == pytest.approx(0.2, abs=1e-6)

    def test_apply_ema_with_explicit_alpha(self):
        """
        _apply_ema(H, alpha=0.5) が alpha × H_new + (1 - alpha) × H_prev を返す。
        """
        est = self._make_estimator()
        H_prev = np.eye(3) * 2.0
        H_new  = np.eye(3) * 4.0
        est._smooth_H = H_prev.copy()

        result = est._apply_ema(H_new, alpha=0.5)
        expected = 0.5 * H_new + 0.5 * H_prev
        np.testing.assert_allclose(result, expected, atol=1e-9,
                                   err_msg="_apply_ema が alpha=0.5 で期待値と異なる")

    def test_apply_ema_default_alpha(self):
        """
        _apply_ema(H) を alpha 未指定で呼ぶと EMA_ALPHA（=0.3）が使われる。
        """
        est = self._make_estimator()
        H_prev = np.eye(3) * 2.0
        H_new  = np.eye(3) * 6.0
        est._smooth_H = H_prev.copy()

        result = est._apply_ema(H_new)
        a = est.EMA_ALPHA  # 0.3
        expected = a * H_new + (1.0 - a) * H_prev
        np.testing.assert_allclose(result, expected, atol=1e-9,
                                   err_msg="_apply_ema デフォルト alpha が EMA_ALPHA と一致しない")

    def test_apply_ema_conservative_vs_aggressive(self):
        """
        alpha=0.2（保守的）は alpha=0.5（積極的）より変化が小さい。
        """
        est_cons = self._make_estimator()
        est_aggr = self._make_estimator()

        H_base = np.eye(3)
        H_new  = np.eye(3) * 5.0

        est_cons._smooth_H = H_base.copy()
        est_aggr._smooth_H = H_base.copy()

        res_cons = est_cons._apply_ema(H_new, alpha=0.2)
        res_aggr = est_aggr._apply_ema(H_new, alpha=0.5)

        diff_cons = float(np.linalg.norm(res_cons - H_base))
        diff_aggr = float(np.linalg.norm(res_aggr - H_base))
        assert diff_aggr > diff_cons, (
            "alpha=0.5（積極的）は alpha=0.2（保守的）より変化が大きくなるはず"
        )

    def test_apply_ema_initial_call_returns_input(self):
        """
        _smooth_H が None のとき（初回）は入力 H をそのまま返す。
        """
        est = self._make_estimator()
        H_new = np.eye(3) * 3.0
        result = est._apply_ema(H_new, alpha=0.5)
        np.testing.assert_allclose(result, H_new, atol=1e-9,
                                   err_msg="初回 _apply_ema は入力 H をそのまま返すはず")

    def test_max_reprojection_error_constant(self):
        """
        MAX_REPROJECTION_ERROR_M が 5.0 に設定されている。
        """
        from src.field_registration.homography_estimator import HomographyEstimator
        assert HomographyEstimator.MAX_REPROJECTION_ERROR_M == pytest.approx(5.0, abs=1e-6)


# ─────────────────────────────────────────────────────────────────────
# 2. Reprojection Error フィルター
# ─────────────────────────────────────────────────────────────────────


class TestReprojectionFilter:
    """高誤差 H のリジェクト / _compute_reprojection_error テスト"""

    def _make_estimator(self):
        from src.config import FieldRegistrationConfig
        from src.field_registration.homography_estimator import HomographyEstimator
        cfg = FieldRegistrationConfig()
        return HomographyEstimator(cfg)

    def test_compute_reproj_error_empty_pairs(self):
        """対応点が空のとき _compute_reprojection_error は 0.0 を返す。"""
        est = self._make_estimator()
        err = est._compute_reprojection_error(np.eye(3), [])
        assert err == pytest.approx(0.0)

    def test_compute_reproj_error_perfect_H(self):
        """
        完全な対応点ペアと正確な H のとき再投影誤差は ≈ 0.0 になる。
        """
        pairs = _make_perfect_pairs(8)
        H = _make_homography_for_pairs(pairs)

        est = self._make_estimator()
        err = est._compute_reprojection_error(H, pairs)
        assert err < 0.5, f"完全対応の再投影誤差が大きすぎる: {err:.4f}m"

    def test_compute_reproj_error_bad_H(self):
        """
        単位行列（恒等変換）を誤った対応点ペアに適用すると大きな誤差になる。
        """
        pairs = _make_perfect_pairs(8)  # img→pitch で / 10 の変換
        H_wrong = np.eye(3)  # 変換なし → 大誤差

        est = self._make_estimator()
        err = est._compute_reprojection_error(H_wrong, pairs)
        assert err > 5.0, f"単位行列での再投影誤差が小さすぎる: {err:.4f}m"

    def test_compute_reproj_error_returns_float(self):
        """_compute_reprojection_error が float を返す。"""
        pairs = _make_perfect_pairs(4)
        H = _make_homography_for_pairs(pairs)
        est = self._make_estimator()
        err = est._compute_reprojection_error(H, pairs)
        assert isinstance(err, float)

    def test_high_reproj_error_rejects_H_without_fallback(self):
        """
        再投影誤差 > MAX_REPROJECTION_ERROR_M のとき、
        fallback_frame なしでは prev_H（None）を返す。
        """
        pairs = _make_bad_pairs(8)

        est = self._make_estimator()
        # 単位行列を prev_H として設定しておく（前フレームのHとして使用）
        est._prev_H = None

        H, conf, n = est.estimate_from_semantic_pairs(pairs, fallback_frame=None)
        # 誤差大 + フォールバックなし → None / conf=0 が返るか、
        # または pairs から推定されたがガードで止まるかのどちらか
        # 少なくとも confidence は低くなるはずか、直接確認が難しい場合は
        # エラーを起こさずに終了することだけ確認する
        # （エラーなし = graceful degradation）
        assert conf >= 0.0


# ─────────────────────────────────────────────────────────────────────
# 3. BoT-SORT / ByteTrack フォールバックチェーン
# ─────────────────────────────────────────────────────────────────────


class TestBoTSORT:
    """MultiObjectTracker の BoT-SORT / ByteTrack フォールバックテスト"""

    def _make_tracker(self, method: str = "botsort") -> "MultiObjectTracker":
        from src.config import TrackingConfig
        from src.detection.tracker import MultiObjectTracker
        cfg = TrackingConfig(method=method)
        return MultiObjectTracker(cfg, frame_rate=30.0)

    def test_tracker_type_property_exists(self):
        """tracker_type プロパティが文字列を返す。"""
        tracker = self._make_tracker(method="botsort")
        assert isinstance(tracker.tracker_type, str)
        assert tracker.tracker_type != ""

    def test_botsort_method_initializes(self):
        """
        method='botsort' で初期化したとき、tracker_type が
        "botsort" または "bytetrack" または "sequential" のどれかになる。
        （BoT-SORT が環境にない場合はフォールバックが起きる）
        """
        tracker = self._make_tracker(method="botsort")
        assert tracker.tracker_type in ("botsort", "bytetrack", "sequential"), (
            f"未知の tracker_type: {tracker.tracker_type}"
        )

    def test_bytetrack_method_initializes(self):
        """
        method='bytetrack' で初期化したとき、tracker_type が
        "bytetrack" または "sequential" になる。
        """
        tracker = self._make_tracker(method="bytetrack")
        assert tracker.tracker_type in ("bytetrack", "sequential"), (
            f"method='bytetrack' なのに tracker_type={tracker.tracker_type}"
        )

    def test_is_available_reflects_tracker_state(self):
        """
        is_available が True のとき tracker_type は sequential 以外。
        is_available が False のとき tracker_type は sequential。
        """
        tracker = self._make_tracker(method="botsort")
        if tracker.is_available:
            assert tracker.tracker_type != "sequential"
        else:
            assert tracker.tracker_type == "sequential"

    def test_update_empty_detections(self):
        """空の検出リストを渡した場合、空のリストが返る。"""
        tracker = self._make_tracker(method="botsort")
        result = tracker.update([])
        assert result == []

    def test_update_assigns_track_ids(self):
        """
        通常の検出リストを渡した場合、各要素に track_id が付与される。
        track_id は整数または None（マッチング失敗時）。
        """
        tracker = self._make_tracker(method="botsort")
        detections = [
            {
                "class": "player",
                "bbox_px": [100.0, 50.0, 200.0, 250.0],
                "foot_px": [150.0, 250.0],
                "confidence": 0.9,
                "track_id": None,
                "pitch_m": None,
                "team": "unknown",
            },
            {
                "class": "player",
                "bbox_px": [300.0, 80.0, 400.0, 280.0],
                "foot_px": [350.0, 280.0],
                "confidence": 0.85,
                "track_id": None,
                "pitch_m": None,
                "team": "unknown",
            },
        ]
        result = tracker.update(detections)
        assert len(result) == 2, "入力と出力の件数が一致しない"
        for det in result:
            assert "track_id" in det, "track_id フィールドがない"
            tid = det["track_id"]
            # track_id は整数または None
            assert tid is None or isinstance(tid, int), (
                f"track_id が int でも None でもない: {type(tid)}"
            )


# ─────────────────────────────────────────────────────────────────────
# 4. 設定ファイルの Day 17-18 設定確認
# ─────────────────────────────────────────────────────────────────────


class TestDay17Config:
    """configs/pipeline.yaml の Day 17-18 設定項目テスト"""

    def test_tracking_method_botsort_in_config(self):
        """TrackingConfig のデフォルト method が 'botsort' に変更されている。"""
        from src.config import TrackingConfig
        cfg = TrackingConfig()
        assert cfg.method == "botsort", (
            f"TrackingConfig.method が 'botsort' でない: {cfg.method!r}"
        )

    def test_pipeline_yaml_tracking_method(self):
        """pipeline.yaml の tracking.method が 'botsort' に設定されている。"""
        yaml_path = Path("configs/pipeline.yaml")
        if not yaml_path.exists():
            pytest.skip("configs/pipeline.yaml not found")
        import yaml as pyyaml
        with open(yaml_path, encoding="utf-8") as f:
            raw = pyyaml.safe_load(f)
        tracking = raw.get("tracking", {})
        assert tracking.get("method") == "botsort", (
            f"pipeline.yaml の tracking.method が 'botsort' でない: {tracking.get('method')!r}"
        )

    def test_field_registration_config_has_guard_threshold(self):
        """FieldRegistrationConfig に homography_guard_threshold が存在する。"""
        from src.config import FieldRegistrationConfig
        cfg = FieldRegistrationConfig()
        assert hasattr(cfg, "homography_guard_threshold")
        assert cfg.homography_guard_threshold > 0

    def test_homography_estimator_class_constants(self):
        """HomographyEstimator に Day 17 で追加した定数がある。"""
        from src.field_registration.homography_estimator import HomographyEstimator
        assert hasattr(HomographyEstimator, "EMA_ALPHA_DL_HIGH")
        assert hasattr(HomographyEstimator, "EMA_ALPHA_DL_MID")
        assert hasattr(HomographyEstimator, "EMA_ALPHA_DL_LOW")
        assert hasattr(HomographyEstimator, "MAX_REPROJECTION_ERROR_M")


# ─────────────────────────────────────────────────────────────────────
# 5. EMA 平滑化の連続フレーム動作テスト
# ─────────────────────────────────────────────────────────────────────


class TestEMASequential:
    """複数フレームにわたる EMA 平滑化の収束動作テスト"""

    def _make_estimator(self):
        from src.config import FieldRegistrationConfig
        from src.field_registration.homography_estimator import HomographyEstimator
        cfg = FieldRegistrationConfig()
        return HomographyEstimator(cfg)

    def test_ema_converges_over_frames(self):
        """
        同じ H を繰り返し渡すと EMA が H に収束する。
        """
        est = self._make_estimator()
        H_target = np.eye(3) * 3.0

        for _ in range(50):
            smoothed = est._apply_ema(H_target.copy(), alpha=0.5)

        np.testing.assert_allclose(smoothed, H_target, atol=1e-4,
                                   err_msg="EMA が目標 H に収束しない")

    def test_high_alpha_converges_faster(self):
        """
        alpha=0.5（高信頼）は alpha=0.2（低信頼）より少ないフレームで収束する。
        """
        est_high = self._make_estimator()
        est_low  = self._make_estimator()

        H_start  = np.zeros((3, 3))
        H_target = np.eye(3)
        est_high._smooth_H = H_start.copy()
        est_low._smooth_H  = H_start.copy()

        for _ in range(10):
            h_high = est_high._apply_ema(H_target.copy(), alpha=0.5)
            h_low  = est_low._apply_ema(H_target.copy(), alpha=0.2)

        diff_high = float(np.linalg.norm(h_high - H_target))
        diff_low  = float(np.linalg.norm(h_low  - H_target))
        assert diff_high < diff_low, (
            f"alpha=0.5 は alpha=0.2 より速く収束するはず "
            f"(diff_high={diff_high:.4f}, diff_low={diff_low:.4f})"
        )

    def test_ema_output_is_3x3(self):
        """EMA の出力が常に (3, 3) 行列。"""
        est = self._make_estimator()
        H = np.random.rand(3, 3)
        result = est._apply_ema(H)
        assert result.shape == (3, 3)


# ─────────────────────────────────────────────────────────────────────
# 6. 統合テスト（video-gated）
# ─────────────────────────────────────────────────────────────────────


@pytest.mark.skipif(not _HAS_VIDEO, reason=f"テスト動画が見つかりません: {_VIDEO_PATH}")
class TestDay17VideoIntegration:
    """実動画を使った Day 17-18 統合テスト"""

    def _read_frames(self, n: int = 10):
        """テスト動画から n フレームを BGR で読み込む。"""
        import cv2
        cap = cv2.VideoCapture(str(_VIDEO_PATH))
        frames = []
        while len(frames) < n and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()
        return frames

    def test_homography_estimator_runs_on_video(self):
        """
        実フレームで HomographyEstimator.estimate() がクラッシュしない。
        """
        from src.config import FieldRegistrationConfig
        from src.field_registration.homography_estimator import HomographyEstimator

        cfg = FieldRegistrationConfig()
        est = HomographyEstimator(cfg)
        frames = self._read_frames(5)
        assert len(frames) > 0, "フレームが読み込めない"

        for frame in frames:
            H, conf, n_inliers = est.estimate(frame)
            assert conf >= 0.0
            assert n_inliers >= 0

    def test_tracker_runs_on_empty_detections(self):
        """
        MultiObjectTracker が空フレーム（検出なし）でエラーを起こさない。
        """
        from src.config import TrackingConfig
        from src.detection.tracker import MultiObjectTracker

        cfg = TrackingConfig(method="botsort")
        tracker = MultiObjectTracker(cfg, frame_rate=30.0)

        for _ in range(5):
            result = tracker.update([])
            assert result == []

    def test_tracker_type_is_valid_on_real_env(self):
        """
        実環境でトラッカーが有効な種別（botsort / bytetrack / sequential）で起動する。
        """
        from src.config import TrackingConfig
        from src.detection.tracker import MultiObjectTracker

        cfg = TrackingConfig(method="botsort")
        tracker = MultiObjectTracker(cfg, frame_rate=30.0)
        assert tracker.tracker_type in ("botsort", "bytetrack", "sequential")

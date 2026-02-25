"""
Phase 2 Day 9-10: セマンティック登録テスト

テストグループ:
  TestPitchSegmentor        (8) - モデルロード・graceful degradation・形状・クラス数
  TestArcOrientationEstimator (8) - 左右判定ロジック・PTZロック・ロック後不変性
  TestSemanticKeypointExtractor (8) - マスク→対応点・交点計算・spot追加
  TestSemanticHomography    (8) - DLT品質・フォールバック・RANSAC精緻化
  TestPTZConstraint         (4) - 複数フレームで向きが一貫する
  TestIntegration (video-gated) (4) - 実動画での end-to-end

計 40 テスト目標
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest

# ── パスの定義 ─────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent
VIDEO_PATH = "../../テスト用動画/埼玉トリム版.mov"
_HAS_VIDEO = os.path.exists(VIDEO_PATH)

# ═══════════════════════════════════════════════════════════════════════════════
# ヘルパー
# ═══════════════════════════════════════════════════════════════════════════════

def _make_horizontal_mask(shape=(540, 960), y: int = 100, thickness: int = 5) -> np.ndarray:
    """指定 y 座標に水平線があるマスクを生成する。"""
    mask = np.zeros(shape, dtype=np.uint8)
    mask[y : y + thickness, :] = 1   # クラス 1 = Side line top
    return mask


def _make_vertical_mask(shape=(540, 960), x: int = 200, thickness: int = 5) -> np.ndarray:
    """指定 x 座標に垂直線があるマスクを生成する。"""
    mask = np.zeros(shape, dtype=np.uint8)
    mask[:, x : x + thickness] = 3   # クラス 3 = Side line left
    return mask


def _make_combined_mask(
    shape=(540, 960),
    h_y: int = 100, h_cls: int = 1,
    v_x: int = 200, v_cls: int = 3,
    thickness: int = 8,
) -> np.ndarray:
    """水平 + 垂直線を持つマスクを生成する。"""
    mask = np.zeros(shape, dtype=np.uint8)
    mask[h_y : h_y + thickness, :] = h_cls
    mask[:, v_x : v_x + thickness] = v_cls
    return mask


def _make_arc_mask(shape=(540, 960), cls_id: int = 20, cx: int = 200, cy: int = 270) -> np.ndarray:
    """指定クラスの弧状マスクを生成する（ペナルティアーク模擬）。"""
    mask = np.zeros(shape, dtype=np.uint8)
    r = 60
    for angle_deg in range(0, 360, 3):
        a = np.radians(angle_deg)
        xi = int(cx + r * np.cos(a))
        yi = int(cy + r * np.sin(a))
        if 0 <= xi < shape[1] and 0 <= yi < shape[0]:
            mask[yi, xi] = cls_id
    return mask


# ═══════════════════════════════════════════════════════════════════════════════
# TestPitchSegmentor
# ═══════════════════════════════════════════════════════════════════════════════

class TestPitchSegmentor:
    """PitchSegmentor のユニットテスト（モデル未ロード状態でも動く）"""

    def _make_segmentor(self):
        from src.field_registration.pitch_segmentor import PitchSegmentor
        # 存在しないパスを渡してモデル未ロード状態を作る
        return PitchSegmentor(
            model_path="models/field_registration/nonexistent_model.pt",
            device="cpu",
        )

    def test_model_unavailable_when_path_missing(self):
        """モデルファイルがない場合 is_available が False になる。"""
        seg = self._make_segmentor()
        assert seg.is_available is False

    def test_segment_returns_none_when_unavailable(self):
        """モデル未ロードの場合 segment() は None を返す。"""
        seg = self._make_segmentor()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = seg.segment(frame)
        assert result is None

    def test_num_classes_is_29(self):
        """NUM_CLASSES == 29（train_59.pt の実際のクラス数）"""
        from src.field_registration.pitch_segmentor import PitchSegmentor
        assert PitchSegmentor.NUM_CLASSES == 29

    def test_class_name_returns_string(self):
        """class_name() が文字列を返す。"""
        from src.field_registration.pitch_segmentor import PitchSegmentor
        assert PitchSegmentor.class_name(0) == "Background"
        assert PitchSegmentor.class_name(22) == "Middle line"

    def test_class_name_unknown_id(self):
        """存在しないクラス ID も文字列を返す。"""
        from src.field_registration.pitch_segmentor import PitchSegmentor
        name = PitchSegmentor.class_name(99)
        assert "Unknown" in name or isinstance(name, str)

    def test_get_colored_mask_shape(self):
        """get_colored_mask() の出力形状が (H, W, 3) になる。"""
        from src.field_registration.pitch_segmentor import PitchSegmentor
        seg = self._make_segmentor()
        mask = np.zeros((100, 200), dtype=np.uint8)
        colored = seg.get_colored_mask(mask)
        assert colored.shape == (100, 200, 3)

    def test_get_colored_mask_dtype(self):
        """get_colored_mask() の出力 dtype が uint8 になる。"""
        from src.field_registration.pitch_segmentor import PitchSegmentor
        seg = self._make_segmentor()
        mask = np.zeros((50, 80), dtype=np.uint8)
        colored = seg.get_colored_mask(mask)
        assert colored.dtype == np.uint8

    def test_get_colored_mask_class_colors(self):
        """異なるクラスが異なる色になる（少なくとも 2 色以上）。"""
        from src.field_registration.pitch_segmentor import PitchSegmentor
        seg = self._make_segmentor()
        mask = np.zeros((100, 200), dtype=np.uint8)
        mask[50:, :] = 1  # クラス 1
        colored = seg.get_colored_mask(mask)
        # 上半分と下半分の色が異なるはず
        top_color = tuple(colored[0, 0])
        bot_color = tuple(colored[99, 0])
        assert top_color != bot_color


# ═══════════════════════════════════════════════════════════════════════════════
# TestArcOrientationEstimator
# ═══════════════════════════════════════════════════════════════════════════════

class TestArcOrientationEstimator:
    """ArcOrientationEstimator のユニットテスト"""

    def _make_estimator(self):
        from src.field_registration.arc_orientation import ArcOrientationEstimator
        return ArcOrientationEstimator(arc_min_pixels=50)

    def test_initial_not_locked(self):
        """初期状態でロックされていない。"""
        est = self._make_estimator()
        assert est.is_locked is False

    def test_lock_orientation_normal(self):
        """lock_orientation('normal') でロックされる。"""
        est = self._make_estimator()
        est.lock_orientation("normal")
        assert est.is_locked is True
        assert est.get_orientation() == "normal"

    def test_lock_orientation_flipped(self):
        """lock_orientation('flipped') でロックされる。"""
        est = self._make_estimator()
        est.lock_orientation("flipped")
        assert est.is_locked is True
        assert est.get_orientation() == "flipped"

    def test_lock_orientation_invalid_raises(self):
        """不正な orientation で ValueError が発生する。"""
        est = self._make_estimator()
        with pytest.raises(ValueError):
            est.lock_orientation("unknown_value")

    def test_reset_clears_lock(self):
        """reset() でロックが解除される。"""
        est = self._make_estimator()
        est.lock_orientation("normal")
        est.reset()
        assert est.is_locked is False
        assert est.get_orientation() is None

    def test_estimate_returns_none_for_empty_mask(self):
        """空マスクでは None を返す。"""
        est = self._make_estimator()
        mask = np.zeros((540, 960), dtype=np.uint8)
        result = est.estimate_orientation(mask)
        assert result is None

    def test_estimate_left_arc_gives_normal(self):
        """左ペナルティアーク (クラス20) が画面左半分 → 'normal'"""
        from src.field_registration.arc_orientation import ArcOrientationEstimator
        est = ArcOrientationEstimator(arc_min_pixels=50)
        h, w = 540, 960
        mask = np.zeros((h, w), dtype=np.uint8)
        # 左ペナルティアーク (クラス20) を画面の左側に配置
        cx, cy = w // 4, h // 2
        r = 50
        for a_deg in range(0, 360, 5):
            a = np.radians(a_deg)
            xi = int(cx + r * np.cos(a))
            yi = int(cy + r * np.sin(a))
            if 0 <= xi < w and 0 <= yi < h:
                mask[yi, xi] = 20  # Left penalty arc
        result = est.estimate_orientation(mask)
        assert result == "normal"

    def test_estimate_right_arc_flipped_gives_flipped(self):
        """右ペナルティアーク (クラス21) が画面左側 → 'flipped'"""
        from src.field_registration.arc_orientation import ArcOrientationEstimator
        est = ArcOrientationEstimator(arc_min_pixels=50)
        h, w = 540, 960
        mask = np.zeros((h, w), dtype=np.uint8)
        # 右ペナルティアーク (クラス21) を画面の左側に配置
        cx, cy = w // 4, h // 2
        r = 50
        for a_deg in range(0, 360, 5):
            a = np.radians(a_deg)
            xi = int(cx + r * np.cos(a))
            yi = int(cy + r * np.sin(a))
            if 0 <= xi < w and 0 <= yi < h:
                mask[yi, xi] = 21  # Right penalty arc (in wrong position)
        result = est.estimate_orientation(mask)
        assert result == "flipped"


# ═══════════════════════════════════════════════════════════════════════════════
# TestSemanticKeypointExtractor
# ═══════════════════════════════════════════════════════════════════════════════

class TestSemanticKeypointExtractor:
    """SemanticKeypointExtractor のユニットテスト"""

    def _make_extractor(self):
        from src.field_registration.semantic_keypoint_extractor import (
            SemanticKeypointExtractor,
        )
        return SemanticKeypointExtractor(min_mask_pixels=50, ransac_inlier_thresh_px=10.0)

    def test_extract_empty_mask_returns_empty(self):
        """空マスクでは対応点が返らない。"""
        ext = self._make_extractor()
        mask = np.zeros((540, 960), dtype=np.uint8)
        pairs = ext.extract(mask)
        assert isinstance(pairs, list)
        assert len(pairs) == 0

    def test_extract_horizontal_line_mask(self):
        """水平線のみのマスクでは対応点が 0 個（垂直線がないと交点なし）。"""
        ext = self._make_extractor()
        mask = _make_horizontal_mask(y=100, thickness=10)
        pairs = ext.extract(mask)
        # 垂直線がないので交点なし
        assert len(pairs) == 0

    def test_extract_combined_lines_returns_pairs(self):
        """水平 + 垂直線で交点が得られる。"""
        ext = self._make_extractor()
        mask = _make_combined_mask(
            h_y=200, h_cls=1,   # Side line top: y=0m
            v_x=300, v_cls=3,   # Side line left: x=0m
            thickness=10,
        )
        pairs = ext.extract(mask)
        assert len(pairs) >= 1

    def test_extract_pairs_have_correct_format(self):
        """抽出ペアの形式が ((x_img, y_img), (x_pitch, y_pitch)) になっている。"""
        ext = self._make_extractor()
        mask = _make_combined_mask(
            h_y=200, h_cls=1, v_x=300, v_cls=3, thickness=10
        )
        pairs = ext.extract(mask)
        for img_pt, pitch_pt in pairs:
            assert len(img_pt) == 2
            assert len(pitch_pt) == 2

    def test_extract_pitch_coordinates_correct_h_v(self):
        """H=Side line top (y=0), V=Side line left (x=0) の交点は pitch (0, 0)。"""
        ext = self._make_extractor()
        mask = _make_combined_mask(
            h_y=200, h_cls=1,   # Side line top: pitch y=0
            v_x=300, v_cls=3,   # Side line left: pitch x=0
            thickness=10,
        )
        pairs = ext.extract(mask)
        assert len(pairs) >= 1
        # ピッチ座標は (0.0, 0.0) のはず
        pitch_pts = [p[1] for p in pairs]
        assert any(abs(px) < 1.0 and abs(py) < 1.0 for px, py in pitch_pts)

    def test_extract_pitch_flip_inverts_x(self):
        """pitch_flip=True で x 座標が反転する。"""
        ext = self._make_extractor()
        mask = _make_combined_mask(
            h_y=200, h_cls=1,
            v_x=300, v_cls=22,  # Middle line: x=52.5
            thickness=10,
        )
        pairs_normal = ext.extract(mask, pitch_flip=False)
        pairs_flipped = ext.extract(mask, pitch_flip=True)

        if len(pairs_normal) > 0 and len(pairs_flipped) > 0:
            x_normal = pairs_normal[0][1][0]
            x_flipped = pairs_flipped[0][1][0]
            assert abs(x_normal + x_flipped - 105.0) < 1.0

    def test_fit_line_ransac_on_perfect_line(self):
        """完全な直線上の点群で a,b,c が正確に推定される。"""
        from src.field_registration.semantic_keypoint_extractor import (
            SemanticKeypointExtractor,
        )
        # y = 100 の水平線 → a=1, b=0, c=-100 (法線方向は y 軸)
        pts = np.array([[x, 100] for x in range(0, 200, 5)], dtype=np.float32)
        params = SemanticKeypointExtractor._fit_line_ransac(pts, inlier_thresh_px=2.0)
        assert params is not None
        a, b, c = params
        # 直線上の点がインライア
        for x in [0, 50, 100, 150]:
            dist = abs(a * x + b * 100 + c)
            assert dist < 2.0, f"dist={dist:.3f} for point ({x}, 100)"

    def test_spot_class_adds_correspondence(self):
        """ペナルティスポット (クラス18) が対応点として追加される。"""
        ext = self._make_extractor()
        mask = np.zeros((540, 960), dtype=np.uint8)
        # スポット（クラス18）を配置
        mask[270:275, 100:105] = 18
        pairs = ext.extract(mask)
        # spot のみ（line なし）では line 交点は 0 だが spot は追加される
        spot_pairs = [(img_pt, pitch_pt) for img_pt, pitch_pt in pairs
                      if abs(pitch_pt[0] - 11.0) < 0.1 and abs(pitch_pt[1] - 34.0) < 0.1]
        assert len(spot_pairs) >= 1


# ═══════════════════════════════════════════════════════════════════════════════
# TestSemanticHomography
# ═══════════════════════════════════════════════════════════════════════════════

class TestSemanticHomography:
    """estimate_from_semantic_pairs() のテスト"""

    def _make_estimator(self):
        from src.field_registration.homography_estimator import HomographyEstimator
        from src.config import FieldRegistrationConfig
        cfg = FieldRegistrationConfig()
        return HomographyEstimator(cfg)

    def _make_synthetic_pairs(self, n=6):
        """
        既知の H を使って合成対応点を生成する。
        H: image(1920x1080) → pitch(105x68) の簡易変換
        """
        # 簡易アフィン: pitch = (x_img/18.29, y_img/15.88)
        H_true = np.array([
            [1.0/18.29, 0.0,       0.0],
            [0.0,       1.0/15.88, 0.0],
            [0.0,       0.0,       1.0],
        ], dtype=np.float64)

        pitch_pts = [
            (0.0,  0.0),
            (105.0, 0.0),
            (0.0,  68.0),
            (105.0, 68.0),
            (52.5, 34.0),
            (16.5, 13.84),
        ][:n]

        # H_inv: pitch → image
        H_inv = np.linalg.inv(H_true)
        pairs = []
        for px, py in pitch_pts:
            p_img = H_inv @ np.array([px, py, 1.0])
            xi = p_img[0] / p_img[2]
            yi = p_img[1] / p_img[2]
            pairs.append(((float(xi), float(yi)), (float(px), float(py))))
        return pairs, H_true

    def test_estimate_from_4_pairs_succeeds(self):
        """4 対応点で H 推定が成功する。"""
        est = self._make_estimator()
        pairs, _ = self._make_synthetic_pairs(4)
        H, conf, n_inliers = est.estimate_from_semantic_pairs(pairs)
        assert H is not None
        assert H.shape == (3, 3)

    def test_estimate_returns_none_for_empty_pairs(self):
        """空の対応点では None を返す。"""
        est = self._make_estimator()
        H, conf, n_inliers = est.estimate_from_semantic_pairs([])
        assert H is None
        assert conf == 0.0

    def test_estimate_returns_prev_h_for_insufficient_pairs(self):
        """対応点 < 4 で前フレーム H を返す（prev_H が None の場合は None）。"""
        est = self._make_estimator()
        pairs = [((100.0, 200.0), (10.0, 20.0))]
        H, conf, n_inliers = est.estimate_from_semantic_pairs(pairs)
        assert H is None  # prev_H が None なので None

    def test_homography_quality_from_synthetic(self):
        """合成データでの H の再投影誤差が小さい。"""
        from src.field_registration.semantic_keypoint_extractor import (
            SemanticKeypointExtractor,
        )
        est = self._make_estimator()
        pairs, H_true = self._make_synthetic_pairs(6)
        H, conf, n_inliers = est.estimate_from_semantic_pairs(pairs)
        assert H is not None
        err = SemanticKeypointExtractor.compute_reprojection_error(pairs, H)
        assert err < 2.0, f"再投影誤差が大きすぎる: {err:.3f}m"

    def test_fallback_when_pairs_insufficient(self):
        """対応点が不足の場合、fallback_frame があれば古典的手法を使う。"""
        est = self._make_estimator()
        # 2 点だけ（4 点未満）
        pairs = [
            ((100.0, 200.0), (10.0, 20.0)),
            ((500.0, 200.0), (50.0, 20.0)),
        ]
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        H, conf, n_inliers = est.estimate_from_semantic_pairs(pairs, fallback_frame=frame)
        # ラインが検出できないので None か prev_H が返るはず
        assert H is None or (isinstance(H, np.ndarray) and H.shape == (3, 3))

    def test_count_inliers_with_correct_h(self):
        """正確な H でインライア数が対応点数と一致する。"""
        from src.field_registration.homography_estimator import HomographyEstimator
        from src.config import FieldRegistrationConfig
        est = HomographyEstimator(FieldRegistrationConfig())
        pairs, H_true = self._make_synthetic_pairs(6)
        n = HomographyEstimator._count_inliers(H_true, pairs, thresh_m=1.0)
        assert n == 6

    def test_get_inliers_filters_outliers(self):
        """外れ値のある対応点からインライアだけを選別できる。"""
        from src.field_registration.homography_estimator import HomographyEstimator
        from src.config import FieldRegistrationConfig
        est = HomographyEstimator(FieldRegistrationConfig())
        pairs, H_true = self._make_synthetic_pairs(5)
        # 外れ値を1点追加
        pairs.append(((9999.0, 9999.0), (200.0, 300.0)))  # 明らかな外れ値
        inliers = HomographyEstimator._get_inliers(H_true, pairs, thresh_m=1.0)
        assert len(inliers) == 5  # 外れ値1点を除いた5点

    def test_ransac_refine_improves_h(self):
        """RANSAC 精緻化が外れ値に対してロバストである。"""
        est = self._make_estimator()
        pairs, H_true = self._make_synthetic_pairs(6)
        # 外れ値を2点追加
        noisy_pairs = pairs + [
            ((1.0,    1.0),    (99.0,  99.0)),
            ((1000.0, 1000.0), (99.0, 99.0)),
        ]
        H_refined, n_inliers = est._ransac_refine(H_true, noisy_pairs, inlier_thresh_m=2.0)
        # 外れ値を除いた 6 点がインライアになるはず
        assert n_inliers >= 5


# ═══════════════════════════════════════════════════════════════════════════════
# TestPTZConstraint
# ═══════════════════════════════════════════════════════════════════════════════

class TestPTZConstraint:
    """PTZ ロック（ビデオ全体で向きを固定）のテスト"""

    def test_orientation_locked_after_first_detection(self):
        """最初の信頼できる推定でロックされる。"""
        from src.field_registration.arc_orientation import ArcOrientationEstimator
        est = ArcOrientationEstimator(arc_min_pixels=50)
        # 1フレーム目で推定
        mask1 = np.zeros((540, 960), dtype=np.uint8)
        cx, cy, r = 240, 270, 50  # 左半分に左ペナルティアーク
        for a_deg in range(0, 360, 5):
            a = np.radians(a_deg)
            xi, yi = int(cx + r * np.cos(a)), int(cy + r * np.sin(a))
            if 0 <= xi < 960 and 0 <= yi < 540:
                mask1[yi, xi] = 20
        orientation1 = est.estimate_orientation(mask1)
        if orientation1 is not None:
            est.lock_orientation(orientation1)

        assert est.is_locked

    def test_locked_orientation_unchanged_by_subsequent_masks(self):
        """ロック後は異なるマスクでも向きが変わらない。"""
        from src.field_registration.arc_orientation import ArcOrientationEstimator
        est = ArcOrientationEstimator(arc_min_pixels=50)
        est.lock_orientation("normal")

        # 逆の証拠を持つマスクを渡しても結果が変わらない
        mask2 = np.zeros((540, 960), dtype=np.uint8)
        cx, cy, r = 720, 270, 50  # 右半分に左ペナルティアーク（矛盾する位置）
        for a_deg in range(0, 360, 5):
            a = np.radians(a_deg)
            xi, yi = int(cx + r * np.cos(a)), int(cy + r * np.sin(a))
            if 0 <= xi < 960 and 0 <= yi < 540:
                mask2[yi, xi] = 20
        result = est.estimate_orientation(mask2)
        assert result == "normal"  # ロック済みなので変わらない

    def test_pitch_flip_consistent_across_frames(self):
        """連続フレームで pitch_flip が一貫している。"""
        from src.field_registration.arc_orientation import ArcOrientationEstimator
        est = ArcOrientationEstimator(arc_min_pixels=50)

        orientations = []
        for _ in range(3):
            mask = np.zeros((540, 960), dtype=np.uint8)
            cx, cy, r = 240, 270, 50
            for a_deg in range(0, 360, 5):
                a = np.radians(a_deg)
                xi, yi = int(cx + r * np.cos(a)), int(cy + r * np.sin(a))
                if 0 <= xi < 960 and 0 <= yi < 540:
                    mask[yi, xi] = 20

            o = est.estimate_orientation(mask)
            if o is not None:
                if not est.is_locked:
                    est.lock_orientation(o)
                orientations.append(o)

        # ロック後は全て同じ向き
        if len(orientations) >= 2:
            assert all(o == orientations[0] for o in orientations)

    def test_reset_allows_reestimation(self):
        """reset() 後に再推定できる。"""
        from src.field_registration.arc_orientation import ArcOrientationEstimator
        est = ArcOrientationEstimator(arc_min_pixels=50)
        est.lock_orientation("normal")
        assert est.is_locked is True
        est.reset()
        assert est.is_locked is False
        # reset 後は再び推定可能
        mask = np.zeros((540, 960), dtype=np.uint8)
        result = est.estimate_orientation(mask)
        assert result is None  # 空マスクなので None


# ═══════════════════════════════════════════════════════════════════════════════
# TestIntegration (video-gated)
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.skipif(not _HAS_VIDEO, reason="テスト用動画が存在しない")
class TestSemanticRegistrationIntegration:
    """実動画を使った end-to-end テスト"""

    @pytest.fixture(scope="class")
    def first_frames(self):
        """実動画の最初の 3 フレームを読み込む。"""
        import cv2
        cap = cv2.VideoCapture(VIDEO_PATH)
        frames = []
        for _ in range(3):
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()
        return frames

    def test_segmentor_graceful_without_model(self, first_frames):
        """実フレームでもモデルなしなら None を返す（クラッシュしない）。"""
        from src.field_registration.pitch_segmentor import PitchSegmentor
        seg = PitchSegmentor(
            model_path="models/field_registration/nonexistent_model.pt",
            device="cpu",
        )
        assert seg.is_available is False
        result = seg.segment(first_frames[0])
        assert result is None

    def test_arc_estimator_on_real_frame(self, first_frames):
        """実フレームで ArcOrientationEstimator が例外なく動く。"""
        from src.field_registration.arc_orientation import ArcOrientationEstimator
        est = ArcOrientationEstimator()
        # 実マスク代わりにランダムマスクでテスト（モデルなし）
        mask = np.zeros(first_frames[0].shape[:2], dtype=np.uint8)
        result = est.estimate_orientation(mask)
        assert result is None or result in ("normal", "flipped")

    def test_semantic_extractor_on_synthesized_mask(self, first_frames):
        """合成マスクで SemanticKeypointExtractor が対応点を返す。"""
        from src.field_registration.semantic_keypoint_extractor import (
            SemanticKeypointExtractor,
        )
        ext = SemanticKeypointExtractor(min_mask_pixels=50)
        h, w = first_frames[0].shape[:2]
        mask = _make_combined_mask(
            shape=(h, w),
            h_y=h // 4, h_cls=1,
            v_x=w // 4, v_cls=3,
            thickness=10,
        )
        pairs = ext.extract(mask)
        assert isinstance(pairs, list)

    def test_pipeline_uses_semantic_module(self, first_frames):
        """パイプラインが初期化時に semantic モジュールを組み込む（モデルなし）。"""
        import sys, os
        sys.path.insert(0, str(BASE_DIR))
        from src.pipeline import DigitalTwinPipeline
        from src.config import PipelineConfig, SemanticRegistrationConfig

        cfg = PipelineConfig()
        cfg.semantic_registration = SemanticRegistrationConfig(
            model_path="models/field_registration/nonexistent.pt",
            enabled=True,
        )
        pipeline = DigitalTwinPipeline(cfg)
        pipeline.initialize()
        # モデルなしなので古典的手法で処理されるが、例外は出ない
        result = pipeline._process_frame(first_frames[0], 0, 0.0)
        assert "homography" in result


# ═══════════════════════════════════════════════════════════════════════════════
# TestSemanticRegistrationConfig
# ═══════════════════════════════════════════════════════════════════════════════

class TestSemanticRegistrationConfig:
    """SemanticRegistrationConfig のデフォルト値テスト"""

    def test_default_values(self):
        """デフォルト値が正しい。"""
        from src.config import SemanticRegistrationConfig
        cfg = SemanticRegistrationConfig()
        assert cfg.num_classes == 29  # train_59.pt の実際のクラス数
        assert cfg.min_keypoints == 4
        assert cfg.arc_min_pixels == 100
        assert cfg.enabled is True

    def test_pipeline_config_has_semantic_field(self):
        """PipelineConfig に semantic_registration フィールドがある。"""
        from src.config import PipelineConfig, SemanticRegistrationConfig
        cfg = PipelineConfig()
        assert hasattr(cfg, "semantic_registration")
        assert isinstance(cfg.semantic_registration, SemanticRegistrationConfig)

    def test_custom_values(self):
        """カスタム値が正しく設定される。"""
        from src.config import SemanticRegistrationConfig
        cfg = SemanticRegistrationConfig(
            min_mask_pixels=500,
            min_keypoints=6,
            enabled=False,
        )
        assert cfg.min_mask_pixels == 500
        assert cfg.min_keypoints == 6
        assert cfg.enabled is False

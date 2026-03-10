"""
ホモグラフィ推定モジュール（Stage 2A）- Day 9-10 実装

パイプライン:
  LineDetector  → ラインセグメント群
  ライン分類（水平 / 垂直）
  RANSAC仮説列挙 → 各仮説で Kornia DLT → スコアリング → 最良 H を採用

座標系:
  src_pts: 入力画像の画素座標 [px]
  dst_pts: FIFA標準ピッチ座標 [m]  (x: 0–105, y: 0–68, 原点=ピッチ左上)

H の意味: dst_homog ≈ H @ src_homog
           (Kornia find_homography_dlt の規約: points1=image, points2=pitch)
"""
from __future__ import annotations

import itertools
import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import kornia
    import torch
    _KORNIA_OK = True
except ImportError:
    _KORNIA_OK = False

from src.config import FieldRegistrationConfig
from src.field_registration.line_detector import LineDetector, LineSegment
from src.field_registration.keypoint_extractor import KeypointExtractor
from src.field_registration.semantic_keypoint_extractor import (
    CorrespondencePair,
    SemanticKeypointExtractor,
)

logger = logging.getLogger(__name__)

# ─── FIFA標準ピッチのライン座標（メートル）─────────────────────────────────
# ピッチ幅方向 (y 座標): タッチライン・ペナルティエリア側線
_PITCH_H_Y: List[float] = [0.0, 13.84, 54.16, 68.0]
# ピッチ長さ方向 (x 座標): ゴールライン・ペナルティエリア・ハーフウェイライン
_PITCH_V_X: List[float] = [0.0, 16.5, 52.5, 88.5, 105.0]

# RANSAC の最大仮説数
_MAX_HYPOTHESES = 80
# _ransac_h_only: y 割り当て候補の最大保持数（ratio_score 上位）
_MAX_Y_CANDIDATES = 20
# スコアリング: インライア判定距離 [m]（ピッチ座標系）
_INLIER_DIST_M = 3.0


class HomographyEstimator:
    """
    白線ラインセグメントからホモグラフィ行列 H を推定するクラス。

    使い方:
        est = HomographyEstimator(cfg)
        H, conf, n_inliers = est.estimate(frame_bgr)
        # 事前に LineDetector で検出済みのセグメントを渡す場合:
        H, conf, n_inliers = est.estimate(frame_bgr, line_segments=segs)
    """

    # FIFA 105m×68m ピッチの主要キーポイント（後方互換のため保持）
    PITCH_KEYPOINTS = {
        "top_left":      np.array([0.0, 0.0]),
        "top_right":     np.array([105.0, 0.0]),
        "bottom_left":   np.array([0.0, 68.0]),
        "bottom_right":  np.array([105.0, 68.0]),
        "center_top":    np.array([52.5, 0.0]),
        "center_bottom": np.array([52.5, 68.0]),
        "center":        np.array([52.5, 34.0]),
        "pen_left_tl":   np.array([0.0, 13.84]),
        "pen_left_tr":   np.array([16.5, 13.84]),
        "pen_left_bl":   np.array([0.0, 54.16]),
        "pen_left_br":   np.array([16.5, 54.16]),
        "pen_right_tl":  np.array([88.5, 13.84]),
        "pen_right_tr":  np.array([105.0, 13.84]),
        "pen_right_bl":  np.array([88.5, 54.16]),
        "pen_right_br":  np.array([105.0, 54.16]),
    }

    # EMA 平滑化の係数（古典的手法デフォルト）
    # Phase 2 Day 17: DL セマンティックパスでは信頼度に応じて動的に変更
    EMA_ALPHA: float = 0.3          # 古典的手法: 固定 0.3
    EMA_ALPHA_DL_HIGH: float = 0.5  # DL 高信頼（conf>0.7）: より素早く追従
    EMA_ALPHA_DL_MID:  float = 0.35 # DL 中信頼（conf>0.4）
    EMA_ALPHA_DL_LOW:  float = 0.2  # DL 低信頼（conf≤0.4）: 保守的
    # DL セマンティック reprojection error の上限 [m]（これ以上ならリジェクト）
    MAX_REPROJECTION_ERROR_M: float = 5.0

    # アダプティブガード: 連続ガード失敗ストリークの閾値
    # GUARD_RELAX_STREAK フレーム以上連続失敗 → 基本閾値 × 3 に緩和
    # GUARD_PAN_STREAK  フレーム以上連続失敗 → 基本閾値 × 8 に緩和（明らかなパン）
    GUARD_RELAX_STREAK: int = 4
    GUARD_PAN_STREAK: int = 8

    def __init__(self, config: FieldRegistrationConfig):
        self.cfg = config
        self._prev_H: Optional[np.ndarray] = None
        self._smooth_H: Optional[np.ndarray] = None   # EMA 平滑化済み H
        self._guard_fail_streak: int = 0              # 連続ガード失敗カウンタ
        self._line_detector = LineDetector()
        self._keypoint_extractor = KeypointExtractor()

    # ──────────────────────────────────────────────────────────────
    # 公開 API
    # ──────────────────────────────────────────────────────────────

    def estimate(
        self,
        frame: np.ndarray,
        line_segments: Optional[List[LineSegment]] = None,
    ) -> Tuple[Optional[np.ndarray], float, int]:
        """
        フレームからホモグラフィ行列 H を推定する。

        Args:
            frame: BGR カラー画像
            line_segments: 事前検出済みセグメント（省略時は内部で LineDetector を呼ぶ）

        Returns:
            (H, confidence, num_inliers)
              H         : (3,3) np.ndarray  image→pitch [m]  / 推定失敗時は None or prev_H
              confidence: 0.0–1.0
              num_inliers: RANSAC スコアリングで得たインライア数
        """
        # 1. ライン検出
        if line_segments is None:
            line_segments = self._line_detector.detect(frame)

        if len(line_segments) < 4:
            logger.debug(f"ライン検出数不足 ({len(line_segments)}本)")
            return self._prev_H, 0.0, 0

        # 2. 水平 / 垂直に分類
        h_segs, v_segs = self._classify_lines(line_segments)

        if len(h_segs) < 2:
            logger.debug(f"水平ライン不足 H={len(h_segs)}")
            return self._prev_H, 0.0, 0

        # 3. RANSAC
        if len(v_segs) >= 1:
            # Case A: 水平 + 垂直ライン両方あり → 交点ベース RANSAC
            best_H, best_score, best_inliers = self._ransac_estimate(
                h_segs, v_segs, frame.shape[1], frame.shape[0]
            )
        else:
            # Case B: 水平ラインのみ → y座標間隔比率ベース RANSAC
            logger.debug("垂直ライン未検出: 水平ライン間隔比率法でホモグラフィを推定")
            best_H, best_score, best_inliers = self._ransac_h_only(
                h_segs, frame.shape[1], frame.shape[0]
            )

        if best_H is None:
            logger.debug("全仮説で DLT 失敗")
            return self._prev_H, 0.0, 0

        # 4. ホモグラフィガードチェック（急激な変動を棄却 / アダプティブ閾値）
        if self._prev_H is not None:
            diff = float(np.linalg.norm(best_H - self._prev_H, "fro"))
            effective_threshold = self._adaptive_guard_threshold()
            if diff > effective_threshold:
                self._guard_fail_streak += 1
                logger.warning(
                    f"H変動大 (Frobenius={diff:.1f}, threshold={effective_threshold:.0f}, "
                    f"streak={self._guard_fail_streak})。前フレームを使用。"
                )
                return self._prev_H, 0.0, 0
            else:
                # ガード通過: カメラパン回復後は EMA をリセットして新 H に素早く収束させる
                if self._guard_fail_streak >= self.GUARD_PAN_STREAK:
                    logger.info(
                        f"カメラパン回復検出 (streak={self._guard_fail_streak} → 0)。"
                        "EMA をリセットして新 H に収束させます。"
                    )
                    self._smooth_H = None
                self._guard_fail_streak = 0
        else:
            # 初回フレーム
            self._guard_fail_streak = 0

        self._prev_H = best_H

        # 5. EMA 平滑化
        smoothed_H = self._apply_ema(best_H)

        confidence = min(1.0, best_inliers / 20.0)
        logger.info(
            f"HomographyEstimator: H推定成功 "
            f"score={best_score:.1f} inliers={best_inliers} kornia={_KORNIA_OK} "
            f"ema={'on' if self._smooth_H is not None else 'init'} "
            f"guard_streak={self._guard_fail_streak}"
        )
        return smoothed_H, confidence, best_inliers

    # ──────────────────────────────────────────────────────────────
    # EMA 平滑化
    # ──────────────────────────────────────────────────────────────

    def _apply_ema(
        self, H_new: np.ndarray, alpha: Optional[float] = None
    ) -> np.ndarray:
        """
        指数移動平均（EMA）で H 行列を平滑化する。

        Day 17: DL セマンティックパスでは信頼度に応じて alpha を変更可能。
          - alpha=0.5 (DL高信頼): 素早く新 H に追従
          - alpha=0.3 (古典的デフォルト): 強めの平滑化
          - alpha=0.2 (DL低信頼): 保守的

        Returns:
            EMA 平滑化済みの H (3×3, float64)
        """
        if self._smooth_H is None:
            self._smooth_H = H_new.copy()
        else:
            a = alpha if alpha is not None else self.EMA_ALPHA
            self._smooth_H = a * H_new + (1.0 - a) * self._smooth_H
        return self._smooth_H.copy()

    def _adaptive_guard_threshold(self) -> float:
        """
        連続ガード失敗ストリークに応じてホモグラフィガードの閾値を動的に調整する。

        ストリーク 0–3:  基本閾値（安定区間）
        ストリーク 4–7:  × 3 に緩和（変化中）
        ストリーク 8+:   × 8 に緩和（明らかなカメラパン区間）

        カメラパン中は RANSAC 結果が前フレーム H と大きく異なるため、
        閾値を緩和して新しい H を積極的に受け入れる。
        パン後の良い H を受け入れたら、EMA をリセットして素早く収束させる。
        """
        base = self.cfg.homography_guard_threshold
        if self._guard_fail_streak >= self.GUARD_PAN_STREAK:
            return base * 8.0
        elif self._guard_fail_streak >= self.GUARD_RELAX_STREAK:
            return base * 3.0
        return base

    def estimate_from_semantic_pairs(
        self,
        pairs: List[CorrespondencePair],
        fallback_frame: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[np.ndarray], float, int]:
        """
        セマンティックキーポイント対応点から H を推定する（Phase 2 Day 9-10）。

        古典的な RANSAC + ライン交点の代わりに、DL セグメンテーションで得られた
        (画像座標, ピッチ座標) ペアを直接使って DLT を実行する。

        DL 推定失敗時は fallback_frame が与えられていれば古典的手法にフォールバック。

        Args:
            pairs:          [(img_pt, pitch_pt), ...] 対応点ペア
            fallback_frame: フォールバック用 BGR フレーム（省略可）

        Returns:
            (H, confidence, num_inliers) ※ 既存の estimate() と同じフォーマット
        """
        # 十分な対応点がない場合はフォールバック
        if len(pairs) < 4:
            logger.debug(
                f"estimate_from_semantic_pairs: 対応点不足 ({len(pairs)}点)"
                " → 古典的手法へフォールバック"
            )
            if fallback_frame is not None:
                return self.estimate(fallback_frame)
            return self._prev_H, 0.0, 0

        # src: 画像座標, dst: ピッチ座標
        src_pts = [[p[0][0], p[0][1]] for p in pairs]
        dst_pts = [[p[1][0], p[1][1]] for p in pairs]

        H_raw = self._compute_dlt(src_pts, dst_pts)

        if H_raw is None:
            logger.debug("estimate_from_semantic_pairs: DLT 失敗")
            if fallback_frame is not None:
                return self.estimate(fallback_frame)
            return self._prev_H, 0.0, 0

        # RANSAC で外れ値を除いた精緻化
        H_refined, n_inliers = self._ransac_refine(H_raw, pairs)
        if H_refined is None:
            H_refined = H_raw
            n_inliers = self._count_inliers(H_raw, pairs)

        # ホモグラフィガードチェック
        if self._prev_H is not None:
            diff = float(np.linalg.norm(H_refined - self._prev_H, "fro"))
            effective_threshold = self._adaptive_guard_threshold()
            if diff > effective_threshold:
                self._guard_fail_streak += 1
                logger.warning(
                    f"semantic H 変動大 (Frobenius={diff:.1f},"
                    f" threshold={effective_threshold:.0f},"
                    f" streak={self._guard_fail_streak})。前フレームを使用。"
                )
                if fallback_frame is not None:
                    return self.estimate(fallback_frame)
                return self._prev_H, 0.0, 0
            else:
                if self._guard_fail_streak >= self.GUARD_PAN_STREAK:
                    logger.info("semantic: カメラパン回復 → EMA リセット")
                    self._smooth_H = None
                self._guard_fail_streak = 0
        else:
            self._guard_fail_streak = 0

        # ── Day 17: reprojection error バリデーション ──
        reproj_err = self._compute_reprojection_error(H_refined, pairs)
        if reproj_err > self.MAX_REPROJECTION_ERROR_M:
            logger.warning(
                f"semantic H: 再投影誤差過大 ({reproj_err:.2f}m > "
                f"{self.MAX_REPROJECTION_ERROR_M:.1f}m) → 古典的手法フォールバック"
            )
            if fallback_frame is not None:
                return self.estimate(fallback_frame)
            return self._prev_H, 0.0, 0

        self._prev_H = H_refined
        confidence = min(1.0, n_inliers / 8.0)

        # ── Day 17: 信頼度連動 EMA ──
        if confidence > 0.7:
            ema_alpha = self.EMA_ALPHA_DL_HIGH   # 0.5: DL高信頼 → 素早く追従
        elif confidence > 0.4:
            ema_alpha = self.EMA_ALPHA_DL_MID    # 0.35
        else:
            ema_alpha = self.EMA_ALPHA_DL_LOW    # 0.2: 保守的

        smoothed_H = self._apply_ema(H_refined, alpha=ema_alpha)

        logger.info(
            f"estimate_from_semantic_pairs: H 推定成功"
            f" pairs={len(pairs)} inliers={n_inliers} conf={confidence:.2f}"
            f" reproj={reproj_err:.2f}m ema_alpha={ema_alpha:.2f}"
        )
        return smoothed_H, confidence, n_inliers

    def _compute_reprojection_error(
        self,
        H: np.ndarray,
        pairs: List[CorrespondencePair],
    ) -> float:
        """
        対応点の再投影誤差の平均 [m] を計算する（Day 17 DL品質バリデーション用）。

        H を使って画像座標 → ピッチ座標に変換し、実際のピッチ座標との
        ユークリッド距離の平均を返す。

        Returns:
            平均再投影誤差 [m]（pairs が空の場合は 0.0）
        """
        if not pairs:
            return 0.0
        errors = []
        for img_pt, pitch_pt in pairs:
            px = np.array([img_pt[0], img_pt[1], 1.0], dtype=np.float64)
            projected = H @ px
            if abs(projected[2]) < 1e-8:
                continue
            pred = projected[:2] / projected[2]
            err = float(np.linalg.norm(pred - np.array(pitch_pt)))
            errors.append(err)
        return float(np.mean(errors)) if errors else 0.0

    def _ransac_refine(
        self,
        H_init: np.ndarray,
        pairs: List[CorrespondencePair],
        inlier_thresh_m: float = 3.0,
        n_iter: int = 30,
    ) -> Tuple[Optional[np.ndarray], int]:
        """
        セマンティック対応点に対して RANSAC でインライア集合を選別し H を精緻化する。

        Args:
            H_init:          初期 H（DLT 結果）
            pairs:           対応点ペア
            inlier_thresh_m: インライア判定距離 [m]
            n_iter:          RANSAC 反復数

        Returns:
            (H_best, n_inliers)
        """
        n = len(pairs)
        if n < 4:
            return None, 0

        rng = np.random.default_rng(0)
        best_H = None
        best_n_inliers = -1

        for _ in range(n_iter):
            # 4 点をランダムサンプリング
            idx = rng.choice(n, size=4, replace=False)
            sub = [pairs[i] for i in idx]
            src_s = [[p[0][0], p[0][1]] for p in sub]
            dst_s = [[p[1][0], p[1][1]] for p in sub]
            H_cand = self._compute_dlt(src_s, dst_s)
            if H_cand is None:
                continue

            n_inl = self._count_inliers(H_cand, pairs, inlier_thresh_m)
            if n_inl > best_n_inliers:
                best_n_inliers = n_inl
                best_H = H_cand

        # 最良インライア集合で再計算
        if best_H is not None:
            inlier_pairs = self._get_inliers(best_H, pairs, inlier_thresh_m)
            if len(inlier_pairs) >= 4:
                src_f = [[p[0][0], p[0][1]] for p in inlier_pairs]
                dst_f = [[p[1][0], p[1][1]] for p in inlier_pairs]
                H_final = self._compute_dlt(src_f, dst_f)
                if H_final is not None:
                    best_H = H_final
                    best_n_inliers = len(inlier_pairs)

        return best_H, best_n_inliers

    @staticmethod
    def _count_inliers(
        H: np.ndarray,
        pairs: List[CorrespondencePair],
        thresh_m: float = 3.0,
    ) -> int:
        """H に対してインライア数を数える。"""
        count = 0
        for (xi, yi), (px, py) in pairs:
            p = H @ np.array([xi, yi, 1.0])
            if abs(p[2]) < 1e-9:
                continue
            pred_x = p[0] / p[2]
            pred_y = p[1] / p[2]
            dist = np.sqrt((pred_x - px) ** 2 + (pred_y - py) ** 2)
            if dist < thresh_m:
                count += 1
        return count

    @staticmethod
    def _get_inliers(
        H: np.ndarray,
        pairs: List[CorrespondencePair],
        thresh_m: float = 3.0,
    ) -> List[CorrespondencePair]:
        """H に対してインライアのペアを返す。"""
        result = []
        for pair in pairs:
            (xi, yi), (px, py) = pair
            p = H @ np.array([xi, yi, 1.0])
            if abs(p[2]) < 1e-9:
                continue
            pred_x = p[0] / p[2]
            pred_y = p[1] / p[2]
            dist = np.sqrt((pred_x - px) ** 2 + (pred_y - py) ** 2)
            if dist < thresh_m:
                result.append(pair)
        return result

    def reset_smoothing(self) -> None:
        """平滑化状態・ガードカウンタをリセットする（シーン切り替えなどに使用）。"""
        self._smooth_H = None
        self._prev_H = None
        self._guard_fail_streak = 0

    # ──────────────────────────────────────────────────────────────
    # ライン分類
    # ──────────────────────────────────────────────────────────────

    @staticmethod
    def _classify_lines(
        segments: List[LineSegment],
    ) -> Tuple[List[LineSegment], List[LineSegment]]:
        """
        ラインを水平 (H) / 垂直 (V) に分類する。

        水平ライン: |angle| < 40° または |angle| > 140°
        垂直ライン: 50° < |angle| < 130°
        斜め(40–50°, 130–140°) は除外。
        """
        h_segs: List[LineSegment] = []
        v_segs: List[LineSegment] = []
        for seg in segments:
            x1, y1, x2, y2 = seg
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if angle < 40 or angle > 140:
                h_segs.append(seg)
            elif 50 < angle < 130:
                v_segs.append(seg)
        return h_segs, v_segs

    # ──────────────────────────────────────────────────────────────
    # RANSAC（水平ライン + 垂直ライン）
    # ──────────────────────────────────────────────────────────────

    def _ransac_h_only(
        self,
        h_segs: List[LineSegment],
        frame_w: int,
        frame_h: int,
    ) -> Tuple[Optional[np.ndarray], float, int]:
        """
        水平ラインのみが検出された場合のホモグラフィ推定。

        Phase 2 改善点:
          - 4クラスタに加え 3クラスタでも推定を試みる（部分ピッチ対応）
          - x 方向の割り当てを複数試みる（_X_PAIR_CANDIDATES）
          - 仮説を ratio_score でソートして上位 _MAX_Y_CANDIDATES 件のみ使用

        アルゴリズム:
          1. 水平ラインを y 位置でクラスタリング（20px 以内を同一クラスタ）
          2. n=4, n=3 のクラスタ組み合わせを FIFA ピッチ水平ライン部分集合に割り当て
          3. y 間隔比率でスコアリングし上位候補を選別
          4. 各候補 × x 割り当てペア の DLT → スコアリング → 最良 H を採用
        """
        # Step 1: y クラスタリング
        clusters = self._cluster_by_y(h_segs, threshold_px=20.0)
        if len(clusters) < 2:
            return None, -1.0, 0

        clusters = sorted(clusters, key=lambda c: c["y_mean"])
        n_c = len(clusters)

        # x 方向割り当てペア: (pitch_x_left, pitch_x_right)
        # カメラパン時にピッチ全体が映っていない場合に部分ピッチを許容する
        _X_PAIR_CANDIDATES: List[Tuple[float, float]] = [
            (0.0, 105.0),   # 全ピッチ（デフォルト）
            (16.5, 105.0),  # 左ペナルティエリア以降
            (0.0, 88.5),    # 右ペナルティエリアまで
            (16.5, 88.5),   # 中央エリア
        ]

        # Step 2: y 割り当て候補を収集（4クラスタ優先, 次に 3クラスタ）
        y_candidates: List[Tuple[float, List[dict], List[float]]] = []

        for n_select in [4, 3]:
            if n_c < n_select:
                continue
            for pitch_ys_tuple in itertools.combinations(_PITCH_H_Y, n_select):
                pitch_ys_sub = list(pitch_ys_tuple)
                for ci in itertools.combinations(range(n_c), n_select):
                    sel = [clusters[i] for i in ci]
                    sel_sorted = sorted(sel, key=lambda c: c["y_mean"])
                    y_imgs = [c["y_mean"] for c in sel_sorted]

                    # Step 3: y 間隔比率でスコアリング
                    ratio_score = self._score_y_spacing(y_imgs, pitch_ys_sub)
                    if ratio_score < 0.4:
                        continue

                    y_candidates.append((ratio_score, sel_sorted, pitch_ys_sub))

            # 4クラスタで上位候補が十分得られた場合は 3クラスタは省略
            if len(y_candidates) >= _MAX_Y_CANDIDATES:
                break

        if not y_candidates:
            return None, -1.0, 0

        # ratio_score 上位 _MAX_Y_CANDIDATES 件に絞る
        y_candidates.sort(key=lambda x: x[0], reverse=True)
        y_candidates = y_candidates[:_MAX_Y_CANDIDATES]

        best_H: Optional[np.ndarray] = None
        best_score = -1.0
        best_inliers = 0
        best_ratio_score = -1.0

        # Step 4: 各 y 候補 × x ペアで DLT を実行
        for ratio_score, sel_sorted, pitch_ys in y_candidates:
            for px_left, px_right in _X_PAIR_CANDIDATES:
                src_pts: List[List[float]] = []
                dst_pts: List[List[float]] = []
                for cluster, py in zip(sel_sorted, pitch_ys):
                    x_min = min(min(s[0], s[2]) for s in cluster["segs"])
                    x_max = max(max(s[0], s[2]) for s in cluster["segs"])
                    y_img = cluster["y_mean"]
                    src_pts.append([x_min, y_img])
                    dst_pts.append([px_left, py])
                    src_pts.append([x_max, y_img])
                    dst_pts.append([px_right, py])

                if len(src_pts) < 4:
                    continue

                H = self._compute_dlt(src_pts, dst_pts)
                if H is None:
                    continue

                score, inliers = self._score_homography(H, h_segs)
                combined = score + ratio_score * 5
                if combined > best_score:
                    best_score = combined
                    best_H = H
                    best_inliers = inliers
                    best_ratio_score = ratio_score

        logger.debug(
            f"_ransac_h_only: clusters={n_c} y_candidates={len(y_candidates)} "
            f"best_inliers={best_inliers} ratio_score={best_ratio_score:.3f}"
        )
        return best_H, best_score, best_inliers

    @staticmethod
    def _cluster_by_y(
        segments: List[LineSegment], threshold_px: float = 20.0
    ) -> List[dict]:
        """水平ラインを y 座標でクラスタリングし、クラスタ辞書のリストを返す。"""
        if not segments:
            return []
        segs_by_y = sorted(segments, key=lambda s: (s[1] + s[3]) / 2)
        clusters: List[dict] = []
        for seg in segs_by_y:
            y = (seg[1] + seg[3]) / 2
            if clusters and abs(y - clusters[-1]["y_mean"]) < threshold_px:
                clusters[-1]["segs"].append(seg)
                ys = [(s[1] + s[3]) / 2 for s in clusters[-1]["segs"]]
                clusters[-1]["y_mean"] = float(np.mean(ys))
            else:
                clusters.append({"y_mean": y, "segs": [seg]})
        return clusters

    @staticmethod
    def _score_y_spacing(
        y_imgs: List[float], pitch_ys: List[float]
    ) -> float:
        """
        画像上の y 位置リストがピッチの y 座標リストの間隔比率に一致するか採点する。

        Returns: 0.0–1.0 (1.0 = 完全一致)
        """
        if len(y_imgs) < 2 or len(pitch_ys) < 2:
            return 0.0
        total_img = y_imgs[-1] - y_imgs[0]
        total_pitch = pitch_ys[-1] - pitch_ys[0]
        if total_img < 1 or total_pitch < 1:
            return 0.0
        errors = []
        for yi, py in zip(y_imgs[1:], pitch_ys[1:]):
            expected_ratio = (py - pitch_ys[0]) / total_pitch
            actual_ratio = (yi - y_imgs[0]) / total_img
            errors.append(abs(expected_ratio - actual_ratio))
        return max(0.0, 1.0 - np.mean(errors) * 3)

    def _ransac_estimate(
        self,
        h_segs: List[LineSegment],
        v_segs: List[LineSegment],
        frame_w: int,
        frame_h: int,
    ) -> Tuple[Optional[np.ndarray], float, int]:
        """
        仮説列挙 + DLT + スコアリングで最良の H を返す。

        仮説の構成:
          - h_segs から 2 本選ぶ（far/near タッチライン候補）
          - 正逆割り当て（タッチライン y=0m or y=68m）を試す
          - v_segs から 2–3 本選び _PITCH_V_X の部分集合に割り当てる
        """
        def seg_len(s: LineSegment) -> float:
            return float(np.hypot(s[2] - s[0], s[3] - s[1]))

        # 長い順でソートし上位だけ使用
        h_top = sorted(h_segs, key=seg_len, reverse=True)[:5]
        v_top = sorted(v_segs, key=seg_len, reverse=True)[:5]

        # 画像 y 座標でソート（上 = far touchline の仮定に備える）
        h_by_y = sorted(h_top, key=lambda s: (s[1] + s[3]) / 2)
        # 画像 x 座標でソート（左→右順）
        v_by_x = sorted(v_top, key=lambda s: (s[0] + s[2]) / 2)

        best_H: Optional[np.ndarray] = None
        best_score = -1.0
        best_inliers = 0
        n_hyp = 0

        # H-line ペアの全組み合わせ
        for hi, hj in itertools.combinations(range(len(h_by_y)), 2):
            if n_hyp >= _MAX_HYPOTHESES:
                break
            seg_far = h_by_y[hi]   # 画像上側 (smaller y) → far touchline 候補
            seg_near = h_by_y[hj]  # 画像下側 → near touchline 候補

            # far/near の y 割り当てを正逆で試す
            for y_far, y_near in [(0.0, 68.0), (68.0, 0.0)]:
                if n_hyp >= _MAX_HYPOTHESES:
                    break
                h_pitch: Dict[LineSegment, float] = {
                    seg_far: y_far,
                    seg_near: y_near,
                }

                # V-line の部分集合とピッチ x 割り当て
                n_v = len(v_by_x)
                for n_use in range(min(n_v, 2), min(n_v, 3) + 1):
                    for v_indices in itertools.combinations(range(n_v), n_use):
                        if n_hyp >= _MAX_HYPOTHESES:
                            break
                        v_sel = [v_by_x[i] for i in v_indices]
                        # V-lines は左→右順のまま _PITCH_V_X の部分集合に割り当て
                        for pitch_v_sub in itertools.combinations(_PITCH_V_X, n_use):
                            if n_hyp >= _MAX_HYPOTHESES:
                                break
                            v_pitch: Dict[LineSegment, float] = dict(
                                zip(v_sel, pitch_v_sub)
                            )

                            # 対応点を構築（H/V ライン交点）
                            src, dst = self._build_correspondences(
                                [seg_far, seg_near], h_pitch,
                                v_sel, v_pitch,
                            )
                            if len(src) < 4:
                                continue

                            # DLT
                            H = self._compute_dlt(src, dst)
                            n_hyp += 1
                            if H is None:
                                continue

                            # スコアリング
                            score, inliers = self._score_homography(
                                H, h_segs + v_segs
                            )
                            if score > best_score:
                                best_score = score
                                best_H = H
                                best_inliers = inliers

        logger.debug(f"RANSAC: {n_hyp} 仮説を評価, best_score={best_score:.1f}")
        return best_H, best_score, best_inliers

    # ──────────────────────────────────────────────────────────────
    # 対応点の構築
    # ──────────────────────────────────────────────────────────────

    def _build_correspondences(
        self,
        h_lines: List[LineSegment],
        h_pitch_y: Dict[LineSegment, float],
        v_lines: List[LineSegment],
        v_pitch_x: Dict[LineSegment, float],
    ) -> Tuple[List[List[float]], List[List[float]]]:
        """H-ライン × V-ライン の交点と対応するピッチ座標を返す。"""
        src: List[List[float]] = []
        dst: List[List[float]] = []
        for h_seg in h_lines:
            py = h_pitch_y[h_seg]
            for v_seg in v_lines:
                px = v_pitch_x[v_seg]
                pt = self._line_intersect_infinite(h_seg, v_seg)
                if pt is None:
                    continue
                src.append([pt[0], pt[1]])
                dst.append([px, py])
        return src, dst

    # ──────────────────────────────────────────────────────────────
    # 無限直線の交点
    # ──────────────────────────────────────────────────────────────

    @staticmethod
    def _line_intersect_infinite(
        seg_a: LineSegment, seg_b: LineSegment
    ) -> Optional[Tuple[float, float]]:
        """2 本の直線（無限延長）の交点を求める。平行な場合は None。"""
        x1, y1, x2, y2 = seg_a
        x3, y3, x4, y4 = seg_b
        dx1, dy1 = x2 - x1, y2 - y1
        dx2, dy2 = x4 - x3, y4 - y3
        denom = dx1 * dy2 - dy1 * dx2
        if abs(denom) < 1e-6:
            return None
        t = ((x3 - x1) * dy2 - (y3 - y1) * dx2) / denom
        return (x1 + t * dx1, y1 + t * dy1)

    # ──────────────────────────────────────────────────────────────
    # Kornia DLT（フォールバック: OpenCV）
    # ──────────────────────────────────────────────────────────────

    @staticmethod
    def _compute_dlt(
        src_pts: List[List[float]], dst_pts: List[List[float]]
    ) -> Optional[np.ndarray]:
        """
        Kornia DLT（または OpenCV findHomography）で H を推定する。

        src_pts: image pixel coordinates [(x, y), ...]
        dst_pts: pitch meter coordinates [(x, y), ...]

        Returns: H (3×3, float64) または None
        """
        src_arr = np.array(src_pts, dtype=np.float64)
        dst_arr = np.array(dst_pts, dtype=np.float64)

        if _KORNIA_OK:
            try:
                src_t = torch.from_numpy(src_arr).float().unsqueeze(0)  # (1, N, 2)
                dst_t = torch.from_numpy(dst_arr).float().unsqueeze(0)
                H_t = kornia.geometry.find_homography_dlt(src_t, dst_t)  # (1, 3, 3)
                H = H_t[0].cpu().numpy().astype(np.float64)
                if np.isnan(H).any() or np.isinf(H).any():
                    return None
                return H
            except Exception as exc:
                logger.debug(f"Kornia DLT 失敗: {exc}, OpenCV へフォールバック")

        # OpenCV フォールバック
        try:
            H, _ = cv2.findHomography(src_arr, dst_arr, method=0)
            if H is None or np.isnan(H).any():
                return None
            return H.astype(np.float64)
        except Exception:
            return None

    # ──────────────────────────────────────────────────────────────
    # スコアリング
    # ──────────────────────────────────────────────────────────────

    def _score_homography(
        self,
        H: np.ndarray,
        segments: List[LineSegment],
    ) -> Tuple[float, int]:
        """
        H の品質を評価する。

        各ラインセグメントの中点を H でピッチ座標に変換し、
        最近傍ピッチラインまでの距離が _INLIER_DIST_M 以内ならインライア。

        Returns: (score, inlier_count)
        """
        inliers = 0
        for seg in segments:
            mx = (seg[0] + seg[2]) / 2
            my = (seg[1] + seg[3]) / 2
            pt = self._project_point(H, mx, my)
            if pt is None:
                continue
            px, py = pt
            # ピッチ外（±10m マージン）は除外
            if not (-10 < px < 115 and -10 < py < 78):
                continue
            dist = self._dist_to_nearest_pitch_line(px, py)
            if dist <= _INLIER_DIST_M:
                inliers += 1
        return float(inliers), inliers

    @staticmethod
    def _project_point(
        H: np.ndarray, x: float, y: float
    ) -> Optional[Tuple[float, float]]:
        """画素座標 (x, y) を H でピッチ座標に変換する。"""
        p = H @ np.array([x, y, 1.0])
        if abs(p[2]) < 1e-9:
            return None
        return (p[0] / p[2], p[1] / p[2])

    @staticmethod
    def _dist_to_nearest_pitch_line(px: float, py: float) -> float:
        """ピッチ座標 (px, py) から最近傍ピッチライン（H/V）までの距離 [m]。"""
        dist_h = min(abs(py - y) for y in _PITCH_H_Y)
        dist_v = min(abs(px - x) for x in _PITCH_V_X)
        return min(dist_h, dist_v)

    # ──────────────────────────────────────────────────────────────
    # 可視化ユーティリティ
    # ──────────────────────────────────────────────────────────────

    @staticmethod
    def warp_to_birdseye(
        frame: np.ndarray,
        H: np.ndarray,
        pitch_w_m: float = 105.0,
        pitch_h_m: float = 68.0,
        scale_px_per_m: float = 8.0,
    ) -> np.ndarray:
        """
        H (image→pitch [m]) を使ってフレームを鳥瞰図に変換する。

        出力サイズ: (pitch_w_m * scale_px_per_m) × (pitch_h_m * scale_px_per_m) [px]
        """
        out_w = int(pitch_w_m * scale_px_per_m)
        out_h = int(pitch_h_m * scale_px_per_m)
        S = np.array(
            [[scale_px_per_m, 0, 0], [0, scale_px_per_m, 0], [0, 0, 1]],
            dtype=np.float64,
        )
        M_warp = S @ H  # image_px → output_px
        warped = cv2.warpPerspective(frame, M_warp, (out_w, out_h))
        return warped

    @staticmethod
    def draw_pitch_overlay(
        canvas: np.ndarray,
        scale_px_per_m: float = 8.0,
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 1,
    ) -> np.ndarray:
        """
        鳥瞰図キャンバスにピッチライン（FIFA標準）を重ね書きする。

        Args:
            canvas: 鳥瞰図 BGR 画像（warp_to_birdseye の出力）
            scale_px_per_m: キャンバスのスケール [px/m]
        """
        out = canvas.copy()
        s = scale_px_per_m

        def m2px(mx: float, my: float) -> Tuple[int, int]:
            return (int(mx * s), int(my * s))

        pitch_w, pitch_h = 105.0, 68.0

        # 水平ライン
        for y in _PITCH_H_Y:
            cv2.line(out, m2px(0, y), m2px(pitch_w, y), color, thickness, cv2.LINE_AA)

        # 垂直ライン
        for x in _PITCH_V_X:
            cv2.line(out, m2px(x, 0), m2px(x, pitch_h), color, thickness, cv2.LINE_AA)

        # センターサークル (r=9.15m)
        cx, cy = m2px(52.5, 34.0)
        r = int(9.15 * s)
        cv2.circle(out, (cx, cy), r, color, thickness, cv2.LINE_AA)

        # ペナルティスポット
        for px in [11.0, 94.0]:
            cv2.circle(out, m2px(px, 34.0), max(1, int(0.3 * s)), color, -1)

        return out

    # ──────────────────────────────────────────────────────────────
    # 後方互換メソッド（以前のスケルトン実装との互換性維持）
    # ──────────────────────────────────────────────────────────────

    def detect_lines(self, gray: np.ndarray) -> np.ndarray:
        """グレースケール画像からライン群を検出する（後方互換）。"""
        frame_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        segs = self._line_detector.detect(frame_bgr)
        if not segs:
            return np.empty((0, 4), dtype=np.float32)
        return np.array(segs, dtype=np.float32)

"""
チーム分類モジュール（Phase 2 Day 5–6）

ユニフォームカラーの HSV ヒストグラム + k-means (k=2) による
ホーム/アウェイ分類を行う。

アルゴリズム:
  1. 選手 BBox の上部（ジャージ胴体部）の Hue ヒストグラムを特徴量として抽出
  2. 最初の fit_frames フレーム分の特徴量を蓄積して k-means をフィッティング
  3. フィッティング後は各フレームで cluster_id を予測し "home" / "away" を割り当て
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.config import TeamClassifierConfig

logger = logging.getLogger(__name__)


class TeamClassifier:
    """
    ユニフォームカラーによる選手チーム分類器。

    HSV Hue ヒストグラム特徴量 + scikit-learn KMeans (k=2) で
    ホーム/アウェイを識別する。フィッティング前は全選手を "unknown" とする。

    使用方法:
        cfg = TeamClassifierConfig()
        clf = TeamClassifier(cfg)
        for frame, detections in video_frames:
            detections = clf.classify(frame, detections)
            # det["team"] == "home" / "away" / "unknown"
    """

    def __init__(self, config: Optional[TeamClassifierConfig] = None) -> None:
        if config is None:
            config = TeamClassifierConfig()
        self.cfg = config

        self._kmeans = None
        self._is_fitted: bool = False
        self._fit_features: List[np.ndarray] = []   # フィッティング用に蓄積した特徴量
        self._frames_processed: int = 0
        # cluster_id (int) → team label (str) の確定マッピング
        self._cluster_to_team: Dict[int, str] = {0: "home", 1: "away"}

    # ──────────────────────────────────────────────────────────────
    # 特徴量抽出
    # ──────────────────────────────────────────────────────────────

    def extract_jersey_feature(
        self,
        frame: np.ndarray,
        bbox: Tuple[float, float, float, float],
    ) -> Optional[np.ndarray]:
        """
        BBox のジャージ領域から正規化 HSV Hue ヒストグラムを抽出する。

        Args:
            frame : BGR 画像 (H, W, 3)
            bbox  : (x1, y1, x2, y2) ピクセル座標（浮動小数可）

        Returns:
            正規化済み Hue ヒストグラム（shape: (hue_bins,)）、
            抽出失敗時は None
        """
        x1, y1, x2, y2 = (int(v) for v in bbox)
        img_h, img_w = frame.shape[:2]

        # 画像境界にクリップ
        x1 = max(0, min(x1, img_w - 1))
        y1 = max(0, min(y1, img_h - 1))
        x2 = max(x1 + 1, min(x2, img_w))
        y2 = max(y1 + 1, min(y2, img_h))

        bbox_h = y2 - y1
        bbox_w = x2 - x1

        if bbox_h < self.cfg.min_bbox_height or bbox_w < 10:
            return None

        # ジャージ領域: bbox 高の [jersey_top_ratio, jersey_bot_ratio]
        jersey_y1 = y1 + int(bbox_h * self.cfg.jersey_top_ratio)
        jersey_y2 = y1 + int(bbox_h * self.cfg.jersey_bot_ratio)

        if jersey_y2 <= jersey_y1:
            return None

        roi = frame[jersey_y1:jersey_y2, x1:x2]
        if roi.size == 0:
            return None

        # HSV 変換 → Hue チャンネルヒストグラム
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist(
            [hsv], [0], None, [self.cfg.hue_bins], [0, 180]
        )
        hist = hist.flatten().astype(np.float32)

        # L1 正規化（合計が 0 のケースを防ぐ）
        total = hist.sum()
        if total < 1.0:
            return None
        hist = hist / total

        return hist

    # ──────────────────────────────────────────────────────────────
    # k-means フィッティング
    # ──────────────────────────────────────────────────────────────

    def _fit(self, features: List[np.ndarray]) -> None:
        """収集した特徴量で k-means をフィッティングする"""
        from sklearn.cluster import KMeans  # lazy import

        X = np.array(features)
        if len(X) < self.cfg.n_clusters:
            logger.warning(
                f"TeamClassifier: フィッティングデータ不足 "
                f"({len(X)} < {self.cfg.n_clusters})"
            )
            return

        self._kmeans = KMeans(
            n_clusters=self.cfg.n_clusters,
            n_init=10,
            random_state=42,
        )
        self._kmeans.fit(X)
        self._is_fitted = True
        logger.info(
            f"TeamClassifier: k-means フィッティング完了 "
            f"({len(X)} サンプル, k={self.cfg.n_clusters})"
        )

    # ──────────────────────────────────────────────────────────────
    # 分類（メインAPI）
    # ──────────────────────────────────────────────────────────────

    def classify(
        self,
        frame: np.ndarray,
        detections: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        選手 detection リストに team ラベルを付与する。

        ボール (det["class"] == "ball") は team ラベルを付与しない。
        フィッティング前の選手は det["team"] = "unknown" となる。

        Args:
            frame      : BGR 画像
            detections : pipeline._process_frame() の検出結果リスト

        Returns:
            det["team"] が追加された検出結果リスト（in-place 変更 + return）
        """
        self._frames_processed += 1

        # 選手のみに絞って特徴量を抽出
        player_feats: List[Tuple[int, np.ndarray]] = []
        for i, det in enumerate(detections):
            if det.get("class") == "ball":
                continue
            bbox = det.get("bbox")
            if bbox is None:
                continue
            feat = self.extract_jersey_feature(frame, bbox)
            if feat is not None:
                player_feats.append((i, feat))

        # ────── フィッティング前: 特徴量を蓄積しフィット試行 ──────
        if not self._is_fitted:
            for _, feat in player_feats:
                self._fit_features.append(feat)

            if (
                self._frames_processed >= self.cfg.fit_frames
                and len(self._fit_features) >= self.cfg.n_clusters * 3
            ):
                self._fit(self._fit_features)

            # フィット前は全選手を "unknown"
            for det in detections:
                if det.get("class") != "ball":
                    det["team"] = "unknown"
            return detections

        # ────── フィッティング後: predict してラベル付与 ──────
        labeled: set = set()
        for idx, feat in player_feats:
            cluster_id = int(self._kmeans.predict(feat.reshape(1, -1))[0])
            team = self._cluster_to_team.get(cluster_id, "unknown")
            detections[idx]["team"] = team
            labeled.add(idx)

        # 特徴量が取れなかった選手は "unknown"
        for i, det in enumerate(detections):
            if det.get("class") != "ball" and i not in labeled:
                det["team"] = "unknown"

        return detections

    # ──────────────────────────────────────────────────────────────
    # ユーティリティ
    # ──────────────────────────────────────────────────────────────

    @property
    def is_fitted(self) -> bool:
        """k-means がフィッティング済みかどうか"""
        return self._is_fitted

    @property
    def frames_processed(self) -> int:
        """classify() が呼ばれたフレーム総数"""
        return self._frames_processed

    def reset(self) -> None:
        """分類器の状態をリセットする（シーン切り替え等）"""
        self._kmeans = None
        self._is_fitted = False
        self._fit_features = []
        self._frames_processed = 0
        self._cluster_to_team = {0: "home", 1: "away"}
        logger.info("TeamClassifier: リセット完了")

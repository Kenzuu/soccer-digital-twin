"""
チーム分類モジュール（Phase 2 Day 5–6 実装 / Day 7–8 改善 / Day 15-16 DL化）

Day 15-16 DLファースト化:
  - MobileNetV3-Small (ImageNet 事前学習) による CNN 特徴量抽出
  - 576次元 L2 正規化特徴量 → k-means (k=2)
  - モデルロード失敗時は HSV ヒストグラムにフォールバック

Day 7–8 改善点:
  - bbox_px キーのサポート（playerDetector の実出力形式に対応）
  - Hue + Saturation 2D ヒストグラム（白/黒ユニフォーム対応）
  - ショーツ（下半身）領域の特徴量を追加（jersey + shorts 結合）
  - per-track 多数決ラベル平滑化（フレーム間のちらつき抑制）
"""
from __future__ import annotations

import logging
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.config import TeamClassifierConfig

logger = logging.getLogger(__name__)

# ─── DL 特徴量抽出器（MobileNetV3-Small）────────────────────────────────────

_DL_INPUT_SIZE = (64, 64)   # CNNへの入力サイズ（jersey ROI をリサイズ）
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class _DLFeatureExtractor:
    """
    MobileNetV3-Small (ImageNet 事前学習) の backbone 特徴量を抽出する。

    出力: 576次元 L2 正規化ベクトル（AdaptiveAvgPool2d → flatten）

    PitchSegmentor._try_load_model() と同じパターンで実装:
      - ロード失敗時は is_available = False
      - 推論失敗時は None を返す
    """

    DL_FEATURE_DIM = 576   # MobileNetV3-Small の avgpool 出力次元

    def __init__(self, device: str = "mps") -> None:
        self._model = None
        self._device = None
        self._available: bool = False
        self._try_load(device)

    def _try_load(self, device: str) -> None:
        try:
            import torch
            import torchvision.models as tvm

            # デバイス自動選択
            if device == "mps" and torch.backends.mps.is_available():
                self._device = torch.device("mps")
            elif device == "cuda" and torch.cuda.is_available():
                self._device = torch.device("cuda")
            else:
                self._device = torch.device("cpu")

            # MobileNetV3-Small (ImageNet1K_V1)
            weights = tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1
            base = tvm.mobilenet_v3_small(weights=weights)

            # backbone = features + avgpool（分類層は除く）
            import torch.nn as nn

            class _Backbone(nn.Module):
                def __init__(self, base: nn.Module) -> None:
                    super().__init__()
                    self.features = base.features
                    self.avgpool  = base.avgpool

                def forward(self, x: "torch.Tensor") -> "torch.Tensor":
                    x = self.features(x)
                    x = self.avgpool(x)
                    return x.flatten(1)   # (B, 576)

            self._model = _Backbone(base).to(self._device).eval()
            self._available = True
            logger.info(
                f"_DLFeatureExtractor: MobileNetV3-Small ロード完了 "
                f"[device={self._device}, dim={self.DL_FEATURE_DIM}]"
            )
        except Exception as exc:
            logger.warning(
                f"_DLFeatureExtractor: ロード失敗 → HSVフォールバック ({exc})"
            )
            self._available = False

    @property
    def is_available(self) -> bool:
        return self._available

    def extract(self, crop_bgr: np.ndarray) -> Optional[np.ndarray]:
        """
        BGR クロップ画像から 576 次元 L2 正規化特徴量を返す。

        Args:
            crop_bgr: BGR 画像 (任意サイズ, HWC)

        Returns:
            shape (576,) float32 L2-正規化ベクトル、失敗時は None
        """
        if not self._available or self._model is None:
            return None
        if crop_bgr.size == 0:
            return None
        try:
            import torch

            # BGR → RGB → resize → float32 → ImageNet normalize
            rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, _DL_INPUT_SIZE)          # (64, 64, 3)
            t = rgb.astype(np.float32) / 255.0
            t = (t - _IMAGENET_MEAN) / _IMAGENET_STD       # ImageNet 正規化
            t = torch.from_numpy(t.transpose(2, 0, 1)).unsqueeze(0).to(self._device)  # (1,3,64,64)

            with torch.no_grad():
                feat = self._model(t)[0].cpu().numpy()      # (576,)

            # L2 正規化
            norm = np.linalg.norm(feat)
            if norm < 1e-8:
                return None
            return feat / norm
        except Exception as exc:
            logger.debug(f"_DLFeatureExtractor.extract 失敗: {exc}")
            return None

class TeamClassifier:
    """
    ユニフォームカラーによる選手チーム分類器。

    Day 15-16 DLファースト:
      MobileNetV3-Small CNN特徴量（576次元）+ scikit-learn KMeans (k=2)
      CNN ロード失敗時は HSV ヒストグラム（26次元）にフォールバック

    フィッティング前は全選手を "unknown" とする。
    フィッティング後は per-track 多数決平滑化でラベルを安定させる。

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
        self._fit_features: List[np.ndarray] = []
        self._frames_processed: int = 0
        # cluster_id → team label の確定マッピング
        self._cluster_to_team: Dict[int, str] = {0: "home", 1: "away"}
        # per-track ラベル履歴（多数決平滑化用）
        self._label_history: Dict[int, deque] = {}

        # Phase 2 Day 15-16: DL特徴量抽出器
        self._dl_extractor: Optional[_DLFeatureExtractor] = None
        if config.use_dl_features:
            self._dl_extractor = _DLFeatureExtractor(device=config.dl_device)
            if self._dl_extractor.is_available:
                logger.info("TeamClassifier: DL特徴量（MobileNetV3）有効")
            else:
                logger.warning("TeamClassifier: DL特徴量ロード失敗 → HSVにフォールバック")
                self._dl_extractor = None

    # ──────────────────────────────────────────────────────────────
    # 特徴量抽出
    # ──────────────────────────────────────────────────────────────

    def _get_bbox(self, det: Dict[str, Any]) -> Optional[Tuple]:
        """det から bbox を取得する。bbox_px → bbox の順で fallback する。"""
        b = det.get("bbox_px")
        if b is None:
            b = det.get("bbox")
        return b

    def _extract_roi_feature(
        self,
        hsv: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        HSV 画像の ROI から H (+S) ヒストグラムを計算して連結する。

        Args:
            hsv  : HSV 変換済み ROI 画像
            mask : (未使用、将来拡張用)

        Returns:
            1D 特徴量ベクトル（未正規化）
        """
        # Hue ヒストグラム
        h_hist = cv2.calcHist([hsv], [0], None, [self.cfg.hue_bins], [0, 180])
        feat = h_hist.flatten().astype(np.float32)

        if self.cfg.use_saturation:
            s_hist = cv2.calcHist([hsv], [1], None, [self.cfg.sat_bins], [0, 256])
            feat = np.concatenate([feat, s_hist.flatten().astype(np.float32)])

        return feat

    def extract_jersey_feature(
        self,
        frame: np.ndarray,
        bbox: Tuple[float, float, float, float],
    ) -> Optional[np.ndarray]:
        """
        BBox のジャージ領域から特徴量を抽出する。

        Day 15-16 DLファースト:
          DL有効: MobileNetV3-Small CNN特徴量（576次元、L2正規化）
          DL無効: HSV (H+S) ヒストグラム（26次元、L1正規化）

        Args:
            frame : BGR 画像 (H, W, 3)
            bbox  : (x1, y1, x2, y2) ピクセル座標（浮動小数可）

        Returns:
            正規化済み特徴量ベクトル、抽出失敗時は None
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

        # ── ジャージ領域 (upper body) ──
        jersey_y1 = y1 + int(bbox_h * self.cfg.jersey_top_ratio)
        jersey_y2 = y1 + int(bbox_h * self.cfg.jersey_bot_ratio)
        if jersey_y2 <= jersey_y1:
            return None

        roi_jersey = frame[jersey_y1:jersey_y2, x1:x2]
        if roi_jersey.size == 0:
            return None

        # ── DL特徴量（MobileNetV3-Small） ──
        if self._dl_extractor is not None and self._dl_extractor.is_available:
            feat = self._dl_extractor.extract(roi_jersey)
            if feat is not None:
                return feat   # 576次元 L2 正規化済み

        # ── フォールバック: HSV ヒストグラム ──
        hsv_jersey = cv2.cvtColor(roi_jersey, cv2.COLOR_BGR2HSV)
        feat = self._extract_roi_feature(hsv_jersey)

        # ショーツ領域 (lower body) ──
        if self.cfg.use_shorts:
            shorts_y1 = y1 + int(bbox_h * self.cfg.shorts_top_ratio)
            shorts_y2 = y1 + int(bbox_h * self.cfg.shorts_bot_ratio)
            if shorts_y2 > shorts_y1:
                roi_shorts = frame[shorts_y1:shorts_y2, x1:x2]
                if roi_shorts.size > 0:
                    hsv_shorts = cv2.cvtColor(roi_shorts, cv2.COLOR_BGR2HSV)
                    feat_shorts = self._extract_roi_feature(hsv_shorts)
                    feat = np.concatenate([feat, feat_shorts])

        # L1 正規化
        total = feat.sum()
        if total < 1.0:
            return None
        return feat / total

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
            f"({len(X)} サンプル, k={self.cfg.n_clusters}, "
            f"feature_dim={X.shape[1]})"
        )

    # ──────────────────────────────────────────────────────────────
    # ラベル平滑化
    # ──────────────────────────────────────────────────────────────

    def _smooth_team_label(self, track_id: Optional[int], raw_label: str) -> str:
        """
        per-track 多数決ラベル平滑化。

        直近 label_smoothing_window フレームのラベル履歴に基づいて
        最頻値（"unknown" を除く）を返す。

        Args:
            track_id  : トラッキングID（None の場合はそのまま返す）
            raw_label : 今フレームの予測ラベル

        Returns:
            平滑化後のラベル
        """
        window = self.cfg.label_smoothing_window
        if window <= 0 or track_id is None:
            return raw_label

        if track_id not in self._label_history:
            self._label_history[track_id] = deque(maxlen=window)

        self._label_history[track_id].append(raw_label)

        # "unknown" を除いた多数決
        counts: Dict[str, int] = {}
        for lbl in self._label_history[track_id]:
            if lbl != "unknown":
                counts[lbl] = counts.get(lbl, 0) + 1

        if counts:
            return max(counts, key=counts.get)
        return raw_label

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
        フィッティング前の選手は det["team"] = "unknown"。
        フィッティング後は per-track 多数決平滑化でラベルを安定させる。

        bbox は "bbox_px" キーを優先し、なければ "bbox" キーを使用する。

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
            bbox = self._get_bbox(det)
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

            for det in detections:
                if det.get("class") != "ball":
                    det["team"] = "unknown"
            return detections

        # ────── フィッティング後: predict + 平滑化 ──────
        labeled: set = set()
        for idx, feat in player_feats:
            cluster_id = int(self._kmeans.predict(feat.reshape(1, -1))[0])
            raw_label = self._cluster_to_team.get(cluster_id, "unknown")
            track_id = detections[idx].get("track_id")
            smooth_label = self._smooth_team_label(track_id, raw_label)
            detections[idx]["team"] = smooth_label
            labeled.add(idx)

        # 特徴量が取れなかった選手は "unknown"（平滑化履歴には "unknown" を追加）
        for i, det in enumerate(detections):
            if det.get("class") != "ball" and i not in labeled:
                track_id = det.get("track_id")
                det["team"] = self._smooth_team_label(track_id, "unknown")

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

    @property
    def feature_dim(self) -> int:
        """抽出される特徴量の次元数（DL有効時: 576, HSVフォールバック時: hue+sat[*2]）"""
        if self._dl_extractor is not None and self._dl_extractor.is_available:
            return _DLFeatureExtractor.DL_FEATURE_DIM  # 576
        dim = self.cfg.hue_bins
        if self.cfg.use_saturation:
            dim += self.cfg.sat_bins
        if self.cfg.use_shorts:
            dim *= 2
        return dim

    @property
    def using_dl_features(self) -> bool:
        """DL特徴量（MobileNetV3）を使用しているかどうか"""
        return self._dl_extractor is not None and self._dl_extractor.is_available

    def reset(self) -> None:
        """分類器の状態をリセットする（シーン切り替え等）"""
        self._kmeans = None
        self._is_fitted = False
        self._fit_features = []
        self._frames_processed = 0
        self._cluster_to_team = {0: "home", 1: "away"}
        self._label_history.clear()
        # DL extractor はモデルを保持し続ける（再ロード不要）
        logger.info(
            f"TeamClassifier: リセット完了 "
            f"[DL={'有効' if self.using_dl_features else 'フォールバック'}]"
        )

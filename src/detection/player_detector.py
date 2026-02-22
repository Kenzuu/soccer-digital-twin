"""
選手・ボール検出モジュール（Stage 2B）
RF-DETR（Apache 2.0）を使用して選手とボールを検出する。

COCO クラス ID（1-indexed）:
    person      = 1
    sports ball = 37
"""
from __future__ import annotations
import logging
from typing import List, Dict, Any

import cv2
import numpy as np
from PIL import Image

from src.config import DetectionConfig

logger = logging.getLogger(__name__)

# RF-DETR が返す COCO クラスID（1-indexed）
_COCO_PERSON_ID = 1
_COCO_BALL_ID = 37

# フィールド領域フィルタ: 画像の上部 N% はスタンド等なので除外
_FIELD_TOP_RATIO = 0.15    # 画像高さの上 15% をフィールド外とみなす
_FIELD_BOTTOM_RATIO = 0.95 # 画像高さの下 5% も広告看板等として除外


class PlayerDetector:
    """
    RF-DETR を用いた選手・ボール検出クラス。

    出力フォーマット（1検出あたり）:
        {
            "class": "player" | "ball",
            "bbox_px": [x1, y1, x2, y2],
            "foot_px": [cx_bottom, y2],   # バウンディングボックス底辺中央
            "confidence": float,
            "track_id": None,             # トラッカーが付与する前は None
            "pitch_m": None,              # 座標変換後に設定される
        }
    """

    def __init__(self, config: DetectionConfig):
        self.cfg = config
        self._model = None
        self._device = config.device
        self._load_model()

    def _load_model(self) -> None:
        """RF-DETR モデルをロードする"""
        try:
            from rfdetr import RFDETRBase
            logger.info(f"RF-DETR をロード中（device={self._device}）...")
            self._model = RFDETRBase(device=self._device)
            self._model.optimize_for_inference()
            logger.info("RF-DETR ロード完了")
        except Exception as e:
            logger.error(f"RF-DETR ロード失敗: {e}")
            logger.warning("ダミー出力モードで動作します。")
            self._model = None

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        フレームから選手・ボールを検出する。

        Args:
            frame: BGR カラー画像 (H, W, 3)

        Returns:
            検出結果のリスト（仕様書 Section 6.1 フォーマット）
        """
        if self._model is None:
            return self._dummy_detect(frame)

        h, w = frame.shape[:2]

        # BGR → RGB → PIL Image に変換（RF-DETR は RGB を期待する）
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)

        # RF-DETR 推論（閾値は player/ball の低い方を設定し後でフィルタ）
        detections = self._model.predict(
            pil_img,
            threshold=min(
                self.cfg.confidence_threshold_player,
                self.cfg.confidence_threshold_ball,
            ),
        )

        results = []
        if detections is None or len(detections.xyxy) == 0:
            return results

        for i in range(len(detections.xyxy)):
            class_id = int(detections.class_id[i])
            confidence = float(detections.confidence[i])
            x1, y1, x2, y2 = [float(v) for v in detections.xyxy[i]]

            # クラス判定と閾値フィルタ
            if class_id == _COCO_PERSON_ID:
                obj_class = "player"
                if confidence < self.cfg.confidence_threshold_player:
                    continue
            elif class_id == _COCO_BALL_ID:
                obj_class = "ball"
                if confidence < self.cfg.confidence_threshold_ball:
                    continue
            else:
                continue  # person / ball 以外は無視

            x1i, y1i, x2i, y2i = int(x1), int(y1), int(x2), int(y2)

            # フィールド外フィルタリング（スタンド観客・広告看板の人物を除去）
            foot_y = y2i
            if foot_y < h * _FIELD_TOP_RATIO:
                continue
            if foot_y > h * _FIELD_BOTTOM_RATIO:
                continue

            # 接地点（足元）= バウンディングボックス底辺の中央
            foot_cx = (x1i + x2i) // 2

            results.append({
                "class": obj_class,
                "bbox_px": [x1i, y1i, x2i, y2i],
                "foot_px": [foot_cx, foot_y],
                "confidence": round(confidence, 4),
                "track_id": None,
                "pitch_m": None,  # Stage 3 で設定される
            })

        return results

    def _dummy_detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """モデル未ロード時のダミー出力（テスト用）"""
        h, w = frame.shape[:2]
        dummies = []
        for cx, cy in [(400, 500), (600, 450), (800, 550), (500, 600), (700, 480), (900, 520)]:
            bw, bh = 40, 80
            x1, y1 = max(0, cx - bw // 2), max(0, cy - bh // 2)
            x2, y2 = min(w, cx + bw // 2), min(h, cy + bh // 2)
            dummies.append({
                "class": "player",
                "bbox_px": [x1, y1, x2, y2],
                "foot_px": [(x1 + x2) // 2, y2],
                "confidence": 0.9,
                "track_id": None,
                "pitch_m": None,
            })
        return dummies

    @staticmethod
    def draw_detections(frame: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
        """
        検出結果をフレームに描画して返す（確認・デバッグ用）。

        Args:
            frame: 入力 BGR 画像
            detections: detect() の出力

        Returns:
            BBox 描画済み BGR 画像
        """
        vis = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det["bbox_px"]
            conf = det["confidence"]
            obj_class = det["class"]
            track_id = det.get("track_id")

            color = (60, 60, 220) if obj_class == "player" else (0, 220, 220)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

            label = f"{obj_class}"
            if track_id is not None:
                label += f"#{track_id}"
            label += f" {conf:.2f}"
            cv2.putText(
                vis, label,
                (x1, max(y1 - 5, 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
            )

            # 足元マーカー（緑ドット）
            fx, fy = det["foot_px"]
            cv2.circle(vis, (fx, fy), 4, (0, 255, 0), -1)

        # 統計情報
        n_players = sum(1 for d in detections if d["class"] == "player")
        n_balls = sum(1 for d in detections if d["class"] == "ball")
        cv2.putText(
            vis,
            f"Players: {n_players}  Balls: {n_balls}",
            (10, 35),
            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA,
        )
        return vis

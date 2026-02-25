"""
マルチオブジェクトトラッキングモジュール（Stage 2B）

Day 17-18 DLファースト化:
  - BoT-SORT（外観Re-ID + カルマンフィルタ）を優先使用
  - supervision.BoTSORT が使えない場合は ByteTrack にフォールバック
  - ByteTrack も使えない場合は単純連番IDにフォールバック

COCO クラスID（1-indexed）:
  person      = 1
  sports ball = 37
"""
from __future__ import annotations

import logging
from typing import List, Dict, Any, Optional

import numpy as np

from src.config import TrackingConfig

logger = logging.getLogger(__name__)


class MultiObjectTracker:
    """BoT-SORT / ByteTrack を用いたマルチオブジェクトトラッカー。

    Day 17-18 DLファースト:
      method="botsort" → BoT-SORT（外観Re-ID + カルマンフィルタ）を優先
      BoT-SORT 失敗時 → ByteTrack にフォールバック
      ByteTrack 失敗時 → 単純連番IDにフォールバック

    PlayerDetector.detect() の出力 List[Dict] を受け取り、
    track_id フィールドを整数で埋めて返す。
    """

    def __init__(self, config: TrackingConfig, frame_rate: float = 30.0):
        self.cfg = config
        self._frame_rate = frame_rate
        self._tracker: Optional[Any] = None
        self._next_id: int = 1
        self._available: bool = False
        self._tracker_type: str = "none"
        self._try_load_tracker()

    # ------------------------------------------------------------------
    # 初期化
    # ------------------------------------------------------------------

    def _try_load_tracker(self) -> None:
        """BoT-SORT → ByteTrack → フォールバックの順で試みる。"""
        method = self.cfg.method.lower()

        # ── BoT-SORT（DLファースト）──
        if method == "botsort":
            try:
                import supervision as sv

                self._tracker = sv.BoTSORT(
                    track_activation_threshold=0.25,
                    lost_track_buffer=self.cfg.max_lost_frames,
                    minimum_matching_threshold=0.8,
                    frame_rate=int(self._frame_rate),
                    minimum_consecutive_frames=1,
                )
                self._available = True
                self._tracker_type = "botsort"
                logger.info(
                    "BoT-SORT (supervision) を初期化しました "
                    f"[lost_buffer={self.cfg.max_lost_frames}, fps={self._frame_rate:.1f}]"
                )
                return
            except (AttributeError, Exception) as exc:
                logger.warning(
                    f"BoT-SORT ロード失敗 → ByteTrack にフォールバック: {exc}"
                )

        # ── ByteTrack（フォールバック1）──
        try:
            import supervision as sv  # noqa: F401

            self._tracker = sv.ByteTrack(
                track_activation_threshold=0.25,
                lost_track_buffer=self.cfg.max_lost_frames,
                minimum_matching_threshold=0.8,
                frame_rate=int(self._frame_rate),
                minimum_consecutive_frames=1,
            )
            self._available = True
            self._tracker_type = "bytetrack"
            logger.info(
                "ByteTrack (supervision) を初期化しました（BoT-SORTフォールバック） "
                f"[lost_buffer={self.cfg.max_lost_frames}, fps={self._frame_rate:.1f}]"
            )
        except Exception as exc:
            logger.warning(
                f"ByteTrack ロード失敗（単純連番 ID にフォールバック）: {exc}"
            )
            self._tracker = None
            self._available = False
            self._tracker_type = "sequential"

    # ------------------------------------------------------------------
    # 公開 API
    # ------------------------------------------------------------------

    @property
    def is_available(self) -> bool:
        """トラッカーが正常に初期化されているかどうか。"""
        return self._available

    @property
    def tracker_type(self) -> str:
        """使用中のトラッカー種別: 'botsort' / 'bytetrack' / 'sequential'"""
        return self._tracker_type

    def update(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """検出結果にトラッキング ID を付与する。

        Args:
            detections: PlayerDetector.detect() の出力リスト。
                各要素は以下のキーを持つ dict:
                  class, bbox_px, foot_px, confidence, track_id, pitch_m

        Returns:
            track_id フィールドが整数で更新された検出結果リスト。
            トラッキングに失敗または ByteTracker 未使用の場合は連番 ID を付与。
        """
        if not detections:
            return detections

        if self._tracker is not None and self._available:
            return self._bytetrack_update(detections)
        else:
            return self._simple_id_assign(detections)

    def reset(self) -> None:
        """トラッカーの内部状態をリセットする（動画切替時などに使用）。"""
        self._next_id = 1
        if self._tracker is not None:
            try:
                self._tracker.reset()
                logger.debug("ByteTracker をリセットしました。")
            except Exception as exc:
                logger.warning(f"ByteTracker reset 失敗: {exc}")

    # ------------------------------------------------------------------
    # 内部処理
    # ------------------------------------------------------------------

    def _bytetrack_update(
        self, detections: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """ByteTracker を使った実トラッキング更新。

        Steps:
          1. List[Dict] → sv.Detections に変換
          2. tracker.update_with_detections() を呼び出す
          3. tracker_id を元の dict に書き戻す
        """
        import supervision as sv

        # --- sv.Detections に変換 ---
        xyxy = np.array([d["bbox_px"] for d in detections], dtype=np.float32)
        confidence = np.array([d["confidence"] for d in detections], dtype=np.float32)
        # class: "player" → 1, "ball" → 37（COCO 1-indexed に合わせる）
        class_id = np.array(
            [1 if d["class"] == "player" else 37 for d in detections],
            dtype=int,
        )

        sv_det = sv.Detections(
            xyxy=xyxy,
            confidence=confidence,
            class_id=class_id,
        )

        # --- ByteTracker に通す ---
        try:
            tracked = self._tracker.update_with_detections(sv_det)
        except Exception as exc:
            logger.error(f"ByteTracker update 失敗、連番 ID にフォールバック: {exc}")
            return self._simple_id_assign(detections)

        # tracker_id が付与されなかった場合（通常は空フレーム直後など）
        if tracked.tracker_id is None or len(tracked.tracker_id) == 0:
            return self._simple_id_assign(detections)

        # --- tracker_id を元の dict に書き戻す ---
        # tracked は元の detections と同じ順序で返るが、
        # オクルージョンなどで件数が変わる場合があるため bbox 座標でマッチングする
        result = self._merge_tracker_ids(detections, tracked)
        return result

    def _merge_tracker_ids(
        self,
        original: List[Dict[str, Any]],
        tracked: Any,
    ) -> List[Dict[str, Any]]:
        """tracker_id を元の検出リストに書き戻す。

        ByteTracker はオクルージョン処理などで件数が変わる場合があるため、
        IoU（バウンディングボックスの重なり）を使って対応付ける。

        IoU で対応が取れなかった検出には track_id = None を残す。
        """
        if len(tracked) == 0:
            return original  # 全件 track_id = None のまま返す

        tracked_xyxy = tracked.xyxy        # shape (N, 4)
        tracked_ids = tracked.tracker_id  # shape (N,)

        results = []
        for det in original:
            orig_box = np.array(det["bbox_px"], dtype=np.float32)  # (4,)
            best_iou = 0.0
            best_id = None

            for txyxy, tid in zip(tracked_xyxy, tracked_ids):
                iou = _box_iou(orig_box, txyxy)
                if iou > best_iou:
                    best_iou = iou
                    best_id = int(tid)

            merged = dict(det)
            merged["track_id"] = best_id if best_iou > 0.3 else None
            results.append(merged)

        return results

    def _simple_id_assign(
        self, detections: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """フォールバック: 毎フレーム連番 ID を付与する（トラッキングなし）。"""
        for det in detections:
            if det.get("track_id") is None:
                det["track_id"] = self._next_id
                self._next_id += 1
        return detections


# ------------------------------------------------------------------
# ユーティリティ
# ------------------------------------------------------------------

def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    """2つのバウンディングボックスの IoU を計算する。

    Args:
        a, b: [x1, y1, x2, y2] 形式の配列

    Returns:
        IoU 値 [0.0, 1.0]
    """
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union_area = area_a + area_b - inter_area

    if union_area <= 0.0:
        return 0.0
    return float(inter_area / union_area)

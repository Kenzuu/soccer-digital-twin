"""
カメラ向き（左/右）推定モジュール（Phase 2 Day 9-10）

セグメンテーションマスクからペナルティアーク・センターサークルの幾何情報を使って、
カメラがピッチの左半分を映しているか右半分を映しているかを判定する。

PTZカメラは位置固定なので、一度確定した向きはビデオ全体で固定する（PTZロック）。

用語:
  "normal"  : カメラが左ゴール方向（ピッチ x=0 側）を映している通常配置
  "flipped" : カメラが右ゴール方向（ピッチ x=105 側）を映している反転配置
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class ArcOrientationEstimator:
    """
    セグメンテーションマスクから pitch_flip フラグを推定し、PTZ 制約でロックする。

    判定ロジック（優先度順）:
      1. ペナルティアーク (クラス20/21) の画像上での重心 x 位置
      2. センターサークル半円 (クラス16/17) の存在と面積比
    """

    # SoccerNet クラス ID
    CLASS_LEFT_PENALTY_ARC  = 20
    CLASS_RIGHT_PENALTY_ARC = 21
    CLASS_CIRCLE_LEFT        = 16
    CLASS_CIRCLE_RIGHT       = 17
    CLASS_MIDDLE_LINE        = 22

    def __init__(
        self,
        arc_min_pixels: int = 100,
        use_penalty_arc: bool = True,
        use_circle_half: bool = True,
    ):
        self.arc_min_pixels  = arc_min_pixels
        self.use_penalty_arc = use_penalty_arc
        self.use_circle_half = use_circle_half

        self._locked: bool = False
        self._orientation: Optional[str] = None   # "normal" or "flipped"

    # ──────────────────────────────────────────────────────────────
    # 公開 API
    # ──────────────────────────────────────────────────────────────

    @property
    def is_locked(self) -> bool:
        """向きがロック済みかどうか"""
        return self._locked

    def get_orientation(self) -> Optional[str]:
        """現在の向き（"normal" / "flipped" / None）"""
        return self._orientation

    def lock_orientation(self, orientation: str) -> None:
        """
        向きをロックする（PTZ 制約）。

        Args:
            orientation: "normal" または "flipped"

        Raises:
            ValueError: orientation が不正な場合
        """
        if orientation not in ("normal", "flipped"):
            raise ValueError(
                f"orientation は 'normal' か 'flipped' を指定してください: {orientation!r}"
            )
        self._orientation = orientation
        self._locked = True
        logger.info(f"ArcOrientationEstimator: 向きをロック → {orientation}")

    def reset(self) -> None:
        """ロック状態をリセットする（デバッグ / テスト用）"""
        self._locked = False
        self._orientation = None

    def estimate_orientation(self, seg_mask: np.ndarray) -> Optional[str]:
        """
        セグメンテーションマスクから向きを推定する。

        ロック済みの場合はキャッシュを返す。
        推定できない場合は None を返す。

        Args:
            seg_mask: クラスマスク (H, W) uint8 [0..25]

        Returns:
            "normal" | "flipped" | None
        """
        if self._locked:
            return self._orientation

        vote_normal  = 0.0
        vote_flipped = 0.0

        if self.use_penalty_arc:
            result = self._vote_from_penalty_arc(seg_mask)
            if result == "normal":
                vote_normal += 2.0
            elif result == "flipped":
                vote_flipped += 2.0

        if self.use_circle_half:
            result = self._vote_from_circle_half(seg_mask)
            if result == "normal":
                vote_normal += 1.0
            elif result == "flipped":
                vote_flipped += 1.0

        if vote_normal == 0.0 and vote_flipped == 0.0:
            return None
        if vote_normal > vote_flipped:
            return "normal"
        elif vote_flipped > vote_normal:
            return "flipped"
        else:
            return None  # 同票: 不確実

    # ──────────────────────────────────────────────────────────────
    # 内部ロジック
    # ──────────────────────────────────────────────────────────────

    def _vote_from_penalty_arc(self, seg_mask: np.ndarray) -> Optional[str]:
        """
        ペナルティアーク (クラス20/21) の画像上での位置から向きに投票する。

        左ペナルティアーク (クラス20):
          - ピッチ上: 中心=(16.5m, 34m), 右側に開く（x 増加方向）
          - 画像上: 重心が左半分 → 正位置（"normal"）

        右ペナルティアーク (クラス21):
          - ピッチ上: 中心=(88.5m, 34m), 左側に開く（x 減少方向）
          - 画像上: 重心が右半分 → 正位置（"normal"）
        """
        h, w = seg_mask.shape
        cx = w / 2.0

        left_arc_mask  = (seg_mask == self.CLASS_LEFT_PENALTY_ARC)
        right_arc_mask = (seg_mask == self.CLASS_RIGHT_PENALTY_ARC)
        n_left  = int(left_arc_mask.sum())
        n_right = int(right_arc_mask.sum())

        votes_normal  = 0.0
        votes_flipped = 0.0

        if n_left >= self.arc_min_pixels:
            ys, xs = np.where(left_arc_mask)
            arc_cx = float(xs.mean())
            if arc_cx < cx:
                votes_normal += 1.0
            else:
                votes_flipped += 1.0

        if n_right >= self.arc_min_pixels:
            ys, xs = np.where(right_arc_mask)
            arc_cx = float(xs.mean())
            if arc_cx >= cx:
                votes_normal += 1.0
            else:
                votes_flipped += 1.0

        if votes_normal > votes_flipped:
            return "normal"
        elif votes_flipped > votes_normal:
            return "flipped"
        return None

    def _vote_from_circle_half(self, seg_mask: np.ndarray) -> Optional[str]:
        """
        センターサークル半円 (クラス16/17) の存在から向きに投票する。

        Circle left (クラス16):  x<52.5m の左半円 → カメラは左寄り → "normal"
        Circle right (クラス17): x>52.5m の右半円 → カメラは右寄り → "flipped"
        """
        n_circle_left  = int((seg_mask == self.CLASS_CIRCLE_LEFT).sum())
        n_circle_right = int((seg_mask == self.CLASS_CIRCLE_RIGHT).sum())
        has_middle_line = (
            int((seg_mask == self.CLASS_MIDDLE_LINE).sum()) >= self.arc_min_pixels
        )

        if n_circle_left >= self.arc_min_pixels and n_circle_right < self.arc_min_pixels:
            return "normal"

        if n_circle_right >= self.arc_min_pixels and n_circle_left < self.arc_min_pixels:
            return "flipped"

        if n_circle_left >= self.arc_min_pixels and n_circle_right >= self.arc_min_pixels:
            # 両半円が見えている → センター付近
            if has_middle_line:
                # ハーフウェイラインと両半円 → 中央付近で不確実
                return None
            if n_circle_left > n_circle_right:
                return "normal"
            else:
                return "flipped"

        return None

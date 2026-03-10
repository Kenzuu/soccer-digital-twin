"""
ボール位置補間モジュール（Phase 2 Day 7–8）

ホモグラフィ推定失敗またはボール未検出フレームで、
過去フレームの位置と速度に基づいてボール位置を線形補間する。

補間ロジック:
  - 直近 history_size フレームの有効 pitch_m を蓄積
  - 消失フレーム数が max_lost_frames 以下なら補間
  - history_size >= 2: 最後の 2 点から速度を計算して線形外挿
  - history_size == 1: 最後の既知位置を静止保持
  - 補間後はピッチ境界にクランプ（margin 含む）
"""
from __future__ import annotations

import logging
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.config import BallInterpolatorConfig

logger = logging.getLogger(__name__)

# ピッチ座標の型エイリアス
PitchCoord = Tuple[float, float]


class BallInterpolator:
    """
    ボール位置の線形補間器。

    パイプラインの _process_frame() 後に呼び出し、
    ボールが検出されなかったフレームに補間位置を埋める。

    使用方法:
        interp = BallInterpolator(cfg)
        # フレームごとに呼び出す
        ball_m = _find_ball_pitch_m(frame_result)
        interp.update(ball_m)
        filled_m = interp.interpolate()
        # filled_m をミニマップ描画に使う
    """

    def __init__(self, config: Optional[BallInterpolatorConfig] = None) -> None:
        if config is None:
            config = BallInterpolatorConfig()
        self.cfg = config

        # 直近の有効ポジションを保持（deque で自動削除）
        self._history: deque = deque(maxlen=config.history_size)
        self._lost_count: int = 0

    # ──────────────────────────────────────────────────────────────
    # 状態更新
    # ──────────────────────────────────────────────────────────────

    def update(self, ball_pitch_m: Optional[PitchCoord]) -> None:
        """
        今フレームのボール位置で状態を更新する。

        Args:
            ball_pitch_m: 今フレームのボール pitch_m（m単位）。
                          検出なし / H推定失敗の場合は None。
        """
        if ball_pitch_m is not None:
            self._history.append(tuple(ball_pitch_m))
            self._lost_count = 0
        else:
            self._lost_count += 1

    def interpolate(self) -> Optional[PitchCoord]:
        """
        現フレームのボール位置を返す（補間込み）。

        Returns:
            有効なボール位置があれば PitchCoord (x_m, y_m)、
            補間不可能なら None。
        """
        if self._lost_count == 0:
            # 今フレームは有効 → 最新の履歴を返す
            return self._history[-1] if self._history else None

        if len(self._history) == 0:
            return None  # 過去情報なし

        if self._lost_count > self.cfg.max_lost_frames:
            return None  # 長時間消失 → 補間しない

        # ── 線形外挿 ──
        if len(self._history) >= 2:
            p1 = np.array(self._history[-2], dtype=np.float64)
            p2 = np.array(self._history[-1], dtype=np.float64)
            velocity = p2 - p1
            pos = p2 + float(self._lost_count) * velocity
        else:
            # 1点しかない → 静止保持
            pos = np.array(self._history[-1], dtype=np.float64)

        # ピッチ境界にクランプ
        margin = self.cfg.margin_m
        pos[0] = float(np.clip(pos[0], -margin, self.cfg.pitch_length_m + margin))
        pos[1] = float(np.clip(pos[1], -margin, self.cfg.pitch_width_m + margin))

        return (float(pos[0]), float(pos[1]))

    # ──────────────────────────────────────────────────────────────
    # ユーティリティ
    # ──────────────────────────────────────────────────────────────

    @property
    def lost_count(self) -> int:
        """消失フレーム数（今フレームが有効なら 0）"""
        return self._lost_count

    @property
    def has_history(self) -> bool:
        """過去の有効ポジションが 1 件以上あるかどうか"""
        return len(self._history) > 0

    def reset(self) -> None:
        """状態をリセットする"""
        self._history.clear()
        self._lost_count = 0
        logger.debug("BallInterpolator: リセット完了")


# ──────────────────────────────────────────────────────────────────
# パイプライン統合ヘルパー
# ──────────────────────────────────────────────────────────────────

def apply_ball_interpolation(
    frame_result: Dict[str, Any],
    interpolator: BallInterpolator,
) -> Dict[str, Any]:
    """
    frame_result に BallInterpolator を適用してボール位置を補完する。

    ボール検出があれば更新し、なければ補間で埋める。
    補間された位置は det["pitch_m"] と det["interpolated"] = True で格納される。

    Args:
        frame_result : pipeline._process_frame() の返り値
        interpolator : BallInterpolator インスタンス

    Returns:
        更新された frame_result（in-place 変更 + return）
    """
    detections = frame_result.get("detections", [])

    # ボール検出を探す
    ball_pitch_m = None
    for det in detections:
        if det.get("class") == "ball" and det.get("pitch_m") is not None:
            ball_pitch_m = det["pitch_m"]
            break

    # 補間器を更新
    interpolator.update(ball_pitch_m)

    # ボール pitch_m が得られなかった場合、補間で埋める
    if ball_pitch_m is None:
        interpolated = interpolator.interpolate()
        if interpolated is not None:
            # ダミーボール検出として追加（track_id=None, interpolated=True）
            fake_ball = {
                "class": "ball",
                "pitch_m": interpolated,
                "track_id": None,
                "confidence": 0.0,
                "interpolated": True,  # 補間フラグ
            }
            # 既存ボール検出がなければ追加
            has_ball = any(d.get("class") == "ball" for d in detections)
            if not has_ball:
                frame_result["detections"].append(fake_ball)
                logger.debug(
                    f"BallInterpolator: フレーム {frame_result.get('frame_id', '?')} "
                    f"にボール位置を補間 {interpolated} (lost={interpolator.lost_count})"
                )

    return frame_result

"""
FIFA標準ピッチのテンプレート描画モジュール
ミニマップの背景（グリーンのピッチ＋白線）を生成する。
"""
from __future__ import annotations
import numpy as np
import cv2


# ピッチ描画定数
PITCH_COLOR = (46, 139, 87)       # BGR: シーグリーン
LINE_COLOR = (255, 255, 255)      # BGR: 白
LINE_THICKNESS = 2
SCALE = 10                         # 1m = 10 px

# FIFA標準寸法（メートル）
PITCH_L = 105.0
PITCH_W = 68.0
PEN_L = 16.5
PEN_W = 40.32
PEN_W_HALF = PEN_W / 2
GOAL_L = 5.5
GOAL_W = 18.32
GOAL_W_HALF = GOAL_W / 2
CENTER_R = 9.15
PENALTY_SPOT = 11.0
CORNER_R = 1.0


def _m2px(x_m: float, y_m: float, scale: int = SCALE) -> tuple[int, int]:
    """メートル座標をピクセル座標に変換"""
    return int(round(x_m * scale)), int(round(y_m * scale))


def create_pitch_template(scale: int = SCALE) -> np.ndarray:
    """
    FIFA標準ピッチの俯瞰図（ミニマップ背景）を生成する。

    Args:
        scale: 1mあたりのピクセル数

    Returns:
        BGR画像 (PITCH_W*scale, PITCH_L*scale, 3)
    """
    W_px = int(PITCH_L * scale)
    H_px = int(PITCH_W * scale)
    img = np.full((H_px, W_px, 3), PITCH_COLOR, dtype=np.uint8)

    def mp(x, y):
        return _m2px(x, y, scale)

    # === タッチライン・ゴールライン ===
    cv2.rectangle(img, mp(0, 0), mp(PITCH_L, PITCH_W), LINE_COLOR, LINE_THICKNESS)

    # === ハーフウェーライン ===
    cv2.line(img, mp(52.5, 0), mp(52.5, PITCH_W), LINE_COLOR, LINE_THICKNESS)

    # === センターサークル ===
    cx, cy = mp(52.5, 34.0)
    cv2.circle(img, (cx, cy), int(CENTER_R * scale), LINE_COLOR, LINE_THICKNESS)
    cv2.circle(img, (cx, cy), max(1, int(0.3 * scale)), LINE_COLOR, -1)  # センタースポット

    # === ペナルティエリア（左） ===
    cv2.rectangle(img, mp(0, (PITCH_W - PEN_W) / 2), mp(PEN_L, (PITCH_W + PEN_W) / 2), LINE_COLOR, LINE_THICKNESS)

    # === ゴールエリア（左） ===
    cv2.rectangle(img, mp(0, (PITCH_W - GOAL_W) / 2), mp(GOAL_L, (PITCH_W + GOAL_W) / 2), LINE_COLOR, LINE_THICKNESS)

    # === ペナルティスポット（左） ===
    ps_x, ps_y = mp(PENALTY_SPOT, 34.0)
    cv2.circle(img, (ps_x, ps_y), max(1, int(0.3 * scale)), LINE_COLOR, -1)

    # === ペナルティアーク（左） ===
    arc_cx, arc_cy = mp(PENALTY_SPOT, 34.0)
    cv2.ellipse(img, (arc_cx, arc_cy), (int(CENTER_R * scale), int(CENTER_R * scale)),
                0, -53, 53, LINE_COLOR, LINE_THICKNESS)

    # === ペナルティエリア（右） ===
    cv2.rectangle(img, mp(PITCH_L - PEN_L, (PITCH_W - PEN_W) / 2),
                  mp(PITCH_L, (PITCH_W + PEN_W) / 2), LINE_COLOR, LINE_THICKNESS)

    # === ゴールエリア（右） ===
    cv2.rectangle(img, mp(PITCH_L - GOAL_L, (PITCH_W - GOAL_W) / 2),
                  mp(PITCH_L, (PITCH_W + GOAL_W) / 2), LINE_COLOR, LINE_THICKNESS)

    # === ペナルティスポット（右） ===
    ps_x2, ps_y2 = mp(PITCH_L - PENALTY_SPOT, 34.0)
    cv2.circle(img, (ps_x2, ps_y2), max(1, int(0.3 * scale)), LINE_COLOR, -1)

    # === ペナルティアーク（右） ===
    cv2.ellipse(img, (ps_x2, ps_y2), (int(CENTER_R * scale), int(CENTER_R * scale)),
                0, 127, 233, LINE_COLOR, LINE_THICKNESS)

    # === コーナーアーク（4隅） ===
    for cx_m, cy_m, start_a, end_a in [
        (0, 0, 0, 90),
        (PITCH_L, 0, 90, 180),
        (0, PITCH_W, 270, 360),
        (PITCH_L, PITCH_W, 180, 270),
    ]:
        corner_px = mp(cx_m, cy_m)
        cv2.ellipse(img, corner_px, (int(CORNER_R * scale), int(CORNER_R * scale)),
                    0, start_a, end_a, LINE_COLOR, LINE_THICKNESS)

    return img

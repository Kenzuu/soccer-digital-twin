"""
2D ミニマップ描画エンジン（Stage 5）
フレームごとの検出結果を受け取り、俯瞰ミニマップ画像を生成する。
"""
from __future__ import annotations
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

import cv2
import numpy as np

from src.config import VisualizationConfig
from src.visualization.pitch_template import create_pitch_template

logger = logging.getLogger(__name__)

# 描画色（BGR）
COLOR_PLAYER = (60, 60, 220)       # 赤系（チーム分類前 / unknown）
COLOR_PLAYER_HOME = (220, 60, 60)  # 青（ホーム）
COLOR_PLAYER_AWAY = (60, 60, 220)  # 赤（アウェイ）
COLOR_BALL = (0, 220, 220)         # 黄色系
COLOR_TEXT = (255, 255, 255)
COLOR_TIMESTAMP = (200, 200, 200)

# チームラベル → 描画色 マッピング
_TEAM_COLOR_MAP = {
    "home": COLOR_PLAYER_HOME,
    "away": COLOR_PLAYER_AWAY,
    "unknown": COLOR_PLAYER,
}


class MinimapRenderer:
    """2D ミニマップの描画と動画出力を担当するクラス"""

    def __init__(self, config: VisualizationConfig):
        self.cfg = config
        self._scale = config.minimap_scale
        self._template = create_pitch_template(scale=self._scale)

    def render_frame(self, frame_result: Dict[str, Any]) -> np.ndarray:
        """
        1フレーム分のミニマップ画像を生成する。

        Args:
            frame_result: pipeline._process_frame() の返り値

        Returns:
            BGR ミニマップ画像
        """
        canvas = self._template.copy()
        frame_id = frame_result.get("frame_id", 0)
        timestamp = frame_result.get("timestamp_sec", 0.0)

        for det in frame_result.get("detections", []):
            pitch_m = det.get("pitch_m")
            if pitch_m is None:
                continue

            x_m, y_m = pitch_m
            px = int(round(x_m * self._scale))
            py = int(round(y_m * self._scale))

            if det["class"] == "ball":
                cv2.circle(canvas, (px, py), self.cfg.ball_radius, COLOR_BALL, -1)
            else:
                # チームラベルに応じて色を切り替え（Phase 2 Day 5–6）
                team = det.get("team", "unknown")
                color = _TEAM_COLOR_MAP.get(team, COLOR_PLAYER)
                cv2.circle(canvas, (px, py), self.cfg.player_radius, color, -1)
                if self.cfg.show_track_id and det.get("track_id") is not None:
                    cv2.putText(
                        canvas, str(det["track_id"]),
                        (px + 6, py - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLOR_TEXT, 1, cv2.LINE_AA
                    )

        if self.cfg.show_timestamp:
            ts_text = f"Frame:{frame_id}  T:{timestamp:.2f}s"
            cv2.putText(
                canvas, ts_text, (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_TIMESTAMP, 1, cv2.LINE_AA
            )

        return canvas

    def write_video(
        self,
        frame_results: List[Dict[str, Any]],
        output_path: str,
        fps: float = 30.0,
    ) -> None:
        """
        全フレームのミニマップを動画として書き出す。

        Args:
            frame_results: 全フレームの処理結果リスト
            output_path: 出力動画パス
            fps: フレームレート
        """
        if not frame_results:
            logger.warning("フレーム結果が空です。動画を生成しません。")
            return

        sample = self.render_frame(frame_results[0])
        h, w = sample.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        for result in frame_results:
            minimap = result.get("minimap")
            if minimap is None:
                minimap = self.render_frame(result)
            writer.write(minimap)

        writer.release()
        logger.info(f"動画書き出し完了: {output_path} ({len(frame_results)}フレーム)")

    # ──────────────────────────────────────────────────────────────
    # 複合動画（元フレーム + ミニマップ 横並び）
    # ──────────────────────────────────────────────────────────────

    # ──────────────────────────────────────────────────────────────
    # カメラフレームへのオーバーレイ（Phase 2 Day 11-12）
    # ──────────────────────────────────────────────────────────────

    def draw_field_overlay(
        self,
        frame_bgr: np.ndarray,
        frame_result: dict,
    ) -> np.ndarray:
        """
        カメラフレームに H 品質テキストを重ね書きする。

        表示内容:
          - ホモグラフィ confidence / inlier 数
          - セマンティック登録の使用有無

        Args:
            frame_bgr:    元カメラフレーム BGR
            frame_result: pipeline._process_frame() の返り値

        Returns:
            オーバーレイ付き BGR 画像（元フレームと同サイズ）
        """
        out = frame_bgr.copy()

        H_info = frame_result.get("homography")
        if H_info is not None:
            conf = float(H_info.get("confidence", 0.0))
            inliers = int(H_info.get("num_inliers", 0))
            sem_used = H_info.get("semantic", False)
            # 背景パネル
            cv2.rectangle(out, (8, 8), (320, 48), (0, 0, 0), -1)
            text1 = f"H conf={conf:.2f}  inliers={inliers}"
            text2 = "semantic" if sem_used else "classical"
            # Phase 2 Day 13-14: 3段階カラーコーディング
            #   conf > 0.7  → 緑 (良好)
            #   0.4 < conf  → 黄 (注意)
            #   conf ≤ 0.4  → 赤 (不安定)
            if conf > 0.7:
                color1 = (0, 220, 80)    # BGR: 緑系
            elif conf > 0.4:
                color1 = (0, 200, 220)   # BGR: 黄系
            else:
                color1 = (40, 40, 220)   # BGR: 赤系
            cv2.putText(out, text1, (12, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color1, 1, cv2.LINE_AA)
            cv2.putText(out, text2, (12, 44),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1, cv2.LINE_AA)
        else:
            cv2.rectangle(out, (8, 8), (200, 30), (0, 0, 0), -1)
            cv2.putText(out, "H: none", (12, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 60, 200), 1, cv2.LINE_AA)

        return out

    def draw_seg_overlay(
        self,
        frame_bgr: np.ndarray,
        seg_mask: np.ndarray,
        alpha: float = 0.4,
    ) -> np.ndarray:
        """
        セグメンテーションマスクをカメラフレームに半透明で重ね書きする。

        背景クラス (0) は描画しない。

        Args:
            frame_bgr: 元カメラフレーム BGR
            seg_mask:  クラスマスク (H, W) uint8 [0..25]
            alpha:     マスクの透明度 (0=透明, 1=不透明)

        Returns:
            オーバーレイ付き BGR 画像
        """
        from src.field_registration.pitch_segmentor import PitchSegmentor

        seg_instance = PitchSegmentor.__new__(PitchSegmentor)
        seg_instance.model_path = None
        seg_instance._available = False

        # 一時的にインスタンス不要な static-like メソッド get_colored_mask を使う
        h, w = frame_bgr.shape[:2]
        if seg_mask.shape[:2] != (h, w):
            import cv2 as _cv2
            seg_mask = _cv2.resize(seg_mask, (w, h), interpolation=cv2.INTER_NEAREST)

        # 26色パレット（pitch_segmentor.py と同じ）
        from src.field_registration.pitch_segmentor import _CLASS_COLORS
        colored = np.zeros((h, w, 3), dtype=np.uint8)
        for cls_id, color in enumerate(_CLASS_COLORS):
            if cls_id == 0:
                continue  # 背景は透明
            colored[seg_mask == cls_id] = color

        # 非背景ピクセルのみ alpha ブレンド
        non_bg = (seg_mask != 0)
        out = frame_bgr.copy().astype(np.float32)
        out[non_bg] = (
            (1.0 - alpha) * out[non_bg] + alpha * colored[non_bg].astype(np.float32)
        )
        return out.astype(np.uint8)

    def render_composite(
        self,
        frame_bgr: np.ndarray,
        minimap: np.ndarray,
        target_height: int = 540,
        frame_result: Optional[dict] = None,
        seg_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        元カメラフレームとミニマップを横並びにした複合画像を生成する。

        レイアウト（オーバーレイなし）:  [  camera frame  |  minimap  ]
        レイアウト（オーバーレイあり）:  [  camera frame (+ overlay)  |  minimap  ]

        両方とも target_height にリサイズ（アスペクト比保持）してから横連結する。

        Args:
            frame_bgr    : 元カメラフレーム（任意サイズ BGR）
            minimap      : ミニマップ画像（BGR）
            target_height: 出力高さ [px]（デフォルト 540px）
            frame_result : フレーム結果辞書（show_field_overlay 用）
            seg_mask     : セグメンテーションマスク（show_seg_overlay 用）

        Returns:
            横並び複合 BGR 画像
        """
        def resize_to_height(img: np.ndarray, h: int) -> np.ndarray:
            orig_h, orig_w = img.shape[:2]
            scale = h / orig_h
            new_w = max(1, int(orig_w * scale))
            return cv2.resize(img, (new_w, h), interpolation=cv2.INTER_AREA)

        cam = frame_bgr.copy()

        # Phase 2 Day 11-12: セグメンテーションオーバーレイ（モデルあり時のみ）
        if seg_mask is not None and self.cfg.show_seg_overlay:
            cam = self.draw_seg_overlay(cam, seg_mask, alpha=self.cfg.seg_overlay_alpha)

        # Phase 2 Day 11-12: H 品質オーバーレイ
        if frame_result is not None and self.cfg.show_field_overlay:
            cam = self.draw_field_overlay(cam, frame_result)

        cam_resized = resize_to_height(cam, target_height)
        map_resized = resize_to_height(minimap, target_height)

        # 高さを揃えてから横連結（念のため再確認）
        assert cam_resized.shape[0] == map_resized.shape[0]

        # 区切り線（3px グレー）
        divider = np.full((target_height, 3, 3), 80, dtype=np.uint8)
        composite = np.concatenate([cam_resized, divider, map_resized], axis=1)
        return composite

    def write_composite_video(
        self,
        frame_results: List[Dict[str, Any]],
        output_path: str,
        fps: float = 30.0,
        target_height: int = 540,
    ) -> None:
        """
        元カメラフレームとミニマップを横並びにした複合動画を書き出す。

        frame_result に "frame_bgr" キーが必要。存在しない場合はミニマップのみ出力。

        Args:
            frame_results : 全フレームの処理結果リスト
            output_path   : 出力動画パス（.mp4）
            fps           : フレームレート
            target_height : 複合画像の高さ [px]
        """
        if not frame_results:
            logger.warning("フレーム結果が空です。composite 動画を生成しません。")
            return

        # --- 出力サイズを先頭フレームから決定 ---
        first = frame_results[0]
        minimap_sample = first.get("minimap")
        if minimap_sample is None:
            minimap_sample = self.render_frame(first)
        frame_bgr_sample = first.get("frame_bgr")

        if frame_bgr_sample is not None:
            seg_sample = first.get("seg_mask")
            sample_composite = self.render_composite(
                frame_bgr_sample, minimap_sample, target_height,
                frame_result=first, seg_mask=seg_sample,
            )
        else:
            logger.warning(
                "'frame_bgr' がフレーム結果に含まれていません。"
                "ミニマップのみで composite を生成します。"
            )
            sample_composite = minimap_sample

        out_h, out_w = sample_composite.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (out_w, out_h))

        for result in frame_results:
            minimap = result.get("minimap")
            if minimap is None:
                minimap = self.render_frame(result)

            frame_bgr = result.get("frame_bgr")
            seg_mask_frame = result.get("seg_mask")
            if frame_bgr is not None:
                composite = self.render_composite(
                    frame_bgr, minimap, target_height,
                    frame_result=result, seg_mask=seg_mask_frame,
                )
            else:
                # frame_bgr なし: ミニマップを target_height にリサイズして代替
                scale = target_height / minimap.shape[0]
                new_w = max(1, int(minimap.shape[1] * scale))
                composite = cv2.resize(minimap, (new_w, target_height))

            # VideoWriter の期待サイズに合わせる
            if composite.shape[:2] != (out_h, out_w):
                composite = cv2.resize(composite, (out_w, out_h))

            writer.write(composite)

        writer.release()
        logger.info(
            f"Composite 動画書き出し完了: {output_path} "
            f"({len(frame_results)}フレーム, {out_w}×{out_h})"
        )

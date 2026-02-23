"""
メインパイプラインオーケストレーター
Stage 1〜5 を順に実行し、入力動画からミニマップ動画を生成する。
"""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.config import PipelineConfig, load_config

logger = logging.getLogger(__name__)


class DigitalTwinPipeline:
    """
    サッカー映像 → デジタルツイン変換パイプライン

    使用方法:
        pipeline = DigitalTwinPipeline.from_config("configs/pipeline.yaml")
        pipeline.run()
    """

    def __init__(self, config: PipelineConfig):
        self.cfg = config
        self._field_registrator = None
        self._detector = None
        self._tracker = None
        self._projector = None
        self._renderer = None
        self._team_classifier = None  # Phase 2 Day 5–6
        self._ball_interpolator = None  # Phase 2 Day 7–8

    @classmethod
    def from_config(cls, config_path: str = "configs/pipeline.yaml") -> "DigitalTwinPipeline":
        """設定ファイルからパイプラインを生成する"""
        cfg = load_config(config_path)
        return cls(cfg)

    def initialize(self) -> None:
        """各Stageのモジュールを初期化する（モデルロード等）"""
        logger.info("パイプラインを初期化中...")

        # Stage 2A: フィールド登録
        from src.field_registration.homography_estimator import HomographyEstimator
        self._field_registrator = HomographyEstimator(self.cfg.field_registration)

        # Stage 2B: 物体検出 + トラッキング
        from src.detection.player_detector import PlayerDetector
        from src.detection.tracker import MultiObjectTracker
        self._detector = PlayerDetector(self.cfg.detection)
        self._tracker = MultiObjectTracker(self.cfg.tracking)

        # Stage 3: 座標変換
        from src.coordinate_transform.projector import PitchProjector
        self._projector = PitchProjector(self.cfg.projection)

        # Stage 5: 可視化
        from src.visualization.minimap_renderer import MinimapRenderer
        self._renderer = MinimapRenderer(self.cfg.visualization)

        # Phase 2 Day 5–6: チーム分類器
        from src.detection.team_classifier import TeamClassifier
        self._team_classifier = TeamClassifier(self.cfg.team_classifier)

        # Phase 2 Day 7–8: ボール位置補間器
        from src.detection.ball_interpolator import BallInterpolator
        self._ball_interpolator = BallInterpolator(self.cfg.ball_interpolator)

        logger.info("初期化完了")

    def run(self, video_path: Optional[str] = None) -> None:
        """
        パイプラインを実行する。

        Args:
            video_path: 入力動画パス（Noneの場合は設定ファイルの値を使用）
        """
        if video_path is None:
            video_path = self.cfg.input.video_path

        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"動画ファイルが見つかりません: {video_path}")

        self.initialize()

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"動画を開けません: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        logger.info(f"動画情報: {total_frames}フレーム / {fps:.2f}fps")

        # 出力設定
        output_dir = Path(self.cfg.visualization.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "minimap_output.mp4"

        frame_results = []
        frame_id = 0

        logger.info("処理開始...")
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if self.cfg.input.max_frames and frame_id >= self.cfg.input.max_frames:
                break

            if self.cfg.input.frame_skip > 0 and frame_id % (self.cfg.input.frame_skip + 1) != 0:
                frame_id += 1
                continue

            timestamp = frame_id / fps
            result = self._process_frame(frame, frame_id, timestamp)
            frame_results.append(result)

            if frame_id % 30 == 0:
                logger.info(f"  フレーム {frame_id}/{total_frames} 処理中...")

            frame_id += 1

        cap.release()
        logger.info(f"処理完了: {len(frame_results)}フレーム")

        # 結果を動画として書き出し
        # frame_skip 適用時は出力 FPS を調整して再生速度を元動画と合わせる
        skip = max(0, self.cfg.input.frame_skip)
        output_fps = fps / (skip + 1) if skip > 0 else fps

        self._renderer.write_video(frame_results, str(output_path), fps=output_fps)
        logger.info(f"ミニマップ動画を保存: {output_path} ({output_fps:.2f}fps)")

        # Phase 2: composite 動画（元フレーム + ミニマップ横並び）を生成
        composite_path = output_dir / "composite_output.mp4"
        self._renderer.write_composite_video(
            frame_results, str(composite_path), fps=output_fps, target_height=540
        )
        logger.info(f"Composite 動画を保存: {composite_path}")

    def _process_frame(self, frame: np.ndarray, frame_id: int, timestamp: float) -> dict:
        """
        1フレームを処理する。

        Args:
            frame: BGR画像 (H, W, 3)
            frame_id: フレーム番号
            timestamp: タイムスタンプ（秒）

        Returns:
            処理結果辞書（仕様書Section 6.1のフォーマット）
        """
        result = {
            "frame_id": frame_id,
            "timestamp_sec": timestamp,
            "homography": None,
            "detections": [],
            "frame_bgr": frame,   # Phase 2: composite 動画生成用に元フレームを保存
        }

        # Stage 2A: ホモグラフィ推定
        H, h_confidence, num_inliers = self._field_registrator.estimate(frame)
        if H is not None:
            result["homography"] = {
                "H": H.tolist(),
                "confidence": float(h_confidence),
                "num_inliers": num_inliers,
            }

        # Stage 2B: 物体検出
        raw_detections = self._detector.detect(frame)

        # Stage 2B: トラッキング
        tracked = self._tracker.update(raw_detections)

        # Phase 2 Day 5–6: チーム分類（座標変換前に実施）
        if self._team_classifier is not None:
            tracked = self._team_classifier.classify(frame, tracked)

        # Stage 3: 座標変換
        for det in tracked:
            if H is not None:
                foot_px = det.get("foot_px")
                if foot_px is not None:
                    pitch_m = self._projector.project(foot_px, H)
                    det["pitch_m"] = pitch_m
            result["detections"].append(det)

        # Phase 2 Day 7–8: ボール位置補間
        if self._ball_interpolator is not None:
            from src.detection.ball_interpolator import apply_ball_interpolation
            result = apply_ball_interpolation(result, self._ball_interpolator)

        # Stage 5: ミニマップ描画用にデータを渡す（描画は write_video でまとめて行う）
        result["minimap"] = self._renderer.render_frame(result)

        return result


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)
    pipeline = DigitalTwinPipeline.from_config("configs/pipeline.yaml")
    video_path = sys.argv[1] if len(sys.argv) > 1 else None
    pipeline.run(video_path)

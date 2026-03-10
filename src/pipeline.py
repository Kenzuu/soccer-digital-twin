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
        self._team_classifier = None    # Phase 2 Day 5–6
        self._ball_interpolator = None  # Phase 2 Day 7–8
        # Phase 2 Day 9-10: セマンティック登録
        self._pitch_segmentor = None
        self._arc_orientation_estimator = None
        self._semantic_keypoint_extractor = None
        self._pitch_flip: bool = False  # PTZ ロック状態（ビデオ全体で固定）
        # Phase 2 Day 13-14: H 品質ログ分析
        self._hq_analyzer = None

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

        # Phase 2 Day 9-10: セマンティック登録
        sem_cfg = self.cfg.semantic_registration
        if sem_cfg.enabled:
            from src.field_registration.pitch_segmentor import PitchSegmentor
            from src.field_registration.arc_orientation import ArcOrientationEstimator
            from src.field_registration.semantic_keypoint_extractor import (
                SemanticKeypointExtractor,
            )
            self._pitch_segmentor = PitchSegmentor(
                model_path=sem_cfg.model_path,
                input_size=sem_cfg.model_input_size,
                device=sem_cfg.device,
                confidence_min=sem_cfg.confidence_min,
            )
            self._arc_orientation_estimator = ArcOrientationEstimator(
                arc_min_pixels=sem_cfg.arc_min_pixels,
                use_penalty_arc=sem_cfg.use_penalty_arc,
                use_circle_half=sem_cfg.use_circle_half,
            )
            self._semantic_keypoint_extractor = SemanticKeypointExtractor(
                min_mask_pixels=sem_cfg.min_mask_pixels,
                ransac_inlier_thresh_px=sem_cfg.ransac_inlier_thresh_px,
                min_keypoints=sem_cfg.min_keypoints,
            )
            if self._pitch_segmentor.is_available:
                logger.info("セマンティック登録: モデル有効")
            else:
                logger.info("セマンティック登録: モデル未検出 → 古典的手法のみ使用")

        # Phase 2 Day 13-14: H品質分析器
        from src.field_registration.hq_analyzer import HomographyQualityAnalyzer
        self._hq_analyzer = HomographyQualityAnalyzer()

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

        # Phase 2 Day 13-14: 最新レビュー評価を読み込んで参考表示
        self._log_review_feedback()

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

        # Phase 2 Day 13-14: H 品質ログ出力
        if self._hq_analyzer is not None:
            hq_csv_path = output_dir / "hq_stats.csv"
            self._hq_analyzer.save_csv(str(hq_csv_path))
            self._hq_analyzer.print_summary()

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
        # Phase 2 Day 9-10: セマンティック登録が有効な場合は DL を優先、失敗時は古典的手法
        H, h_confidence, num_inliers, seg_mask = self._estimate_homography_with_semantic(frame)
        if seg_mask is not None:
            result["seg_mask"] = seg_mask   # composite 動画オーバーレイ用 (Day 11-12)
        if H is not None:
            result["homography"] = {
                "H": H.tolist(),
                "confidence": float(h_confidence),
                "num_inliers": num_inliers,
                "semantic": seg_mask is not None,
            }

        # Phase 2 Day 13-14: H 品質ログ記録
        if self._hq_analyzer is not None:
            self._hq_analyzer.record(frame_id, result.get("homography"))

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


    def _log_review_feedback(self) -> None:
        """
        output/review/latest_review.json が存在すれば読み込んでログ出力する。
        開発の方向性を把握するために run() の冒頭で呼ぶ。
        """
        review_path = Path(self.cfg.visualization.output_dir) / "review" / "latest_review.json"
        if not review_path.exists():
            return

        try:
            import json
            with open(review_path, "r", encoding="utf-8") as f:
                review = json.load(f)

            meta = review.get("metadata", {})
            summary = review.get("summary", {})
            overall = review.get("overall", {})

            logger.info("=" * 56)
            logger.info("📋 最新レビュー評価を参照中")
            logger.info(f"   比較: {meta.get('comparison', '?')}  ({meta.get('timestamp', '?')[:10]})")

            LABEL_MAP = {
                "line_proj":  "投影ライン精度",
                "pitch_ctx":  "ピッチコンテキスト",
                "stability":  "安定性",
                "detection":  "検出整合性",
            }
            SCORE_MARK = {None: " - ", 1: "⬇悪化 ", 2: "━変化なし", 3: "↗やや改善",
                          4: "⬆改善   ", 5: "★大幅改善"}

            for key, label in LABEL_MAP.items():
                info = summary.get(key, {})
                mean = info.get("mean")
                mark = SCORE_MARK.get(round(mean) if mean is not None else None, "?")
                mean_str = f"{mean:.1f}" if mean is not None else "-"
                logger.info(f"   {label:16s}: {mean_str}/5.0  {mark}")

            o_rating = overall.get("rating")
            o_note   = overall.get("notes", "").strip()
            logger.info(f"   {'総合評価':16s}: {o_rating or '-'}/5  {SCORE_MARK.get(o_rating, '')}")
            if o_note:
                logger.info(f"   コメント: {o_note[:80]}")
            logger.info("=" * 56)

        except Exception as e:
            logger.debug(f"レビュー読み込みスキップ: {e}")

    def _estimate_homography_with_semantic(
        self, frame: np.ndarray
    ) -> tuple:
        """
        セマンティック登録を試み、失敗時は古典的手法にフォールバックする。

        Returns:
            (H, confidence, num_inliers)
        """
        # セマンティック登録が無効 or モデル未ロードの場合は古典的手法のみ
        if (
            self._pitch_segmentor is None
            or not self._pitch_segmentor.is_available
        ):
            H, conf, n = self._field_registrator.estimate(frame)
            return (H, conf, n, None)

        # セグメンテーション
        seg_mask = self._pitch_segmentor.segment(frame)
        if seg_mask is None:
            H, conf, n = self._field_registrator.estimate(frame)
            return (H, conf, n, None)

        # PTZ 向き推定（ロック済みならキャッシュを使用）
        if not self._arc_orientation_estimator.is_locked:
            orientation = self._arc_orientation_estimator.estimate_orientation(seg_mask)
            if orientation is not None:
                self._arc_orientation_estimator.lock_orientation(orientation)
                self._pitch_flip = (orientation == "flipped")

        # セマンティックキーポイント抽出
        pairs = self._semantic_keypoint_extractor.extract(seg_mask, pitch_flip=self._pitch_flip)

        # セマンティック H 推定（対応点が不足する場合は古典的手法でフォールバック）
        H, conf, n_inliers = self._field_registrator.estimate_from_semantic_pairs(
            pairs, fallback_frame=frame,
        )

        result_tuple = (H, conf, n_inliers, seg_mask)
        logger.debug(
            f"_estimate_homography_with_semantic:"
            f" seg_classes={len(set(seg_mask.flatten()))}"
            f" pairs={len(pairs)} conf={conf:.2f} n_inliers={n_inliers}"
        )
        return result_tuple


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)
    pipeline = DigitalTwinPipeline.from_config("configs/pipeline.yaml")
    video_path = sys.argv[1] if len(sys.argv) > 1 else None
    pipeline.run(video_path)

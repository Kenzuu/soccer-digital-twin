"""
ホモグラフィ品質ログ分析モジュール（Phase 2 Day 13-14）

per-frame の信頼度 / インライア数を記録し、
- 統計サマリーの算出
- 不安定区間（低 confidence 連続区間）の特定
- CSV レポート出力

を行う。
"""
from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class HQRecord:
    """1フレーム分のホモグラフィ品質レコード"""
    frame_id: int
    confidence: float   # 0.0 = H なし（推定失敗）
    num_inliers: int
    semantic: bool      # True = セマンティック登録を使用


class HomographyQualityAnalyzer:
    """
    ホモグラフィ品質のフレームごとログ分析器。

    使用方法:
        analyzer = HomographyQualityAnalyzer()

        # フレームごとに record() を呼ぶ
        for frame_id, result in enumerate(frame_results):
            analyzer.record(frame_id, result.get("homography"))

        # パイプライン終了後にサマリーを出力・保存
        analyzer.print_summary()
        analyzer.save_csv("output/hq_stats.csv")
    """

    def __init__(self) -> None:
        self._records: List[HQRecord] = []

    # ──────────────────────────────────────────────────────────────
    # データ収集
    # ──────────────────────────────────────────────────────────────

    def record(
        self,
        frame_id: int,
        homography_info: Optional[dict],
    ) -> None:
        """
        1フレームの homography 情報を記録する。

        Args:
            frame_id:        フレーム番号
            homography_info: pipeline._process_frame() の result["homography"]
                             None → H 推定失敗（confidence=0 として記録）
        """
        if homography_info is None:
            self._records.append(HQRecord(
                frame_id=frame_id,
                confidence=0.0,
                num_inliers=0,
                semantic=False,
            ))
        else:
            self._records.append(HQRecord(
                frame_id=frame_id,
                confidence=float(homography_info.get("confidence", 0.0)),
                num_inliers=int(homography_info.get("num_inliers", 0)),
                semantic=bool(homography_info.get("semantic", False)),
            ))

    # ──────────────────────────────────────────────────────────────
    # 統計・分析
    # ──────────────────────────────────────────────────────────────

    @property
    def records(self) -> List[HQRecord]:
        """全レコードのコピーを返す。"""
        return list(self._records)

    def stats(self) -> dict:
        """
        統計サマリーを辞書で返す。

        Returns:
            空の場合は {}。
            それ以外:
              n_frames, n_valid_H, n_none_H,
              mean_conf, std_conf, mean_inliers,
              n_semantic, n_classical
        """
        if not self._records:
            return {}

        confs = [r.confidence for r in self._records]
        inliers_list = [r.num_inliers for r in self._records]
        n_valid = sum(1 for r in self._records if r.confidence > 0)
        n_none = len(self._records) - n_valid
        n_semantic = sum(1 for r in self._records if r.semantic)

        return {
            "n_frames": len(self._records),
            "n_valid_H": n_valid,
            "n_none_H": n_none,
            "mean_conf": float(np.mean(confs)),
            "std_conf": float(np.std(confs)),
            "mean_inliers": float(np.mean(inliers_list)),
            "n_semantic": n_semantic,
            "n_classical": n_valid - n_semantic,
        }

    def find_unstable_ranges(
        self,
        conf_thresh: float = 0.3,
        min_len: int = 5,
    ) -> List[Tuple[int, int]]:
        """
        confidence < conf_thresh が min_len フレーム以上連続する区間を返す。

        Args:
            conf_thresh: この値未満の confidence を「不安定」とみなす
            min_len:     不安定区間と判定する最短フレーム数

        Returns:
            (start_frame_id, end_frame_id) のリスト（フレーム番号は record() に渡した値）
        """
        ranges: List[Tuple[int, int]] = []
        start: Optional[int] = None
        end_id: int = 0

        for r in self._records:
            if r.confidence < conf_thresh:
                if start is None:
                    start = r.frame_id
                end_id = r.frame_id
            else:
                if start is not None:
                    length = end_id - start + 1
                    if length >= min_len:
                        ranges.append((start, end_id))
                    start = None

        # レコード末尾まで不安定だった場合
        if start is not None:
            length = end_id - start + 1
            if length >= min_len:
                ranges.append((start, end_id))

        return ranges

    # ──────────────────────────────────────────────────────────────
    # 出力
    # ──────────────────────────────────────────────────────────────

    def save_csv(self, output_path: str) -> None:
        """
        per-frame 統計を CSV ファイルに保存する。

        CSV ヘッダ: frame_id, confidence, num_inliers, semantic
        """
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["frame_id", "confidence", "num_inliers", "semantic"])
            for r in self._records:
                writer.writerow([
                    r.frame_id,
                    f"{r.confidence:.6f}",
                    r.num_inliers,
                    int(r.semantic),
                ])
        logger.info(
            f"H品質ログ保存: {output_path} ({len(self._records)} フレーム)"
        )

    def print_summary(self) -> None:
        """統計サマリーを INFO レベルでログに出力する。"""
        s = self.stats()
        if not s:
            logger.info("H品質ログ: レコードなし")
            return

        logger.info(
            "=== H品質サマリー ===\n"
            f"  総フレーム数  : {s['n_frames']}\n"
            f"  有効H        : {s['n_valid_H']}  /  なし: {s['n_none_H']}\n"
            f"  conf 平均    : {s['mean_conf']:.3f}  標準偏差: {s['std_conf']:.3f}\n"
            f"  inliers 平均 : {s['mean_inliers']:.1f}\n"
            f"  セマンティック: {s['n_semantic']}  /  古典的: {s['n_classical']}"
        )
        unstable = self.find_unstable_ranges()
        if unstable:
            ranges_str = ", ".join(f"{a}–{b}" for a, b in unstable)
            logger.info(f"  不安定区間    : {ranges_str}")
        else:
            logger.info("  不安定区間    : なし")

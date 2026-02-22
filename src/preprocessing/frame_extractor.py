"""
フレーム抽出モジュール（Stage 1）
動画ファイルからフレームを逐次取り出すイテレータを提供する。
"""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Iterator, Tuple, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class FrameExtractor:
    """
    cv2.VideoCapture を用いた動画フレームイテレータ。

    使用例:
        extractor = FrameExtractor("video.mp4")
        for frame_id, timestamp, frame in extractor:
            process(frame)

    コンテキストマネージャとしても使用可能:
        with FrameExtractor("video.mp4") as extractor:
            for frame_id, timestamp, frame in extractor:
                process(frame)
    """

    def __init__(
        self,
        video_path: str | Path,
        frame_skip: int = 0,
        max_frames: Optional[int] = None,
        resize: Optional[Tuple[int, int]] = None,
    ):
        """
        Args:
            video_path: 入力動画ファイルのパス
            frame_skip: n を指定すると 1 フレームおきに n フレームをスキップ
            max_frames: 処理する最大フレーム数（None = 全フレーム）
            resize: リサイズ先のサイズ (width, height)。None = リサイズなし
        """
        self.video_path = Path(video_path)
        self.frame_skip = frame_skip
        self.max_frames = max_frames
        self.resize = resize

        if not self.video_path.exists():
            raise FileNotFoundError(f"動画ファイルが見つかりません: {self.video_path}")

        self._cap: Optional[cv2.VideoCapture] = None
        self._fps: float = 0.0
        self._total_frames: int = 0
        self._width: int = 0
        self._height: int = 0

    def _open(self) -> None:
        self._cap = cv2.VideoCapture(str(self.video_path))
        if not self._cap.isOpened():
            raise RuntimeError(f"動画を開けません: {self.video_path}")
        self._fps = self._cap.get(cv2.CAP_PROP_FPS)
        self._total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        logger.info(
            f"動画オープン: {self.video_path.name} "
            f"({self._width}x{self._height}, {self._fps:.2f}fps, "
            f"{self._total_frames}フレーム)"
        )

    def _close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    # ── プロパティ ────────────────────────────────────────────
    @property
    def fps(self) -> float:
        """動画のフレームレート"""
        if self._cap is None:
            self._open()
        return self._fps

    @property
    def total_frames(self) -> int:
        """動画の総フレーム数"""
        if self._cap is None:
            self._open()
        return self._total_frames

    @property
    def width(self) -> int:
        if self._cap is None:
            self._open()
        return self._width

    @property
    def height(self) -> int:
        if self._cap is None:
            self._open()
        return self._height

    # ── コンテキストマネージャ ────────────────────────────────
    def __enter__(self) -> "FrameExtractor":
        self._open()
        return self

    def __exit__(self, *args) -> None:
        self._close()

    # ── イテレータ ────────────────────────────────────────────
    def __iter__(self) -> Iterator[Tuple[int, float, np.ndarray]]:
        """
        フレームを順に返すジェネレータ。

        Yields:
            (frame_id, timestamp_sec, frame_bgr)
            - frame_id: フレーム番号（0始まり）
            - timestamp_sec: タイムスタンプ（秒）
            - frame_bgr: BGR 画像 np.ndarray (H, W, 3)
        """
        should_close = self._cap is None
        if should_close:
            self._open()

        try:
            raw_frame_id = 0  # 動画内の実フレーム番号
            output_frame_id = 0  # 出力フレーム番号（スキップ後）

            while True:
                ret, frame = self._cap.read()
                if not ret:
                    break

                # フレームスキップ
                if self.frame_skip > 0 and raw_frame_id % (self.frame_skip + 1) != 0:
                    raw_frame_id += 1
                    continue

                timestamp = raw_frame_id / self._fps if self._fps > 0 else 0.0

                # リサイズ
                if self.resize is not None:
                    frame = cv2.resize(frame, self.resize, interpolation=cv2.INTER_LINEAR)

                yield output_frame_id, timestamp, frame

                output_frame_id += 1
                raw_frame_id += 1

                # 最大フレーム数チェック
                if self.max_frames is not None and output_frame_id >= self.max_frames:
                    break

        finally:
            if should_close:
                self._close()

    def get_frame(self, frame_id: int) -> Optional[np.ndarray]:
        """
        指定フレーム番号のフレームを1枚取得する。

        Args:
            frame_id: フレーム番号（0始まり）

        Returns:
            BGR 画像、取得失敗時は None
        """
        cap = cv2.VideoCapture(str(self.video_path))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ret, frame = cap.read()
            if not ret:
                return None
            if self.resize is not None:
                frame = cv2.resize(frame, self.resize, interpolation=cv2.INTER_LINEAR)
            return frame
        finally:
            cap.release()

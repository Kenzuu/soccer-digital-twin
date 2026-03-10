"""
ピッチセグメンテーションモジュール（Phase 2 Day 9-10）

TVCalib / SoccerNet DeepLabv3 ベースのセグメンテーションでピッチラインを
意味論的に認識する。モデル train_59.pt は 29クラス（Background + 28ライン）。
モデルが存在しない場合は None を返し、古典的手法へのフォールバックを許容する。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# TVCalib 29クラス定義（SoccerNet 準拠）
# train_59.pt は 29出力チャンネル（classifier.4 の形状から確認済み）
SOCCERNET_CLASSES = {
    0:  "Background",
    1:  "Side line top",           # タッチライン上 (y=0)
    2:  "Side line bottom",        # タッチライン下 (y=68)
    3:  "Side line left",          # ゴールライン左 (x=0)
    4:  "Side line right",         # ゴールライン右 (x=105)
    5:  "Goal left crossbar",
    6:  "Goal right crossbar",
    7:  "Goal left post left",
    8:  "Goal left post right",
    9:  "Goal right post left",
    10: "Goal right post right",
    11: "Goal left side line",
    12: "Goal right side line",
    13: "Goal left bottom post",
    14: "Goal right bottom post",
    15: "Circle central",          # センターサークル中心点
    16: "Circle left",             # センターサークル左半円 (x<52.5)
    17: "Circle right",            # センターサークル右半円 (x>52.5)
    18: "Left penalty spot",       # ペナルティスポット左 (x=11, y=34)
    19: "Right penalty spot",      # ペナルティスポット右 (x=94, y=34)
    20: "Left penalty arc",        # ペナルティアーク左
    21: "Right penalty arc",       # ペナルティアーク右
    22: "Middle line",             # ハーフウェイライン (x=52.5)
    23: "Big rect. left main",     # ペナルティエリア左縦 (x=16.5)
    24: "Big rect. right main",    # ペナルティエリア右縦 (x=88.5)
    25: "Big rect. left top",      # ペナルティエリア左上横 (y=13.84)
    # Day 17: train_59.pt の実際のクラス数は 29（3クラス追加）
    26: "Big rect. left bottom",   # ペナルティエリア左下横 (y=54.16)
    27: "Big rect. right top",     # ペナルティエリア右上横 (y=13.84)
    28: "Big rect. right bottom",  # ペナルティエリア右下横 (y=54.16)
}

NUM_CLASSES = 29  # train_59.pt の実際のクラス数（29出力チャンネル）

# クラスごとの可視化色（BGR）
_CLASS_COLORS: list = [
    (0,   0,   0),    # 0: Background
    (0,   255, 0),    # 1: Side line top
    (0,   200, 0),    # 2: Side line bottom
    (255, 0,   0),    # 3: Side line left
    (200, 0,   0),    # 4: Side line right
    (0,   255, 255),  # 5: Goal left crossbar
    (0,   200, 255),  # 6: Goal right crossbar
    (255, 255, 0),    # 7: Goal left post left
    (200, 255, 0),    # 8: Goal left post right
    (255, 0,   255),  # 9: Goal right post left
    (200, 0,   255),  # 10: Goal right post right
    (128, 255, 0),    # 11: Goal left side line
    (128, 200, 0),    # 12: Goal right side line
    (0,   128, 255),  # 13: Goal left bottom post
    (0,   100, 255),  # 14: Goal right bottom post
    (255, 128, 0),    # 15: Circle central
    (255, 200, 0),    # 16: Circle left
    (200, 128, 0),    # 17: Circle right
    (0,   0,   255),  # 18: Left penalty spot
    (0,   0,   200),  # 19: Right penalty spot
    (128, 0,   255),  # 20: Left penalty arc
    (100, 0,   255),  # 21: Right penalty arc
    (0,   255, 128),  # 22: Middle line
    (255, 0,   128),  # 23: Big rect. left main
    (200, 0,   128),  # 24: Big rect. right main
    (128, 255, 128),  # 25: Big rect. left top
    (64,  255, 64),   # 26: Big rect. left bottom
    (64,  128, 255),  # 27: Big rect. right top
    (64,  64,  128),  # 28: Big rect. right bottom
]


class PitchSegmentor:
    """
    TVCalib DeepLabv3 ベースのピッチセグメンテーション。

    モデルファイルが存在しない / ロード失敗の場合は ``is_available`` が False になり、
    ``segment()`` は None を返す。この場合、パイプラインは古典的手法へフォールバックする。

    使い方:
        seg = PitchSegmentor(model_path="models/field_registration/train_59.pt")
        if seg.is_available:
            mask = seg.segment(frame_bgr)   # (H, W) uint8 [0..25]
            vis  = seg.get_colored_mask(mask)
    """

    NUM_CLASSES = NUM_CLASSES

    def __init__(
        self,
        model_path: str = "models/field_registration/train_59.pt",
        input_size: Tuple[int, int] = (960, 540),
        device: str = "mps",
        confidence_min: float = 0.3,
    ):
        self.model_path = Path(model_path)
        self.input_size = input_size          # (W, H)
        self.confidence_min = confidence_min
        self._model = None
        self._device = None
        self._available = False

        self._try_load_model(device)

    # ──────────────────────────────────────────────────────────────
    # モデルロード
    # ──────────────────────────────────────────────────────────────

    def _try_load_model(self, device: str) -> None:
        """モデルをロードする。失敗した場合は利用不可フラグを立てる。"""
        try:
            import torch
            import torchvision  # noqa: F401

            if not self.model_path.exists():
                logger.warning(
                    f"セグメンテーションモデルが見つかりません: {self.model_path}\n"
                    "  → 古典的白線検出にフォールバックします。\n"
                    "  → モデルをダウンロードするには:"
                    " python scripts/download_segmentation_model.py"
                )
                return

            # デバイス選択
            if device == "mps" and torch.backends.mps.is_available():
                self._device = torch.device("mps")
            elif device == "cuda" and torch.cuda.is_available():
                self._device = torch.device("cuda")
            else:
                self._device = torch.device("cpu")

            # DeepLabv3-ResNet101 (26クラス)
            model = torchvision.models.segmentation.deeplabv3_resnet101(
                weights=None,
                num_classes=self.NUM_CLASSES,
            )

            # weights_only=False: train_59.pt は argparse.Namespace を含む古い形式
            # PyTorch 2.6 で weights_only のデフォルトが True に変更されたため明示的に指定
            state = torch.load(
                str(self.model_path),
                map_location=self._device,
                weights_only=False,
            )

            # state_dict の保存形式に応じてキーを選択
            if isinstance(state, dict) and "model" in state:
                state = state["model"]
            elif isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]

            model.load_state_dict(state, strict=False)
            model.eval()
            model.to(self._device)
            self._model = model
            self._available = True
            logger.info(f"PitchSegmentor: モデルロード完了 (device={self._device})")

        except Exception as exc:
            logger.warning(f"PitchSegmentor: モデルロード失敗 ({exc}) → フォールバック")
            self._available = False

    # ──────────────────────────────────────────────────────────────
    # 公開 API
    # ──────────────────────────────────────────────────────────────

    @property
    def is_available(self) -> bool:
        """モデルが正常にロードされているか"""
        return self._available

    def segment(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        """
        フレームをセグメンテーションし、クラスマスクを返す。

        Args:
            frame_bgr: BGR カラー画像 (H, W, 3)

        Returns:
            クラスマスク (H_orig, W_orig) uint8 [0..25]
            モデル未ロード時は None
        """
        if not self._available or self._model is None:
            return None

        try:
            import torch

            orig_h, orig_w = frame_bgr.shape[:2]
            in_w, in_h = self.input_size

            # 前処理: BGR → RGB → リサイズ → [0,1] → ImageNet 標準化
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(frame_rgb, (in_w, in_h), interpolation=cv2.INTER_LINEAR)

            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            tensor_np = (resized.astype(np.float32) / 255.0 - mean) / std  # (H, W, 3)
            tensor = (
                torch.from_numpy(tensor_np.transpose(2, 0, 1))
                .unsqueeze(0)
                .to(self._device)
            )  # (1, 3, H, W)

            with torch.no_grad():
                output = self._model(tensor)["out"]       # (1, 26, H, W)
                pred = output.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

            # 元解像度にリサイズ（nearest で補間してクラス値を保持）
            mask = cv2.resize(pred, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            return mask

        except Exception as exc:
            logger.warning(f"PitchSegmentor.segment() 失敗: {exc}")
            return None

    def get_colored_mask(self, mask: np.ndarray) -> np.ndarray:
        """
        クラスマスクをカラー可視化画像 (BGR) に変換する。

        Args:
            mask: クラスマスク (H, W) uint8 [0..25]

        Returns:
            BGR カラー画像 (H, W, 3)
        """
        h, w = mask.shape
        colored = np.zeros((h, w, 3), dtype=np.uint8)
        for cls_id, color in enumerate(_CLASS_COLORS):
            if cls_id >= self.NUM_CLASSES:
                break
            colored[mask == cls_id] = color
        return colored

    @staticmethod
    def class_name(cls_id: int) -> str:
        """クラス ID からクラス名を返す。"""
        return SOCCERNET_CLASSES.get(cls_id, f"Unknown({cls_id})")

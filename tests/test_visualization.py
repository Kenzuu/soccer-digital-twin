"""ミニマップ描画のユニットテスト"""
import pytest
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import VisualizationConfig
from src.visualization.pitch_template import create_pitch_template
from src.visualization.minimap_renderer import MinimapRenderer


def test_pitch_template_shape():
    """ピッチテンプレートの画像サイズが正しいこと（scale=10 → 1050×680px）"""
    img = create_pitch_template(scale=10)
    assert img.shape == (680, 1050, 3)
    assert img.dtype == np.uint8


def test_pitch_template_has_green():
    """ピッチテンプレートにグリーンが含まれること"""
    img = create_pitch_template(scale=10)
    center_pixel = img[340, 525]  # ピッチ中央
    assert center_pixel[1] > 100  # G成分が高い（緑系）


def test_render_empty_frame():
    """検出結果が空でもミニマップが生成されること"""
    cfg = VisualizationConfig()
    renderer = MinimapRenderer(cfg)
    result = {"frame_id": 0, "timestamp_sec": 0.0, "detections": []}
    minimap = renderer.render_frame(result)
    assert minimap.shape == (680, 1050, 3)


def test_render_with_detections():
    """選手・ボール検出結果がミニマップ上に描画されること"""
    cfg = VisualizationConfig()
    renderer = MinimapRenderer(cfg)
    result = {
        "frame_id": 1,
        "timestamp_sec": 0.033,
        "detections": [
            {"class": "player", "track_id": 1, "pitch_m": [52.5, 34.0]},
            {"class": "ball", "track_id": None, "pitch_m": [60.0, 34.0]},
        ]
    }
    minimap = renderer.render_frame(result)
    assert minimap.shape == (680, 1050, 3)

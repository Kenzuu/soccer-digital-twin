"""座標変換のユニットテスト"""
import pytest
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import ProjectionConfig
from src.coordinate_transform.projector import PitchProjector


def test_project_center():
    """ピッチ中央の点を正しく変換できること"""
    cfg = ProjectionConfig()
    projector = PitchProjector(cfg)

    # 単位行列（1px = 1m と仮定した簡略テスト）
    H = np.eye(3)
    result = projector.project([52.5, 34.0], H)
    assert result is not None
    assert abs(result[0] - 52.5) < 0.01
    assert abs(result[1] - 34.0) < 0.01


def test_project_out_of_bounds():
    """ピッチ範囲外の点はNoneを返すこと"""
    cfg = ProjectionConfig(out_of_bounds_margin_m=5.0)
    projector = PitchProjector(cfg)
    H = np.eye(3)

    result = projector.project([-100.0, -100.0], H)
    assert result is None


def test_project_batch():
    """バッチ変換が正常に動作すること"""
    cfg = ProjectionConfig()
    projector = PitchProjector(cfg)
    H = np.eye(3)

    points = np.array([[52.5, 34.0], [0.0, 0.0], [200.0, 200.0]])
    results = projector.project_batch(points, H)
    assert results.shape == (3, 2)
    assert not np.isnan(results[0]).any()   # ピッチ内
    assert not np.isnan(results[1]).any()   # ピッチ内（角）
    assert np.isnan(results[2]).any()       # ピッチ外 → NaN

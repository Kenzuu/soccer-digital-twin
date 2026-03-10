"""設定読み込みのユニットテスト"""
import pytest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import load_config, PipelineConfig


def test_load_config_default():
    """デフォルト設定が正常に読み込めること"""
    cfg = PipelineConfig()
    assert cfg.projection.pitch_length_m == 105.0
    assert cfg.projection.pitch_width_m == 68.0
    assert cfg.detection.confidence_threshold_player == 0.5


def test_load_config_from_yaml():
    """pipeline.yaml から正常に読み込めること"""
    yaml_path = Path(__file__).parent.parent / "configs" / "pipeline.yaml"
    if yaml_path.exists():
        cfg = load_config(yaml_path)
        assert cfg.projection.pitch_length_m == 105.0
        assert cfg.field_registration.line_detector == "scale_lsd"
        assert cfg.detection.model == "rf_detr"
    else:
        pytest.skip("pipeline.yaml が見つかりません")


def test_pitch_dimensions():
    """ピッチ寸法が FIFA 標準であること"""
    cfg = PipelineConfig()
    assert cfg.projection.pitch_length_m == 105.0
    assert cfg.projection.pitch_width_m == 68.0

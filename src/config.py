"""
設定管理モジュール
pipeline.yaml を読み込み、型付きのコンフィグオブジェクトを提供する。
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple
import yaml


@dataclass
class InputConfig:
    video_path: str = "../../テスト用動画/埼玉トリム版.mov"
    frame_skip: int = 0
    max_frames: Optional[int] = None


@dataclass
class FieldRegistrationConfig:
    line_detector: str = "scale_lsd"
    homography_method: str = "kornia_line_dlt"
    ransac_backend: str = "superansac"
    camera_model: str = "homography"
    temporal_smoothing: str = "kalman"
    homography_guard_threshold: float = 50.0


@dataclass
class DetectionConfig:
    model: str = "rf_detr"
    weights: str = "models/object_detection/rf_detr_base.pth"
    confidence_threshold_player: float = 0.5
    confidence_threshold_ball: float = 0.3
    input_size: Tuple[int, int] = (640, 640)
    device: str = "cuda"


@dataclass
class TrackingConfig:
    method: str = "bytetrack"
    max_lost_frames: int = 30


@dataclass
class ProjectionConfig:
    pitch_length_m: float = 105.0
    pitch_width_m: float = 68.0
    out_of_bounds_margin_m: float = 5.0


@dataclass
class TeamClassifierConfig:
    """チーム分類器の設定（Phase 2 Day 7–8 拡張済み）"""
    n_clusters: int = 2                 # クラスタ数（ホーム/アウェイ）
    fit_frames: int = 5                 # フィッティングを開始するフレーム数
    jersey_top_ratio: float = 0.30      # ジャージ領域の上端（bbox高さの割合）
    jersey_bot_ratio: float = 0.65      # ジャージ領域の下端（bbox高さの割合）
    min_bbox_height: int = 40           # 最小bbox高さ（これ以下は特徴量抽出をスキップ）
    hue_bins: int = 18                  # Hueヒストグラムのビン数
    # Phase 2 Day 7–8: マルチチャンネル特徴量
    use_saturation: bool = True         # Saturation チャンネルも使用（白/黒ユニフォーム対応）
    sat_bins: int = 8                   # Saturation ヒストグラムのビン数
    use_shorts: bool = True             # ショーツ（下半身）領域も特徴量に含める
    shorts_top_ratio: float = 0.65      # ショーツ領域の上端（jersey_bot_ratio に等しい）
    shorts_bot_ratio: float = 0.90      # ショーツ領域の下端
    # Phase 2 Day 7–8: 時系列ラベル平滑化
    label_smoothing_window: int = 10    # 多数決に使う直近フレーム数（0 で無効）


@dataclass
class BallInterpolatorConfig:
    """ボール位置補間器の設定"""
    max_lost_frames: int = 10           # これ以上失われたら補間しない
    history_size: int = 3               # 速度計算に使う過去フレーム数（1 なら静止補間）
    pitch_length_m: float = 105.0       # クランプ用ピッチ長
    pitch_width_m: float = 68.0         # クランプ用ピッチ幅
    margin_m: float = 5.0               # クランプ余白（m）


@dataclass
class VisualizationConfig:
    minimap_scale: int = 10
    player_radius: int = 5
    ball_radius: int = 3
    show_track_id: bool = True
    show_timestamp: bool = True
    output_format: str = "mp4"
    output_dir: str = "output/"


@dataclass
class PipelineConfig:
    """パイプライン全体の設定を保持するデータクラス"""
    input: InputConfig = field(default_factory=InputConfig)
    field_registration: FieldRegistrationConfig = field(default_factory=FieldRegistrationConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    projection: ProjectionConfig = field(default_factory=ProjectionConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    team_classifier: TeamClassifierConfig = field(default_factory=TeamClassifierConfig)
    ball_interpolator: BallInterpolatorConfig = field(default_factory=BallInterpolatorConfig)


def load_config(config_path: str | Path = "configs/pipeline.yaml") -> PipelineConfig:
    """
    YAML設定ファイルを読み込んでPipelineConfigを返す。

    Args:
        config_path: pipeline.yaml へのパス

    Returns:
        PipelineConfig オブジェクト
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"設定ファイルが見つかりません: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    cfg = PipelineConfig(
        input=InputConfig(**raw.get("input", {})),
        field_registration=FieldRegistrationConfig(**raw.get("field_registration", {})),
        detection=DetectionConfig(**{
            k: tuple(v) if isinstance(v, list) else v
            for k, v in raw.get("detection", {}).items()
        }),
        tracking=TrackingConfig(**raw.get("tracking", {})),
        projection=ProjectionConfig(**raw.get("projection", {})),
        visualization=VisualizationConfig(**raw.get("visualization", {})),
    )
    return cfg

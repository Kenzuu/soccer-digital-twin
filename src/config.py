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
    method: str = "botsort"    # Day 17-18: bytetrack → botsort（外観Re-ID付き追跡）
    max_lost_frames: int = 30


@dataclass
class ProjectionConfig:
    pitch_length_m: float = 105.0
    pitch_width_m: float = 68.0
    out_of_bounds_margin_m: float = 5.0


@dataclass
class TeamClassifierConfig:
    """チーム分類器の設定（Phase 2 Day 7–8 拡張済み / Day 15-16 DL化）"""
    n_clusters: int = 2                 # クラスタ数（ホーム/アウェイ）
    fit_frames: int = 5                 # フィッティングを開始するフレーム数
    jersey_top_ratio: float = 0.30      # ジャージ領域の上端（bbox高さの割合）
    jersey_bot_ratio: float = 0.65      # ジャージ領域の下端（bbox高さの割合）
    min_bbox_height: int = 40           # 最小bbox高さ（これ以下は特徴量抽出をスキップ）
    hue_bins: int = 18                  # Hueヒストグラムのビン数（HSVフォールバック用）
    # Phase 2 Day 7–8: マルチチャンネル特徴量
    use_saturation: bool = True         # Saturation チャンネルも使用（白/黒ユニフォーム対応）
    sat_bins: int = 8                   # Saturation ヒストグラムのビン数
    use_shorts: bool = True             # ショーツ（下半身）領域も特徴量に含める
    shorts_top_ratio: float = 0.65      # ショーツ領域の上端（jersey_bot_ratio に等しい）
    shorts_bot_ratio: float = 0.90      # ショーツ領域の下端
    # Phase 2 Day 7–8: 時系列ラベル平滑化
    label_smoothing_window: int = 10    # 多数決に使う直近フレーム数（0 で無効）
    # Phase 2 Day 15-16: DL特徴量（MobileNetV3）
    use_dl_features: bool = True        # True: CNN特徴量, False: HSVヒストグラムにフォールバック
    dl_device: str = "mps"             # mps / cuda / cpu


@dataclass
class SemanticRegistrationConfig:
    """深層学習ベースのピッチセグメンテーション設定（Phase 2 Day 9-10）"""
    model_path: str = "models/field_registration/train_59.pt"
    model_input_size: Tuple[int, int] = (960, 540)   # TVCalib 標準入力サイズ (W, H)
    num_classes: int = 29                             # train_59.pt の実際のクラス数（29）
    device: str = "mps"                              # mps / cuda / cpu
    min_mask_pixels: int = 200                        # ライン抽出最小ピクセル数
    ransac_inlier_thresh_px: float = 5.0              # DLT 後 RANSAC 閾値
    min_keypoints: int = 4                            # DLT 最小対応点数
    confidence_min: float = 0.3                       # セグメンテーション信頼度閾値
    arc_min_pixels: int = 100                         # 弧認識最小ピクセル数
    use_penalty_arc: bool = True                      # ペナルティアーク左右判定
    use_circle_half: bool = True                      # センターサークル左右判定
    enabled: bool = True                              # セマンティック登録の有効/無効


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
    # Phase 2 Day 11-12: composite 動画への追加オーバーレイ
    show_field_overlay: bool = True    # カメラフレームにフィールドライン + H 品質を重ね書き
    show_seg_overlay: bool = True      # セグメンテーションマスクを重ね書き（モデルがある場合）
    seg_overlay_alpha: float = 0.4     # セグメンテーションオーバーレイの透明度 (0–1)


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
    semantic_registration: SemanticRegistrationConfig = field(default_factory=SemanticRegistrationConfig)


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

    def _to_tuple(v):
        """リストを tuple に変換する（Tuple[int, int] フィールド対応）。"""
        return tuple(v) if isinstance(v, list) else v

    cfg = PipelineConfig(
        input=InputConfig(**raw.get("input", {})),
        field_registration=FieldRegistrationConfig(**raw.get("field_registration", {})),
        detection=DetectionConfig(**{
            k: _to_tuple(v) for k, v in raw.get("detection", {}).items()
        }),
        tracking=TrackingConfig(**raw.get("tracking", {})),
        projection=ProjectionConfig(**raw.get("projection", {})),
        visualization=VisualizationConfig(**raw.get("visualization", {})),
        semantic_registration=SemanticRegistrationConfig(**{
            k: _to_tuple(v) for k, v in raw.get("semantic_registration", {}).items()
        }),
        # Phase 2 Day 13-14: YAML から明示的に読み込む（デフォルト値の上書きのため）
        ball_interpolator=BallInterpolatorConfig(**raw.get("ball_interpolator", {})),
        team_classifier=TeamClassifierConfig(**raw.get("team_classifier", {})),
    )
    return cfg

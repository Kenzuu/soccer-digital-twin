# Phase 2 Day 9-10: 深層学習ベースカメラキャリブレーション

## 実装方針

### 主軸: Method A (深層学習キーポイント検出)
- **モデル**: TVCalib/SoccerNet DeepLabv3 セグメンテーション (train_59.pt)
- **補助**: ペナルティアーク・センターサークル幾何推論による左右判定
- **制約**: PTZカメラ固定 → 左右関係はビデオ全体で不変

### アーキテクチャ概要

```
Frame (1920×1080)
  ↓ [PitchSegmentor: DeepLabv3, 26クラス]
  ↓ 意味セグメンテーションマスク
  ↓ [SemanticKeypointExtractor]
  ↓ ラベル付きライン端点 + 円弧パラメータ
  ↓ [ArcOrientationEstimator (左右判定)]
  ↓ pitch_flip フラグ (ビデオ全体で固定)
  ↓ [SemanticHomographyEstimator]
  ↓ (画像点, ピッチ座標) 対応ペア
  ↓ [RANSAC + DLT]
  ↓ H行列 + confidence + n_inliers
```

## 新規ファイル

### 1. scripts/download_segmentation_model.py
TVCalib pretrained model を自動ダウンロードするスクリプト

### 2. src/field_registration/pitch_segmentor.py
- `PitchSegmentor` クラス
- DeepLabv3-ResNet101 ラッパー (26クラス出力)
- MPS/CPU 自動選択
- segment(frame_bgr) → np.ndarray (H×W uint8 マスク)
- get_colored_mask(mask) → BGR可視化画像

### 3. src/field_registration/arc_orientation.py
- `ArcOrientationEstimator` クラス
- **左右判定ロジック**:
  - ペナルティアーク: クラス"Left penalty arc" / "Right penalty arc" → 弧の開き方向
  - センターサークル: クラス"Circle left" / "Circle right" → ハーフウェイラインで分割された半円
  - "Middle line" クラス: 存在すればセンター付近
- `estimate_orientation(seg_mask) → Optional["normal"|"flipped"]`
- `lock_orientation(flip)` — PTZ制約で一度決まったら固定
- `is_locked() → bool`

### 4. src/field_registration/semantic_keypoint_extractor.py
- `SemanticKeypointExtractor` クラス
- 各セグメンテーションクラスマスクから端点・交点を抽出
- ピッチ座標への対応を返す
- **ライン系**: マスク → 画素列 → RANSACライン当て嵌め → 端点2点 + ピッチ座標
- **円系**: マスク → Hough Circle / RANSAC円当て嵌め → 円弧上点群 + ピッチ座標
- extract(seg_mask) → List[Tuple[img_pt, pitch_pt]]

### 5. (修正) src/field_registration/homography_estimator.py
- `estimate()` に `use_semantic=True` 分岐を追加
- DL成功時: SemanticHomographyEstimator の結果を採用
- DL失敗時: 既存の古典的手法にフォールバック (streak カウント付き)

## 修正ファイル

### 6. src/config.py
```python
@dataclass
class SemanticRegistrationConfig:
    model_path: str = "models/field_registration/train_59.pt"
    model_input_size: Tuple[int,int] = (960, 540)  # TVCalib標準
    num_classes: int = 26
    device: str = "mps"
    min_mask_pixels: int = 200     # ライン抽出最小ピクセル数
    ransac_inlier_thresh_px: float = 5.0   # DLT後RANSAC閾値
    min_keypoints: int = 4         # DLT最小対応点数
    confidence_min: float = 0.3    # セグメンテーション信頼度閾値
    arc_min_pixels: int = 100      # 弧認識最小ピクセル数
    use_penalty_arc: bool = True   # ペナルティアーク左右判定
    use_circle_half: bool = True   # センターサークル左右判定
```

### 7. src/pipeline.py
- `initialize()`: `SemanticRegistrationConfig` ベースの推定器を初期化
- `_process_frame()`: 既存APIと互換 (H, conf, n_inliers)
- `_pitch_flip` フラグをセッション状態として保持

### 8. configs/pipeline.yaml
- `semantic_registration:` セクション追加

### 9. requirements.txt
- torchvision >= 0.17 (already present), requests (for download)

## テスト計画 (tests/test_semantic_registration.py)

| グループ | テスト数 | 内容 |
|---------|---------|------|
| TestPitchSegmentor | 8 | モデル読込, 推定形状, クラス数, MPS推論 |
| TestArcOrientationEstimator | 8 | 左右判定ロジック, PTZロック, ロック後不変性 |
| TestSemanticKeypointExtractor | 8 | マスク→端点, 円弧→点群, 対応数 |
| TestSemanticHomography | 8 | DLT品質, 逆投影画面内, フォールバック |
| TestPTZConstraint | 4 | 複数フレームで左右が一貫する |
| TestIntegration (video-gated) | 4 | 実動画での end-to-end |

計 40テスト目標

## 実装順序 (Day 9)

1. モデルダウンロードスクリプト + `PitchSegmentor` 実装・テスト
2. セグメンテーション可視化で26クラスの出力確認
3. `ArcOrientationEstimator` 実装・テスト
4. `SemanticKeypointExtractor` 実装・テスト

## 実装順序 (Day 10)

5. `HomographyEstimator` にセマンティック分岐を追加
6. `pipeline.py` 統合 (pitch_flip フラグ追加)
7. 実動画で検証 (オーバーレイ可視化で確認)
8. テスト一式 + PROGRESS_LOG 更新

## TVCalibs 26クラス定義 (SoccerNet準拠)

```python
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
    11: "Goal left side line",     # ゴールエリア左縦
    12: "Goal right side line",    # ゴールエリア右縦
    13: "Goal left bottom post",
    14: "Goal right bottom post",
    15: "Circle central",          # センターサークル中心点
    16: "Circle left",             # センターサークル左半円 (x<52.5)
    17: "Circle right",            # センターサークル右半円 (x>52.5)
    18: "Left penalty spot",       # ペナルティスポット左 (x=11, y=34)
    19: "Right penalty spot",      # ペナルティスポット右 (x=94, y=34)
    20: "Left penalty arc",        # ペナルティアーク左 (x≈16.5m 右側に開く)
    21: "Right penalty arc",       # ペナルティアーク右 (x≈88.5m 左側に開く)
    22: "Middle line",             # ハーフウェイライン (x=52.5)
    23: "Big rect. left main",     # ペナルティエリア左縦 (x=16.5)
    24: "Big rect. right main",    # ペナルティエリア右縦 (x=88.5)
    25: "Big rect. left top",      # ペナルティエリア左上横 (y=13.84)
    # ...他
}
```

## 左右判定の詳細ロジック

### ペナルティアークによる左右判定
```
左ペナルティアーク (クラス20):
  - ピッチ上の位置: 中心=(16.5, 34)m, 半径=9.15m, 開き方向=右(x増加方向)
  - 画像上: 弧の開いている側が画面の右方向ならば → "left penalty visible"
  
右ペナルティアーク (クラス21):  
  - ピッチ上の位置: 中心=(88.5, 34)m, 半径=9.15m, 開き方向=左(x減少方向)
  - 画像上: 弧の開いている側が画面の左方向ならば → "right penalty visible"
```

### センターサークル半円による左右判定
```
Circle left (クラス16): x<52.5m の左半円が見える → カメラはピッチ左半分を映している
Circle right (クラス17): x>52.5m の右半円が見える → カメラはピッチ右半分を映している

Middle line (クラス22) が同時に見える場合:
  → ハーフウェイラインで分割されていることを確認
  → Circle left + Middle line → 左寄りカメラ
  → Circle right + Middle line → 右寄りカメラ
```

### PTZロック (ビデオ全体で不変)
```python
# 最初の信頼できるフレームで向きを決定
if self._orientation_estimator.is_locked():
    pitch_flip = self._pitch_flip  # キャッシュを使用
else:
    orientation = self._orientation_estimator.estimate_orientation(seg_mask)
    if orientation is not None:
        self._orientation_estimator.lock_orientation(orientation)
        self._pitch_flip = (orientation == "flipped")
```

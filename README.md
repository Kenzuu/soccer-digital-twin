# Soccer Digital Twin

サッカー中継映像から選手・ボールの位置を推定し、2Dミニマップに描画するデジタルツインシステム。

## ⚠️ 開発者へ（AIを含む）

**開発開始前に必ず以下の2ファイルを読むこと：**
1. `../DEVELOPMENT_RULES.md` — 開発ルール
2. `../PROGRESS_LOG.md` — 現在の進捗と次のタスク

## セットアップ

```bash
cd soccer_digital_twin
pip install -r requirements.txt
```

## 実行

```bash
python -m src.pipeline
```

## テスト

```bash
pytest tests/
```

## パイプライン構成

Stage 1 → 2A（白線・ホモグラフィ） & 2B（検出・追跡）→ Stage 3（座標変換）→ Stage 4（平滑化）→ Stage 5（ミニマップ描画）

詳細は `../開発仕様書_デジタルツイン_v1.0.md` を参照。

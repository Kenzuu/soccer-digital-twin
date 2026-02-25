"""
TVCalib / SoccerNet セグメンテーションモデルのダウンロードスクリプト

使い方:
    python scripts/download_segmentation_model.py

ダウンロード先: models/field_registration/train_59.pt

Note:
  TVCalib モデルは GitHub リリースで公開されている場合があります。
  このスクリプトは手動でダウンロードする場合の手順案内も含んでいます。
"""
from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    dest = Path("models/field_registration/train_59.pt")
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        print(f"[OK] モデルが既に存在します: {dest}")
        return

    print("TVCalib セグメンテーションモデルをダウンロードするには:")
    print()
    print("  1. TVCalib GitHub リポジトリ (https://github.com/MM4SPA/tvcalib) を確認する")
    print("  2. リリースページまたは pretrained_models/ から train_59.pt をダウンロードする")
    print(f"  3. 次のパスに配置する: {dest.resolve()}")
    print()
    print("モデルが利用できない場合、パイプラインは古典的白線検出 (ScaleLSD + RANSAC) に")
    print("フォールバックします。")

    # HuggingFace Hub 経由でのダウンロードを試みる（公開されている場合）
    try:
        from huggingface_hub import hf_hub_download  # type: ignore
        print()
        print("HuggingFace Hub からのダウンロードを試みています...")
        path = hf_hub_download(
            repo_id="MM4SPA/tvcalib",
            filename="train_59.pt",
            local_dir=str(dest.parent),
        )
        print(f"[OK] ダウンロード完了: {path}")
    except ImportError:
        print()
        print("(huggingface_hub が未インストール: pip install huggingface_hub)")
    except Exception as exc:
        print(f"(HuggingFace からのダウンロード失敗: {exc})")
        print("手動でダウンロードしてください。")
        sys.exit(1)


if __name__ == "__main__":
    main()

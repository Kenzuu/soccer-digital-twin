# 汎用レビューシステム設計書

## 概要

このドキュメントは、ホモグラフィ品質改善の比較評価システムを、他のプロジェクトでも再利用可能な形にした汎用設計です。

**目的:**
- 2つのバージョン（改善前後）の成果物を左右に並べて比較
- 複数の評価基準で段階的に評価
- 評価結果を自動的にJSON形式で保存
- 評価データが次の開発サイクルにフィードバック

---

## システムアーキテクチャ

```
┌─────────────────────────────────────────────────┐
│         ブラウザ (Chrome/Safari/Firefox)        │
│                                                 │
│  ┌─────────────────────────────────────────┐  │
│  │         HTML5 レビューUI                │  │
│  │  ┌─────────────┬──────────────┐        │  │
│  │  │ 動画/画像   │ フレーム表示 │        │  │
│  │  │  プレイヤー │    (s1-s5)  │        │  │
│  │  └─────────────┴──────────────┘        │  │
│  │  ┌──────────────────────────────────┐  │  │
│  │  │  評価UI (複数基準×5段階評価)     │  │  │
│  │  │  - 基準1, 基準2, ...            │  │  │
│  │  │  - 全体評価 + メモ               │  │  │
│  │  └──────────────────────────────────┘  │  │
│  │  ┌──────────────────────────────────┐  │  │
│  │  │  localStorage (自動保存)         │  │  │
│  │  └──────────────────────────────────┘  │  │
│  └─────────────────────────────────────────┘  │
│                    ↕ (HTTP)                    │
└─────────────────────────────────────────────────┘
         ↓ POST /save_review (JSON)
┌─────────────────────────────────────────────────┐
│     Python HTTP サーバー (port 8765)           │
│                                                 │
│  ┌──────────────┐    ┌──────────────────┐    │
│  │ Range対応    │    │ POST エンドポイント│    │
│  │ 静的配信     │    │ /save_review      │    │
│  │ (.mp4/.jpg) │    │ → JSON保存        │    │
│  └──────────────┘    └──────────────────┘    │
│                                                 │
│  CORS対応 / エラーハンドリング                 │
└─────────────────────────────────────────────────┘
         ↓ ファイルシステム
┌─────────────────────────────────────────────────┐
│         保存ディレクトリ構成                    │
│  ├── index.html            (レビューUI)        │
│  ├── comparison_video.mp4   (比較動画)         │
│  ├── frames/                (フレーム画像)     │
│  │   ├── frame_0000_left.jpg                   │
│  │   ├── frame_0000_right.jpg                  │
│  │   └── ...                                   │
│  └── latest_review.json     (評価結果)        │
└─────────────────────────────────────────────────┘
```

---

## データスキーマ

### 保存される JSON フォーマット

```json
{
  "sections": {
    "s1": {
      "criteria": {
        "基準1": 1,  // 1=悪化, 2=変化なし, 3=やや改善, 4=改善, 5=大幅改善
        "基準2": 2,
        "基準3": 3,
        "基準4": 4
      },
      "notes": "セクション固有のメモ"
    },
    "s2": { /* ... */ },
    "s3": { /* ... */ },
    "s4": { /* ... */ },
    "s5": { /* ... */ }
  },
  "overall": {
    "rating": 3,
    "notes": "全体的な評価・コメント"
  },
  "metadata": {
    "comparison": "v20b_vs_v29",
    "previous": "バージョン情報A",
    "current": "バージョン情報B",
    "timestamp": "2026-02-24T01:52:35.588Z",
    "total_frames": 150,
    "fps": 30
  },
  "summary": {
    "基準1": {
      "scores": [3, 2, 4, 3, 5],
      "mean": 3.4
    },
    "基準2": {
      "scores": [2, 2, 2, 2, 2],
      "mean": 2.0
    }
    // ...
  }
}
```

### 評価レベルの標準化

| スコア | アイコン | 意味 | 色 |
|--------|----------|------|-----|
| 1 | ⬇悪化 | 改善前より悪化 | 赤 (#FF6B6B) |
| 2 | ➖変化なし | 改善なし | 灰色 (#808080) |
| 3 | ↗やや改善 | 若干改善 | 黄 (#FFD93D) |
| 4 | ⬆改善 | 明らかに改善 | 緑 (#6BCB77) |
| 5 | ⭐大幅改善 | 大きく改善 | 青 (#4D96FF) |

---

## フロントエンド実装ガイド

### 1. HTML構造（汎用テンプレート）

```html
<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8">
  <title>Review System: [PROJECT_NAME]</title>
  <style>
    /* ダークテーマ推奨 */
    body { background-color: #1e1e1e; color: #e0e0e0; }

    .comparison-container {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 20px;
    }

    .section-card {
      background-color: #2d2d2d;
      border: 1px solid #404040;
      border-radius: 8px;
      padding: 16px;
      margin-bottom: 16px;
    }

    .rating-buttons {
      display: flex;
      gap: 8px;
    }

    .rating-btn {
      flex: 1;
      padding: 8px;
      border: 2px solid transparent;
      border-radius: 4px;
      cursor: pointer;
      font-weight: bold;
    }

    .rating-btn.score-1 { background-color: #3d1f1f; border-color: #FF6B6B; }
    .rating-btn.score-2 { background-color: #3d3d3d; border-color: #808080; }
    .rating-btn.score-3 { background-color: #3d3d1f; border-color: #FFD93D; }
    .rating-btn.score-4 { background-color: #1f3d1f; border-color: #6BCB77; }
    .rating-btn.score-5 { background-color: #1f1f3d; border-color: #4D96FF; }

    .rating-btn.selected { border-width: 3px; }
  </style>
</head>
<body>
  <div class="container">
    <h1>[PROJECT_NAME] Review</h1>
    <p>Previous: [VERSION_A] → Current: [VERSION_B]</p>

    <!-- メディアセクション（動画/画像） -->
    <div class="media-section">
      <video controls preload="auto" style="width: 100%; max-width: 1200px;">
        <source src="comparison_video.mp4" type="video/mp4">
      </video>
    </div>

    <!-- 評価セクション -->
    <div id="sections-container"></div>

    <!-- 全体評価 -->
    <div class="overall-section">
      <h2>Overall Assessment</h2>
      <div id="overall-rating"></div>
      <textarea id="overall-notes" placeholder="Comments..."></textarea>
    </div>

    <!-- 保存ボタン -->
    <button onclick="saveReview()">Save Review</button>
  </div>

  <script src="review.js"></script>
</body>
</html>
```

### 2. JavaScript ロジック（review.js）

```javascript
// ===== 設定 =====
const CRITERIA = ['基準1', '基準2', '基準3', '基準4'];
const SCORE_LEVELS = {
  1: { icon: '⬇悪化', label: 'worse', color: '#FF6B6B' },
  2: { icon: '➖変化なし', label: 'no-change', color: '#808080' },
  3: { icon: '↗やや改善', label: 'slight-improvement', color: '#FFD93D' },
  4: { icon: '⬆改善', label: 'improvement', color: '#6BCB77' },
  5: { icon: '⭐大幅改善', label: 'major-improvement', color: '#4D96FF' }
};

const NUM_SECTIONS = 5;
const STORAGE_KEY = 'reviewState';
const SERVER_URL = 'http://localhost:8765/save_review';

// ===== 状態管理 =====
let state = {
  sections: {},
  overall: { rating: null, notes: '' },
  metadata: {}
};

let openSections = new Set(['s1']); // デフォルトで s1 を開く

// ===== 初期化 =====
function initialize() {
  loadFromStorage();
  buildSections();
  restoreOpenState();
  autoSave();
}

function buildSections() {
  const container = document.getElementById('sections-container');
  container.innerHTML = '';

  for (let i = 1; i <= NUM_SECTIONS; i++) {
    const secId = `s${i}`;
    if (!state.sections[secId]) {
      state.sections[secId] = {
        criteria: {},
        notes: ''
      };
      CRITERIA.forEach(c => {
        state.sections[secId].criteria[c] = null;
      });
    }

    container.appendChild(buildSectionCard(secId, i));
  }

  buildOverallRating();
}

function buildSectionCard(secId, sectionNum) {
  const div = document.createElement('div');
  div.className = 'section-card';
  div.id = `card_${secId}`;

  const isOpen = openSections.has(secId);

  let html = `
    <h3 onclick="toggleSection('${secId}')" style="cursor: pointer;">
      Section ${sectionNum}
      <span style="float: right;">${isOpen ? '▼' : '▶'}</span>
    </h3>
    <div id="content_${secId}" style="display: ${isOpen ? 'block' : 'none'};">
  `;

  CRITERIA.forEach(criterion => {
    const rowId = `ratingrow_${secId}_${criterion}`;
    const score = state.sections[secId].criteria[criterion];

    html += `
      <div style="margin-bottom: 12px;">
        <label>${criterion}</label>
        <div class="rating-buttons" id="${rowId}">
          ${renderRatingButtons(secId, criterion, score)}
        </div>
      </div>
    `;
  });

  html += `
    <textarea placeholder="Notes for this section..."
      onchange="updateSectionNotes('${secId}', this.value)"
      style="width: 100%; min-height: 60px;">${state.sections[secId].notes}</textarea>
    </div>
  `;

  div.innerHTML = html;
  return div;
}

function renderRatingButtons(secId, criterion, currentScore) {
  let html = '';
  for (let score = 1; score <= 5; score++) {
    const isSelected = currentScore === score ? 'selected' : '';
    const level = SCORE_LEVELS[score];
    html += `
      <button class="rating-btn score-${score} ${isSelected}"
        style="border-color: ${level.color};"
        onclick="rateCriteria('${secId}', '${criterion}', ${score})">
        ${level.icon}
      </button>
    `;
  }
  return html;
}

function rateCriteria(secId, criterion, score) {
  state.sections[secId].criteria[criterion] = score;
  autoSave();

  // DOM更新: 特定の評価行のみ更新
  const rowEl = document.getElementById(`ratingrow_${secId}_${criterion}`);
  if (rowEl) {
    rowEl.innerHTML = renderRatingButtons(secId, criterion, score);
  }

  updateProgress();
}

function updateSectionNotes(secId, notes) {
  state.sections[secId].notes = notes;
  autoSave();
}

function toggleSection(secId) {
  if (openSections.has(secId)) {
    openSections.delete(secId);
  } else {
    openSections.add(secId);
  }

  const contentEl = document.getElementById(`content_${secId}`);
  if (contentEl) {
    contentEl.style.display = openSections.has(secId) ? 'block' : 'none';
  }

  autoSave();
}

function restoreOpenState() {
  for (let i = 1; i <= NUM_SECTIONS; i++) {
    const secId = `s${i}`;
    const contentEl = document.getElementById(`content_${secId}`);
    if (contentEl) {
      contentEl.style.display = openSections.has(secId) ? 'block' : 'none';
    }
  }
}

// ===== 全体評価 =====
function buildOverallRating() {
  const div = document.getElementById('overall-rating');
  div.innerHTML = `
    <div class="rating-buttons">
      ${Array.from({length: 5}, (_, i) => {
        const score = i + 1;
        const level = SCORE_LEVELS[score];
        const isSelected = state.overall.rating === score ? 'selected' : '';
        return `
          <button class="rating-btn score-${score} ${isSelected}"
            style="border-color: ${level.color};"
            onclick="rateOverall(${score})">
            ${level.icon}
          </button>
        `;
      }).join('')}
    </div>
  `;

  const notesEl = document.getElementById('overall-notes');
  if (notesEl) {
    notesEl.value = state.overall.notes;
  }
}

function rateOverall(score) {
  state.overall.rating = score;
  autoSave();
  buildOverallRating();
  updateProgress();
}

function updateSectionNotes(secId, notes) {
  state.sections[secId].notes = notes;
  autoSave();
}

// ===== 進捗表示 =====
function updateProgress() {
  let completed = 0;
  let total = NUM_SECTIONS * CRITERIA.length + 1; // sections + overall

  for (let i = 1; i <= NUM_SECTIONS; i++) {
    const secId = `s${i}`;
    CRITERIA.forEach(c => {
      if (state.sections[secId].criteria[c] !== null) {
        completed++;
      }
    });
  }

  if (state.overall.rating !== null) {
    completed++;
  }

  const percent = Math.round((completed / total) * 100);
  const progressEl = document.getElementById('progress');
  if (progressEl) {
    progressEl.textContent = `${completed} / ${total} evaluated (${percent}%)`;
  }
}

// ===== 保存 =====
async function saveReview() {
  state.overall.notes = document.getElementById('overall-notes').value;

  // サマリー計算
  const summary = {};
  CRITERIA.forEach(criterion => {
    const scores = [];
    for (let i = 1; i <= NUM_SECTIONS; i++) {
      const score = state.sections[`s${i}`].criteria[criterion];
      if (score !== null) {
        scores.push(score);
      }
    }
    summary[criterion] = {
      scores: scores,
      mean: scores.length > 0 ? (scores.reduce((a,b) => a+b) / scores.length) : null
    };
  });

  const payload = {
    sections: state.sections,
    overall: state.overall,
    metadata: state.metadata,
    summary: summary
  };

  try {
    const response = await fetch(SERVER_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });

    if (response.ok) {
      alert('✅ Saved to server');
      localStorage.removeItem(STORAGE_KEY);
    } else {
      throw new Error(`HTTP ${response.status}`);
    }
  } catch (e) {
    console.warn('Server save failed, downloading as file:', e);
    downloadAsJSON(payload);
  }
}

function downloadAsJSON(data) {
  const json = JSON.stringify(data, null, 2);
  const blob = new Blob([json], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'review.json';
  a.click();
}

// ===== localStorage =====
function autoSave() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify({
    state: state,
    openSections: Array.from(openSections)
  }));
}

function loadFromStorage() {
  const saved = localStorage.getItem(STORAGE_KEY);
  if (saved) {
    const data = JSON.parse(saved);
    state = data.state || state;
    openSections = new Set(data.openSections || ['s1']);
  }
}

// ===== 初期起動 =====
window.addEventListener('DOMContentLoaded', initialize);
```

---

## バックエンド実装ガイド

### Python HTTP サーバー（汎用テンプレート）

```python
"""
Generic Review Server Template
"""
from __future__ import annotations

import json
import os
import sys
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

# ───────────────────────────────────────
# 設定（カスタマイズ可能）
# ───────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
REVIEW_DIR = PROJECT_ROOT / "output" / "review"  # 結果保存先
SAVE_FILENAME = "latest_review.json"  # 保存ファイル名
PORT = 8765

class ReviewHandler(SimpleHTTPRequestHandler):
    """HTTP サーバー: Range対応静的配信 + POST エンドポイント"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(REVIEW_DIR), **kwargs)

    # ─ Range リクエスト対応 ─
    def do_GET(self):
        range_header = self.headers.get("Range")
        if range_header and not self.path.startswith("/save_review"):
            self._serve_range(range_header)
        else:
            super().do_GET()

    def _serve_range(self, range_header: str):
        """HTTP Range リクエスト処理（動画ストリーミング用）"""
        path = self.translate_path(self.path)
        try:
            file_size = os.path.getsize(path)
        except OSError:
            self.send_error(404, "File not found")
            return

        # Range ヘッダー解析: "bytes=start-end"
        try:
            range_spec = range_header.split("=", 1)[1]
            start_str, end_str = range_spec.split("-", 1)
            start = int(start_str) if start_str else 0
            end = int(end_str) if end_str else file_size - 1
        except (ValueError, IndexError):
            self.send_error(400, "Bad Range header")
            return

        end = min(end, file_size - 1)
        length = end - start + 1

        import mimetypes
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"

        try:
            with open(path, "rb") as f:
                f.seek(start)
                data = f.read(length)
        except OSError:
            self.send_error(500, "Read error")
            return

        self.send_response(206)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        self.wfile.write(data)

    # ─ 評価保存 ─
    def do_POST(self):
        if self.path == "/save_review":
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(length)
                data = json.loads(body.decode("utf-8"))

                save_path = REVIEW_DIR / SAVE_FILENAME
                save_path.parent.mkdir(parents=True, exist_ok=True)

                with open(save_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)

                print(f"✅ Review saved: {save_path}")
                self._json_response(200, {"ok": True, "path": str(save_path)})
            except Exception as e:
                print(f"❌ Save failed: {e}", file=sys.stderr)
                self._json_response(500, {"ok": False, "error": str(e)})
        else:
            self.send_response(404)
            self.end_headers()

    # ─ CORS対応 ─
    def do_OPTIONS(self):
        self.send_response(200)
        self._cors_headers()
        self.end_headers()

    def _cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _json_response(self, code: int, data: dict):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        """アセットリクエストはログ出力しない"""
        url = str(args[0]) if args else ""
        if any(url.endswith(ext) for ext in (".jpg", ".png", ".ico", ".css", ".js")):
            return
        super().log_message(fmt, *args)

if __name__ == "__main__":
    if not REVIEW_DIR.exists():
        print(f"Error: {REVIEW_DIR} not found.")
        sys.exit(1)

    url = f"http://localhost:{PORT}"
    print(f"[Review Server] Starting: {url}")
    print(f"[Review Server] Save path: {REVIEW_DIR / SAVE_FILENAME}")
    print(f"[Review Server] Stop with: Ctrl+C")
    print("-" * 60)

    server = HTTPServer(("localhost", PORT), ReviewHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Review Server] Stopped")
```

---

## .claude/launch.json 設定

```json
{
  "version": "0.0.1",
  "configurations": [
    {
      "name": "review-server",
      "runtimeExecutable": "python3",
      "runtimeArgs": ["scripts/review_server.py"],
      "port": 8765
    }
  ]
}
```

起動: `preview_start("review-server")`

---

## カスタマイズポイント

### 1. 評価基準を変更したい場合

**JavaScript (`review.js`)**
```javascript
const CRITERIA = ['基準A', '基準B', '基準C'];  // カスタマイズ
```

**自動的に以下も更新される:**
- HTML UI（セクション内の基準フィールド）
- サマリー計算（mean値）

### 2. セクション数を変更したい場合

```javascript
const NUM_SECTIONS = 10;  // デフォルト: 5
```

### 3. スコアレベルをカスタマイズしたい場合

```javascript
const SCORE_LEVELS = {
  1: { icon: '✗', label: 'failure', color: '#FF0000' },
  2: { icon: '?', label: 'unknown', color: '#CCCCCC' },
  3: { icon: '△', label: 'partial', color: '#FFFF00' },
  4: { icon: '◎', label: 'good', color: '#00FF00' },
  5: { icon: '◉', label: 'excellent', color: '#0000FF' }
};
```

### 4. 保存先ディレクトリを変更したい場合

**Python (`review_server.py`)**
```python
REVIEW_DIR = Path("/path/to/results")  # 任意のディレクトリ
SAVE_FILENAME = "custom_name.json"     # 任意のファイル名
```

### 5. 動画・画像の形式をサポート

HTML の `<video>` または `<img>` タグで以下に対応:
- **動画**: `.mp4` (H.264), `.webm` (VP8/VP9)
- **画像**: `.jpg`, `.png`, `.webp`

---

## 実装チェックリスト

- [ ] HTML テンプレート作成
- [ ] `review.js` をカスタマイズ（CRITERIA, NUM_SECTIONS）
- [ ] `review_server.py` をカスタマイズ（REVIEW_DIR, SAVE_FILENAME）
- [ ] `.claude/launch.json` 追加
- [ ] 比較動画/画像を `REVIEW_DIR` に配置
- [ ] `preview_start("review-server")` で起動テスト
- [ ] ブラウザで評価を入力 → 保存
- [ ] `SAVE_FILENAME` に JSON が生成される確認

---

## データフロー例

1. ユーザーが評価UI で「⬆改善」をクリック
   ```
   JavaScript event → rateCriteria() → state 更新 → localStorage 保存
   ```

2. ユーザーが「Save Review」をクリック
   ```
   JavaScript → fetch POST /save_review → Python サーバー → JSON 写入
   ```

3. 次回起動時
   ```
   localStorage から復元 → UI に前回の状態反映（自動）
   ```

---

## トラブルシューティング

| 問題 | 原因 | 解決方法 |
|------|------|---------|
| 動画が再生されない | コーデック非対応 | H.264で再エンコード、またはブラウザ互換性確認 |
| 評価が保存されない | サーバー起動失敗 | `preview_start` でサーバー起動確認 |
| CORS エラー | サーバー CORS ヘッダー不足 | `_cors_headers()` が呼ばれているか確認 |
| localStorage クリア | ブラウザキャッシュ削除 | デベロッパーツール → Application → Clear All |

---

## 参考：実装例（ホモグラフィ品質評価）

本設計書の元となったホモグラフィ品質改善の評価システムは以下の通り:

- **比較対象**: `voter20b_rebaseline_after_unstablegate` vs `voter29_featuretrack_guardtight`
- **評価基準**: line_proj, pitch_ctx, stability, detection
- **セクション数**: 5（フレーム範囲の異なる5つの区間）
- **保存先**: `soccer_digital_twin/output/review/latest_review.json`
- **メディア**: 動画 (comparison_video_1920.mp4) + フレーム画像

この設計を踏襲することで、他のプロジェクトでも同じ UX/DX が実現できます。

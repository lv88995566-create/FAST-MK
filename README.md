# FAST-MK — 雲端硬碟事件處理庫

`FAST-MK` 是一套以事件驅動（Event-driven）為核心的 Python 雲端硬碟處理函式庫與 CLI 工具，將檔案新增／修改／移動／刪除事件統一標準化，並提供三大核心能力：

1. **雙層檔案查重（Deduplication）**：第一層 `SHA-256` 精確查重（零模型成本）＋第二層向量餘弦相似度近似查重（揪出改名或微調內容的重複檔）。
2. **語意搜尋（Semantic Search / RAG）**：內建零伺服器 SQLite 向量索引庫，支援中文／多語切塊檢索。
3. **自動歸檔（Auto-Archiving）**：依分類語意描述自動判斷目標資料夾，支援 `dry-run` 預覽與安全搬移（不覆蓋同名檔案）。

---

## 架構特色

- **可抽換模型層（Embedder）**：
  - `local`（推薦）：Python 本機直接跑 **`Qwen/Qwen3-Embedding-0.6B`**（預設 `qwen3`，Apache 2.0，繁中極佳），改一行設定即可切換 **`BAAI/bge-m3`**（`bge-m3`，MIT）。
  - `api`：串接本機 **Ollama**（`http://localhost:11434/v1`）或任何 OpenAI 相容 Embedding API。
  - `hashing`：零依賴輕量離線模式，免下載大模型即可快速跑測試與流程驗證。
- **可擴充事件來源（DriveAdapter）**：
  - `LocalFolderAdapter`：本機資料夾掃描與即時監控（安裝 `watchdog` 時自動啟用系統事件，未安裝時自動退回輕量輪詢）。
  - `GDriveCLIAdapter`：直接串接已登入的 `gdrive` CLI，**嚴格限定唯讀**（僅呼叫 `gdrive readonly`，不刪除也不搬移檔案），提供重複檔案與資料夾健檢。
  - `GoogleDriveAdapter`：預留 Google Drive API v3 掃描、Changes API 增量輪詢、Google Docs 匯出、移動歸檔與 Webhook Header 解析介面。

---

## 安裝方式

```bash
# 1. 核心安裝（零外部依賴，可直接跑離線模式與測試）
pip install -e .

# 2. 啟用本機 AI 模型（Qwen3-Embedding-0.6B / BGE-M3）
pip install -e ".[local]"

# 3. 依需求加裝本機即時監控、PDF/DOCX 解析或 Google Drive API
pip install -e ".[local,watch,docs,gdrive]"
```

---

## 快速開始（CLI）

先複製設定範本：

```bash
cp config.example.toml config.toml
```

### 1. 掃描並索引資料夾

```bash
# 使用 config.toml（預設本機 Qwen3-Embedding-0.6B）
fast-mk -c config.toml scan ./my_docs

# 若尚未下載大模型，可先用離線模式快速體驗
fast-mk --provider hashing scan ./my_docs
```

### 2. 語意搜尋

```bash
fast-mk -c config.toml search "上季度的發票報帳明細在哪裡？" -k 5
```

### 3. 檔案查重（精確＋近似）

```bash
fast-mk -c config.toml dedup
```

### 4. 自動歸檔（先預覽，確認無誤再加 `--apply` 實際搬移）

```bash
fast-mk -c config.toml archive --archive-dir ./archived
fast-mk -c config.toml archive --archive-dir ./archived --apply
```

### 5. 即時監控資料夾

```bash
fast-mk -c config.toml watch ./my_docs
```

### 6. Google Drive 唯讀健檢（絕不刪除或修改檔案）

```bash
# 抽樣檢視全雲端前 2,000 筆重複檔案與重複資料夾
fast-mk gdrive-audit --max 2000

# 或針對特定資料夾 ID 輸出 JSON 健檢報告
fast-mk gdrive-audit --folder YOUR_FOLDER_ID --json
```

---

## 一行切換 `Qwen3-Embedding` 與 `BGE-M3`

在 `config.toml` 中修改 `[embedder]` 即可：

```toml
[embedder]
provider = "local"
model = "qwen3"    # 對應 Qwen/Qwen3-Embedding-0.6B
# model = "bge-m3" # 改成這行即可切換為 BAAI/bge-m3
```

---

## Python 程式整合範例

```python
from fast_mk import FastMKConfig, FastMKPipeline, LocalFolderAdapter

cfg = FastMKConfig.from_file("config.toml")

with FastMKPipeline(config=cfg) as pipeline:
    adapter = LocalFolderAdapter("./my_docs")
    pipeline.scan_adapter(adapter)

    # 語意搜尋
    for hit in pipeline.search("專案會議決議"):
        print(f"[{hit.score:.3f}] {hit.path}: {hit.text[:80]}")

    # 查詢重複檔
    for dup in pipeline.find_duplicates():
        print(dup.kind, dup.path, "<->", dup.matched_path, dup.similarity)
```

### 擴充 Google Drive

```python
from fast_mk import FastMKConfig, FastMKPipeline, GoogleDriveAdapter

# 傳入已驗證的 google.oauth2 Credentials
adapter = GoogleDriveAdapter.from_credentials(credentials, folder_id="YOUR_FOLDER_ID")

with FastMKPipeline(config=FastMKConfig.from_file("config.toml")) as pipeline:
    pipeline.scan_adapter(adapter)
    pipeline.watch_adapter(adapter)
```

---

## 執行測試

```bash
python3 -m unittest discover -s tests -v
```

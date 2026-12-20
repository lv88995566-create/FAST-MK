"""Command-line interface for FAST-MK."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import threading

from fast_mk.adapters.gdrive_cli import GDriveCLIAdapter
from fast_mk.adapters.local_fs import LocalFolderAdapter
from fast_mk.audit import format_audit_report
from fast_mk.config import EmbedderConfig, FastMKConfig
from fast_mk.pipeline import FastMKPipeline, ProcessingResult


def _build_config(args: argparse.Namespace) -> FastMKConfig:
    if getattr(args, "config", None):
        cfg = FastMKConfig.from_file(args.config)
    else:
        cfg = FastMKConfig(embedder=EmbedderConfig(provider="hashing", model="hashing"))

    if getattr(args, "db", None):
        cfg.db_path = args.db
    if getattr(args, "provider", None):
        cfg.embedder.provider = args.provider
    if getattr(args, "model", None):
        cfg.embedder.model = args.model
    if getattr(args, "near_threshold", None) is not None:
        cfg.near_duplicate_threshold = args.near_threshold
    if getattr(args, "archive_dir", None):
        cfg.archive_base_dir = args.archive_dir
    if getattr(args, "apply_archive", False):
        cfg.auto_archive_enabled = True
    return cfg


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fast-mk",
        description="FAST-MK 雲端硬碟事件處理庫 CLI（檔案查重 / 語意搜尋 / 自動歸檔）",
    )
    parser.add_argument("-c", "--config", help="設定檔路徑（.toml / .json / .yaml）")
    parser.add_argument("--db", help="SQLite 索引檔路徑（預設 .fast_mk/index.db）")
    parser.add_argument(
        "--provider",
        choices=["local", "api", "hashing"],
        help="Embedding 模型供應者（local / api / hashing）",
    )
    parser.add_argument(
        "--model",
        help="模型名稱或預設別名（如 qwen3、bge-m3 或完整 Hugging Face ID）",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    scan_p = sub.add_parser("scan", help="掃描並索引指定本機資料夾")
    scan_p.add_argument("folder", help="要掃描的資料夾路徑")
    scan_p.add_argument("--json", action="store_true", dest="as_json", help="輸出 JSON 格式")

    watch_p = sub.add_parser("watch", help="即時監控本機資料夾異動事件")
    watch_p.add_argument("folder", help="要監控的資料夾路徑")
    watch_p.add_argument("--poll-interval", type=float, default=1.0, help="輪詢間隔秒數（無 watchdog 時使用）")

    search_p = sub.add_parser("search", help="以自然語言進行語意搜尋（RAG）")
    search_p.add_argument("query", help="搜尋問題或關鍵語意")
    search_p.add_argument("-k", "--top-k", type=int, default=5, help="回傳筆數")
    search_p.add_argument("--category", help="限定分類資料夾")
    search_p.add_argument("--json", action="store_true", dest="as_json", help="輸出 JSON 格式")

    dedup_p = sub.add_parser("dedup", help="列出完全重複（SHA-256）與近似重複（向量）檔案")
    dedup_p.add_argument("--near-threshold", type=float, help="近似重複相似度門檻（預設 0.92）")
    dedup_p.add_argument("--json", action="store_true", dest="as_json", help="輸出 JSON 格式")

    archive_p = sub.add_parser("archive", help="檢查或執行自動歸檔")
    archive_p.add_argument("--archive-dir", help="歸檔目標根目錄")
    archive_p.add_argument(
        "--apply",
        action="store_true",
        dest="apply_archive",
        help="實際搬移檔案（預設僅預覽 dry-run）",
    )
    archive_p.add_argument("--json", action="store_true", dest="as_json", help="輸出 JSON 格式")

    stats_p = sub.add_parser("stats", help="查看目前索引統計")
    stats_p.add_argument("--json", action="store_true", dest="as_json", help="輸出 JSON 格式")

    gdrive_audit_p = sub.add_parser(
        "gdrive-audit",
        help="透過 gdrive readonly 對 Google Drive 進行唯讀重複檔案與資料夾健檢（絕不刪除或修改）",
    )
    gdrive_audit_p.add_argument("--folder", help="指定 Google Drive 資料夾 ID（省略則掃描全雲端清單）")
    gdrive_audit_p.add_argument("--max", type=int, default=2000, dest="max_items", help="最多掃描筆數（預設 2000）")
    gdrive_audit_p.add_argument("--top", type=int, default=15, help="報表顯示前 N 組重複項目（預設 15）")
    gdrive_audit_p.add_argument("--json", action="store_true", dest="as_json", help="輸出 JSON 格式")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "gdrive-audit":
        adapter = GDriveCLIAdapter(folder_id=args.folder, max_items=args.max_items)
        report = adapter.audit()
        if args.as_json:
            print(json.dumps(report.to_dict(top_n=args.top), ensure_ascii=False, indent=2))
        else:
            print(format_audit_report(report, top_n=args.top))
        return 0

    cfg = _build_config(args)

    with FastMKPipeline(config=cfg) as pipeline:
        if args.command == "scan":
            adapter = LocalFolderAdapter(args.folder)
            results = pipeline.scan_adapter(adapter)
            if args.as_json:
                payload = [
                    {
                        "file_id": r.file_id,
                        "path": r.path,
                        "indexed": r.indexed,
                        "chunks": r.chunk_count,
                        "duplicates": len(r.duplicates),
                        "category": r.archive_decision.category if r.archive_decision else None,
                    }
                    for r in results
                ]
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                print(f"掃描完成：共處理 {len(results)} 個檔案（模型：{pipeline.embedder.model_name}）")
                for r in results:
                    dup_note = f" [重複:{len(r.duplicates)}]" if r.duplicates else ""
                    cat_note = (
                        f" [分類:{r.archive_decision.category}]"
                        if r.archive_decision and r.archive_decision.should_archive
                        else ""
                    )
                    print(f"  - {r.path} (chunks={r.chunk_count}){dup_note}{cat_note}")
            return 0

        if args.command == "watch":
            adapter = LocalFolderAdapter(args.folder, poll_interval=args.poll_interval)
            print(f"開始監控資料夾：{Path(args.folder).resolve()}（按 Ctrl+C 停止）")
            stop_event = threading.Event()

            def _on_result(res: ProcessingResult) -> None:
                print(
                    f"[{res.event_type.value}] {res.path} "
                    f"(indexed={res.indexed}, deleted={res.deleted}, duplicates={len(res.duplicates)})"
                )

            try:
                pipeline.watch_adapter(adapter, stop_event=stop_event, on_result=_on_result)
            except KeyboardInterrupt:
                stop_event.set()
            return 0

        if args.command == "search":
            hits = pipeline.search(args.query, top_k=args.top_k, category=args.category)
            if args.as_json:
                payload = [
                    {
                        "path": h.path,
                        "score": round(h.score, 4),
                        "chunk_index": h.chunk_index,
                        "category": h.category,
                        "text": h.text,
                    }
                    for h in hits
                ]
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                if not hits:
                    print("找不到相符結果。")
                for rank, h in enumerate(hits, 1):
                    preview = h.text.replace("\n", " ")[:120]
                    print(f"{rank}. [{h.score:.3f}] {h.path} (chunk #{h.chunk_index})")
                    print(f"   {preview}")
            return 0

        if args.command == "dedup":
            matches = pipeline.find_duplicates()
            if args.as_json:
                payload = [
                    {
                        "kind": m.kind,
                        "path": m.path,
                        "matched_path": m.matched_path,
                        "similarity": round(m.similarity, 4),
                    }
                    for m in matches
                ]
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                if not matches:
                    print("未偵測到重複或近似重複檔案。")
                for m in matches:
                    label = "完全重複" if m.kind == "exact" else "近似重複"
                    print(f"- [{label} {m.similarity:.3f}] {m.path} <-> {m.matched_path}")
            return 0

        if args.command == "archive":
            docs = pipeline.store.list_documents()
            decisions = []
            for doc in docs:
                dec = pipeline.apply_archive(
                    doc.file_id,
                    archive_base_dir=cfg.archive_base_dir,
                    dry_run=not args.apply_archive,
                )
                if dec.should_archive:
                    decisions.append((doc.path, dec))
            if args.as_json:
                payload = [
                    {
                        "source": src,
                        "category": d.category,
                        "score": round(d.score, 4),
                        "destination": d.destination_path,
                        "moved": d.moved,
                    }
                    for src, d in decisions
                ]
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                mode = "已搬移" if args.apply_archive else "預覽（dry-run）"
                if not decisions:
                    print("目前沒有符合歸檔門檻的檔案（請確認設定檔已定義 categories）。")
                for src, d in decisions:
                    print(f"- [{mode}] {src} -> {d.category} (score={d.score:.3f}, dest={d.destination_path})")
            return 0

        if args.command == "stats":
            info = pipeline.store.stats()
            info["model"] = pipeline.embedder.model_name
            if args.as_json:
                print(json.dumps(info, ensure_ascii=False, indent=2))
            else:
                print(
                    f"已索引檔案：{info['documents']} 筆｜切塊數：{info['chunks']} 筆｜模型：{info['model']}"
                )
            return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

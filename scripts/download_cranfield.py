#!/usr/bin/env python3
"""Tải và chuẩn hóa bộ dữ liệu benchmark Cranfield (1,400 docs / 225 queries).

Script này tải bản phân phối chính thức từ University of Glasgow (`cran.tar.gz`),
lưu bản gốc vào `<output_dir>/raw/`, đồng thời chuyển đổi sang định dạng JSONL và
TREC qrels chuẩn để dùng trực tiếp cho bước đánh giá độc lập (`MAP`, `P`, `R`, `F1`)
trong đồ án CS419 mà không trộn lẫn với `reteco_data/`.

Cách chạy (từ thư mục gốc của repo hoặc bất kỳ thư mục nào):
    # 1. Cài môi trường nếu mới clone/pull repo:
    uv sync

    # 2. Tải Cranfield về thư mục mặc định `cranfield_data/` (cache-first, đã có sẽ bỏ qua):
    uv run python scripts/download_cranfield.py

    # 3. Tải lại từ đầu (ghi đè cache):
    uv run python scripts/download_cranfield.py --force

    # 4. Chỉ định thư mục đích khác hoặc parse từ file `cran.tar.gz` có sẵn offline:
    uv run python scripts/download_cranfield.py --output-dir path/to/cranfield_data
    uv run python scripts/download_cranfield.py --archive path/to/cran.tar.gz

Cấu trúc thư mục đầu ra (`cranfield_data/`):
    cranfield_data/
    ├── documents.jsonl   # 1,400 dòng: {"doc_id", "title", "author", "bib", "text", "content"}
    ├── queries.jsonl     # 225 dòng:   {"query_id", "orig_query_id", "query"}
    ├── qrels.txt         # 1,837 dòng: chuẩn TREC 4 cột `query_id 0 doc_id relevance`
    ├── manifest.json     # Metadata kiểm tra toàn vẹn (số lượng, SHA-256, mapping nhãn)
    └── raw/              # 4 file gốc: cran.all.1400, cran.qry, cranqrel, cranqrel.readme

Lưu ý quan trọng về chuẩn hóa ID & nhãn liên quan:
    1. Query ID: Trong `cran.qry`, nhãn `.I` bị nhảy số (`001, 002, 004, 008, ...` đến `365`),
       nhưng `cranqrel` đánh số thứ tự liên tục `1..225`. Script gán `query_id` theo
       thứ tự `1..225` để khớp 1-1 với `qrels.txt`, đồng thời giữ `orig_query_id` để đối chiếu.
    2. Nhãn liên quan (`relevance`): Trong `cranqrel` gốc theo thang Cleverdon, `1` là liên
       quan nhất -> `4` là ít liên quan nhất, và `-1` là không liên quan. Để tương thích
       với `pytrec_eval` và `src/reteco/utilities/scorer.py` (coi `rel > 0` là liên quan và
       điểm lớn hơn là liên quan hơn), script quy đổi:
           1 -> 4, 2 -> 3, 3 -> 2, 4 -> 1, -1 -> 0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from tqdm import tqdm
except ImportError:  # Fallback nếu chạy bằng python thuần không qua `uv run`
    tqdm = None  # type: ignore[assignment]


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "cranfield_data"

CRANFIELD_URLS = (
    "https://ir.dcs.gla.ac.uk/resources/test_collections/cran/cran.tar.gz",
    "http://ir.dcs.gla.ac.uk/resources/test_collections/cran/cran.tar.gz",
)

EXPECTED_RAW_FILES = ("cran.all.1400", "cran.qry", "cranqrel", "cranqrel.readme")
EXPECTED_NUM_DOCS = 1400
EXPECTED_NUM_QUERIES = 225

# Quy đổi thang Cleverdon (1 = cao nhất .. 4 = thấp nhất, -1 = không liên quan)
# sang thang chuẩn TREC/ir-datasets (lớn hơn = liên quan hơn, 0 = không liên quan).
RELEVANCE_MAP = {
    1: 4,
    2: 3,
    3: 2,
    4: 1,
    -1: 0,
    0: 0,
}

_TAG_LINE_RE = re.compile(r"^\.([ITABW])(?:\s+(.*))?$")


def _collapse_whitespace(text: str) -> str:
    """Chuẩn hóa khoảng trắng/xuống dòng thừa trong văn bản Cranfield."""
    return " ".join(text.split())


def _download_archive(dest_path: Path, urls: tuple[str, ...], timeout: int = 30) -> str:
    """Tải archive `cran.tar.gz` từ các URL chính thức (thử lần lượt nếu lỗi)."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".gz.part")
    errors: list[str] = []

    for url in urls:
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "reteco-cranfield-downloader/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                total = resp.headers.get("Content-Length")
                total_bytes = int(total) if total and total.isdigit() else None
                progress = (
                    tqdm(
                        total=total_bytes,
                        unit="B",
                        unit_scale=True,
                        desc="Downloading cran.tar.gz",
                    )
                    if tqdm is not None
                    else None
                )
                try:
                    with tmp_path.open("wb") as out_fh:
                        while True:
                            chunk = resp.read(64 * 1024)
                            if not chunk:
                                break
                            out_fh.write(chunk)
                            if progress is not None:
                                progress.update(len(chunk))
                finally:
                    if progress is not None:
                        progress.close()

            tmp_path.replace(dest_path)
            return url
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            errors.append(f"{url}: {exc}")
            if tmp_path.exists():
                tmp_path.unlink()

    joined = "\n  - ".join(errors)
    raise RuntimeError(
        "Không thể tải bộ dữ liệu Cranfield từ các nguồn:\n"
        f"  - {joined}\n"
        "Gợi ý: Kiểm tra kết nối mạng hoặc tải thủ công `cran.tar.gz` rồi chạy lại với `--archive`."
    )


def _sha256_file(path: Path) -> str:
    """Tính mã băm SHA-256 của một file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(64 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_raw_files(archive_path: Path, raw_dir: Path) -> dict[str, Path]:
    """Giải nén an toàn các file gốc Cranfield từ `cran.tar.gz` vào `raw_dir`."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    extracted: dict[str, Path] = {}

    with tarfile.open(archive_path, mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            member_name = Path(member.name).name
            if member_name not in EXPECTED_RAW_FILES:
                continue
            src_fh = tf.extractfile(member)
            if src_fh is None:
                continue
            target_path = raw_dir / member_name
            with src_fh, target_path.open("wb") as out_fh:
                out_fh.write(src_fh.read())
            extracted[member_name] = target_path

    missing = [name for name in EXPECTED_RAW_FILES if name not in extracted]
    if missing:
        raise ValueError(f"Archive {archive_path} thiếu các file bắt buộc: {missing}")

    return extracted


def _read_text(path: Path) -> str:
    """Đọc văn bản Cranfield (UTF-8, fallback Latin-1 cho ký tự cổ điển)."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1")


def parse_cranfield_documents(path: Path) -> list[dict[str, str]]:
    """Parse `cran.all.1400` thành danh sách 1,400 tài liệu chuẩn hóa."""
    docs: list[dict[str, str]] = []
    current_id: str | None = None
    sections: dict[str, list[str]] = {}
    active_tag: str | None = None

    def flush_doc() -> None:
        if current_id is None:
            return
        title = _collapse_whitespace(" ".join(sections.get("T", [])))
        author = _collapse_whitespace(" ".join(sections.get("A", [])))
        bib = _collapse_whitespace(" ".join(sections.get("B", [])))
        text = _collapse_whitespace(" ".join(sections.get("W", [])))
        # Trường `content` nối title + text để tương thích trực tiếp với `official_baseline.py`
        # (nếu `text` đã lặp lại `title` ở đầu như bản Cranfield gốc vẫn giữ nguyên `title` + `text` rõ ràng).
        if title and text and not text.startswith(title):
            content = f"{title}\n\n{text}"
        else:
            content = text or title
        docs.append(
            {
                "doc_id": current_id,
                "title": title,
                "author": author,
                "bib": bib,
                "text": text,
                "content": content,
            }
        )

    for raw_line in _read_text(path).splitlines():
        match = _TAG_LINE_RE.match(raw_line.strip())
        if match:
            tag, inline_val = match.group(1), (match.group(2) or "").strip()
            if tag == "I":
                flush_doc()
                current_id = str(int(inline_val))
                sections = {"T": [], "A": [], "B": [], "W": []}
                active_tag = None
            else:
                active_tag = tag
                if inline_val:
                    sections.setdefault(tag, []).append(inline_val)
        elif active_tag is not None:
            sections.setdefault(active_tag, []).append(raw_line.strip())

    flush_doc()
    return docs


def parse_cranfield_queries(path: Path) -> list[dict[str, str]]:
    """Parse `cran.qry` thành 225 truy vấn với `query_id` tuần tự `1..225`."""
    queries: list[dict[str, str]] = []
    orig_id: str | None = None
    body_lines: list[str] = []
    in_body = False

    def flush_query() -> None:
        if orig_id is None:
            return
        seq_id = str(len(queries) + 1)
        queries.append(
            {
                "query_id": seq_id,
                "orig_query_id": orig_id,
                "query": _collapse_whitespace(" ".join(body_lines)),
            }
        )

    for raw_line in _read_text(path).splitlines():
        match = _TAG_LINE_RE.match(raw_line.strip())
        if match:
            tag, inline_val = match.group(1), (match.group(2) or "").strip()
            if tag == "I":
                flush_query()
                orig_id = inline_val
                body_lines = []
                in_body = False
            elif tag == "W":
                in_body = True
                if inline_val:
                    body_lines.append(inline_val)
        elif in_body:
            body_lines.append(raw_line.strip())

    flush_query()
    return queries


def parse_cranfield_qrels(path: Path) -> list[tuple[str, str, int]]:
    """Parse `cranqrel` và quy đổi nhãn sang thang TREC (0 = không liên quan, 1..4 = liên quan)."""
    rows: list[tuple[str, str, int]] = []
    seen: set[tuple[str, str]] = set()

    for line_no, raw_line in enumerate(_read_text(path).splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 3:
            raise ValueError(f"Dòng {line_no} trong {path} không đúng định dạng 3 cột: {raw_line!r}")
        qid = str(int(parts[0]))
        doc_id = str(int(parts[1]))
        raw_rel = int(parts[2])
        if raw_rel not in RELEVANCE_MAP:
            raise ValueError(f"Mã relevance không hợp lệ ({raw_rel}) tại dòng {line_no}")
        mapped_rel = RELEVANCE_MAP[raw_rel]
        pair = (qid, doc_id)
        if pair in seen:
            continue
        seen.add(pair)
        rows.append((qid, doc_id, mapped_rel))

    return rows


def _write_jsonl(path: Path, records: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _write_qrels(path: Path, rows: list[tuple[str, str, int]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for qid, doc_id, rel in rows:
            fh.write(f"{qid} 0 {doc_id} {rel}\n")


def _is_cached(output_dir: Path) -> bool:
    required = ("documents.jsonl", "queries.jsonl", "qrels.txt", "manifest.json")
    return all((output_dir / name).is_file() for name in required)


def prepare_cranfield(
    output_dir: Path,
    *,
    force: bool = False,
    archive_path: Path | None = None,
) -> dict[str, Any]:
    """Tải, kiểm tra tính toàn vẹn và chuẩn hóa bộ dữ liệu Cranfield vào `output_dir`."""
    output_dir = output_dir.resolve()
    if not force and _is_cached(output_dir):
        manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
        print(
            f"[cache-hit] Dữ liệu Cranfield đã sẵn sàng tại {output_dir} "
            f"({manifest['num_documents']} docs, {manifest['num_queries']} queries). "
            "Dùng --force nếu muốn tải và tạo lại."
        )
        return manifest

    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    if archive_path is not None:
        local_archive = archive_path.resolve()
        if not local_archive.is_file():
            raise FileNotFoundError(f"Không tìm thấy archive tại {local_archive}")
        source_url = f"local://{local_archive}"
    else:
        local_archive = raw_dir / "cran.tar.gz"
        if force or not local_archive.is_file():
            source_url = _download_archive(local_archive, CRANFIELD_URLS)
        else:
            source_url = CRANFIELD_URLS[0]

    archive_sha256 = _sha256_file(local_archive)
    extracted = _extract_raw_files(local_archive, raw_dir)

    docs = parse_cranfield_documents(extracted["cran.all.1400"])
    queries = parse_cranfield_queries(extracted["cran.qry"])
    qrels = parse_cranfield_qrels(extracted["cranqrel"])

    if len(docs) != EXPECTED_NUM_DOCS:
        raise ValueError(f"Kỳ vọng {EXPECTED_NUM_DOCS} tài liệu, nhưng parse được {len(docs)}")
    if len(queries) != EXPECTED_NUM_QUERIES:
        raise ValueError(f"Kỳ vọng {EXPECTED_NUM_QUERIES} truy vấn, nhưng parse được {len(queries)}")

    valid_doc_ids = {d["doc_id"] for d in docs}
    valid_query_ids = {q["query_id"] for q in queries}
    unknown_qids = {qid for qid, _, _ in qrels if qid not in valid_query_ids}
    unknown_dids = {did for _, did, _ in qrels if did not in valid_doc_ids}
    if unknown_qids or unknown_dids:
        raise ValueError(
            f"Qrels chứa ID không khớp corpus/queries: "
            f"unknown_qids={sorted(unknown_qids)}, unknown_dids={sorted(unknown_dids)}"
        )

    _write_jsonl(output_dir / "documents.jsonl", docs)
    _write_jsonl(output_dir / "queries.jsonl", queries)
    _write_qrels(output_dir / "qrels.txt", qrels)

    positive_qrels = sum(1 for _, _, rel in qrels if rel > 0)
    manifest: dict[str, Any] = {
        "dataset": "cranfield",
        "source_url": source_url,
        "archive_sha256": archive_sha256,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "num_documents": len(docs),
        "num_queries": len(queries),
        "num_qrels_total": len(qrels),
        "num_qrels_positive": positive_qrels,
        "relevance_mapping": {str(k): v for k, v in RELEVANCE_MAP.items()},
        "files": {
            "documents": "documents.jsonl",
            "queries": "queries.jsonl",
            "qrels": "qrels.txt",
            "raw_dir": "raw",
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(
        f"[done] Đã chuẩn bị Cranfield tại {output_dir}: "
        f"{len(docs)} docs, {len(queries)} queries, "
        f"{len(qrels)} qrels ({positive_qrels} positive)."
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tải và chuẩn hóa bộ dữ liệu Cranfield (1,400 docs / 225 queries) độc lập với reteco_data/."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Thư mục lưu dữ liệu Cranfield (mặc định: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=None,
        help="Đường dẫn tới file cran.tar.gz có sẵn (nếu muốn chạy offline không cần tải mạng).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Tải lại và ghi đè toàn bộ file kể cả khi cache đã tồn tại.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prepare_cranfield(
        args.output_dir,
        force=args.force,
        archive_path=args.archive,
    )


if __name__ == "__main__":
    main()

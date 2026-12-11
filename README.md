# RETECO — SemEval 2027 Track 2 (RECOR) & Đồ án CS419

Repository triển khai và đánh giá các phương pháp **Conversational Retrieval** cho **RETECO – SemEval 2027 (Track 2: RECOR, Sub-track 2a)** trên tập dữ liệu 11 lĩnh vực (`507,141` tài liệu).

- **Đặc tả nhiệm vụ & đánh giá:** [TASK.md](TASK.md)
- **Kế hoạch triển khai & checklist đồ án CS419:** [TODO.md](TODO.md)
- **Thiết kế kiến trúc pipeline & phân công:** [IDEA.md](IDEA.md)
- **Quy tắc cho AI Agent:** [AGENTS.md](AGENTS.md) và thư mục [.agents/rules/](.agents/rules/)

> **Phạm vi hiện tại:**
> - Mã nguồn baseline chính thức và bộ công cụ chấm điểm/kiểm tra định dạng cho **Sub-track 2a** đã sẵn sàng tại `src/reteco/starter_kit/` và `src/reteco/utilities/`.
> - Phần khảo sát dữ liệu (EDA chất lượng dữ liệu, phân tích độ dài/chunking và thống kê 11 domain) đã có tại `scripts/` và `reports/eda/`.
> - Phần **khung dùng chung & pipeline Thành viên 2** theo [IDEA.md](IDEA.md) đã triển khai xong và có unit test tại `tests/test_member2_pipeline.py`: `config.py`, `models.py`, `data_loader.py`, `mornitoring.py`, `query_processing/{base,simple}.py`, `indexing/dense_indexer.py` (**Voyage AI `voyage-4-large`** + FAISS `IndexFlatIP`), `retrieval/dense.py`, `ranking/fusion.py` (Weighted RRF), `ranking/reranker.py` (Cross-Encoder Reranker), `evaluation/{trec_io,eval_runner,cranfield}.py` (chấm **Cranfield** `MAP, P, R, F1` trên toàn bộ 1,400 tài liệu không cắt `@k`), và CLI `src/reteco/main.py`.
> - Các module của **Thành viên 1** (`query_processing/rewriter.py` Gemma 4, `indexing/bm25_indexer.py`, `retrieval/bm25.py`, `evaluation/analyzer.py`) hiện vẫn ở dạng stub chờ ghép nối. Phần sinh câu trả lời và LLM Judge cho **2b/2c** chưa được triển khai.

---

## 1. Dữ liệu & Chỉ số đánh giá

Dữ liệu nằm tại `reteco_data/track2_recor/<domain>/` với **11 lĩnh vực**:

```text
biology drones earth_science economics hardware law medicalsciences
politics psychology robotics sustainable_living
```

- **Quy mô:** `507,141` tài liệu (dùng chung cho train và dev theo từng domain); `496` hội thoại / `2,113` target turns (Train) và `211` hội thoại / `858` target turns (Dev). Chi tiết chia tập được ghi trong `reteco_data/split_manifest.json` (`seed: 20270101`).
- **Topic ID:** `<conversation_id>_turn_<turn_id>` (ví dụ: `ex_3025_turn_1`).
- **Chỉ số xếp hạng chính thức:** **Macro-average `nDCG@10`** (tính trung bình `nDCG@10` cấp độ turn trong từng domain, sau đó lấy trung bình cộng qua toàn bộ 11 domain).
- **Quy tắc dữ liệu:** Chỉ sử dụng kho văn bản chính thức do BTC cung cấp; tinh chỉnh tham số/prompt trên `train` và đánh giá báo cáo trên `dev`.

---

## 2. Chuẩn bị môi trường

Yêu cầu **Python 3.13+** (`.python-version`) và [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
```

> **Lưu ý về dependencies:** `pyproject.toml` đã khai báo đầy đủ các gói cho cả baseline lẫn pipeline mở rộng (`pyserini`, `gensim`, `pytrec-eval-terrier`, `pydantic`, `pydantic-settings`, `python-dotenv`, `huggingface-hub`, `pyarrow`, `tqdm`, `faiss-cpu`, `voyageai`, `google-genai`, `sentence-transformers`, `torch`), và entry point `reteco = "reteco.main:main"` trỏ tới `src/reteco/main.py`. Khi chạy pipeline Thành viên 2 cần tạo `.env` từ `.env.example` và điền `VOYAGE_API_KEY`.

Nếu chưa có dữ liệu tại `reteco_data/`, tải từ Hugging Face:

```bash
uv run --with huggingface-hub hf download DataScience-UIBK/RETECO-SemEval2027 \
    --repo-type dataset --local-dir reteco_data
```

---

## 3. Chạy Official BM25 Baseline (Sub-track 2a)

Script `src/reteco/starter_kit/official_baseline.py` sử dụng Lucene analyzer (qua `pyserini`), `gensim` `LuceneBM25Model` (`k1=0.9`, `b=0.4`) và `pytrec_eval`. Yêu cầu cài **JDK** (khuyến nghị JDK 21) và cấu hình biến môi trường trước khi chạy trên Linux:

```bash
export JAVA_HOME=/path/to/jdk
export JVM_PATH="$JAVA_HOME/lib/server/libjvm.so"
```

Chạy thử một domain (`drones`) trên cả `train` và `dev`:

```bash
uv run python src/reteco/starter_kit/official_baseline.py \
    --data reteco_data \
    --out baselines_official \
    --track1 \
    --track2 drones \
    --splits train dev
```

Chạy toàn bộ 11 domain Track 2:

```bash
uv run python src/reteco/starter_kit/official_baseline.py \
    --data reteco_data \
    --out baselines_official \
    --track1 \
    --track2 biology drones earth_science economics hardware law medicalsciences \
        politics psychology robotics sustainable_living \
    --splits train dev
```

> Lưu ý: `--track1` để trống có chủ ý vì repo dữ liệu hiện tại chỉ chứa `track2_recor` (bỏ `--track2` cũng sẽ tự duyệt toàn bộ domain trong `reteco_data/track2_recor/`).

Baseline chạy hai cấu hình truy vấn:
- `2a`: chỉ dùng `query` ở turn hiện tại.
- `2a_hist`: nối thêm `conversation_history` vào `query`.

Kết quả được lưu tại `baselines_official/track2_recor/<domain>/` (`run_2a_<split>.trec`, `run_2a_hist_<split>.trec`, `results.json`) và file tổng hợp `baselines_official/summary.json`.

---

## 4. Chấm điểm và kiểm tra định dạng run TREC

Chấm điểm cục bộ `nDCG@10` và phân tích theo độ sâu turn (`T1..T5+`) bằng `scorer.py`:

```bash
uv run python src/reteco/utilities/scorer.py \
    --track 2 \
    --run baselines_official/track2_recor/drones/run_2a_dev.trec \
    --qrels reteco_data/track2_recor/drones/qrels_dev.txt
```

Kiểm tra định dạng TREC 6 cột (`qid Q0 docid rank score tag`) và tính hợp lệ của `doc_id` trong corpus bằng `format_checker.py`:

```bash
uv run python src/reteco/utilities/format_checker.py \
    baselines_official/track2_recor/drones/run_2a_dev.trec \
    --qrels reteco_data/track2_recor/drones/qrels_dev.txt \
    --corpus reteco_data/track2_recor/drones/documents.jsonl \
    --doc-key doc_id
```

---

## 5. Cấu trúc mã nguồn hiện tại

```text
.
├── AGENTS.md                         # Quy tắc chung cấp workspace cho AI agent
├── .agents/rules/                    # Quy tắc chi tiết (architecture, retrieval, eval)
├── TASK.md                           # Đặc tả bài toán RETECO Track 2 & quy cách nộp bài
├── TODO.md                           # Checklist nội dung nghiên cứu & thực nghiệm CS419
├── IDEA.md                           # Thiết kế kiến trúc pipeline & CLI dự kiến
├── pyproject.toml                    # Cấu hình dự án Python >=3.13 & uv (đã đủ deps cho pipeline mở rộng)
├── .env.example                      # Mẫu biến môi trường (VOYAGE_API_KEY, GOOGLE_API_KEY)
├── reteco_data/
│   ├── split_manifest.json           # Metadata chia tập & danh sách ID theo domain
│   └── track2_recor/<domain>/        # documents.jsonl, benchmark_{train,dev}.json, qrels_{train,dev}.txt
├── cranfield_data/                   # Dữ liệu Cranfield chuẩn hóa (1,400 docs / 225 queries / qrels.txt)
├── scripts/
│   ├── domain_stats.py               # Thống kê corpus, hội thoại, turn depth & qrels cho 11 domain
│   ├── download_cranfield.py         # Tải & chuẩn hóa Cranfield từ University of Glasgow
│   └── eda/
│       ├── eda_data_quality.py       # EDA chất lượng dữ liệu & báo cáo tổng hợp
│       └── eda_chunking.py           # EDA phân bố độ dài & đánh giá chiến lược chunking
├── reports/
│   └── eda/
│       ├── data_quality/             # Báo cáo & biểu đồ chất lượng dữ liệu
│       └── chunking/                 # Báo cáo & biểu đồ khảo sát chunking
├── tests/
│   └── test_member2_pipeline.py      # Unit tests cho Dense, RRF, Cross-Encoder, Cranfield & CLI
└── src/reteco/
    ├── __init__.py                   # Re-export `main` từ `reteco.main`
    ├── starter_kit/
    │   └── official_baseline.py      # [Đã có] Baseline Lucene BM25 + pytrec_eval
    ├── utilities/
    │   ├── scorer.py                 # [Đã có] Chấm nDCG@10 & breakdown theo turn T1..T5+
    │   ├── format_checker.py         # [Đã có] Kiểm tra định dạng file run TREC 6 cột
    │   └── ir_metrics.py             # [Đã có] Các hàm tính metric IR thuần Python
    ├── config.py                     # [Đã có] Settings (DOMAINS, paths, hyperparams, seed)
    ├── models.py                     # [Đã có] Pydantic schemas (Document, Turn, ScoredDoc, RunConfig, ...)
    ├── main.py                       # [Đã có] CLI điều phối (retrieve | fuse | rerank | eval | cranfield)
    ├── data_loader.py                # [Đã có] Nạp dữ liệu RETECO theo domain & split + Cranfield
    ├── mornitoring.py                # [Đã có] Structured logging ra `logs/experiments.jsonl`
    ├── query_processing/             # [Đã có] base.py, simple.py (raw/concat) | [Stub] rewriter.py (Gemma 4 QR)
    ├── indexing/                     # [Đã có] dense_indexer.py (Voyage AI + FAISS IndexFlatIP) | [Stub] bm25_indexer.py
    ├── retrieval/                    # [Đã có] base.py, dense.py | [Stub] bm25.py
    ├── ranking/                      # [Đã có] fusion.py (Weighted RRF), reranker.py (Cross-Encoder)
    └── evaluation/                   # [Đã có] trec_io.py, eval_runner.py, cranfield.py | [Stub] analyzer.py
```

> Pipeline chạy qua CLI `src/reteco/main.py` với cơ chế cache-first tại `artifacts/`, lưu run tại `runs/` và log tái lập tại `logs/experiments.jsonl`; đồng thời phần đánh giá đối chứng **Cranfield** (`MAP`, `P`, `R`, `F1` trên toàn bộ 1,400 tài liệu, không cắt `@k`) được tách biệt hoàn toàn vào `runs/cranfield/` khỏi `reteco_data/` và `summary.json` của RETECO.

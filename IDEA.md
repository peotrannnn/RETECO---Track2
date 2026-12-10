# IDEA

## 1. Cấu trúc cây thư mục

```
project_root/
├── reteco_data/track2_recor/<domain>/    # Dữ liệu gốc 11 domain (documents.jsonl, benchmark_*, qrels_*)
│
├── artifacts/                            # Cache trung gian (chạy 1 lần, dùng lại nhiều lần)
│   ├── indexes/<domain>/
│   │   ├── bm25_lucene/                  # Chỉ mục đảo ngược Lucene
│   │   └── dense_voyage-4-large/         # Chỉ mục FAISS IndexFlatIP (faiss.index + doc_ids.json)
│   ├── queries/<domain>/
│   │   ├── {train,dev}_raw.jsonl
│   │   ├── {train,dev}_concat.jsonl
│   │   └── {train,dev}_qr.jsonl          # Cache kết quả Gemma 4 Query Rewriting
│   └── cranfield/                        # Cache riêng cho Cranfield (tách biệt khỏi RETECO)
│
├── runs/<run_id>/                        # Kết quả chạy từng cấu hình (VD: dev_bm25_qr)
│   ├── <domain_1>/
│   │   ├── run.trec                      # Chuẩn TREC 6 cột
│   │   └── metrics.json                  # Điểm cục bộ của domain
│   ├── ...
│   └── summary.json                      # Tổng hợp 11 domain + Macro-average
│
├── logs/
│   └── experiments.jsonl                 # Structured log từ mornitoring.py để xuất Bảng 1
│
└── src/
    ├── main.py                           # CLI điều phối (retrieve | fuse | rerank | eval)
    ├── config.py                         # get_settings() (paths, hyperparams, seed, DOMAINS)
    ├── models.py                         # Pydantic schemas (Document, Turn, ScoredDoc, RunConfig)
    ├── data_loader.py                    # Nạp dữ liệu theo từng domain & split
    ├── mornitoring.py                     # Structured logging phục vụ tái lập
    ├── query_processing/
    │   ├── base.py                       # BaseQueryProcessor
    │   ├── simple.py                     # RawQueryProcessor, ConcatHistoryProcessor
    │   └── rewriter.py                   # LLMQueryRewriter (có cache)
    ├── indexing/
    │   ├── bm25_indexer.py               # Build Lucene index + xuất thống kê term (Mục 2)
    │   └── dense_indexer.py              # build FAISS IndexFlatIP + lưu doc_ids.json
    ├── retrieval/
    │   ├── base.py                       # BaseRetriever
    │   ├── bm25.py                       # BM25Retriever
    │   └── dense.py                      # DenseRetriever
    ├── ranking/
    │   ├── fusion.py                     # Weighted RRF từ 2 file run.trec
    │   └── reranker.py                   # CrossEncoderReranker từ Top-K của run.trec
    ├── evaluation/
    │   ├── trec_io.py                    # Đọc/ghi file chuẩn TREC 6 cột
    │   └── analyzer.py                   # Phân rã theo 11 domain, độ sâu turn (T1..T5+), Best/Worst cases
    └── utils/
        ├── format_checker.py             # Kiểm tra định dạng run.trec
        └── scorer.py                     # Chấm điểm nDCG@10, MAP@10, Recall@10, MRR
```

## 2. Ý tưởng lệnh CLI (`src/main.py`)

Thiết kế theo cơ chế **Cache-first** (có rồi thì bỏ qua, thêm `--force` nếu muốn ép chạy lại) và hỗ trợ cờ `--domain` (mặc định `all`, hoặc truyền 1 domain / danh sách domain đại diện `drones,law,economics` để phát triển nhanh):

Bash

```
# 1. Truy xuất (tự động build index & rewrite nếu chưa có cache)
uv run src/main.py retrieve --model bm25 --query-mode qr --split train --domain drones,law,economics
uv run src/main.py retrieve --model dense --query-mode qr --split dev --domain all

# 2. Kết hợp Hybrid RRF (đọc trực tiếp 2 run đã có; thiếu thì báo lỗi fail-fast)
uv run src/main.py fuse --run-a dev_bm25_qr --run-b dev_dense_qr --alpha 0.7 --k-rrf 60

# 3. Rerank trên Top-K của 1 run bất kỳ (thiếu thì báo lỗi fail-fast)
uv run src/main.py rerank --run dev_fuse_bm25_qr_dense_qr_a0.7_k60 --top-k 50

# 4. Chấm điểm lại & xuất báo cáo phân tích (Bảng 1, Bảng 2, Error Analysis)
uv run src/main.py eval --run dev_fuse_bm25_qr_dense_qr_a0.7_k60_rerank50
```

## 3. Chiến lược phát triển & Luồng chạy tổng thể

### 3.1. Kiến trúc mô hình & phân bổ hạ tầng chốt
- **Lexical (`BM25`):** Pyserini / Lucene trên CPU local.
- **Query Rewriting (`qr`):** **Gemma 4** (Google AI Studio Free Tier) chạy trên `2,971` target turns — giải quyết đồng tham chiếu (`H_{<t}, q_t -> q'_t`) và mở rộng thuật ngữ kỹ thuật cho các câu hỏi đời thường.
- **Dense Embedding (`FAISS IndexFlatIP`):** **Voyage AI `voyage-4-large`** (`32k` context, `dim = 1,024`, dùng `input_type="document"` khi index corpus và `input_type="query"` khi search, chuẩn hóa L2). Tận dụng gói **200M free tokens** (dư chạy trọn 11 domain ~40.3M tokens với `$0`; gắn thẻ mở Tier 1 để đạt 3M TPM / 2,000 RPM) và chỉ encode `documents.jsonl` **1 lần/domain**.
- **Cross-Encoder Reranker:** Chạy self-host trên GPU **L4 / A100** (từ quỹ 200 compute units) trên Top-50/100 ứng viên.
- **Không chia Parent-Child Chunking / Contextual Retrieval trên corpus:** Đo trực tiếp 507,141 tài liệu cho thấy văn bản vốn đã ngắn (`p50 = 20` từ, `p95 = 271` từ, chỉ `0.4% > 500` từ), Sub-track 2a chỉ chấm `doc_id` và nhiều đoạn BRIGHT không có full parent document đi kèm; tập trung toàn bộ nỗ lực tối ưu vào Query Rewriting, Hybrid RRF và Reranker.

### 3.2. Quy trình 2 pha (Phát triển nhanh trên tập đại diện $\rightarrow$ Chạy chốt 11 domain & Cranfield)
1. **Pha 1 – Phát triển & tinh chỉnh trên `Cranfield` + 3 domain đại diện (`--split train`):**
    - Chọn **3 domain đại diện** (`86,628` docs / `464` train turns — ~17% tổng corpus) phủ đủ cả 2 cụm nguồn của RETECO:
      - `drones` (`16,381` docs, `avgW = 122.0`, StackExchange): nhẹ nhất để debug luồng end-to-end và chọn **1 Running Example xuyên suốt** cho thuyết trình.
      - `law` (`20,027` docs, `avgW = 156.2`, StackExchange): thuật ngữ chuyên ngành dày và nhiều hội thoại sâu (`T5+`).
      - `economics` (`50,220` docs, `avgW = 51.5`, `bright`): đại diện nhóm văn bản ngắn cần suy luận.
    - Chạy thử nghiệm prompt Gemma 4 QR, quét siêu tham số BM25 ($k_1, b$), Weighted RRF ($\alpha, k_{\text{RRF}}$) và Reranker ($K_{\text{cand}}$) trên 3 domain (`--split train`) và đối chứng trên **Cranfield** (`MAP, P, R, F1`).
    - Chốt toàn bộ siêu tham số tốt nhất vào `config.py`.
    - *(Stress-test 1 lần trước khi chạy toàn bộ)*: Chạy thử trên `earth_science` (`121,249` docs — lớn nhất) để kiểm tra giới hạn RAM/VRAM.
2. **Pha 2 – Chạy chốt 1 lần cuối trên `--split dev` (11 domain) & `Cranfield`:**
    - Chạy độc lập 5 **biến thể gốc** trên RETECO `--split dev` (3 bản BM25 + 2 bản Dense `voyage-4-large`). Nhờ **Cache-first**, các `faiss.index` và query cache của 3 domain đã chạy với cấu hình cuối được giữ nguyên, chỉ cần build nốt **8 domain còn lại**.
    - Chọn cặp **Best BM25 + Best Dense** để chạy `fuse` với $(\alpha, k_{\text{RRF}})$ đã chốt, sau đó chạy `rerank` trên Top-50/100 của cấu hình Hybrid tốt nhất.
    - Chạy đánh giá đối chứng bắt buộc trên **Cranfield** (`MAP, P, R, F1`), tách biệt hoàn toàn với `reteco_data/` và `summary.json` của RETECO.
3. **Cơ chế lặp 11 domain trong mỗi lệnh:**
    - Với mỗi `domain`: kiểm tra cache `run.trec` $\rightarrow$ nếu chưa có thì xử lý riêng cho domain đó $\rightarrow$ giải phóng RAM/GPU (`gc.collect()`, `torch.cuda.empty_cache()`) $\rightarrow$ gọi `format_checker.py` & `scorer.py` xuất `metrics.json`.
    - Sau khi đủ 11 domain: tự động gom 11 file `metrics.json`, tính **Macro-average `nDCG@10`** (và các metric phụ) ra `summary.json`, đồng thời ghi 1 dòng log vào `logs/experiments.jsonl`.

## 4. Chia việc cho 2 người

| **Hạng mục** | **Thành viên 1 (Lexical + Query Rewriting + Eval)** | **Thành viên 2 (Dense + Hybrid + Reranker)** |
| --- | --- | --- |
| **Chốt chung (Ngày 1)** | Cùng thống nhất `config.py`, `models.py`, `trec_io.py` và tên các `run_id`. | Cùng thống nhất `config.py`, `models.py`, `trec_io.py` và tên các `run_id`. |
| **Module Code** | `query_processing/` (`raw`, `concat`, `rewriter`), `indexing/bm25_indexer.py`, `retrieval/bm25.py`, `evaluation/analyzer.py`. | `indexing/dense_indexer.py` (FAISS IndexFlatIP), `retrieval/dense.py`, `ranking/fusion.py` (RRF), `ranking/reranker.py` (Cross-Encoder). |
| **Thực nghiệm** | Khảo sát dữ liệu 11 domain, thống kê term, tune prompt Query Rewriting, chạy 3 bản BM25, xuất Bảng 1, Bảng 2 & Error Analysis. | Chạy 2 bản Dense Embedding (concat, qr), tune $(\alpha, k_{\text{RRF}})$ cho Hybrid trên `train`, chạy Hybrid + Reranker trên `dev`. |
| **Nội dung Slide / Báo cáo** | **Mục 1** (Bài toán), **Mục 2** (Chọn Term + mã giả + tỷ lệ %), **Mục 6** (Mô tả dữ liệu, Bảng kết quả, Best/Worst cases). | **Mục 3** (Đối chiếu các mô hình), **Mục 4** (Công thức xếp hạng $RSV$), **Mục 5** (Cơ chế Inverted Index + FAISS IndexFlatIP + mã giả). |
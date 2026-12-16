# RETECO — SemEval 2027 Track 2 (RECOR) & Đồ án CS419

Repository triển khai, đánh giá và so sánh các phương pháp **Conversational Retrieval** cho bài toán **RETECO – SemEval 2027 (Track 2: RECOR, Sub-track 2a)** trên tập dữ liệu đa lĩnh vực tiếng Anh gồm **11 domains (`507,141` tài liệu)**, kèm đánh giá đối chứng độc lập trên bộ **Cranfield**.

> **Bắt đầu nhanh cho người mới (đọc theo thứ tự):**
> 1. **[README.md](README.md)** *(tệp này)* — Tiến độ hiện tại, kết quả mới nhất, cách cài đặt và chạy pipeline CLI.
> 2. **[TASK.md](TASK.md)** — Đặc tả bài toán RETECO Track 2, định dạng dữ liệu và chỉ số đánh giá chính thức.
> 3. **[IDEA.md](IDEA.md)** — Kiến trúc pipeline (`cache-first`), phân rã module `src/reteco/` và quy ước đặt tên run.
> 4. **[TODO.md](TODO.md)** — Checklist nội dung thuyết trình/báo cáo CS419 (5 mục) và ghi chú kỹ thuật bàn giao.
> 5. **[AGENTS.md](AGENTS.md)** & **[.agents/rules/](.agents/rules/)** — Ràng buộc dữ liệu (`train`/`dev`, chuẩn TREC, cô lập Cranfield) và quy chuẩn code.

---

## 1. Tiến độ dự án & Kết quả hiện tại *(Cập nhật 2026-12-15)*

### Trạng thái hoàn thành
- **Mã nguồn Sub-track 2a (100%):** Đầy đủ cho cả 2 nhánh Thành viên 1 & Thành viên 2 trong `src/reteco/`:
  - *Khung dùng chung & Dense / Fusion / Rerank / Cranfield:* `config.py`, `models.py`, `data_loader.py`, `mornitoring.py`, `main.py`, `query_processing/{base,simple}.py`, `indexing/dense_indexer.py` (**Voyage AI `voyage-4-large`** + FAISS `IndexFlatIP`), `retrieval/dense.py`, `ranking/fusion.py` (Weighted RRF), `ranking/reranker.py` (Cross-Encoder Reranker), `evaluation/{trec_io,eval_runner,cranfield}.py`.
  - *Lexical BM25 / Query Rewriting / Phân tích:* `indexing/bm25_indexer.py` (tự nhận diện JDK, cache Lucene/Gensim & xuất thống kê term), `retrieval/bm25.py` (khớp parity với `official_baseline.py`), `query_processing/rewriter.py` (**Gemma 4 `gemma-4-31b-it`**, prompt `recor-qr-v1`, 8 luồng + checkpoint từng turn), `evaluation/analyzer.py` (CLI `analyze` xuất Bảng 1, Bảng 2 `11 domains × T1..T5+`, Error Analysis & Running Example).
- **Unit tests:** `13` tests trong `tests/` (`5` trong `test_member1_pipeline.py` + `8` trong `test_member2_pipeline.py`) chạy pass (test tích hợp Cranfield tự động `skip` nếu chưa tải `cranfield_data/`).
- **EDA dữ liệu & Trực quan hóa:** Hoàn tất tại `scripts/domain_stats.py`, `scripts/eda/` và `reports/eda/` (gồm cả `reports/eda/retrieval_results/retrieval_eda_report.md` và 4 biểu đồ PNG trong `reports/eda/retrieval_results/figures/`).
- **Lập chỉ mục & Thực nghiệm đã chạy (lịch sử đầy đủ trong [logs/experiments.jsonl](logs/experiments.jsonl)):**
  - ✔ Index xong cả **Lucene BM25** (`308.69 MB`, thống kê term tại [reports/analysis/bm25_term_stats.md](reports/analysis/bm25_term_stats.md)) và **Dense `voyage-4-large` (`dim=1024`, FAISS `IndexFlatIP`)** cho toàn bộ **11/11 domains (`507,141` docs)**.
  - ✔ Chạy Grid Search RRF trên **`train`** (11 domains, `2,113` turns): `fuse_train11_bm25_concat_train11_dense_qr_a0.5_k10` đạt **`0.55007`** (`Official = 0.55114`), `a0.4_k10` đạt **`0.54983`**.
  - ✔ Chạy đầy đủ các cấu hình **BM25 (`raw`, `concat`, `qr`)**, **Dense (`concat`, `qr`)** và **Hybrid RRF** trên **`dev`** (11 domains, `858` turns) — báo cáo chi tiết tại [reports/analysis/analysis_report.md](reports/analysis/analysis_report.md) và [reports/reteco_status_note.md](reports/reteco_status_note.md).
  - ✔ Chạy xong **Cranfield** (`1,400` docs / `225` queries) cho BM25, Dense và Hybrid.

### Tóm tắt kết quả chính thức trên RETECO `dev` (11 domains, 858 turns)

| Hạng | Run ID | Chiến lược | `Macro nDCG@10` | `Official nDCG@10` | `Recall@10` | `Recall@100` | `MRR` |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **#1** | **`dev_fuse_bm25_concat_dense_qr_a0.5_k10`** | Hybrid RRF (`a=0.5, k=10`, tune `train11`) | **0.51734** | **0.52224** | 0.70667 | 0.94318 | **0.51065** |
| #2 | `dev_fuse_bm25_concat_dense_qr_a0.4_k10` | Hybrid RRF (`a=0.4, k=10`, sạch ties) | 0.51464 | 0.51452 | **0.70732** | 0.94267 | 0.50628 |
| #3 | `dev_fuse_bm25_concat_dense_qr_a0.35_k10` | Hybrid RRF (`a=0.35, k=10`, tune `train3`) | 0.51028 | 0.51018 | 0.70475 | 0.94576 | 0.50135 |
| #4 | `dev_dense_qr` | Dense `voyage-4-large` + QR (`gemma-4-31b-it`) | 0.45850 | 0.45921 | 0.63686 | 0.91785 | 0.45579 |
| **#5** | **`dev_bm25_concat`** | **Official Baseline: BM25 + `concat`** | **0.43787** | **0.43876** | 0.56307 | 0.82171 | 0.46231 |
| #6 | `dev_dense_concat` | Dense `voyage-4-large` + `concat` | 0.42077 | 0.42115 | 0.61146 | 0.91098 | 0.41340 |
| #7 | `dev_bm25_qr` | BM25 + QR (`gemma-4-31b-it`) | 0.37099 | 0.37093 | 0.51649 | 0.80916 | 0.38050 |
| #8 | `dev_bm25_raw` | BM25 + `raw` (chỉ turn hiện tại) | 0.18267 | 0.18270 | 0.27943 | 0.55607 | 0.18617 |

> **Lưu ý kỹ thuật về `a0.5_k10` vs. `a0.4_k10`:** Khi `alpha = 0.5`, có `271` cặp đồng điểm trong Top-10 giữa BM25 và Dense, khiến `pytrec_eval` (`0.51734`) và `scorer.py` (`0.52224`) chênh nhau `0.0049` do khác quy ước phá tie theo `doc_id`. Cấu hình `a0.4_k10` sạch ties (`0.51464` vs. `0.51452`) thích hợp làm mốc đối chứng bổ sung.

### Tóm tắt kết quả trên Cranfield (1,400 docs / 225 queries — Đánh giá độc lập)

Bảng đầy đủ các độ đo bắt buộc trên toàn bộ tập tài liệu (không cắt `@k`, trích từ [logs/experiments.jsonl](logs/experiments.jsonl)), gồm cả chế độ không đặt ngưỡng lọc (`score_threshold=null`) và ngưỡng tối ưu `F1` (`best_threshold_sweep`):

| Hạng | Run ID | `MAP` | `Rprec` | Full-set `P / R / F1` | Ngưỡng sweep (`thr`) | Sweep `P / R / Best F1` (`avg_ret`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **#1** | **`cranfield_dense_voyage-4-large`** | **0.43562** | **0.41022** | `0.00512 / 1.00000 / 0.01015` *(1,400 docs)* | `0.505922` | `0.36447 / 0.47199 / 0.34826` *(10.58)* |
| #2 | `cranfield_hybrid_a0.3` (`k=60`) | 0.40935 | 0.39427 | `0.00512 / 1.00000 / 0.01015` *(1,400 docs)* | `0.014037` | `0.37550 / 0.44819 /` **`0.36306`** *(6.52)* |
| #3 | `cranfield_hybrid_a0.5_k10` | 0.39316 | 0.38762 | `0.00512 / 1.00000 / 0.01015` *(1,400 docs)* | `0.050319` | `0.38470 / 0.42112 / 0.35513` *(5.97)* |
| #4 | `cranfield_hybrid` (`a=0.5, k=60`) | 0.38645 | 0.38928 | `0.00512 / 1.00000 / 0.01015` *(1,400 docs)* | `0.014037` | `0.36749 / 0.40933 / 0.33890` *(5.92)* |
| #5 | `cranfield_bm25` (Baseline) | 0.25566 | 0.23915 | `0.00769 / 0.96227 / 0.01517` *(`positive_only`, 968.72 docs)* | — | `— / — / 0.20059` |

> **Giải thích `Full-set P / R / F1` vs. `Sweep`:** Khi chấm trên toàn bộ 1,400 tài liệu mà không đặt ngưỡng điểm (`score_threshold=null`), Dense/Hybrid trả về tất cả 1,400 tài liệu cho mỗi query nên `R = 1.0` nhưng `P ≈ 0.00512`; còn `cranfield_bm25` chạy với `positive_only=true` (chỉ giữ tài liệu khớp term có điểm > 0, trung bình `968.72` docs/query). Khi áp dụng `best_threshold_sweep` trong `cranfield.py` (quét 40 bước để tối đa hóa macro `F1`), `F1` tăng lên `0.348–0.363`. *(Riêng `cranfield_bm25` trong `logs/experiments.jsonl` chạy với `positive_only=true` nên chưa lưu kèm `thr`, `P`, `R` của điểm sweep `0.20059`.)*

### Việc còn lại cần làm tiếp
1. **Chạy Cross-Encoder Reranker (`BAAI/bge-reranker-v2-m3`) trên máy có GPU** (khuyến nghị VRAM ≥ 8 GB, ổ trống ≥ 3 GB):
   - **Trên RETECO `dev` (Top-100, tận dụng `Recall@100 ≈ 94.3%`):** dùng `--query-mode qr` và nâng `RETECO_RERANK_MAX_LENGTH=1024` để tránh cắt cụt đoạn văn dài:
     ```bash
     RETECO_RERANK_MAX_LENGTH=1024 uv run reteco rerank \
         --run dev_fuse_bm25_concat_dense_qr_a0.5_k10 \
         --query-mode qr --split dev --domain all --top-k 100
     ```
     *(Nên chạy thêm trên bản sạch ties `dev_fuse_bm25_concat_dense_qr_a0.4_k10` để đối chiếu.)*
   - **Trên Cranfield (Top-100):**
     ```bash
     uv run reteco cranfield rerank --run cranfield_dense_voyage-4-large --rerank-top-k 100
     ```
   - **Cập nhật báo cáo phân tích sau khi rerank:** chạy lại `uv run reteco analyze ...` để bổ sung cột Rerank vào Bảng 1, Bảng 2 và Error Analysis.
2. **Hoàn thiện Slide & Báo cáo CS419 (5 mục theo [TODO.md](TODO.md)):** Lấy số liệu từ [reports/analysis/analysis_report.md](reports/analysis/analysis_report.md), [reports/reteco_status_note.md](reports/reteco_status_note.md) và 4 hình trong `reports/eda/retrieval_results/figures/`.
3. *(Ngoài phạm vi hiện tại)* Phần sinh câu trả lời và chấm LLM Judge cho **Sub-tracks 2b/2c** chưa được triển khai.

---

## 2. Dữ liệu & Quy tắc đánh giá

- **11 lĩnh vực RETECO Track 2 (`reteco_data/track2_recor/<domain>/`):**
  ```text
  biology drones earth_science economics hardware law medicalsciences
  politics psychology robotics sustainable_living
  ```
- **Quy mô:** `507,141` tài liệu (`documents.jsonl`, dùng chung cho train/dev theo từng domain); `496` hội thoại / `2,113` target turns (`train`) và `211` hội thoại / `858` target turns (`dev`). Metadata chia tập lưu tại `reteco_data/split_manifest.json` (`seed: 20270101`).
- **Topic ID:** `<conversation_id>_turn_<turn_id>` (ví dụ: `ex_3025_turn_1`).
- **Chỉ số xếp hạng chính thức:** **Macro-average `nDCG@10`** (trung bình `nDCG@10` cấp turn trong từng domain, rồi trung bình cộng qua 11 domain).
- **Ràng buộc bắt buộc:**
  - Không dùng ngữ liệu ngoài hay chunking làm thay đổi `doc_id` gốc.
  - Chỉ tinh chỉnh prompt / siêu tham số (`k1`, `b`, `alpha`, `k_rrf`, `top_k`) trên `--split train`; báo cáo kết quả chính thức trên `--split dev`.
  - Bộ **Cranfield** (`cranfield_data/`, `1,400` docs / `225` queries) được đánh giá tách biệt hoàn toàn (`MAP`, `P`, `R`, `F1` trên toàn bộ tập tài liệu, không cắt `@k`).

---

## 3. Cài đặt môi trường & Tải dữ liệu (Cho người mới)

### 3.1. Cài Python, dependencies và JDK
Yêu cầu **Python 3.13+** (`.python-version`), [`uv`](https://docs.astral.sh/uv/) và **JDK 21** (cho Lucene/`pyserini` ở nhánh BM25):

```bash
uv sync
```

- Tạo file `.env` từ mẫu `.env.example` nếu bạn cần chạy **Gemma 4 Query Rewriting** hoặc **Voyage AI Dense Embedding**:
  ```bash
  cp .env.example .env
  ```
  Điền `VOYAGE_API_KEY` và `GOOGLE_API_KEY`. Các tham số cấu hình trong `src/reteco/config.py` đều hỗ trợ ghi đè bằng biến môi trường tiền tố **`RETECO_`** (ví dụ `RETECO_BM25_K1`, `RETECO_RERANK_MAX_LENGTH`).
- **Lưu ý về Java/JDK:** Pipeline mới (`bm25_indexer.py`) tự động tìm `JAVA_HOME` / `libjvm.so` (`jvm.dll` trên Windows). Riêng khi chạy `official_baseline.py` trên Linux, cần export thủ công nếu chưa đặt trong shell:
  ```bash
  export JAVA_HOME=/path/to/jdk
  export JVM_PATH="$JAVA_HOME/lib/server/libjvm.so"
  ```

### 3.2. Tải dữ liệu (`reteco_data/` và `cranfield_data/`)
> Lưu ý: `reteco_data/`, `cranfield_data/`, `artifacts/` và `runs/` nằm trong `.gitignore` (chỉ có `logs/experiments.jsonl` và `reports/` được commit sẵn trong Git), vì vậy khi clone repo về máy mới bạn cần tải dữ liệu trước khi chạy.

- **Tải RETECO Track 2 từ Hugging Face:**
  ```bash
  uv run --with huggingface-hub hf download DataScience-UIBK/RETECO-SemEval2027 \
      --repo-type dataset --local-dir reteco_data
  ```
- **Tải & chuẩn hóa Cranfield (từ University of Glasgow):**
  ```bash
  uv run python scripts/download_cranfield.py
  ```

### 3.3. Chạy Unit Tests kiểm tra cài đặt
```bash
uv run python -m unittest discover -s tests -v
```

---

## 4. Sử dụng Pipeline CLI (`reteco`)

Entry point `reteco` (khai báo trong `pyproject.toml`, trỏ tới `src/reteco/main.py`) hoạt động theo cơ chế **cache-first**: nếu chỉ mục trong `artifacts/` hoặc kết quả trong `runs/<run_id>/<domain>/run.trec` đã tồn tại thì sẽ bỏ qua, trừ khi truyền `--force`. Cờ `--domain` hỗ trợ `all`, tên 1 domain, hoặc danh sách phân tách bằng dấu phẩy (ví dụ `drones,law,economics` để thử nghiệm nhanh).

```bash
# 1. Truy xuất (tự động build index & query rewrite cache nếu chưa có)
uv run reteco retrieve --model bm25 --query-mode concat --split dev --domain all
uv run reteco retrieve --model dense --query-mode qr --split dev --domain all

# 2. Kết hợp Hybrid Weighted RRF từ 2 run đã có (fail-fast nếu thiếu run đầu vào)
uv run reteco fuse \
    --run-a dev_bm25_concat \
    --run-b dev_dense_qr \
    --alpha 0.5 --k-rrf 10 --split dev --domain all

# 3. Rerank Top-K bằng Cross-Encoder (nên chạy trên GPU)
RETECO_RERANK_MAX_LENGTH=1024 uv run reteco rerank \
    --run dev_fuse_bm25_concat_dense_qr_a0.5_k10 \
    --query-mode qr --split dev --domain all --top-k 100

# 4. Kiểm tra định dạng TREC & chấm điểm lại một run đã có
uv run reteco eval --run dev_fuse_bm25_concat_dense_qr_a0.5_k10 --split dev --domain all

# 5. Xuất báo cáo phân tích (Bảng 1, Bảng 2 theo 11 domains × T1..T5+, Error Analysis)
uv run reteco analyze \
    --runs dev_bm25_raw,dev_bm25_concat,dev_bm25_qr,dev_dense_concat,dev_dense_qr,dev_fuse_bm25_concat_dense_qr_a0.4_k10,dev_fuse_bm25_concat_dense_qr_a0.5_k10 \
    --baseline dev_bm25_concat \
    --target dev_fuse_bm25_concat_dense_qr_a0.5_k10 \
    --split dev --domain all

# 6. Pipeline Cranfield độc lập (retrieve | fuse | rerank | eval)
uv run reteco cranfield retrieve --model bm25
uv run reteco cranfield retrieve --model dense
uv run reteco cranfield rerank --run cranfield_dense_voyage-4-large --rerank-top-k 100
```

> **Mẹo khi thử nghiệm cục bộ:** Nếu chạy thử `--domain drones,law,economics` trên một `run_id` đã có đủ 11 domain, `summary.json` sẽ được ghi theo tập domain vừa truyền; hãy chạy `uv run reteco eval --run <run_id> --domain all` khi muốn tổng hợp lại đủ 11 domain.

---

## 5. Chạy Official Baseline & Công cụ kiểm tra gốc

Các script gốc của BTC trong `src/reteco/starter_kit/` và `src/reteco/utilities/` vẫn được giữ nguyên vẹn để đối chiếu parity và kiểm chuẩn:

- **Chạy Official BM25 Baseline (toàn bộ 11 domain Track 2):**
  ```bash
  uv run python src/reteco/starter_kit/official_baseline.py \
      --data reteco_data \
      --out baselines_official \
      --track1 \
      --track2 biology drones earth_science economics hardware law medicalsciences \
          politics psychology robotics sustainable_living \
      --splits train dev
  ```
  > `--track1` để trống có chủ ý vì bộ dữ liệu hiện tại chỉ chứa `track2_recor`. Kết quả xuất ra `baselines_official/track2_recor/<domain>/` (`2a` = raw, `2a_hist` = concat history).

- **Chấm điểm & kiểm tra định dạng run TREC 6 cột (`qid Q0 docid rank score tag`):**
  ```bash
  uv run python src/reteco/utilities/scorer.py \
      --track 2 \
      --run baselines_official/track2_recor/drones/run_2a_dev.trec \
      --qrels reteco_data/track2_recor/drones/qrels_dev.txt

  uv run python src/reteco/utilities/format_checker.py \
      baselines_official/track2_recor/drones/run_2a_dev.trec \
      --qrels reteco_data/track2_recor/drones/qrels_dev.txt \
      --corpus reteco_data/track2_recor/drones/documents.jsonl \
      --doc-key doc_id
  ```

---

## 6. Cấu trúc dự án

```text
.
├── AGENTS.md                         # Quy tắc cấp workspace cho AI agent
├── .agents/rules/                    # Quy tắc chi tiết (architecture, retrieval, eval)
├── TASK.md                           # Đặc tả bài toán RETECO Track 2 & quy cách nộp bài
├── IDEA.md                           # Thiết kế kiến trúc pipeline & CLI
├── TODO.md                           # Checklist nội dung nghiên cứu, thực nghiệm & bàn giao CS419
├── pyproject.toml                    # Cấu hình Python >=3.13, dependencies & entrypoint `reteco`
├── .env.example                      # Mẫu biến môi trường (VOYAGE_API_KEY, GOOGLE_API_KEY, RETECO_*)
├── logs/
│   └── experiments.jsonl             # Structured log tái lập toàn bộ các lần chạy (tracked in Git)
├── scripts/
│   ├── domain_stats.py               # Thống kê corpus, hội thoại, turn depth & qrels cho 11 domain
│   ├── download_cranfield.py         # Tải & chuẩn hóa Cranfield từ University of Glasgow
│   └── eda/
│       ├── eda_data_quality.py       # EDA chất lượng dữ liệu & báo cáo tổng hợp
│       └── eda_chunking.py           # EDA phân bố độ dài & đánh giá chiến lược chunking
├── reports/
│   ├── reteco_status_note.md         # Tóm tắt bảng kết quả train/dev/Cranfield & bước tiếp theo
│   ├── analysis/
│   │   ├── analysis_report.md        # Bảng 1, Bảng 2 (11 domains × T1..T5+) & Error Analysis
│   │   └── bm25_term_stats.md        # Thống kê term BM25 trước/sau lọc trên 11 domains
│   └── eda/
│       ├── data_quality/             # Báo cáo & biểu đồ chất lượng dữ liệu
│       ├── chunking/                 # Báo cáo & biểu đồ khảo sát chunking
│       └── retrieval_results/        # Báo cáo phân tích retrieval + 4 biểu đồ PNG (`figures/`)
├── tests/
│   ├── test_member1_pipeline.py      # Unit tests cho BM25, Gemma 4 QR, Analyzer & Cranfield BM25
│   └── test_member2_pipeline.py      # Unit tests cho Dense, RRF, Cross-Encoder, Cranfield & CLI
├── src/reteco/
│   ├── __init__.py                   # Re-export `main` từ `reteco.main`
│   ├── starter_kit/
│   │   └── official_baseline.py      # [Gốc BTC] Baseline Lucene BM25 + pytrec_eval
│   ├── utilities/
│   │   ├── scorer.py                 # [Gốc BTC] Chấm nDCG@10 & breakdown theo turn T1..T5+
│   │   ├── format_checker.py         # [Gốc BTC] Kiểm tra định dạng file run TREC 6 cột
│   │   └── ir_metrics.py             # [Gốc BTC] Các hàm tính metric IR thuần Python
│   ├── config.py                     # Settings (`DOMAINS`, paths, hyperparams, seed, `RETECO_*`)
│   ├── models.py                     # Pydantic schemas (`Document`, `Turn`, `ScoredDoc`, `RunConfig`, ...)
│   ├── main.py                       # CLI điều phối (`retrieve | fuse | rerank | eval | analyze | cranfield`)
│   ├── data_loader.py                # Nạp dữ liệu RETECO theo domain & split + Cranfield
│   ├── mornitoring.py                # Structured logging ra `logs/experiments.jsonl`
│   ├── query_processing/             # `base.py`, `simple.py` (`raw`/`concat`), `rewriter.py` (Gemma 4 QR)
│   ├── indexing/                     # `bm25_indexer.py` (Lucene + term stats), `dense_indexer.py` (Voyage AI + FAISS)
│   ├── retrieval/                    # `base.py`, `bm25.py`, `dense.py`
│   ├── ranking/                      # `fusion.py` (Weighted RRF), `reranker.py` (Cross-Encoder)
│   └── evaluation/                   # `trec_io.py`, `eval_runner.py`, `cranfield.py`, `analyzer.py`
│
├── reteco_data/                      # [Gitignored - tải về local] Dữ liệu gốc RETECO 11 domains
├── cranfield_data/                   # [Gitignored - tải bằng script] Dữ liệu benchmark Cranfield
├── artifacts/                        # [Gitignored - sinh tự động] Cache indexes (BM25, FAISS) & queries
└── runs/                             # [Gitignored - sinh tự động] Output runs TREC & metrics (RETECO + Cranfield)

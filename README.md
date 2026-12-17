# RETECO — SemEval 2027 Track 2 (RECOR) & Đồ án CS419

Repository triển khai, đánh giá và so sánh các phương pháp **Conversational Retrieval** cho bài toán **RETECO – SemEval 2027 (Track 2: RECOR, Sub-track 2a)** trên tập dữ liệu đa lĩnh vực tiếng Anh gồm **11 domains (`507,141` tài liệu)**, kèm đánh giá đối chứng độc lập trên bộ **Cranfield**.

> **Bắt đầu nhanh cho người mới (đọc theo thứ tự):**
> 1. **[README.md](README.md)** *(tệp này)* — Tiến độ hiện tại, kết quả mới nhất, cách cài đặt và chạy pipeline CLI.
> 2. **[TASK.md](TASK.md)** — Đặc tả bài toán RETECO Track 2, định dạng dữ liệu và chỉ số đánh giá chính thức.
> 3. **[IDEA.md](IDEA.md)** — Kiến trúc pipeline (`cache-first`), phân rã module `src/reteco/` và quy ước đặt tên run.
> 4. **[TODO.md](TODO.md)** — Checklist nội dung thuyết trình/báo cáo CS419 (5 mục) và ghi chú kỹ thuật bàn giao.
> 5. **[AGENTS.md](AGENTS.md)** & **[.agents/rules/](.agents/rules/)** — Ràng buộc dữ liệu (`train`/`dev`, chuẩn TREC, cô lập Cranfield) và quy chuẩn code.

---

## 1. Tiến độ dự án & Kết quả hiện tại *(Cập nhật 2026-12-17)*

### Trạng thái hoàn thành
- **Mã nguồn Sub-track 2a (100%):** Đầy đủ cho cả 2 nhánh Thành viên 1 & Thành viên 2 trong `src/reteco/`:
  - *Khung dùng chung & Dense / Fusion / Rerank / Cranfield:* `config.py`, `models.py`, `data_loader.py`, `mornitoring.py`, `main.py`, `query_processing/{base,simple}.py`, `indexing/dense_indexer.py` (**Voyage AI `voyage-4-large`** + FAISS `IndexFlatIP`), `retrieval/dense.py`, `ranking/fusion.py` (Weighted RRF, mặc định `alpha=0.35, k_rrf=10`), `ranking/reranker.py` (Reranker đa chế độ: Remote HTTP API + Multi-GPU `auto` `float16`/`bfloat16`), `evaluation/{trec_io,eval_runner,cranfield}.py`.
  - *Lexical BM25 / Query Rewriting / Phân tích:* `indexing/bm25_indexer.py` (tự nhận diện JDK, cache Lucene/Gensim & xuất thống kê term), `retrieval/bm25.py` (khớp parity với `official_baseline.py`), `query_processing/rewriter.py` (**Gemma 4 `gemma-4-31b-it`**, prompt **`recor-qr-v2`** tự động tách nhánh `T1` / `T2+`, `thinking_level=MINIMAL`, `4` luồng + pacing `3.2s` + checkpoint từng turn), `evaluation/analyzer.py` (CLI `analyze` xuất Bảng 1, Bảng 2 `11 domains × T1..T5+`, Error Analysis & Running Example).
- **Unit tests:** `19/19` tests trong `tests/` (`6` trong `test_member1_pipeline.py` + `13` trong `test_member2_pipeline.py`) chạy pass (test tích hợp Cranfield tự động `skip` nếu chưa tải `cranfield_data/`).
- **EDA dữ liệu & Trực quan hóa:** Hoàn tất tại `scripts/domain_stats.py`, `scripts/eda/`, `reports/eda/` và `reports/retrieval_results/` (gồm `reports/retrieval_results/retrieval_eda_report.md` và 4 biểu đồ PNG trong `reports/retrieval_results/figures/`).
- **Lập chỉ mục & Thực nghiệm đã chạy (lịch sử đầy đủ trong [logs/experiments.jsonl](logs/experiments.jsonl)):**
  - ✔ Index xong cả **Lucene BM25** (`308.69 MB`, thống kê term tại [reports/analysis/bm25_term_stats.md](reports/analysis/bm25_term_stats.md)) và **Dense `voyage-4-large` (`dim=1024`, FAISS `IndexFlatIP`)** cho toàn bộ **11/11 domains (`507,141` docs)**.
  - ✔ **Nâng cấp Query Rewriting lên `recor-qr-v2` & Grid Search RRF trên `train` (11 domains, `2,113` turns):**
    - `train11_dense_qr_v2` đạt **`0.53378`** (**`+0.0417`** so với `v1` `0.4921`, tăng trên **11/11 domains**); `train11_bm25_concat` (`0.45388`) vẫn vượt `train11_bm25_qr_v2` (`0.43540`).
    - Grid Search RRF (`train11_bm25_concat + train11_dense_qr_v2`): **`#1` `a=0.35, k=10`** đạt **`0.56661`** (`Official = 0.56655`, `Recall@100 = 0.95308`, sạch ties), kế tiếp `a=0.30, k=10` (`0.56589`) và `a=0.40, k=10` (`0.56502`) — vượt xa mốc `v1` (`0.55007`).
  - ✔ Chạy đầy đủ các cấu hình **BM25 (`raw`, `concat`, `qr`)**, **Dense (`concat`, `qr v1`, `qr v2`)**, **Hybrid RRF (`v1` & `v2`)**, **Rerank (`mixedbread-ai/mxbai-rerank-large-v2`, Top-100)** và **Stage 1 + Rerank RRF Fusion** trên **`dev`** (11 domains, `858` turns) — báo cáo chi tiết tại [reports/analysis/analysis_report.md](reports/analysis/analysis_report.md), [reports/retrieval_results/retrieval_eda_report.md](reports/retrieval_results/retrieval_eda_report.md) và [reports/reteco_status_note.md](reports/reteco_status_note.md).
  - ✔ Chạy xong **Cranfield** (`1,400` docs / `225` queries) cho BM25, Dense và Hybrid.

### Tóm tắt kết quả chính thức trên RETECO `dev` (11 domains, 858 turns)

| Hạng | Run ID | Chiến lược | `Macro nDCG@10` | `Official nDCG@10` | `Recall@10` | `Recall@100` | `MRR` |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **#1** | **`dev_fuse_stage1_mxbai_a0.4_k10`** | **Stage 1 + Rerank RRF** (`a=0.4, k=10`, Stage 1 `#2` + `mxbai-rerank-large-v2`) | **0.55479** | **0.55480** | **0.72711** | 0.94475 | **0.56381** |
| #2 | `dev_fuse_bm25_concat_dense_qr_v2_a0.4_k10` | Hybrid RRF Stage 1 (`a=0.4, k=10`, QR `v2`, sạch ties) | 0.53416 | 0.53423 | 0.71091 | 0.94475 | 0.53707 |
| #3 | `dev_fuse_bm25_concat_dense_qr_v2_a0.35_k10` | Hybrid RRF Stage 1 (`a=0.35, k=10`, QR `v2`, #1 `train11`, sạch ties) | 0.52796 | 0.52807 | 0.70954 | **0.94579** | 0.53095 |
| #4 | `dev_fuse_bm25_concat_dense_qr_a0.5_k10` | Hybrid RRF (`a=0.5, k=10`, QR `v1`, #1 `train11` v1) | 0.51734 | 0.52223 | 0.70667 | 0.94318 | 0.51065 |
| #5 | `dev_fuse_bm25_concat_dense_qr_a0.4_k10` | Hybrid RRF (`a=0.4, k=10`, QR `v1`, sạch ties) | 0.51455 | 0.51444 | 0.70732 | 0.94267 | 0.50626 |
| #6 | `dev_rerank_mxbai_large_v2` | Rerank Top-100 (`mixedbread-ai/mxbai-rerank-large-v2`, `max_len=1024`) | 0.51115 | 0.51235 | 0.67938 | 0.94475 | 0.52000 |
| #7 | `dev_fuse_bm25_concat_dense_qr_a0.35_k10` | Hybrid RRF (`a=0.35, k=10`, QR `v1`, tune `train3`) | 0.51028 | 0.51018 | 0.70475 | 0.94576 | 0.50135 |
| #8 | **`dev_dense_qr_v2`** | Dense `voyage-4-large` + QR **`recor-qr-v2`** (`gemma-4-31b-it`) | **0.48019** | **0.48078** | 0.67133 | 0.93805 | 0.47465 |
| #9 | `dev_dense_qr` | Dense `voyage-4-large` + QR `recor-qr-v1` (`gemma-4-31b-it`) | 0.45851 | 0.45916 | 0.63686 | 0.91785 | 0.45580 |
| **#10** | **`dev_bm25_concat`** | **Official Baseline: BM25 + `concat`** | **0.43787** | **0.43876** | 0.56307 | 0.82171 | 0.46231 |
| #11 | `dev_dense_concat` | Dense `voyage-4-large` + `concat` | 0.42101 | 0.42117 | 0.61186 | 0.91098 | 0.41374 |
| #12 | `dev_bm25_qr` | BM25 + QR `recor-qr-v1` (`gemma-4-31b-it`) | 0.37099 | 0.37093 | 0.51649 | 0.80916 | 0.38050 |
| #13 | `dev_bm25_raw` | BM25 + `raw` (chỉ turn hiện tại) | 0.18267 | 0.18270 | 0.27943 | 0.55607 | 0.18617 |

> **Ghi chú kỹ thuật (`recor-qr-v2`, Reranking & đồng điểm RRF):**
> - Prompt `recor-qr-v2` giữ nguyên `recor-qr-v1` cho lượt đầu `T1` (`0.4548`) và áp dụng rewrite 1 dòng định lượng (`20–35` từ, `3–6` thực thể neo từ cả câu hỏi & câu trả lời trước + `0–2` khái niệm suy luận, 2-shot) cho `T2+`, giúp `dev_dense_qr_v2` tăng **`+0.0217`** (`0.45851 → 0.48019`) và đẩy Hybrid RRF Stage 1 (`a=0.4, k=10`) lên **`0.53416`** (**`+22.0%`** so với Official Baseline `0.43787`).
> - Trên 3 domains đại diện (`drones, law, economics`), `mixedbread-ai/mxbai-rerank-large-v2` (`0.47828`) vượt `BAAI/bge-reranker-v2-m3` (`0.45833`) và `Qwen/Qwen3-Reranker-0.6B` (`0.38585`). Trên đủ **11 domains**, `dev_rerank_mxbai_large_v2` (`0.51115`) tăng mạnh ở `medicalsciences` (`+0.0560`) và `law` (`+0.0494`), nhưng giảm ở `robotics` / `sustainable_living`; khi **fuse Stage 1 + Rerank** (`alpha=0.4, k_rrf=10`), **`dev_fuse_stage1_mxbai_a0.4_k10`** đạt **`0.55479`** (`Official = 0.55480`, **`+0.02063`** so với Stage 1, **`+26.7%`** so với Official Baseline), cải thiện **8/11 domains**.
> - Ở mốc `v1`, `alpha = 0.5` tạo `271` cặp đồng điểm trong Top-10 giữa BM25 và Dense, khiến `pytrec_eval` (`0.51734`) và `scorer.py` (`0.52223`) lệch `0.0049`. Các cấu hình `a=0.4`, `a=0.35` (`v2`) và `dev_fuse_stage1_mxbai_a0.4_k10` đều sạch ties (`pytrec_eval` và `scorer.py` lệch `< 0.00012`).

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
1. **Reranking mở rộng (tùy chọn):** Đã hoàn tất 11 domains cho `mixedbread-ai/mxbai-rerank-large-v2` (`dev_rerank_mxbai_large_v2`, `0.51115`) và fuse lại với Stage 1 (`dev_fuse_stage1_mxbai_a0.4_k10`, **`0.55479`**). Có thể đối chứng thêm `BAAI/bge-reranker-v2-m3` / `Qwen/Qwen3-Reranker-4B` trên 11 domains hoặc chạy rerank trên `dev_fuse_bm25_concat_dense_qr_v2_a0.35_k10` (`Recall@100 = 94.58%`) bằng 2 chế độ hỗ trợ sẵn cho Kaggle 2× T4 hoặc GPU mạnh hơn:
   - **Cách A — Test tập nhỏ qua Remote HTTP API (`scripts/kaggle_rerank_server.py`):**
     ```bash
     # Trên Kaggle 2x T4:
     # pip install -q -U "sentence-transformers>=5.4.0" "transformers>=4.51.0" fastapi uvicorn
     # python scripts/kaggle_rerank_server.py --model Qwen/Qwen3-Reranker-0.6B --port 8000 --api-key my-secret
     # Mở tunnel: cloudflared tunnel --url http://127.0.0.1:8000

     # Trên máy local (test nhanh 3 domain đại diện):
     uv run reteco rerank \
         --run dev_fuse_bm25_concat_dense_qr_v2_a0.4_k10 \
         --query-mode qr --split dev --domain drones,law,economics --top-k 100 \
         --reranker-model Qwen/Qwen3-Reranker-0.6B \
         --run-id dev_rerank_qwen3_0.6b_rep3 \
         --api-url https://your-tunnel-url.trycloudflare.com \
         --api-key my-secret
     ```
   - **Cách B — Chạy chính thức toàn bộ 11 domains trực tiếp trên GPU (Kaggle offline hoặc máy local/A100):**
     - *Nếu chạy trực tiếp trên máy có GPU đủ bộ:*
       ```bash
       RETECO_RERANK_MAX_LENGTH=1024 uv run reteco rerank \
           --run dev_fuse_bm25_concat_dense_qr_v2_a0.4_k10 \
           --query-mode qr --split dev --domain all --top-k 100 \
           --reranker-model BAAI/bge-reranker-v2-m3
       ```
     - *Nếu chạy trên Kaggle 2× T4 (không cần JDK/`pyserini`/Python 3.13):* đóng gói bundle bằng `scripts/package_kaggle_bundle.py`, chạy `scripts/kaggle_rerank_offline.py` trên Kaggle, tải thư mục `runs/<out_run>` về local rồi chạy `uv run reteco eval` (chi tiết lệnh ở **Mục 4.1**).
     *(Nên chạy đối chứng thêm trên bản `#1 train11` là `dev_fuse_bm25_concat_dense_qr_v2_a0.35_k10`.)*
   - **Trên Cranfield (Top-100):**
     ```bash
     uv run reteco cranfield rerank --run cranfield_dense_voyage-4-large --rerank-top-k 100
     ```
   - **Cập nhật báo cáo phân tích khi thêm mô hình mới:** chạy lại `uv run reteco analyze ...` để bổ sung cột vào Bảng 1, Bảng 2 và Error Analysis (đã cập nhật sẵn `dev_rerank_mxbai_large_v2` và `dev_fuse_stage1_mxbai_a0.4_k10`).
2. **Hoàn thiện Slide & Báo cáo CS419 (5 mục theo [TODO.md](TODO.md)):** Lấy số liệu từ [reports/analysis/analysis_report.md](reports/analysis/analysis_report.md), [reports/reteco_status_note.md](reports/reteco_status_note.md) và 4 hình trong `reports/retrieval_results/figures/`.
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
    --run-b dev_dense_qr_v2 \
    --alpha 0.4 --k-rrf 10 --split dev --domain all

# 3. Rerank Top-K trên GPU local (auto float16 trên T4 / bfloat16 trên Ampere+, multi-GPU)
#    hoặc qua Remote API (--api-url, --api-key, --batch-size, --max-length, --dtype)
RETECO_RERANK_MAX_LENGTH=1024 uv run reteco rerank \
    --run dev_fuse_bm25_concat_dense_qr_v2_a0.4_k10 \
    --query-mode qr --split dev --domain all --top-k 100 \
    --reranker-model BAAI/bge-reranker-v2-m3

# 4. Kiểm tra định dạng TREC & chấm điểm lại một run đã có
uv run reteco eval --run dev_fuse_bm25_concat_dense_qr_v2_a0.4_k10 --split dev --domain all

# 5. Xuất báo cáo phân tích (Bảng 1, Bảng 2 theo 11 domains × T1..T5+, Error Analysis)
uv run reteco analyze \
    --runs dev_bm25_raw,dev_bm25_concat,dev_bm25_qr,dev_dense_concat,dev_dense_qr,dev_dense_qr_v2,dev_fuse_bm25_concat_dense_qr_a0.4_k10,dev_fuse_bm25_concat_dense_qr_a0.5_k10,dev_fuse_bm25_concat_dense_qr_v2_a0.35_k10,dev_fuse_bm25_concat_dense_qr_v2_a0.4_k10 \
    --baseline dev_bm25_concat \
    --target dev_fuse_bm25_concat_dense_qr_v2_a0.4_k10 \
    --split dev --domain all

# 6. Pipeline Cranfield độc lập (retrieve | fuse | rerank | eval)
uv run reteco cranfield retrieve --model bm25
uv run reteco cranfield retrieve --model dense
uv run reteco cranfield rerank --run cranfield_dense_voyage-4-large --rerank-top-k 100
```

> **Mẹo khi thử nghiệm cục bộ:** Nếu chạy thử `--domain drones,law,economics` trên một `run_id` đã có đủ 11 domain, `summary.json` sẽ được ghi theo tập domain vừa truyền; hãy chạy `uv run reteco eval --run <run_id> --domain all` khi muốn tổng hợp lại đủ 11 domain.

### 4.1. Quy trình Rerank trên Kaggle 2× T4 (Cách B — Chạy offline nhiều domain)

1. **Đóng gói bundle tối giản tại local** (chỉ gồm `documents.jsonl`, query cache, `run.trec` và script offline):
   ```bash
   uv run python scripts/package_kaggle_bundle.py \
       --run dev_fuse_bm25_concat_dense_qr_v2_a0.4_k10 \
       --split dev --query-mode qr --domain all \
       --cranfield-run cranfield_dense_voyage-4-large
   ```
2. **Upload file `.tar.gz` trong `artifacts/` lên Kaggle Dataset** (giải nén vào `/kaggle/working/bundle`) và chạy với 2× T4 (`auto` dùng `float16` + multi-process pool trên `cuda:0`, `cuda:1`):
   ```bash
   pip install -q -U "sentence-transformers>=5.4.0" "transformers>=4.51.0" accelerate
   python /kaggle/working/bundle/scripts/kaggle_rerank_offline.py \
       --data-root /kaggle/working/bundle \
       --run dev_fuse_bm25_concat_dense_qr_v2_a0.4_k10 \
       --out-run dev_fuse_bm25_concat_dense_qr_v2_a0.4_k10_rerank100_qwen3_0.6b \
       --reranker-model Qwen/Qwen3-Reranker-0.6B \
       --split dev --query-mode qr --domain all --top-k 100 \
       --archive-out /kaggle/working/rerank_output.tar.gz
   ```
   *(Thêm `--cranfield --run cranfield_dense_voyage-4-large` nếu muốn rerank luôn Cranfield.)*
3. **Tải `rerank_output.tar.gz` giải nén vào thư mục gốc repo** (`runs/<out_run>/`) rồi kiểm chuẩn & chấm điểm bằng CLI local:
   ```bash
   uv run reteco eval --run dev_fuse_bm25_concat_dense_qr_v2_a0.4_k10_rerank100_qwen3_0.6b --split dev --domain all
   ```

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
│   ├── kaggle_rerank_server.py       # [Cách A] FastAPI server host reranker trên Kaggle 2× T4 qua tunnel
│   ├── kaggle_rerank_offline.py      # [Cách B] Script rerank offline multi-GPU độc lập trên Kaggle
│   ├── package_kaggle_bundle.py      # Đóng gói bundle tối giản (documents, queries, run.trec) cho Kaggle Cách B
│   └── eda/
│       ├── eda_data_quality.py       # EDA chất lượng dữ liệu & báo cáo tổng hợp
│       ├── eda_chunking.py           # EDA phân bố độ dài & đánh giá chiến lược chunking
│       └── plot_retrieval_results.py # Vẽ 4 biểu đồ kết quả retrieval (dev & train11 RRF grid)
├── reports/
│   ├── reteco_status_note.md         # Tóm tắt bảng kết quả train/dev/Cranfield & bước tiếp theo
│   ├── analysis/
│   │   ├── analysis_report.md        # Bảng 1, Bảng 2 (11 domains × T1..T5+) & Error Analysis
│   │   └── bm25_term_stats.md        # Thống kê term BM25 trước/sau lọc trên 11 domains
│   ├── eda/
│   │   ├── data_quality/             # Báo cáo & biểu đồ chất lượng dữ liệu
│   │   └── chunking/                 # Báo cáo & biểu đồ khảo sát chunking
│   └── retrieval_results/            # Báo cáo phân tích retrieval + 4 biểu đồ PNG (`figures/`)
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

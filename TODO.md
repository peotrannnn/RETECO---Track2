# TODO – Đồ án CS419: So sánh các cách tiếp cận Truy xuất Tài liệu Hội thoại (RETECO – Sub-track 2a)

> **Quy tắc tái lập (Reproducibility):** Ghi log đầy đủ `model versions`, `query_rewriting_prompt`, `preprocessing`, `index_config`, `random_seed` và `API dates` cho mọi lần chạy.
>
> **Định hướng thuyết trình (25 phút) & Trọng tâm Rubric:**
> - Cấu trúc **5 mục** khớp 1–1 với yêu cầu đồ án; lấy **Mục 3 (Mô hình và công thức xếp hạng – 3.5đ)** làm trọng tâm chính.
> - Sử dụng **1 Running Example xuyên suốt** (chọn 1 lượt thoại thực tế `turn_id >= 2` có đại từ/tham chiếu ngữ cảnh + `gold_doc` tương ứng từ RETECO) cho các ví dụ minh họa ở Mục 2, 3 và 4.
>
> ---
>
> ## Trạng thái tiến độ & Thực nghiệm (Cập nhật 2026-12-17)
>
> - **Code pipeline Sub-track 2a:** Đã hoàn thiện 100% cả phần Thành viên 1 & Thành viên 2 (`16/16` unit tests pass tại `tests/test_member1_pipeline.py` và `tests/test_member2_pipeline.py`). Đã nâng cấp Query Rewriting lên **`recor-qr-v2`** (tự động tách nhánh `T1` / `T2+`, `thinking_level=MINIMAL`, `4` luồng, pacing `3.2s`) và cập nhật mặc định RRF `alpha=0.35, k_rrf=10`.
> - **Đã chạy xong (✔):**
>   - ✔ **Lập chỉ mục BM25 + Dense FAISS:** Đã index đủ 11/11 domains (`507,141` docs) cho cả Lucene BM25 (`308.69 MB`) và `voyage-4-large` (`dim=1024`, `IndexFlatIP`), lưu cache sẵn trong `artifacts/indexes/`. Xuất bảng thống kê term tại `reports/analysis/bm25_term_stats.md` (`84.80%` retention).
>   - ✔ **RETECO `train` (`recor-qr-v2` & Grid Search trên 11 domains, `2,113` turns):**
>     - `train11_dense_qr_v2` đạt **`0.53378`** (`+0.0417` so với `v1` `0.4921`, cải thiện trên `11/11` domains); `train11_bm25_concat` (`0.45388`) vẫn vượt `train11_bm25_qr_v2` (`0.43540`).
>     - Grid Search RRF (`bm25_concat + dense_qr_v2`): **`#1` `train11_fuse_bm25_concat_dense_qr_v2_a0.35_k10`** đạt **`0.56661`** (`Official = 0.56655`, `Recall@10 = 0.73595`, `Recall@100 = 0.95308`, sạch ties); kế tiếp `a0.30_k10` (`0.56589`) và `a0.40_k10` (`0.56502`) — vượt xa mốc `v1` (`0.55007`).
>   - ✔ **RETECO `dev` (11 domains, `858` turns — Kết quả chính thức):**
>     - `dev_bm25_raw`: `0.18267` | `dev_bm25_qr`: `0.37099` | `dev_dense_concat`: `0.42101`
>     - **`dev_bm25_concat` (Official Baseline)**: **`0.43787`** (`Official = 0.43876`, `Recall@10 = 0.56307`)
>     - `dev_dense_qr` (`v1`): `0.45851` (`Official = 0.45916`, `Recall@10 = 0.63686`, `Recall@100 = 0.91785`)
>     - **`dev_dense_qr_v2`**: **`0.48019`** (`Official = 0.48078`, `Recall@10 = 0.67133`, `Recall@100 = 0.93805`) — tăng **`+0.0217`** so với `v1`
>     - `dev_fuse_bm25_concat_dense_qr_a0.4_k10` (`v1`, sạch ties): `0.51455` | `a0.5_k10` (`v1`): `0.51734` (`Official = 0.52223`)
>     - `dev_fuse_bm25_concat_dense_qr_v2_a0.35_k10` (`v2`, `#1 train11`, sạch ties): **`0.52796`** (`Official = 0.52807`, `Recall@10 = 0.70954`, `Recall@100 = 0.94579`)
>     - **`dev_fuse_bm25_concat_dense_qr_v2_a0.4_k10` (#1 hiện tại, sạch ties)**: **`0.53416`** (`Official = 0.53423`, `MRR = 0.53707`, `Recall@10 = 0.71091`, `Recall@100 = 0.94475`) — vượt baseline **`+0.0963` (+22.0%)**.
>   - ✔ **Cranfield (`1,400` docs / `225` queries):** `cranfield_bm25` (`MAP = 0.25566`), `cranfield_hybrid_a0.3` (`MAP = 0.40935`, `Best F1 = 0.36306`), `cranfield_hybrid_a0.5_k10` (`MAP = 0.39316`), **`cranfield_dense_voyage-4-large` (#1 MAP = `0.43562`, `Rprec = 0.41022`)**.
>   - ✔ **Phân tích & Trực quan hóa:** Đã xuất `reports/analysis/analysis_report.md` (đã cập nhật `recor-qr-v2`), `reports/reteco_status_note.md`, và `reports/retrieval_results/retrieval_eda_report.md` (kèm 4 biểu đồ PNG trong `reports/retrieval_results/figures/`).
> - **Việc còn lại cho người tiếp theo (▶):**
>   1. **▶ Chạy Cross-Encoder Reranker (`BAAI/bge-reranker-v2-m3`) trên GPU (Colab L4/A100 hoặc máy có GPU ≥ 8 GB VRAM, ổ trống ≥ 3 GB):**
>      - Trên RETECO `dev` (tận dụng `Recall@100 ≈ 94.5–94.6%`; code tự ưu tiên `--query-mode qr` với cache `recor-qr-v2` sẵn có, nên nâng `RETECO_RERANK_MAX_LENGTH=1024` để tránh cắt cụt đoạn văn dài):
>        `RETECO_RERANK_MAX_LENGTH=1024 uv run reteco rerank --run dev_fuse_bm25_concat_dense_qr_v2_a0.4_k10 --query-mode qr --split dev --domain all --top-k 100`
>        *(Khuyên chạy thêm trên bản `#1 train11` là `dev_fuse_bm25_concat_dense_qr_v2_a0.35_k10` để đối chiếu.)*
>      - Trên Cranfield:
>        `uv run reteco cranfield rerank --run cranfield_dense_voyage-4-large --rerank-top-k 100`
>      - Sau khi rerank xong, chạy lại `analyze` để cập nhật bảng có thêm cột Rerank.
>   2. **▶ Làm nội dung Slide / Báo cáo (Mục 1–5 bên dưới):** Lấy số liệu từ `reports/analysis/analysis_report.md`, `reports/reteco_status_note.md` và 4 hình từ `reports/retrieval_results/figures/`.
> - **Lưu ý kỹ thuật cần nhớ khi phát triển tiếp:**
>   - **Biến môi trường cấu hình (`config.py`):** Dùng tiền tố **`RETECO_`** (ví dụ `RETECO_BM25_K1`, `RETECO_BM25_B`, `RETECO_RERANK_MAX_LENGTH`), không bỏ tiền tố.
>   - **Nhiễu đồng điểm RRF ở `alpha = 0.5` (`fusion.py`):** Khi `alpha = 0.5` (mốc `v1`), tài liệu chỉ xuất hiện ở 1 nhánh với cùng hạng sẽ hòa điểm (`271` ties trong Top-10 trên `dev`); `scorer.py` xếp theo `rank` (`doc_id` tăng dần) còn `pytrec_eval` xếp theo `doc_id` giảm dần (`0.52223` vs `0.51734`). Ở `recor-qr-v2`, hai cấu hình dẫn đầu `a=0.4` (`0.53416` / `0.53423`) và `a=0.35` (`0.52796` / `0.52807`) đều sạch ties.
>   - **Tổng hợp `summary.json` theo `--domain`:** Khi chạy thử 1–3 domain trên một `run_id` đã có, `aggregate_run_summary` sẽ ghi đè `summary.json` theo đúng tập domain vừa truyền; hãy chạy `reteco eval --run <run_id> --domain all` sau khi hoàn tất đủ 11 domain.
>   - **Cache query embeddings (`dense.py`):** Đã nâng cấp hash `texts_sha256` trong `.qids.json` để tự động làm mới vector query khi sửa prompt QR (vẫn tương thích ngược với cache cũ).
>   - **Chạy CLI:** Ưu tiên dùng `reteco ...` (hoặc `.\.venv\Scripts\reteco.exe`) thay cho `python -m reteco.main` để tránh cảnh báo `RuntimeWarning` của `runpy` (vô hại).

---

## 1) Giới thiệu đồ án & Phát biểu bài toán tìm tài liệu *(1đ)*

- [ ]  **Mô tả bài toán (Problem Description):**
    - Trình bày đặc thù của **Truy xuất tài liệu hội thoại dựa trên suy luận** (Sub-track 2a – RECOR): câu truy vấn ở lượt $t$ thường ngắn, chứa đại từ tham chiếu phụ thuộc vào lịch sử hội thoại (`conversation_history`) và đòi hỏi suy luận để khớp với đoạn văn bản liên quan.
- [ ]  **Phát biểu bài toán hình thức (Problem Statement):**
    - Vẽ sơ đồ tổng quan: **Input** ($D, q_t, H_{<t}$) $\rightarrow$ **Conversational Retrieval System**  $\rightarrow$ **Output** (Danh sách xếp hạng Top-$k$).
    - Viết công thức toán học:
        - Input: Kho văn bản $D = \{d_1, d_2, \dots, d_n\}$ ($n = 507,141$), câu truy vấn mục tiêu $q_t$ và lịch sử hội thoại $H_{<t} = \{(q_1, a_1), \dots, (q_{t-1}, a_{t-1})\}$.
        - Output: Danh sách xếp hạng $D'_t = \{d_i \in D \mid d_i \text{ thỏa } (q_t, H_{<t})\}$, đánh giá chính tại Top-10.
- [ ]  **Bài toán đồ án được chọn (1/5):**
    - Chọn bài toán số 2: **So sánh các cách tiếp cận** trên cùng ngữ liệu và độ đo:
        1. *Probabilistic Lexical:* Lucene BM25.
        2. *Dense Semantic:* Dense Embedding *(Voyage AI `voyage-4-large`)*.
        3. *Hybrid & Two-stage:* Kết hợp BM25 + Dense (RRF Fusion) và Cross-Encoder Reranker.
        4. *Đối chiếu ngữ cảnh hội thoại:* Raw/Concat History vs. Query Rewriting.
- [ ]  **Miền tri thức được áp dụng:**
    - **Đa lĩnh vực (Multi-domain):** 11 lĩnh vực tiếng Anh gồm 6 lĩnh vực từ **BRIGHT** và 5 lĩnh vực từ **StackExchange** (nêu rõ tính chất chuyên ngành và yêu cầu suy luận).

---

## 2) Chọn Term và lý giải *(1.5đ cơ bản; phần so sánh 2 cách chọn term là Optional)*

- [ ]  **Loại term được chọn và lý giải:**
    - *Nhánh Lexical (BM25):* **Stemmed/Lemmatized & Filtered Unigrams** (theo chuẩn Lucene English Analyzer trong `official_baseline.py`).
    - *Nhánh Neural (Dense Embedding & Reranker):* **Subword tokens** (WordPiece / BPE) để xử lý từ chuyên ngành hiếm (OOV) trên 11 lĩnh vực.
    - Lý giải 4 tiêu chí cho Unigrams: Chất lượng term (*Term Quality*), độ mịn tính điểm (*Scoring Granularity* – tăng Recall), hiệu quả lưu trữ (*Storage Efficiency* trên 507k tài liệu), và độ ổn định đa lĩnh vực (*Domain Robustness*).
- [ ]  **Phương pháp chọn term & xử lý câu truy vấn hội thoại:**
    - Chiến lược *Filter & Normalize* cho tài liệu: Tokenization $\rightarrow$ Lowercase $\rightarrow$ Loại bỏ Stopwords & dấu câu $\rightarrow$ Stemming/Lemmatization.
    - Chiến lược tiền xử lý truy vấn hội thoại:
        - Cách 1 (Baseline: chỉ dùng `query` hiện tại.
        - *Cách 2 :* Nối `conversation_history` + `query` hiện tại.
        - *Cách 3 (Query Rewriting):* Dùng LLM (**Gemma 4**) viết lại `(H_{<t}, q_t) -> q'_t` thành câu truy vấn độc lập, giải quyết đồng tham chiếu (coreference) và mở rộng thuật ngữ kỹ thuật trước khi tách term / mã hóa vector.
- [ ]  **Thuật toán chọn term:**
    - Viết **mã giả (Pseudocode)** cho quy trình phân tích & chọn term `EXTRACT_TERMS(D, S, P)` tương ứng với bộ phân tích của Lucene/NLTK.
- [x]  **Danh sách term & thống kê tỷ lệ:** *(Đã chạy xuất bảng 11 domain + trung bình + 15 sample terms/domain tại `reports/analysis/bm25_term_stats.md`)*
    - Báo cáo theo **bảng 11 dòng theo từng domain + 1 dòng Trung bình (Macro-average) ở cuối** gồm các cột: `Domain | Số tài liệu | Unique Term trước lọc | Unique Term sau lọc | Tỷ lệ giữ lại (%)` (dòng cuối ghi tổng số tài liệu, trung bình số term trước/sau lọc và trung bình cộng tỷ lệ % giữ lại qua 11 domain):
    
    | Domain | Số tài liệu | Unique Term trước lọc | Unique Term sau lọc | Tỷ lệ giữ lại (%) |
    | --- | --- | --- | --- | --- |
    | `drones` | ... | ... | ... | ...% |
    | *... (10 domain còn lại)* | ... | ... | ... | ...% |
    | **Trung bình (11 domains)** | *(tổng)* | ... | ... | ...% *(trung bình cộng)* |
    - Trích xuất **10–15 ví dụ term tiêu biểu** trên từng domain và nhận xét ngắn về đặc trưng từ vựng kỹ thuật.
- [ ]  **Ví dụ minh họa thực tế (Running Example – Bước 1):**
    - Chọn 1 lượt thoại thực tế (`turn_id >= 2`, có đại từ/tham chiếu ngữ cảnh) và 1 `gold_doc` tương ứng từ RETECO; trình bày quá trình biến đổi ra danh sách term sau khi lọc & chuẩn hóa theo `Raw`, `Concat` và `Query Rewriting`.
- [ ]  **[Optional – Làm nếu đủ thời gian] So sánh 2 cách chọn Term:**
    - Chạy đối chứng thêm trên BM25 (ví dụ: *Stemmed & Filtered Unigrams* vs. *Unfiltered Unigrams* hoặc *Unigrams vs. Bigrams*) để so sánh thống kê lượng term và điểm `nDCG@10`.

---

## 3) Mô hình và công thức xếp hạng *(Trọng tâm chính – 3.5đ)*

### 3.1) Mô hình truy xuất tài liệu

- [ ]  **Trình bày & đối chiếu 3 lớp mô hình:**
    1. **2-Poisson (BM25):** Mô hình xác suất dựa trên từ vựng (Probabilistic Lexical).
    2. **Dense Embedding (Voyage AI `voyage-4-large`):** Mô hình không gian vector ngữ nghĩa (Dense Semantic).
    3.  **Cross-Encoder Hybrid (RRF) + Reranker:** Kết hợp tín hiệu từ vựng + ngữ nghĩa và tinh chỉnh xếp hạng bằng tương tác chéo (Cross-Attention) giữa cặp `(query, doc)`.
- [ ]  **Biểu diễn tài liệu và câu truy vấn:**
    - Vẽ sơ đồ biến đổi dữ liệu cho từng mô hình:
        - BM25: Sparse Bag-of-Words vector $v_{\text{BoW}} = \{(t, w_t) \mid t \in d/q\}$.
        - Dense Embedding: Dense Semantic vector $v_{\text{dense}} \in \mathbb{R}^{d_{\text{emb}}}$.
        - Reranker: Chuỗi nối trực tiếp `[CLS] query [SEP] doc [SEP]` đưa qua Cross-Encoder.
- [ ]  **Độ đo tương đồng (Similarity Metrics):**
    - Lập bảng so sánh trực quan:
        - BM25 $\rightarrow$ **Probability Odds** $O(R=1 \mid d, q)$.
        - Dense Embedding $\rightarrow$ **Cosine Similarity** $\cos(v_d, v_q) = \frac{v_d^T v_q}{\|v_d\|\|v_q\|}$.
        - Cross-Encoder Reranker $\rightarrow$ **Relevance Logit / Sigmoid Score** $f_\theta(q, d)$.

---

### 3.2) Công thức xếp hạng

- [ ]  **Công thức cơ sở (Base Formula):**
    - *BM25:* Bắt đầu từ Probability Odds $O(R=1 \mid d, q) = \frac{p(d \mid R=1, q)p(R=1 \mid q)}{p(d \mid R=0, q)p(R=0 \mid q)}$, tóm tắt các bước rút gọn từ giả thiết 2-Poisson (Elite vs. Non-Elite) sang hàm bão hòa.
    - *Dense Embedding:* $\cos(v_d, v_q) = \frac{v_d^T v_q}{\|v_d\|\|v_q\|}$ (rút gọn thành tích vô hướng $v_d^T v_q$ khi đã chuẩn hóa L2).
- [ ]  **Công thức tính trọng số term ($w_{q_i, d}$):**
    - *BM25 (Lucene IDF):*
        - $IDF_{\text{Lucene}}(q_i) = \ln\left(\frac{N - df_{q_i} + 0.5}{df_{q_i} + 0.5} + 1\right)$ (làm mượt chống âm).
        - $STF(q_i, d) = \frac{tf(q_i, d) \cdot (k_1 + 1)}{tf(q_i, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{avg\_dl}\right)}$.
    - *Hybrid Fusion (RRF – Reciprocal Rank Fusion):*
        - $\text{score}_{\text{RRF}}(d, q) = \sum_{m \in \{\text{BM25}, \text{Dense}\}} \frac{w_m}{k_{\text{RRF}} + \text{rank}_m(d)}$.
- [ ]  **Công thức xếp hạng tài liệu cuối cùng ($RSV(d, q)$):**
    - Viết tường minh $RSV_{\text{BM25}}(d, q)$, $RSV_{\text{Dense}}(d, q)$, $RSV_{\text{Hybrid}}(d, q)$ và $RSV_{\text{Rerank}}(d, q)$, kèm miền giá trị và ý nghĩa các siêu tham số ($k_1, b, k_{\text{RRF}}, w_m$).
- [ ]  **Ví dụ minh họa thực tế (Running Example – Bước 2):**
    - Dùng lại chính cặp `(query / rewritten_query, gold_doc)` ở Mục 2 để tính minh họa bằng số thực tế: `tf`, `df`, `|d|`, `avg_dl` $\rightarrow$ điểm $RSV_{\text{BM25}}$; độ đo $\cos(v_d, v_q)$ cho Dense; thứ hạng hai nguồn $\rightarrow$ điểm RRF; và điểm Cross-Encoder Reranker.

---

## 4) Lập chỉ mục và xử lý câu truy vấn *(2đ)*

*(Triển khai bằng thư viện: Pyserini/Lucene + FAISS `IndexFlatIP`, tách chỉ mục độc lập theo 11 domain; trình bày rõ cơ chế bên dưới trên slide).*

- [ ]  **Cấu trúc dữ liệu cho chỉ mục:**
    - *Chỉ mục đảo ngược (Lucene Inverted Index):* Từ điển thuật ngữ (FST: `term -> {df, pointer}`), Postings List nén (`[(doc_id, tf), ...]`), bảng độ dài tài liệu (`doc_id -> doc_len`), thống kê toàn cục (`N`, `avg_dl`) riêng cho từng domain.
    - *Chỉ mục Vector (FAISS `IndexFlatIP`):* Ma trận đặc (Dense Matrix) lưu liên tiếp trong bộ nhớ chứa các vector tài liệu đã chuẩn hóa L2 ($\|v_d\|_2 = 1$), đi kèm tệp ánh xạ `index_to_docid.json` để đồng bộ chỉ số dòng với `doc_id` của Lucene.
    - *Lý giải lựa chọn `IndexFlatIP` thay vì HNSW:* Do mỗi domain chỉ có trung bình ~46k tài liệu (~200MB RAM/domain), `IndexFlatIP` cho phép tìm kiếm chính xác tuyệt đối (Exact Search, 0% recall loss) trong vài mili-giây, đảm bảo tính công bằng tối đa khi benchmark.
- [ ]  **Thuật toán lập chỉ mục (trình bày cơ chế + mã giả):**
    - Viết **mã giả (Pseudocode)** cho quá trình xây dựng Inverted Index (`BUILD_INVERTED_INDEX(D)`): tách term $\rightarrow$ đếm `tf`, `doc_len` $\rightarrow$ cập nhật postings list & `df` $\rightarrow$ tính `N`, `avg_dl` và lưu xuống đĩa.
    - Mô tả quy trình xây dựng Vector Index (`BUILD_FAISS_INDEX(D)`): chia batch mã hóa 507,141 tài liệu theo từng domain $\rightarrow$ chuẩn hóa L2 (`faiss.normalize_L2`) $\rightarrow$ nạp vào `faiss.IndexFlatIP(dim)` và lưu tệp `.index` + `doc_ids.json`.
    - Ghi nhận & so sánh thời gian lập chỉ mục và dung lượng ổ cứng của 2 loại chỉ mục trên 11 domain.
- [ ]  **Thuật toán xử lý câu truy vấn:**
    - Vẽ sơ đồ luồng xử lý End-to-End cho 1 target turn:
    `(H_{<t}, q_t)` →`[Query Rewriting]`→ Truy xuất song song trên Inverted Index (BM25) & FAISS `IndexFlatIP` (Dense) → **[RRF Fusion]** → **[Cross-Encoder Rerank Top-K]** → Xuất file chuẩn **TREC 6 cột**.
    - Trình bày ngắn cơ chế tìm kiếm của từng thư viện:
        - *Lexical Search (Lucene):* Tra cứu FST lấy postings list, gom ứng viên chứa term truy vấn và cộng dồn điểm BM25 (tối ưu cắt tỉa bằng Block-Max WAND).
        - *Exact Vector Search (FAISS `IndexFlatIP`):* Chuẩn hóa L2 vector truy vấn $v_q$ $\rightarrow$ tính tích vô hướng ma trận $S = V_D \cdot v_q^T$ (tương đương Cosine Similarity) với độ phức tạp $O(N \cdot d)$ tối ưu hóa bằng SIMD/BLAS $\rightarrow$ dùng Max-Heap chọn Top-$k$.
    - [x]  Kiểm tra hợp lệ file kết quả bằng `src/reteco/utilities/format_checker.py` (đúng định dạng `<conv_id>_turn_<turn_id>`, không trùng `doc_id`, không thiếu turn, không dùng corpus ngoài). *(Đã tích hợp tự động trong `evaluation/eval_runner.py` và kiểm chứng qua mọi run đã chạy)*
- [ ]  **Ví dụ minh họa thực tế (Running Example – Bước 3):**
    - Minh họa trực tiếp trên Running Example ở Mục 2–3: trích mẫu Term Dictionary + Postings List thực tế từ Lucene index, thông tin vector + ánh xạ `doc_ids.json` từ FAISS, và trace trọn vẹn lượt truy vấn qua các bước đến dòng kết quả trong `run.trec`.

---

## 5) Thử nghiệm, đánh giá và diễn giải kết quả *(2đ)*

- [x]  **Mô tả & khảo sát ngữ liệu thử nghiệm (RETECO Track 2: RECOR):** *(Đã chạy tại `scripts/domain_stats.py`, `scripts/eda/` và `reports/eda/`)*
    - Tổng quan: Tiếng Anh, 11 lĩnh vực (6 BRIGHT + 5 StackExchange), 507,141 tài liệu.
    - Tập dữ liệu: Train (496 hội thoại / 2,113 turns) & Dev (211 hội thoại / 858 turns).
    - Thống kê mô tả (chạy script tính từ dữ liệu thật):
        - Độ dài tài liệu (`min`, `max`, `mean`, `median`, `std`).
        - Độ dài câu truy vấn & phân bố số lượng theo độ sâu lượt thoại ($T_1, T_2, T_3, T_4, T_5+$).
        - Thống kê nhãn `qrels_*.txt` (nhị phân 0/1, trung bình số tài liệu liên quan / lượt thoại).
- [ ]  **Cài đặt & chiến lược thử nghiệm:**
    - **Tech stack chốt:** Python 3.13+ (`uv`, Pydantic), **Pyserini / Lucene** (BM25), **FAISS `IndexFlatIP`** (Exact Dense Search), **Voyage AI API** (`voyage-4-large` Embedding), **Google AI Studio** (`Gemma 4` Query Rewriting), **Sentence-Transformers / PyTorch** (Cross-Encoder Reranker), `pytrec_eval`, `scorer.py`, `format_checker.py`.
    - Chiến lược thực nghiệm gọn (Greedy Search):
        1. [x] Chạy Baseline **BM25** (Raw Query vs. Concat History vs. Query Rewriting) – đối chiếu với baseline chính thức. *(Đã xong `raw`/`concat`/`qr` trên cả `train` và `dev` 11 domain)*
        2. [x] Chạy **Dense Embedding + FAISS `IndexFlatIP`** (Concat History vs. Query Rewriting). *(Đã xong `dev_dense_concat` = `0.4210`, `dev_dense_qr` `v1` = `0.4585` và `dev_dense_qr_v2` = `0.4802`)*
        3. [x] Chạy **Hybrid RRF** kết hợp cặp BM25 + Dense tốt nhất (tinh chỉnh siêu tham số $k_{\text{RRF}}$ và trọng số $w_{\text{BM25}}, w_{\text{Dense}}$). *(Đã grid search trên `train11` với `recor-qr-v2`: `a0.35_k10` = `0.5666`; chạy chốt `dev`: `a0.35_k10` = `0.5280`, **`a0.4_k10` = `0.5342`** / Official `0.5342`, sạch ties)*
        4. [ ] Bật **Cross-Encoder Reranker** trên Top-50/100 của cấu hình Hybrid tốt nhất. *(Code xong; ▶ chờ bạn tiếp theo chạy trên GPU)*
- [ ]  **Đánh giá bắt buộc trên bộ ngữ liệu Cranfield (`MAP, P, R, F1` trên toàn bộ tập dữ liệu, không cắt `@k`):**
    - [x]  Viết pipeline/script đánh giá riêng trên bộ **Cranfield** (1,400 tài liệu / 225 truy vấn), tách biệt hoàn toàn với `reteco_data/` và không chỉnh sửa `src/reteco/utilities/`. *(Đã xong `evaluation/cranfield.py` + chạy xong BM25 `0.25566`, Dense `0.43562`, Hybrid `a0.3` `0.40935` / `a0.5_k10` `0.39316`)*
    - [ ]  Báo cáo bảng kết quả đối chứng trên Cranfield với đủ 4 độ đo bắt buộc trên toàn bộ tập dữ liệu (không dùng `@k`): **`MAP`** (toàn bộ 1,400 tài liệu), **`P` (Precision)**, **`R` (Recall)**, **`F1`** (`set_P`, `set_recall`, `set_F` — nêu rõ ngưỡng điểm `score_threshold` / `positive_only` dùng để lọc tập trả về). *(Đã có số liệu BM25, Dense, Hybrid; ▶ còn chạy thêm Rerank & đưa vào slide)*
- [x]  **Bảng kết quả đánh giá trên ngữ liệu chính RETECO:** *(Đã xuất tại `reports/analysis/analysis_report.md` và `reports/retrieval_results/retrieval_eda_report.md`)*
    - Trình bày công thức các độ đo: **nDCG@10** (chỉ số chính thức – **Macro-average trên 11 lĩnh vực**), **MAP@10**, **Recall@10**, **MRR** (và **P@10**).
    - *Bảng 1:* So sánh tổng hợp các cấu hình trên tập Dev (BM25, Dense, Hybrid, Hybrid+Rerank; có/không có Query Rewriting).
    - *Bảng 2 (Chẩn đoán sâu):* Phân rã `nDCG@10` theo **11 lĩnh vực** và theo **độ sâu lượt thoại ($T_1 \rightarrow T_5+$)** để chứng minh tác dụng của Query Rewriting và Dense/Hybrid ở các lượt thoại sâu.
- [x]  **Phân tích trường hợp kết quả cao và thấp trên ngữ liệu riêng RETECO (Error Analysis):** *(Đã trích xuất sẵn Best/Worst cases và Running Example tại `reports/analysis/analysis_report.md`; ▶ người tiếp theo chỉ cần bổ sung cột Rerank sau khi chạy)*
    - Chọn **2 Best Cases**: Ví dụ trường hợp Query Rewriting + Dense/Hybrid giải quyết tốt đại từ tham chiếu và suy luận ngữ nghĩa mà BM25 bỏ sót.
    - Chọn **2 Worst Cases**: Phân tích cụ thể nguyên nhân (ví dụ: *Reasoning Gap* quá sâu, *Query Rewriting* làm lệch ý gốc, hoặc *Domain Shift* khiến Reranker giảm điểm trên domain chuyên biệt).
    - So sánh trực tiếp Top-3/Top-5 tài liệu trả về của BM25 vs. Dense vs. Hybrid cho cùng một `qid`.
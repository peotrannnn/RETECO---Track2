# RETECO Track 2 (RECOR) — Báo Cáo Tổng Hợp & So Sánh Baseline

Nguồn dữ liệu: `logs/experiments.jsonl`, `runs/*/summary.json` và `reports/analysis/analysis_report.md` (cập nhật `2026-12-17`).

> **Official Baseline của RETECO:** **`dev_bm25_concat`** — Lucene BM25 (`k1=0.9, b=0.4`, analyzer `lucene_english_porter_stopwords`, `top_k=1000`), query nối lịch sử hội thoại + lượt hiện tại trên đủ **11 domains** của tập `dev` (`858` turns).
> - `Macro nDCG@10 (pytrec_eval)` = **`0.43787`**
> - `Official Scorer nDCG@10 (scorer.py)` = **`0.43876`**

---

## A. Tập `dev` (11 domains, 858 turns — Kết quả chính thức)

| Hạng | Run ID | Chiến lược | `Macro nDCG@10` | `Official nDCG@10` | `MRR` | `MAP@10` | `Recall@10` | `Recall@100` |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | **`dev_fuse_stage1_mxbai_a0.4_k10`** | **Stage 1 + Rerank RRF** (`a=0.4, k=10`, Stage 1 `#2` + `mxbai-rerank-large-v2`) | **0.55479** | **0.55480** | **0.56381** | **0.45791** | **0.72711** | 0.94475 |
| #2 | `dev_fuse_bm25_concat_dense_qr_v2_a0.4_k10` | Hybrid RRF Stage 1 (`a=0.4, k=10`, QR `v2`, sạch ties) | 0.53416 | 0.53423 | 0.53707 | 0.43861 | 0.71091 | 0.94475 |
| #3 | `dev_fuse_bm25_concat_dense_qr_v2_a0.35_k10` | Hybrid RRF Stage 1 (`a=0.35, k=10`, QR `v2`, #1 tune `train11`, sạch ties) | 0.52796 | 0.52807 | 0.53095 | 0.43038 | 0.70954 | **0.94579** |
| #4 | `dev_fuse_bm25_concat_dense_qr_a0.5_k10` | Hybrid RRF (`a=0.5, k=10`, QR `v1`, #1 tune `train11` v1) | 0.51734 | 0.52223 | 0.51065 | 0.41897 | 0.70667 | 0.94318 |
| #5 | `dev_fuse_bm25_concat_dense_qr_a0.4_k10` | Hybrid RRF (`a=0.4, k=10`, QR `v1`, sạch ties) | 0.51455 | 0.51444 | 0.50626 | 0.41582 | 0.70732 | 0.94267 |
| #6 | `dev_rerank_mxbai_large_v2` | Rerank Top-100 (`mixedbread-ai/mxbai-rerank-large-v2`, `max_len=1024`) | 0.51115 | 0.51235 | 0.52000 | 0.41621 | 0.67938 | 0.94475 |
| #7 | `dev_fuse_bm25_concat_dense_qr_a0.35_k10` | Hybrid RRF (`a=0.35, k=10`, QR `v1`, tune 3d `train`) | 0.51028 | 0.51018 | 0.50135 | 0.41122 | 0.70475 | 0.94576 |
| #8 | `dev_fuse_bm25_concat_dense_qr_a0.3_k60` | Hybrid RRF (`a=0.3, k=60`, QR `v1`, chưa tune) | 0.50228 | 0.50228 | 0.49821 | 0.40637 | 0.68561 | 0.94631 |
| #9 | **`dev_dense_qr_v2`** | Dense `voyage-4-large` + QR **`recor-qr-v2`** (`gemma-4-31b-it`) | **0.48019** | **0.48078** | 0.47465 | 0.38116 | 0.67133 | 0.93805 |
| #10 | `dev_dense_qr` | Dense `voyage-4-large` + QR `recor-qr-v1` (`gemma-4-31b-it`) | 0.45851 | 0.45916 | 0.45580 | 0.36435 | 0.63686 | 0.91785 |
| **#11** | **`dev_bm25_concat`** | **Official Baseline: BM25 + `concat`** | **0.43787** | **0.43876** | 0.46231 | 0.36131 | 0.56307 | 0.82171 |
| #12 | `dev_fuse_bm25_concat_bm25_qr_a0.6_k60` | BM25 RRF (`concat` + `qr v1`, `a=0.6, k=60`) | 0.43376 | 0.43375 | — | — | 0.57883 | 0.86794 |
| #13 | `dev_dense_concat` | Dense `voyage-4-large` + `concat` | 0.42101 | 0.42117 | 0.41374 | 0.32480 | 0.61186 | 0.91098 |
| #14 | `dev_bm25_qr` | BM25 + `qr v1` (`gemma-4-31b-it`) | 0.37099 | 0.37093 | 0.38050 | 0.29285 | 0.51649 | 0.80916 |
| #15 | `dev_bm25_raw` | BM25 + `raw` (chỉ turn hiện tại) | 0.18267 | 0.18270 | 0.18617 | 0.13583 | 0.27943 | 0.55607 |

> **Cải tiến nổi bật với `recor-qr-v2` (Prompt tách nhánh `T1` / `T2+`, `thinking_level=MINIMAL`):**
> - Trên **Dense** (`dev`): `dev_dense_qr_v2` đạt **`0.48019`** (**`+0.0217`** so với `v1` `0.45851`, `Recall@10` tăng `+3.45%`, `Recall@100` tăng `+2.02%` lên `93.81%`), cải thiện ở **9/11 domains** và toàn bộ nhóm lượt sâu `T2–T5+` (`T2 +0.0341`, `T3 +0.0338`, `T4 +0.0360`, `T5+ +0.0102`) trong khi giữ nguyên `T1` (`0.4548`).
> - Trên **Hybrid RRF** (`dev`): cấu hình sạch ties `dev_fuse_bm25_concat_dense_qr_v2_a0.4_k10` đạt **`0.53416`** (`Official = 0.53423`), tăng **`+0.0196`** so với `v1 a=0.4` (`0.51455`) và vượt **Official Baseline (`0.43787`) `+0.0963` (`+22.0%`)**; cấu hình chọn theo `#1 train11` (`a=0.35, k=10`, cũng sạch ties) đạt **`0.52796`** (`Official = 0.52807`, `Recall@100 = 94.58%`).
> - **Cải tiến mới nhất — Reranking (`mixedbread-ai/mxbai-rerank-large-v2`) & Fusion Stage 1 + Rerank trên toàn bộ 11 domains (`dev`, 858 turns):**
>   - Trên tập thử nghiệm nhanh 3 domains đại diện (`drones, law, economics`, 196 turns), `mxbai-rerank-large-v2` (`0.47828`) vượt rõ `BAAI/bge-reranker-v2-m3` (`0.45833`) và `Qwen/Qwen3-Reranker-0.6B` (`0.38585`).
>   - Khi chạy chính thức trên đủ **11 domains** (`top_k=100`, `max_length=1024`, query `recor-qr-v2`), `dev_rerank_mxbai_large_v2` đứng một mình đạt `0.51115` (`Official = 0.51235`), tăng mạnh ở `medicalsciences` (`+0.0560`), `law` (`+0.0494`), `psychology` (`+0.0108`) nhưng giảm ở `robotics` (`-0.0886`), `sustainable_living` (`-0.0739`), `hardware` (`-0.0515`).
>   - Khi **fuse lại Stage 1 với Rerank** qua Weighted RRF (`alpha=0.4, k_rrf=10`), **`dev_fuse_stage1_mxbai_a0.4_k10`** lập kỷ lục mới **`Macro nDCG@10 = 0.55479`** (`Official = 0.55480`, `MRR = 0.56381`, `nDCG@1 = 0.42048`, `Recall@10 = 0.72711`), tăng **`+0.02063`** so với Stage 1 (`0.53416`), vượt **Official Baseline (`0.43787`) `+0.1169` (`+26.7%`)**, cải thiện **8/11 domains** (nổi bật: `psychology +0.0531`, `law +0.0518`, `medicalsciences +0.0507`, `drones +0.0305`, `economics +0.0281`, `politics +0.0218`, `biology +0.0154`) và ổn định ở các lượt `T1` (`+0.0338`), `T2` (`+0.0181`), `T3` (`+0.0217`), `T5+` (`+0.0244`).
> - **Lưu ý kỹ thuật về `a0.5_k10` (QR `v1`) vs `a0.4` / `a0.35`:** Khi `alpha = 0.5`, có `271` cặp đồng điểm trong Top-10 giữa BM25 và Dense, khiến `pytrec_eval` (`0.51734`) và `scorer.py` (`0.52223`) chênh `0.0049` do khác thứ tự phá tie theo `doc_id`. Các cấu hình `a=0.35` và `a=0.4` của `v2`, cũng như `dev_fuse_stage1_mxbai_a0.4_k10`, đều hoàn toàn sạch ties (`pytrec_eval` và `scorer.py` gần như trùng khít, lệch `< 0.00012`).

---

## B. Tập `train` (Error Analysis, `recor-qr-v2` & Grid Search trên 11 domains, 2,113 turns)

- **Giai đoạn `recor-qr-v2` (Prompt mới tích hợp vào `src/reteco/query_processing/rewriter.py`):**
  - Nhánh đơn lẻ trên 11 domains (`2,113` turns):
    - `train11_dense_qr_v2`: `Macro nDCG@10 = 0.53378` (`Official = 0.53373`, `Recall@10 = 0.70213`, `Recall@100 = 0.93831`) — tăng **`+0.0417`** so với `train11_dense_qr` (`v1`: `0.4921`), cải thiện ở **11/11 domains**.
    - `train11_bm25_concat` (`0.45388`) vẫn vượt `train11_bm25_qr_v2` (`0.43540`), khẳng định nhánh BM25 tiếp tục giữ `concat` khi ghép Hybrid.
  - Grid Search Hybrid RRF (`train11_bm25_concat` + `train11_dense_qr_v2`, `alpha ∈ [0.15..0.50]`, `k ∈ {10, 20, 40, 60}`):
    - **#1:** `train11_fuse_bm25_concat_dense_qr_v2_a0.35_k10` → **`Macro nDCG@10 = 0.56661`** (`Official = 0.56655`, `Recall@10 = 0.73595`, `Recall@100 = 0.95308`, sạch ties).
    - **#2:** `a=0.30, k=10` → `Macro nDCG@10 = 0.56589` (`Recall@100 = 0.95270`).
    - **#3:** `a=0.40, k=10` → `Macro nDCG@10 = 0.56502` (`Recall@100 = 0.95153`).
    - *(Đối chứng ghép `train11_bm25_qr_v2 + train11_dense_qr_v2` chỉ đạt tối đa `0.5517`, thấp hơn `bm25_concat + dense_qr_v2` tới `-0.0149`.)*
- **Giai đoạn `recor-qr-v1` (mốc so sánh trước nâng cấp):**
  - `train11_bm25_concat` + `train11_dense_qr` (`0.4921`):
    - #1: `a0.5_k10` → `0.55007` (`Official = 0.55114`, `Recall@10 = 0.72200`)
    - #2: `a0.4_k10` → `0.54983` (`Official = 0.54973`, `Recall@10 = 0.72711`)

---

## C. Cranfield (1,400 docs, 225 queries — Đánh giá tách biệt)

| Hạng | Run ID | `MAP` | `Rprec` | Full-set `P / R / F1` | Ngưỡng sweep (`thr`) | Sweep `P / R / Best F1` (`avg_ret`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **#1** | **`cranfield_dense_voyage-4-large`** | **0.43562** | **0.41022** | `0.00512 / 1.00000 / 0.01015` *(1,400)* | `0.505922` | `0.36447 / 0.47199 / 0.34826` *(10.58)* |
| #2 | `cranfield_hybrid_a0.3` (`k=60`) | 0.40935 | 0.39427 | `0.00512 / 1.00000 / 0.01015` *(1,400)* | `0.014037` | `0.37550 / 0.44819 /` **`0.36306`** *(6.52)* |
| #3 | `cranfield_hybrid_a0.5_k10` | 0.39316 | 0.38762 | `0.00512 / 1.00000 / 0.01015` *(1,400)* | `0.050319` | `0.38470 / 0.42112 / 0.35513` *(5.97)* |
| #4 | `cranfield_hybrid` (`a=0.5, k=60`) | 0.38645 | 0.38928 | `0.00512 / 1.00000 / 0.01015` *(1,400)* | `0.014037` | `0.36749 / 0.40933 / 0.33890` *(5.92)* |
| #5 | `cranfield_bm25` (Baseline) | 0.25566 | 0.23915 | `0.00769 / 0.96227 / 0.01517` *(`positive_only`, 968.72)* | — | `— / — / 0.20059` |

> **Lưu ý:** `Full-set P / R / F1` là kết quả không cắt ngưỡng (`score_threshold=null`); `Sweep` là kết quả tại ngưỡng tối ưu `F1` trong `best_threshold_sweep` (`logs/experiments.jsonl`). Riêng `cranfield_bm25` trong log chạy với `positive_only=true` nên chưa lưu kèm `thr`, `P`, `R` của điểm sweep `0.20059`.

---

## D. Bước tiếp theo (Reranking mở rộng & Báo cáo CS419)

- **Đã hoàn tất** Rerank Top-100 toàn bộ 11 domains với `mixedbread-ai/mxbai-rerank-large-v2` (`dev_rerank_mxbai_large_v2`) và Stage 1 + Rerank Fusion (`dev_fuse_stage1_mxbai_a0.4_k10`, `Macro nDCG@10 = 0.55479`), đồng thời cập nhật `reports/analysis/analysis_report.md` và `reports/retrieval_results/retrieval_eda_report.md`.
- **Nếu mở rộng thêm (tùy chọn):**
  - Chạy thêm rerank trên `dev_fuse_bm25_concat_dense_qr_v2_a0.35_k10` (`Recall@100 = 94.58%`) hoặc đối chứng với `BAAI/bge-reranker-v2-m3` / `Qwen/Qwen3-Reranker-4B` trên đủ 11 domains.
  - Chạy `uv run reteco cranfield rerank --run cranfield_dense_voyage-4-large --rerank-top-k 100` để hoàn thiện cột Rerank trên Cranfield.
  - Tái sinh biểu đồ PNG trong `reports/retrieval_results/figures/` nếu muốn đưa trực tiếp các cột Rerank / Fusion vào slide CS419.

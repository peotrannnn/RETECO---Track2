# RETECO Track 2 (RECOR) — Báo Cáo Tổng Hợp & So Sánh Baseline

Nguồn dữ liệu: `logs/experiments.jsonl` và `reports/analysis/analysis_report.md` (cập nhật `2026-12-14`).

> **Official Baseline của RETECO:** **`dev_bm25_concat`** — Lucene BM25 (`k1=0.9, b=0.4`, analyzer `lucene_english_porter_stopwords`, `top_k=1000`), query nối lịch sử hội thoại + lượt hiện tại trên đủ **11 domains** của tập `dev` (`858` turns).
> - `Macro nDCG@10 (pytrec_eval)` = **`0.43787`**
> - `Official Scorer nDCG@10 (scorer.py)` = **`0.43876`**

---

## A. Tập `dev` (11 domains, 858 turns — Kết quả chính thức)

| Hạng | Run ID | Chiến lược | `Macro nDCG@10` | `Official nDCG@10` | `MRR` | `MAP@10` | `Recall@10` | `Recall@100` |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | **`dev_fuse_bm25_concat_dense_qr_a0.5_k10`** | Hybrid RRF (`a=0.5, k=10`, tune 11d `train`) | **0.51734** | **0.52224** | **0.51065** | **0.41897** | 0.70667 | 0.94318 |
| #2 | `dev_fuse_bm25_concat_dense_qr_a0.4_k10` | Hybrid RRF (`a=0.4, k=10`, sạch ties) | 0.51464 | 0.51452 | 0.50628 | 0.41600 | **0.70732** | 0.94267 |
| #3 | `dev_fuse_bm25_concat_dense_qr_a0.35_k10` | Hybrid RRF (`a=0.35, k=10`, tune 3d `train`) | 0.51028 | 0.51018 | 0.50135 | 0.41122 | 0.70475 | 0.94576 |
| #4 | `dev_fuse_bm25_concat_dense_qr_a0.3_k60` | Hybrid RRF (`a=0.3, k=60`, chưa tune) | 0.50228 | 0.50228 | 0.49821 | 0.40637 | 0.68561 | **0.94631** |
| #5 | `dev_dense_qr` | Dense `voyage-4-large` + QR `gemma-4-31b-it` | 0.45850 | 0.45921 | 0.45579 | 0.36434 | 0.63686 | 0.91785 |
| **#6** | **`dev_bm25_concat`** | **Official Baseline: BM25 + `concat`** | **0.43787** | **0.43876** | 0.46231 | 0.36131 | 0.56307 | 0.82171 |
| #7 | `dev_fuse_bm25_concat_bm25_qr_a0.6_k60` | BM25 RRF (`concat` + `qr`, `a=0.6, k=60`) | 0.43376 | 0.43375 | — | — | 0.57883 | 0.86794 |
| #8 | `dev_dense_concat` | Dense `voyage-4-large` + `concat` | 0.42077 | 0.42115 | 0.41340 | 0.32460 | 0.61146 | 0.91098 |
| #9 | `dev_bm25_qr` | BM25 + `qr` (`gemma-4-31b-it`) | 0.37099 | 0.37093 | 0.38050 | 0.29285 | 0.51649 | 0.80916 |
| #10 | `dev_bm25_raw` | BM25 + `raw` (chỉ turn hiện tại) | 0.18267 | 0.18270 | 0.18617 | 0.13583 | 0.27943 | 0.55607 |

> **Lưu ý kỹ thuật về `a0.5_k10` vs `a0.4_k10`:** Khi `alpha = 0.5`, có `271` cặp đồng điểm trong Top-10 giữa BM25 và Dense, khiến `pytrec_eval` (`0.51734`) và `scorer.py` (`0.52224`) chênh `0.0049` do khác thứ tự phá tie theo `doc_id`. Trong khi đó `a0.4_k10` gần như không có nhiễu đồng điểm (`0.51464` vs `0.51452`).

---

## B. Tập `train` (Grid Search trên 11 domains, 2,113 turns)

- **`train11_bm25_concat`** + **`train11_dense_qr`** (`0.4921`):
  - **#1:** `fuse_train11_bm25_concat_train11_dense_qr_a0.5_k10` → `Macro nDCG@10 = 0.55007` (`Official = 0.55114`), `Recall@10 = 0.72200`
  - **#2:** `fuse_train11_bm25_concat_train11_dense_qr_a0.4_k10` → `Macro nDCG@10 = 0.54983` (`Official = 0.54973`), `Recall@10 = 0.72711`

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

## D. Bước tiếp theo (dành cho phần Reranking)

- Chạy **Cross-Encoder Reranker (`BAAI/bge-reranker-v2-m3`)** trên GPU với Top-100 của `dev_fuse_bm25_concat_dense_qr_a0.5_k10` (hoặc `a0.4_k10`), tận dụng `Recall@100 ≈ 94.3%`.
- Báo cáo trực quan & EDA chi tiết đã xuất tại `reports/eda/retrieval_results/retrieval_eda_report.md` kèm 4 biểu đồ trong `reports/eda/retrieval_results/figures/`.

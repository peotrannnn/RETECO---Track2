# Retrieval & Evaluation EDA Report — RETECO Track 2 (RECOR)

Báo cáo phân tích định lượng và trực quan hóa kết quả thực nghiệm trên tập **`dev`** (11 domains, 858 turns) và quá trình tinh chỉnh trên tập **`train`** (11 domains, 2,113 turns), tổng hợp từ `reports/analysis/analysis_report.md` và `logs/experiments.jsonl`.

---

## 1. So sánh tổng hợp các cấu hình trên `dev` (11 domains, 858 turns)

![Overall Dev Comparison](figures/fig1_dev_overall_comparison.png)

| Run ID | Query Mode | `Macro nDCG@10` | `Official nDCG@10` | `MAP@10` | `Recall@10` | `Recall@100` | `MRR` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev_bm25_raw` | `raw` | 0.1827 | 0.1827 | 0.1358 | 0.2794 | 0.5561 | 0.1862 |
| `dev_bm25_qr` | `qr` | 0.3710 | 0.3709 | 0.2928 | 0.5165 | 0.8092 | 0.3805 |
| `dev_dense_concat` | `concat` | 0.4208 | 0.4212 | 0.3246 | 0.6115 | 0.9110 | 0.4134 |
| **`dev_bm25_concat` (Official Baseline)** | `concat` | **0.4379** | **0.4388** | 0.3613 | 0.5631 | 0.8217 | 0.4623 |
| `dev_dense_qr` | `qr` | 0.4585 | 0.4592 | 0.3643 | 0.6369 | 0.9179 | 0.4558 |
| `dev_fuse_bm25_concat_dense_qr_a0.4_k10` | Hybrid | **0.5146** | **0.5145** | 0.4160 | **0.7073** | 0.9427 | 0.5063 |
| **`dev_fuse_bm25_concat_dense_qr_a0.5_k10`** | Hybrid | **0.5173** | **0.5222** | **0.4190** | 0.7067 | **0.9432** | **0.5107** |

### Phát hiện cốt lõi
1. **Tác động trái ngược của Query Mode lên BM25 vs. Dense:**
   - Trên **BM25**, `concat` (`0.4379`) vượt `qr` (`0.3710`) **+0.0669** vì BM25 cần giữ nguyên từ khóa gốc trong lịch sử hội thoại.
   - Trên **Dense**, **`qr` (`0.4585`) vượt `concat` (`0.4208`) +0.0377**, vì Dense embedding hoạt động tốt nhất khi câu truy vấn cô đọng, sạch nhiễu hội thoại và đã giải quyết đại từ.
2. **Sức mạnh cộng hưởng của Hybrid (`BM25 concat` + `Dense qr`):**
   - Kết hợp 2 nhánh bổ trợ này giúp **`dev_fuse_bm25_concat_dense_qr_a0.5_k10`** đạt **`0.5173`** (`Official nDCG@10 = 0.5222`), vượt Official Baseline **+19.0%** và đẩy `Recall@100` lên **`94.32%`**.

---

## 2. Phân rã hiệu năng theo 11 Domains (`dev`)

![Per-Domain Heatmap](figures/fig2_dev_per_domain_heatmap.png)

- **Nhóm BRIGHT / Kỹ thuật nặng từ khóa (`biology`, `earth_science`, `psychology`, `robotics`, `sustainable_living`):** BM25 (`concat`) rất mạnh (`0.5123`–`0.6264`). Khi kết hợp Hybrid, điểm đều tăng vượt mốc đơn lẻ (ví dụ `biology` đạt **`0.6798`**, `earth_science` đạt **`0.6507`**).
- **Nhóm StackExchange / Suy luận ngữ nghĩa (`medicalsciences`, `politics`, `drones`, `law`, `hardware`):** Dense (`qr`) vượt trội hoàn toàn so với BM25 (ví dụ `medicalsciences` nhảy từ `0.1730` lên **`0.5300`**, `politics` từ `0.3219` lên **`0.4952`**).
- **Lưu ý về trọng số `alpha`:** Ở `medicalsciences` và `politics`, `a0.4_k10` (`0.4010`, `0.4626`) giữ điểm tốt hơn `a0.5_k10` (`0.3339`, `0.4232`) vì giảm ảnh hưởng của nhánh BM25 yếu trên 2 domain này.

---

## 3. Phân rã theo Độ sâu Lượt thoại (`T1` → `T5+`)

![Turn Depth Comparison](figures/fig3_dev_turn_depth.png)

- **`dev_bm25_raw` tụt dốc mạnh** từ `T1` (`0.2613`) xuống `T5+` (`0.1144`) do thiếu ngữ cảnh hội thoại.
- **Ở lượt đầu `T1`:** `dev_dense_qr` (`0.4548`) và `dev_fuse_a0.4_k10` (`0.4562`) vượt xa `dev_bm25_concat` (`0.2613`) nhờ khả năng mở rộng thuật ngữ và khớp ngữ nghĩa.
- **Ở các lượt sâu (`T2`–`T5+`):** Hybrid duy trì phong độ rất cao và ổn định (`0.5213`–`0.5666` ở `a0.5_k10`), vượt trội mọi mô hình đơn lẻ.

---

## 4. Quá trình Grid Search RRF trên `train` (11 domains, 2,113 turns)

![Train 11-Domain RRF Grid Search](figures/fig4_train11_rrf_gridsearch.png)

- Việc giảm `k_rrf` từ mặc định `60` xuống **`10`** giúp tăng mạnh trọng số cho các tài liệu đứng top đầu, cải thiện `Macro nDCG@10` từ `0.5307` lên **`0.5501`** (`Official = 0.5511`) trên `train11`.
- Hai cấu hình dẫn đầu trên `train11` là **`(alpha=0.5, k_rrf=10)`** (`0.5501`) và **`(alpha=0.4, k_rrf=10)`** (`0.5498`), cả hai đều giữ nguyên thứ hạng dẫn đầu khi chuyển sang `dev`.

---

## 5. Tóm tắt Error Analysis (`reports/analysis/analysis_report.md`)

- **Best Cases (`delta = +1.0000`):**
  - `hardware / ex_10266_turn_2` (T2): `BM25 (concat)` đạt `0.0000` vì nhiễu từ lịch sử về "SATA SSD", trong khi `qr` làm rõ ngữ cảnh *"NVMe SSD vs SATA SSD for software code build times"*, giúp `Dense (qr)` và `Hybrid` đưa `gold_doc` lên **Rank 1 (`nDCG@10 = 1.0000`)**.
  - `politics / ex_90729_turn_2` (T2): Câu hỏi đời thường *"take them to court"* không trùng từ khóa với tài liệu pháp lý; `qr` chuyển thành *"legally sue ... breach of contract"*, giúp `Dense (qr)` và `Hybrid` đạt **Rank 1 (`nDCG@10 = 1.0000`)**.
- **Worst Cases (`delta = -0.6667`):**
  - `earth_science / 9_turn_6` (T6) & `law / ex_111150_turn_2` (T2): Khi `BM25 (concat)` đã tìm đúng `gold_doc` ở **Rank 1**, nhưng `Dense (qr)` không đưa `gold_doc` vào top đầu, nên RRF bị kéo xuống Rank 3–4 (hoặc trượt Top-10 ở `a0.4`). Đây là cơ hội trực tiếp cho bước **Cross-Encoder Reranker** tiếp theo.

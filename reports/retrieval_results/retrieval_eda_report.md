# Retrieval & Evaluation EDA Report — RETECO Track 2 (RECOR)

Báo cáo phân tích định lượng và trực quan hóa kết quả thực nghiệm trên tập **`dev`** (11 domains, 858 turns) và quá trình nâng cấp Query Rewriting **`recor-qr-v2`** + Grid Search RRF trên tập **`train`** (11 domains, 2,113 turns), tổng hợp từ [`reports/analysis/analysis_report.md`](../analysis/analysis_report.md) và [`logs/experiments.jsonl`](../../logs/experiments.jsonl) *(cập nhật `2026-12-17`, tái sinh biểu đồ qua `uv run python scripts/eda/plot_retrieval_results.py`)*.

---

## 1. So sánh tổng hợp các cấu hình trên `dev` (11 domains, 858 turns)

![Overall Dev Comparison](figures/fig1_dev_overall_comparison.png)

| Run ID | Query Mode | `Macro nDCG@10` | `Official nDCG@10` | `MAP@10` | `Recall@10` | `Recall@100` | `MRR` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev_bm25_raw` | `raw` | 0.1827 | 0.1827 | 0.1358 | 0.2794 | 0.5561 | 0.1862 |
| `dev_bm25_qr` | `qr v1` | 0.3710 | 0.3709 | 0.2928 | 0.5165 | 0.8092 | 0.3805 |
| `dev_dense_concat` | `concat` | 0.4210 | 0.4212 | 0.3248 | 0.6119 | 0.9110 | 0.4137 |
| **`dev_bm25_concat` (Official Baseline)** | `concat` | **0.4379** | **0.4388** | 0.3613 | 0.5631 | 0.8217 | 0.4623 |
| `dev_dense_qr` | `qr v1` | 0.4585 | 0.4592 | 0.3644 | 0.6369 | 0.9179 | 0.4558 |
| **`dev_dense_qr_v2`** | **`qr v2`** | **0.4802** | **0.4808** | 0.3812 | 0.6713 | 0.9381 | 0.4747 |
| `dev_fuse_bm25_concat_dense_qr_a0.4_k10` | Hybrid `v1` | 0.5146 | 0.5144 | 0.4158 | 0.7073 | 0.9427 | 0.5063 |
| `dev_fuse_bm25_concat_dense_qr_a0.5_k10` | Hybrid `v1` | 0.5173 | 0.5222 | 0.4190 | 0.7067 | 0.9432 | 0.5107 |
| `dev_fuse_bm25_concat_dense_qr_v2_a0.35_k10` | Hybrid `v2` (`#1 train11`) | 0.5280 | 0.5281 | 0.4304 | 0.7095 | **0.9458** | 0.5310 |
| **`dev_fuse_bm25_concat_dense_qr_v2_a0.4_k10`** | **Hybrid `v2` (`#1 dev`)** | **0.5342** | **0.5342** | **0.4386** | **0.7109** | 0.9448 | **0.5371** |

### Phát hiện cốt lõi
1. **Tác động trái ngược của Query Mode lên BM25 vs. Dense:**
   - Trên **BM25**, `concat` (`0.4379` trên `dev`, `0.4539` trên `train11`) luôn vượt `qr` (`0.3710` `v1` trên `dev`; `0.4354` `v2` trên `train11`) vì BM25 hưởng lợi từ việc giữ nguyên toàn bộ từ khóa gốc trong lịch sử hội thoại.
   - Trên **Dense**, **`qr v2` (`0.4802`) vượt `qr v1` (`0.4585`) `+0.0217` và vượt `concat` (`0.4210`) `+0.0592`**, đồng thời đẩy `Recall@10` lên **`67.13%`** (`+3.45%`) và `Recall@100` lên **`93.81%`** (`+2.02%`).
2. **Sức mạnh cộng hưởng của Hybrid (`BM25 concat` + `Dense qr v2`):**
   - Kết hợp 2 nhánh bổ trợ này giúp **`dev_fuse_bm25_concat_dense_qr_v2_a0.4_k10`** đạt **`0.5342`** (`Official nDCG@10 = 0.5342`, `MRR = 0.5371`), tăng **`+0.0196`** so với `v1 a=0.4` (`0.5146`), vượt Official Baseline **`+0.0963` (`+22.0%`)**, và hoàn toàn sạch ties (`pytrec_eval ≈ scorer.py`).
   - Cấu hình chọn theo `#1 train11` (`a=0.35, k=10`, sạch ties) đạt **`0.5280`** với `Recall@100` cao nhất đạt **`94.58%`**, tạo nguồn ứng viên rất mạnh cho bước Cross-Encoder Reranking.

---

## 2. Phân rã hiệu năng theo 11 Domains (`dev`)

![Per-Domain Heatmap](figures/fig2_dev_per_domain_heatmap.png)

- **Nhóm BRIGHT / Kỹ thuật giàu từ khóa (`biology`, `earth_science`, `economics`, `psychology`, `robotics`, `sustainable_living`):** BM25 (`concat`) rất mạnh (`0.4739`–`0.6264`). Khi nâng cấp lên **`Dense qr v2`** và kết hợp **Hybrid `v2` (`a=0.4`)**, điểm tăng bứt phá ở gần như toàn bộ nhóm này: `biology` **`0.679`**, `earth_science` **`0.659`** (`+0.045` vs `v1 a=0.4`), `sustainable_living` **`0.621`**, `psychology` **`0.622`**, `economics` **`0.596`** (`+0.063`), `robotics` **`0.574`** (`+0.048`).
- **Nhóm StackExchange / Suy luận ngữ nghĩa (`medicalsciences`, `politics`, `drones`, `law`, `hardware`):** Dense vượt trội BM25 (ví dụ `medicalsciences`: `0.530`/`0.461` vs BM25 `0.173`; `politics`: `Dense qr v2` đạt **`0.516`** vs BM25 `0.322`). Trên `drones` (`0.437`) và `hardware` (`0.423`), Hybrid `v2` (`a=0.4`) tiếp tục lập đỉnh mới.
- **Lưu ý độ nhạy trọng số `alpha`:** Ở 2 domain mà BM25 yếu hẳn (`medicalsciences`, `politics`), `Hybrid v2 (a=0.35)` (`0.413`, `0.481`) giữ điểm tốt hơn `a=0.4` (`0.386`, `0.481`) vì giảm tỷ trọng của nhánh BM25.

---

## 3. Phân rã theo Độ sâu Lượt thoại (`T1` → `T5+`)

![Turn Depth Comparison](figures/fig3_dev_turn_depth.png)

- **`dev_bm25_raw` tụt dốc mạnh** từ `T1` (`0.2613`) xuống `T5+` (`0.1144`) do mất ngữ cảnh hội thoại.
- **Ở lượt đầu `T1`:** `recor-qr-v2` giữ nguyên nhánh prompt `recor-qr-v1` nên bảo toàn trọn vẹn lợi thế mở rộng thuật ngữ khoa học (`Dense = 0.4548`, `Hybrid v2 a=0.35 = 0.4629` vs `BM25 concat = 0.2613`).
- **Ở các lượt nối tiếp (`T2`–`T5+`):** Prompt `T2+` mới (1 câu định lượng 20–35 từ, giữ 3–6 thực thể neo từ cả `Q` và `A` trước đó + 2-shot) giúp **`Dense (qr v2)` tăng đều trên mọi độ sâu** (`T2: 0.4564 → 0.4905`, `T3: 0.4545 → 0.4884`, `T4: 0.4777 → 0.5137`, `T5+: 0.4347 → 0.4449`), kéo **`Hybrid v2 (a=0.4, k=10)`** giữ ổn định **`0.5680–0.5719`** xuyên suốt `T2–T4` và `0.4776` ở `T5+`.

---

## 4. Quá trình Grid Search RRF trên `train` (11 domains, 2,113 turns)

![Train 11-Domain RRF Grid Search](figures/fig4_train11_rrf_gridsearch.png)

- Sau khi nâng cấp Dense từ `v1` (`0.4921`) lên **`train11_dense_qr_v2`** (**`0.5338`**, tăng trên **11/11 domains**), toàn bộ bề mặt Grid Search RRF (`BM25 concat + Dense qr v2`) dịch chuyển mạnh lên cao và tạo đỉnh rõ rệt tại **`k = 10`**.
- Do nhánh Dense `v2` mạnh hơn đáng kể, trọng số tối ưu trên `train11` dịch từ `alpha = 0.50` (`v1`: `0.5501`) về **`alpha = 0.35, k = 10`** (**`0.5666`**, sạch ties), kế tiếp sát nút là `alpha = 0.30, k = 10` (`0.5656`) và `alpha = 0.40, k = 10` (`0.5653`).
- Thử nghiệm đối chứng ghép `train11_bm25_qr_v2 + train11_dense_qr_v2` chỉ đạt tối đa `0.5517`, thấp hơn `bm25_concat + dense_qr_v2` tới `-0.0149`.

---

## 5. Tóm tắt Error Analysis (`reports/analysis/analysis_report.md`)

- **Best Cases (`delta = +1.0000` so với Baseline `dev_bm25_concat`):**
  - `biology / 5_turn_2` (T2): `BM25 (concat)` đạt `0.0000` vì ngập từ khóa chung *"twin"* từ lịch sử, trong khi `recor-qr-v2` xác định rõ thuật ngữ *"superfecundation in fraternal dizygotic twins ... two different fathers"*, giúp `Dense (qr v2)` và `Hybrid v2` đưa `gold_doc` (`Superfecundation_0.txt`) lên **Rank 1 (`nDCG@10 = 1.0000`)**.
  - `hardware / ex_10266_turn_2` (T2): `BM25 (concat)` đạt `0.0000` do nhiễu từ lịch sử về *"SATA SSD"*, trong khi `recor-qr-v2` làm rõ ngữ cảnh *"NVMe SSD instead of SATA SSD improve code build speeds, or is CPU the primary bottleneck"*, đưa `gold_doc` lên **Rank 1 (`nDCG@10 = 1.0000`)**.
- **Worst Cases (cơ hội cho Cross-Encoder Reranking):**
  - `earth_science / 1_turn_6` (T6, `delta = -0.7109`): `BM25 (concat)` tìm đúng `gold_doc` (`Tropical_cyclone1.txt`) ở **Rank 1**, nhưng nhánh Dense ưu tiên các đoạn fan-wiki tương tự hơn nên RRF kéo tụt hạng tài liệu gốc. Vì `Recall@100` của Hybrid `v2` đã đạt **`94.48–94.58%`**, bước **Cross-Encoder Reranker (`BAAI/bge-reranker-v2-m3`)** có dư địa lớn để phục hồi trực tiếp các ca này.

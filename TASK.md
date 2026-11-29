# TASK

# Thông tin Dự án: RETECO – SemEval 2027 (Track 2: RECOR)

## 1. Tổng quan (Overview)

- **Dataset (Hugging Face):** `DataScience-UIBK/RETECO-SemEval2027`
- **Starter Kit (GitHub upstream):** `DataScienceUIBK/RETECO` (nhánh `main`, thư mục `RETECO/starter_kit`)
- **Mã nguồn hiện tại trong repo:** Baseline official và công cụ đánh giá cho **Sub-track 2a** nằm tại `src/reteco/starter_kit/official_baseline.py` và `src/reteco/utilities/` (`scorer.py`, `format_checker.py`, `ir_metrics.py`). Phần sinh câu trả lời và chấm LLM Judge cho **2b/2c** chưa được triển khai sẵn.
- **Yêu cầu về tính tái lập (Reproducibility):** Cần lưu trữ đầy đủ thông tin về phiên bản mô hình (model versions), prompts, các bước tiền xử lý (preprocessing), cấu hình đánh chỉ mục (indexing configuration), random seeds và ngày gọi API (API dates). Đây là các thông tin bắt buộc để viết bài báo hệ thống (SemEval system paper).

---

## 2. Dữ liệu (Data)

### Tổng quan tập Train & Dev

Bộ dữ liệu **RECOR** kết hợp ngữ cảnh hội thoại nhiều lượt (multi-turn context) với việc đánh giá độ liên quan của đoạn văn bản dựa trên suy luận (reasoning-dependent passage relevance).

- **Quy mô:** Gồm **11 lĩnh vực (domains)** (6 lĩnh vực từ bộ dữ liệu BRIGHT và 5 lĩnh vực từ StackExchange) với tổng cộng **507,141** tài liệu (documents).

| Track | Thành phần | Tập Train | Tập Dev |
| --- | --- | --- | --- |
| **2 · RECOR** | Số hội thoại (Conversations) | 496 | 211 |
| **2 · RECOR** | Số lượt thoại mục tiêu (Target turns) | 2,113 | 858 |
- **Tập đánh giá ẩn (Held-out evaluation set):** Khoảng **200** lượt thoại mục tiêu (target turns) của Track 2, được phân tầng đều (stratified) trên toàn bộ 11 lĩnh vực của RECOR.

### Định dạng file cốt lõi (Core Formats)

Dữ liệu sử dụng định dạng JSON/JSONL và file đánh giá `qrels` theo chuẩn TREC. Ngoại trừ kho văn bản (`documents.jsonl`) dùng chung cho cả hai tập, mỗi file dưới đây đều có riêng cho từng lĩnh vực và từng tập dữ liệu với hậu tố `_train` hoặc `_dev`:

| Tên File | Các trường dữ liệu (Fields) | Mục đích sử dụng |
| --- | --- | --- |
| `documents.jsonl` | `doc_id`, `content` | Kho dữ liệu truy xuất (dùng chung cho cả train và dev) |
| `benchmark_*.json` | `id`, `task`, `turns` (`turn_id`, `query`, `answer`, `conversation_history`, `gold_doc_ids`), `metadata` | Dữ liệu chính cho Sub-tracks 2a, 2b, 2c |
| `qrels_*.txt` | `topic id`, `0`, `document id`, `relevance` | Chấm điểm cục bộ (Local scoring) |
| `split_manifest.json` | `seed`, `per-domain counts`, `ID lists`, `provenance` | Tái lập lại cách chia tập dữ liệu (Reproducing the split) |

---

## 3. Cấu trúc thư mục & Dữ liệu mẫu (Samples)

### Dữ liệu cần dùng theo từng Sub-track

| Sub-track | Nhiệm vụ truy xuất / sinh văn bản | File dữ liệu cần dùng |
| --- | --- | --- |
| **2a: Conversational retrieval** | Truy xuất tài liệu cho từng lượt thoại mục tiêu của cuộc hội thoại | `benchmark_*.json` + `qrels_*.txt` |
| **2b: Gold-passage generation** | Sinh câu trả lời dựa trên các đoạn văn bản chuẩn được cung cấp sẵn | `benchmark_*.json` |
| **2c: Full conversational RAG** | Kết hợp truy xuất tài liệu và sinh câu trả lời cho từng lượt thoại | `benchmark_*.json` + `qrels_*.txt` |

### Cấu trúc cây thư mục

```
reteco_data/
  track2_recor/<domain>/
    documents.jsonl            # Kho dữ liệu đầy đủ: {doc_id, content}
    benchmark_train.json       # Dữ liệu hội thoại: turns, history, gold_doc_ids
    benchmark_dev.json
    qrels_train.txt            # Nhãn đánh giá cho 2a/2c — qid = <conv_id>_turn_<turn_id>
    qrels_dev.txt
  split_manifest.json          # Thông tin seed, số lượng theo từng domain, danh sách ID, nguồn gốc

src/reteco/
  starter_kit/
    official_baseline.py       # Baseline official cho Sub-track 2a (Lucene BM25 + pytrec_eval)
  utilities/
    scorer.py                  # Chấm điểm cục bộ nDCG@10 theo turn
    format_checker.py          # Kiểm tra định dạng file run TREC 6 cột
    ir_metrics.py              # Các hàm tính metric IR
```

### Mẫu định dạng file dữ liệu

**1. File `reteco_data/track2_recor/<domain>/benchmark_{train,dev}.json` (Sub-tracks 2a/2b/2c):**

```json
{
  "id": "ex_3025",
  "task": "drones",
  "original_query": "...",
  "original_answer": "...",
  "turns": [
    {
      "turn_id": 1,
      "query": "In FPV drone motors, why is lubrication only ...",
      "answer": "...",
      "conversation_history": "No previous conversation.",
      "subquestion_reasoning": "...",
      "gold_doc_ids": ["drones_ex_3025_doc_0", "..."]
    }
  ],
  "metadata": {
    "num_turns": 4,
    "gold_doc_count": 11,
    "source": "annotated_data"
  }
}
```

**2. File `qrels_*.txt` (Chuẩn TREC 4 cột, độ liên quan nhị phân, phân cách bằng dấu Tab):**

```
# Định dạng ID: <conversation_id>_turn_<turn_id>
ex_3025_turn_1  0   drones_ex_3025_doc_0    1
```

---

## 4. Đánh giá (Evaluation)

- **Chỉ số xếp hạng chính thức (Official ranking metric):** `nDCG@10` (tính ở cấp độ lượt thoại – Turn-level).

### Tổng quan đánh giá 3 Sub-track

| Sub-track | Chỉ số xếp hạng chính thức | Báo cáo / Chẩn đoán bổ sung |
| --- | --- | --- |
| **2a: Conversational retrieval** | Turn-level `nDCG@10` | Phân tích theo độ sâu lượt thoại & từng lĩnh vực |
| **2b: Gold-passage generation** | — *(Không xếp hạng bằng [nDCG@10](mailto:nDCG@10))* | 5 tiêu chí đánh giá từ LLM Judge |
| **2c: Full conversational RAG** | Turn-level `nDCG@10` | 5 tiêu chí đánh giá từ LLM Judge |

### Chi tiết nhiệm vụ & chỉ số từng Sub-track

1. **Sub-track 2a – Conversational retrieval (Truy xuất hội thoại):**
    - **Nhiệm vụ:** Tìm kiếm các đoạn văn bản (passages) liên quan nhất từ kho dữ liệu dựa trên ngữ cảnh hội thoại hiện tại (tại lượt thoại mục tiêu – target turn).
    - **Chỉ số chính:** `nDCG@10` cho từng lượt thoại mục tiêu (turn-level `nDCG@10`).
    - **Chẩn đoán bổ sung:** Tính điểm theo từng độ sâu lượt thoại ($T_1, T_2, T_3, T_4, T_5+$) để đánh giá khả năng duy trì ngữ cảnh dài của hệ thống, đi kèm các chỉ số `MAP@10`, `Recall@10`, `MRR` và phân tích theo từng domain.
2. **Sub-track 2b – Gold-passage generation (Sinh văn bản từ đoạn thông tin chuẩn):**
    - **Nhiệm vụ:** Sinh câu trả lời cho người dùng dựa trên lượt thoại mục tiêu và các đoạn văn bản chuẩn (`gold passages`) được BTC cung cấp sẵn.
    - **Chỉ số chính:** Đánh giá tự động bằng LLM Judge (GPT-4o) theo 5 tiêu chí độc lập (không xếp hạng bằng `nDCG@10`).
3. **Sub-track 2c – Full conversational RAG (RAG hội thoại toàn diện):**
    - **Nhiệm vụ:** Kết hợp cả 2 bước: Truy xuất thông tin từ kho dữ liệu $\rightarrow$ lấy **Top-5** đoạn văn bản truy xuất được để sinh câu trả lời.
    - **Chỉ số đánh giá:**
        - *Xếp hạng trên Leaderboard (Chỉ số chính):* Dựa trên `nDCG@10` của phần truy xuất.
        - *Chất lượng câu trả lời (Chỉ số phụ):* Đánh giá bằng LLM Judge theo 5 tiêu chí độc lập.

### 5 Tiêu chí đánh giá chất lượng mô hình sinh (Sub-track 2b & 2c)

Mỗi câu trả lời được mô hình tạo ra sẽ được hệ thống giám khảo tự động (**GPT-4o**) chấm trên thang điểm Likert từ **1–5** theo 5 khía cạnh riêng biệt (sau đó quy đổi về thang **0–1**):

| Tiêu chí | Câu hỏi kiểm tra đánh giá |
| --- | --- |
| **Correctness** *(Độ chính xác)* | Các thông tin/sự thật được đưa ra trong câu trả lời có chính xác không? |
| **Completeness** *(Độ đầy đủ)* | Câu trả lời có đáp ứng trọn vẹn thông tin mà lượt thoại đó yêu cầu không? |
| **Relevance** *(Độ liên quan)* | Câu trả lời có giải quyết trực tiếp nhu cầu hiện tại của người dùng không? |
| **Conversational coherence** *(Độ mạch lạc)* | Câu trả lời có ăn khớp và tự nhiên với các lượt hội thoại trước đó không? |
| **Faithfulness** *(Độ trung thực / Bám sát ngữ cảnh)* | Các khẳng định trong câu trả lời có được hỗ trợ bởi các đoạn văn bản được cung cấp/truy xuất không (không bị “ảo giác” / hallucination)? |

### Quy cách tính điểm tổng hợp

- **Trung bình vĩ mô (Macro-average):** Điểm `nDCG@10` chính thức của Sub-track 2a và 2c được tính bằng cách lấy trung bình `nDCG@10` của các lượt thoại trong từng lĩnh vực, sau đó lấy trung bình cộng trên toàn bộ **11 lĩnh vực**.
- **Không gộp chung điểm:** Hệ thống không cộng gộp điểm truy xuất và điểm sinh văn bản thành một con số duy nhất. Điểm truy xuất (`nDCG@10`) quyết định thứ hạng chính thức, còn 5 chỉ số chất lượng sinh văn bản được báo cáo độc lập đi kèm.

---

## 5. Quy cách nộp bài & Xử lý kết quả (Submission Rules)

### Định dạng file nộp

- **Phần Truy xuất (Retrieval runs – Sub-track 2a & 2c):**
    - Sử dụng định dạng chuẩn TREC 6 cột:
        
        ```
        query_id Q0 document_id rank score run_id
        ```
        
    - Định dạng `query_id` (Topic ID) cho cả 2a và 2c là: `<conversation_id>_turn_<turn_id>` (ví dụ: `ex_3025_turn_1`).
- **Phần Sinh văn bản (Generation output – Sub-track 2b & 2c):**
    - File **JSONL** (mã hóa UTF-8) chứa `turn_id` mục tiêu và `answer`.
    - Schema chuẩn và file nộp mẫu (sample submissions) trên nền tảng thi đấu sẽ được BTC công bố trước giai đoạn đánh giá chính thức.

### Các quy tắc chấm điểm & ràng buộc

- **Không nộp bài = Không xếp hạng:** Nếu không nộp kết quả cho một sub-track nào đó, bạn đơn giản là không có tên trên bảng xếp hạng của sub-track đó (không bị tính 0 điểm).
- **Thiếu dữ liệu trong sub-track đã nộp = 0 điểm:** Trong sub-track bạn đã tham gia nộp bài, bất kỳ target turn nào bị thiếu sẽ bị tính **0 điểm**.
- **Xử lý trùng lặp và ID không hợp lệ:** Các `document_id` trùng lặp trong cùng một query sẽ bị loại bỏ sau lần xuất hiện đầu tiên; các `document_id` không tồn tại (unknown) sẽ bị hủy bỏ.
- **Giới hạn kho dữ liệu (Corpus):** Hệ thống truy xuất chính thức bắt buộc chỉ sử dụng kho dữ liệu do BTC cung cấp. Nghiêm cấm sử dụng dữ liệu bên ngoài để thay thế hoặc bổ sung cho kho dữ liệu chính thức khi tranh hạng.
# Tóm tắt kết quả bản sửa NLP-2026-0216 — bàn giao viết bài

Mọi số liệu dưới đây lấy từ `results/revision/` (mục lục: `results/revision/README.md`). Quy ước:
`diff` = hệ thứ nhất − hệ thứ hai; CI 95% Newcombe ghép cặp; McNemar cho EA. Kế hoạch phân tích
cho es/tr được đóng băng trước khi chạy (`prereg/analysis_plan_v1.md`, tag `prereg-v1`, push 29/11/2026);
phân tích ngoài kế hoạch được ghi là **exploratory**.

---

## 1. Những điểm phải sửa trong bản gốc

| # | Vấn đề | Đúng ra là | Nguồn |
|---|---|---|---|
| 1 | Kiểm định "TOST Wilcoxon" cho EA sai: kiểm định trung vị nên gần như luôn ra "equivalent" | Dùng hiệu tỉ lệ ghép cặp + CI + McNemar; **bỏ mọi kết luận "statistically equivalent" về EA** | `scripts/utils/paired_stats.py`, `tests/` |
| 2 | ε = 0.04 cho Spider gọi là "pre-registered" nhưng không có trong code | Bỏ | — |
| 3 | BIRD: OSS/MADLAD so với GPT bị lệch id một (file GPT đánh số từ 0, file khác từ 1) | Ghép theo nội dung câu hỏi EN | C4, C6 |
| 4 | EA của OSS/MADLAD gốc chấm bằng script khác với các round GPT (BIRD: quy tắc thứ tự dòng, định dạng evidence) | Chấm lại mọi hệ bằng **một giao thức** (G6) — dùng làm số chính | `G6/`, `EA_qwen_summary.json` |
| 5 | Table 8 mô tả ghép cặp nhưng code làm Welch không ghép cặp trên hai tập câu khác nhau | Thay bằng E6 ghép cặp thật trên L5\L3 | `C16/` |
| 6 | Siêu tham số fine-tune ghi sai (lr 2e-5, warmup ratio 0.03, batch 32) | lr **2e-4**, warmup **100 step**, cosine, LoRA r16/α32/0.05, 3 epoch; effective batch **16** (Spider) / **32** (BIRD) | `P5/finetune_config_actual.json` |
| 7 | LLR có 3 cách cài đặt khác nhau (0.9394 / 0.8233 / 0.9708 cho BIRD GPT R5) | Một hàm duy nhất `scripts/utils/llr.py` | `C5/` |
| 8 | Bộ từ vựng LLR chứa chính tên cột (name, age, population…) trong khi Appendix nói đã loại | Báo cả biến thể A (42 từ) và B (loại từ trùng tên cột/bảng của DB) | `C5/` |
| 9 | Backbone TAT-QA ghi Qwen2.5-Math-7B nhưng số trong bảng là gpt-5.4-nano | Báo gpt-5.4-nano + Qwen2.5-7B-Instruct (local). Qwen2.5-Math không tuân prompt "chỉ trả lời" nên không dùng | `C9/` |
| 10 | Viết "downstream models are trained on translated data" | Đánh giá **zero-shot** | — |
| 11 | §3.6 consistency control (kiểm tra thủ công accept/reject) không có trong code | Bỏ hoặc mô tả lại đúng những gì đã làm | — |
| 12 | Không báo EA của R2 (GPT-control) | R2 có EA cao nhất trong các round VI | `C6/`, `G6/` |
| 13 | Table 7: chú thích ghi một phía nhưng p là hai phía; p = 1.0 của BIRD không đúng | Xem `C7/round_tests.json` | `C7/` |
| 14 | Chi phí gán nhãn ghi 15% | Thực tế đã dịch tay **25%** (L5) để làm phân tích bão hoà | `C27/` |
| 15 | Ceiling-corrected Wilcoxon: bài đúng (940 câu còn lại với R1 BtSim < 0.99); docs ghi sai | Giữ | `C7/` |

---

## 2. Thiết lập mở rộng

- **Ngôn ngữ:** vi (Spider, BIRD, TAT-QA); es (MultiSpider) và tr (TURSpider) trên Spider, dùng đúng id seed L1–L5, id GPT-25% và id dev của vi.
- **Hai biến thể seed cho es/tr:** `A` = bản dịch người gốc; `B` = giá trị DB khôi phục về tiếng Anh. TURSpider dịch cả schema, SQL và giá trị DB; 2% số dòng lệch, đã loại (L3: 13, L5: 28, dev: 11).
- **Teacher:** gpt-5.4-nano (qua OpenRouter). **Student:** Qwen2.5-7B-Instruct và Llama-3.1-8B-Instruct (QLoRA), cùng cấu hình như vi.
- **Evaluator NL2SQL:** Qwen2.5-Coder-7B (chính, G6); gpt-5.4-nano (C21); Llama-3.1-8B (G7, vi theo prereg; es/tr exploratory).
- **Thước đo:** EA; LLR (A/B, bộ từ vựng riêng es/tr suy từ bản dịch người); BtSim với hai mô hình dịch ngược (opus-mt, NLLB-600M); e5_sim; chrF++ và COMET-22 so với bản dịch người; CometKiwi (BIRD).
- **Đánh giá người:** 2 người chấm tiếng Việt (Spider 150 câu × 4 hệ, BIRD 100 câu × 4 hệ); es/tr dùng 2 LLM judge khác họ OpenAI (Claude Sonnet 5.5, Gemini 4 Carbon), được hiệu chỉnh trên tiếng Việt.

---

## 3. Kết quả chính

### 3.1 RQ1 — Format effect vs quality effect (vững nhất, lặp lại ở mọi ngôn ngữ)

LLR (inventory spider42, biến thể A); H1 = R3 > R2 (Wilcoxon một phía), H1b = R2 so với R1:

| | R1 zero-shot | R2 exemplar GPT | R3 exemplar người (5%) | H1 R3−R2 | H1b R2−R1 |
|---|---|---|---|---|---|
| Spider vi | 0.857 | 0.694 | 0.897 | +0.203 (p≈1e-26) | −0.162 (p≈1e-17) |
| Spider es (A) | 0.914 | 0.697 | 0.944 | +0.246 (p≈1e-35) | −0.217 (p≈1e-29) |
| Spider tr (A) | 0.879 | 0.763 | 0.904 | +0.142 (p≈1e-17) | −0.116 (p≈1e-13) |
| BIRD vi (q) | 0.879 | 0.785 | 0.869 | +0.085 (p≈1e-7) | −0.094 (p≈1e-9) |

- Không đổi khi dùng bộ từ vựng riêng cho es/tr (`H5/`), và với biến thể B.
- **BtSim không ổn định:** R3−R2 = +0.012 với opus-mt nhưng −0.004 với NLLB (Spider vi). Không dùng BtSim làm bằng chứng cho RQ1.
- **EA:** seed người **không** làm tăng EA. R2 ≥ R3 ở mọi ngôn ngữ (Qwen, R3−R2: vi −3.1pp, p = 0.002; es −2.1 / −3.1pp; tr −3.1 / −4.5pp).

### 3.2 RQ2 — Bão hoà

- **LLR** (quy tắc bước ε = 0.002, prereg): k\* = **15%** (vi), **10%** (es A và B), **10% / 5%** (tr A / B).
- **BtSim-opus Spider vi:** k90 = 8.9%, CI bootstrap [3.1; 18.3] (rộng).
- **EA:** không có đường bão hoà (đi ngang hoặc giảm theo lượng seed).
- Nguồn: `C8/`, `C24/saturation_ml.json`.

### 3.3 Chọn exemplar (§4.6)

- **Evaluator Qwen:** QF-BKD không khác random (3 seed) và R-BM25 ở bất kỳ ngôn ngữ nào (mọi CI chứa 0).
- **Evaluator GPT:** riêng Spider vi, QF-BKD hơn 2.4–3.5pp; không lặp lại ở es/tr/BIRD.
- **Kết luận:** không có ưu thế vững của QF-BKD về EA → mô tả là lựa chọn thiết kế, không phải đóng góp.

### 3.4 RQ3 — Hybrid (student) so với GPT R5 và MT (EA)

Evaluator Qwen, một giao thức (G6):

| | OSS − GPT R5 | 95% CI | OSS − MT |
|---|---|---|---|
| Spider vi (Qwen student) | −2.6pp | [−4.7; −0.5] | +7.2pp |
| Spider vi (Llama student) | −2.9pp | [−4.9; −0.9] | +6.9pp |
| BIRD vi | −1.0pp | [−2.7; +0.6] | +6.8pp |
| Spider es (Qwen A / B) | −3.0 / −2.3pp | có ý nghĩa | +3.1 / +3.5pp |
| Spider es (Llama A / B) | −2.2 / −2.1pp | có ý nghĩa | +3.9 / +3.7pp |
| Spider tr (Qwen A / B) | −6.7 / −5.5pp | có ý nghĩa | +4.3 / +5.9pp |
| Spider tr (Llama A / B) | −6.0 / −3.9pp | có ý nghĩa | +4.9 / +7.5pp |

**Non-inferiority** (δ = 50% × (EA GPT R5 − EA MT), một phía α 0.025):
- vi Spider và BIRD **đạt** (hậu kiểm; δ = 0.049 và 0.039).
- es và tr **không đạt** (đã đăng ký trước).

**Độ nhạy theo evaluator:**
- Evaluator GPT: vi −3.3pp; BIRD −0.5pp (không có ý nghĩa); es −4.2 / −3.8pp; tr −7.2 / −7.6pp.
- Evaluator Llama: vi −1.6pp (không có ý nghĩa); es −3.4 / −3.1pp; tr −4.4 / −4.6pp.

**TAT-QA (EM):**
- Backbone gpt-5.4-nano: OSS − GPT R5 = −0.9pp [−2.7; +0.9], đạt NI; OSS − MT = +7.7pp.
- Backbone Qwen2.5-7B (local): −0.2pp [−1.4; +1.0], đạt NI; OSS − MT = +3.1pp.

### 3.5 E5 — Student không có seed người (kiểu CycleDistill)

| | EA (Qwen) | LLR (A, q) |
|---|---|---|
| Spider vi: student hybrid | 0.718 | 0.977 |
| Spider vi: student không seed | **0.756** | **0.912** |
| BIRD vi: student hybrid | 0.336 | 0.978 |
| BIRD vi: student không seed | 0.354 | 0.926 |

Hành vi bản địa hoá học từ seed người **được giữ lại sau chưng cất**; cái giá là EA. Cùng một trục đánh đổi.

### 3.6 E6 — Người vs GPT R5 trên held-out L5\L3 (thay Table 8)

- **BtSim-opus:** GPT − người = +0.002 đến +0.006; tương đương ở biên ε = 0.01 trên mọi tập.
- **NLLB / e5:** GPT còn cao hơn (bám sát câu gốc hơn).
- **LLR:** GPT thấp hơn người **4–7pp** (biến thể A); gần 0 với biến thể B.
- Nguồn: `C16/heldout_human_vs_gpt.json`.

### 3.7 Bản dịch người công bố sẵn cũng làm EA tụt mạnh

EA (Qwen): EN 0.782; MultiSpider-vi 0.635; es human A/B 0.669 / 0.702; tr human A/B 0.556 / 0.575. GPT R5 tương ứng: 0.744 / 0.747 / 0.660. Đây là động cơ mạnh cho bài toán dịch có ý thức cấu trúc.

### 3.8 Phân tích lỗi

**C25a, tự động, exploratory — nguyên nhân chính student mất EA là làm hỏng giá trị DB:**
- Tỉ lệ mất giá trị: GPT 3–26%; student 21–38%; MADLAD và bản dịch người gốc 40–49%.
- Logit EA ~ mất giá trị: hệ số −1.4 đến −1.6, p ≈ 0 ở cả 3 ngôn ngữ. Giữ tên cột tiếng Anh chỉ có ý nghĩa ở vi (+0.59).
- Seed biến thể B giảm mức mất giá trị của student gần một nửa.

**C29, exploratory — khôi phục giá trị DB sau khi dịch:**
- EA student tăng +0.5 đến +2.5pp, thu hẹp khoảng 20–35% khoảng chênh với GPT R5.
- Cách phát hiện giá trị không dùng gold (`dbmatch`: precision 95%, recall 69%) hiệu quả gần bằng oracle.
- **Kết luận:** mất giá trị DB là một nguyên nhân thật nhưng chỉ giải thích được một phần.

**C25b (nhãn của người):** ít nhãn lỗi → lực thống kê yếu. Chỉ `missing_condition` có ý nghĩa (Spider, p = 0.02). Dùng làm minh hoạ.

### 3.9 Đánh giá người và LLM judge

**Đồng thuận người–người (Krippendorff α):**
- Spider vi: đúng nghĩa 0.63, tự nhiên 0.74, giữ giá trị 0.59.
- BIRD vi: 0.54 / 0.58 / 0.48.

**Trung bình judge so với trung bình người:**
- Đúng nghĩa: 0.69 (Spider), 0.73 (BIRD). Tự nhiên: 0.84, 0.78.
- Ngang hoặc cao hơn mức người–người → dùng trung bình 2 judge cho es/tr. Từng judge riêng lẻ khớp kém hơn.

**Spider vi, điểm người (người 1 / người 2):**

| | Đúng nghĩa | Tự nhiên | Giữ giá trị DB | Schema leakage |
|---|---|---|---|---|
| MADLAD | 3.63 / 3.55 | 3.59 / 3.45 | 0.87 / 0.69 | 1% |
| OSS hybrid | 3.93 / 3.83 | 3.37 / 3.29 | 0.89 / 0.82 | 32–39% |
| GPT R5 | 3.90 / 3.91 | 2.91 / 2.96 | 0.97 / 0.91 | 70–73% |
| GPT R1 | 3.91 / 3.95 | 2.74 / 2.89 | 0.97 / 0.95 | 79–81% |

- **BIRD vi:** OSS được chấm tự nhiên nhất (3.35 / 3.20), giữ giá trị 0.96 / 0.87; MADLAD giữ giá trị kém nhất (0.75 / 0.60).
- **es/tr (trung bình 2 judge), cùng thứ tự:** tự nhiên MADLAD > OSS > GPT R5 > R1; leakage GPT 54–76%, OSS 17–32%; đúng nghĩa OSS ≈ GPT (es), thấp hơn một chút (tr).

### 3.10 Độ tin cậy của các thước đo (trả lời R1-Q3)

- **Tương quan với điểm đúng nghĩa của người:** BtSim-opus 0.04–0.06 (gần 0); BtSim-NLLB 0.20–0.22; e5 0.13–0.23; COMET 0.09. Có hiệu ứng trần (phần lớn điểm bằng 4).
- **Cấp từng câu:** opus vs NLLB chỉ tương quan 0.33–0.65; BtSim vs COMET 0.17–0.37.
- **Cấp hệ thống:** COMET (so với bản dịch người) tương quan với LLR **+0.84 đến +0.91** và với EA **−0.60 đến −0.84**. Cùng trục đánh đổi, quan sát bằng các thước đo độc lập.
- **Kết luận:** không dùng BtSim làm thước đo chính.

### 3.11 Khác

- **Nhiễm dữ liệu (C18):** không có dấu hiệu. GPT zero-shot không gần bản dịch công bố hơn so với hệ độc lập; tỉ lệ trùng khớp hoàn toàn 0.6–6.8%.
- **Độ lặp lại của evaluator Qwen:** cùng giao thức, các round GPT khớp 99% giữa hai lần chạy.

---

## 4. Chi phí (C27; ước lượng có ghi rõ giả định)

| Kịch bản | Spider: giờ dịch tay (mid; khoảng) | Spider: tổng $ | BIRD: giờ | BIRD: tổng $ |
|---|---|---|---|---|
| Dịch tay 100% | 261 (174–417) | ~417 | 675 (450–1080) | ~1,080 |
| Full-GPT (15% seed + GPT R5) | 39 (26–63) | ~64.5 | 101 (68–162) | ~165 |
| Hybrid (15% + 25% GPT + student) | 39 (26–63) | ~64 | 101 (68–162) | ~164 |
| Như đã thực hiện (25% dịch tay) | 65 (44–104) | ~106 | 169 (113–270) | ~276 |

**Giả định:**
- Sinh viên CNTT dịch 400 từ/giờ (khoảng 250–600), $1.6/giờ.
- Số từ mỗi câu đo trên dữ liệu: Spider 12.1, BIRD 28.6.
- GPU **đo thật** trên A6000 ($0.5/giờ): student Spider 1.13 giờ, BIRD 2.26 giờ. Toàn bộ đợt GPU của bản sửa 25.9 giờ.
- API: bài gốc tái tạo ≈ $8; bản sửa log chính xác ≈ $39.

**Diễn giải:** tiết kiệm thật nằm ở **công dịch tay (~85% so với dịch tay toàn bộ)**. Hybrid và full-GPT tốn ngang nhau về tiền; lợi ích của student là **không phụ thuộc API đóng, tái lập được, phát hành được model**, không phải tiền.

---

## 5. Hướng kể chuyện gợi ý

**Bỏ:**
- "hybrid statistically equivalent to full-GPT on EA";
- "balance unreachable by MT or LLM";
- "hybrid cheaper than full-GPT";
- BtSim là thước đo chính;
- QF-BKD là đóng góp phương pháp.

**Giữ / nêu mạnh:**
1. Seed người quyết định hành vi bản địa hoá (format vs quality effect), lặp lại trên 3 ngôn ngữ và 2 benchmark, và **được giữ lại sau chưng cất** (E5).
2. Có một **trục đánh đổi** bản địa hoá ↔ độ chính xác thực thi: LLR, COMET, độ tự nhiên do người và judge chấm cùng tương quan nghịch với EA. Cả MT lẫn **bản dịch người công bố sẵn** đều ở đầu "bản địa hoá" của trục.
3. Định lượng cái giá: student hybrid mất 1–3pp EA (vi), 2–3pp (es), 4–7pp (tr) so với GPT R5, vẫn hơn MT 3–8pp; tự nhiên hơn GPT và ít leakage hơn, giữ nghĩa ngang GPT; trên TAT-QA không mất.
4. Phần lớn lỗi thực thi của student đến từ làm hỏng giá trị DB; khôi phục giá trị chỉ gỡ được một phần.
5. Seed ít là đủ: 5–15% theo LLR.

---

## 6. Ánh xạ tới ý kiến reviewer

| Ý | Trả lời bằng |
|---|---|
| R1-1 baseline full-GPT | R5 = GPT few-shot, pool 15%, dịch toàn bộ dev |
| R1-2 "highest LLR" | Sửa nhãn (MT có LLR cao nhất) |
| R1-3 độ tin cậy BtSim | §3.10, §3.1 (BtSim phụ thuộc mô hình dịch ngược), E6 |
| R1-4 tham chiếu chéo | Văn bản |
| R1-5 ví dụ LLR | Ví dụ từ Figure 1; định nghĩa và biến thể A/B |
| R2-1 tổng quan tài liệu | Agrawal 2023 (cơ chế R2), Enis & Hopkins 2024 (teacher → student), CycleDistill (E5), Şeker 2026 (lỗi lan truyền) |
| R2-2 đánh giá người và metric khác | §3.9, chrF++ / COMET / CometKiwi |
| R2-3 lỗi → downstream | §3.8 |
| R2-4 ngoài tiếng Việt | es + tr (§2, §3) |
| R2-5 họ mô hình khác | Student Llama; evaluator GPT và Llama |
| R2-6 BIRD 0.0311 > 0.03 | §1 (#1, #3, #4), §3.4 |
| R2-7 random selection | §3.3 |
| R2-8 chi phí thật | §4 |
| R2-9 văn phong | Văn bản |
| R2-10 khai báo AI | GPT-5.4-nano là thành phần phương pháp; LLM judge (Claude, Gemini) dùng cho es/tr; công cụ AI hỗ trợ lập trình và phân tích (nêu trung thực) |

---

## 7. Hạn chế cần nêu

- Đánh giá người chỉ trên tiếng Việt. es/tr dùng LLM judge (đồng thuận với người trên vi ở mức người–người).
- Độ đồng thuận người–người ở mức vừa phải (α 0.48–0.74); hiệu ứng trần ở điểm đúng nghĩa.
- Chi phí dịch tay là ước lượng theo năng suất giả định.
- Kết quả vi (non-inferiority, C29, C25a) là hậu kiểm / exploratory; chỉ es/tr được đăng ký trước.
- EA phụ thuộc evaluator (Qwen, GPT, Llama cho độ lớn khác nhau ở BIRD và vi).
- MultiSpider/TURSpider dịch cả schema và giá trị → biến thể B là tái dựng tự động.

## 8. Tài nguyên

- **Code:** `scripts/revision/`, `scripts/utils/{paired_stats,llr,gpt_client}.py`.
- **Kết quả:** `results/revision/` (mục lục trong `README.md`).
- **Model student (private):** HF `hoadm/nlp2026-0216-revision-students`.
- **Log và output GPU (private):** HF `hoadm/nlp2026-0216-revision-gpu-outputs`.

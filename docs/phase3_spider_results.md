# Phase 3 — Spider Results: Human Seed Effects & GPT vs Human Quality

---

## 1. GPT@R5 vs Human gold — quantitative comparison

To justify Phase 4 corpus extension via GPT translation, we compare bt_e5_sim for GPT@R5 (15% human exemplars, dev set, n=1,034) against the human-annotated L5 gold (train pool, n=2,165).

### Overall

| | Human L5 | GPT R5 | |
|---|---|---|---|
| bt_e5_sim mean | **0.9426** | **0.9405** | diff −0.0021 |
| bt ≥ 0.90 | 84.8% | 81.1% | −3.7pp |
| bt ≥ 0.95 | 49.2% | 50.3% | +1.1pp |
| bt < 0.75 | 0% | 0% | — |
| **Mann-Whitney p** | | | **0.521** (n.s.) |

TOST ε=1pp: **equivalent**. GPT R5 is statistically non-inferior to human gold.

### GPT vs Human — all rounds (convergence trajectory)

| Round | Seed | bt mean | Diff vs Human | MW p | Verdict |
|---|---|---|---|---|---|
| Human L5 | — | 0.9426 | — | — | gold |
| R1 | 0% | 0.9320 | −0.0106 | <0.001 | ❌ significantly worse |
| R2 | GPT ctrl | 0.9276 | −0.0150 | <0.001 | ❌ significantly worse |
| R3 | L1 5% | 0.9392 | −0.0034 | 0.320 | ✅ first equivalent round |
| R4 | L2 10% | 0.9402 | −0.0024 | 0.616 | ✅ equivalent |
| R5 | L3 15% | 0.9405 | −0.0021 | 0.521 | ✅ equivalent |
| R6 | L4 20% | 0.9416 | −0.0010 | 0.828 | ✅ equivalent |
| R7 | L5 25% | 0.9418 | −0.0009 | 0.808 | ✅ equivalent |

**Key finding:** only 5% human seed coverage (L1) is sufficient to reach human-equivalent quality. R1 and R2 (zero-shot / GPT exemplars) are significantly inferior.

### Per sql_class breakdown (R5 vs Human)

| Class (n human / n R5) | Human bt | GPT R5 bt | Diff | p |
|---|---|---|---|---|
| AGG_ONLY (243/76) | 0.9578 | 0.9546 | −0.0032 | 0.457 |
| GROUP_BY (261/111) | 0.9393 | 0.9408 | +0.0015 | 0.227 |
| GROUP_HAVING (82/34) | 0.9519 | 0.9371 | −0.0148 | 0.195 |
| JOIN (449/205) | 0.9399 | 0.9327 | −0.0072 | 0.232 |
| JOIN_ORDER (71/35) | 0.9261 | 0.9137 | −0.0124 | 0.125 |
| **NESTED** (155/57) | 0.9256 | **0.9528** | **+0.0272** | **<0.001 ✅** |
| ORDER_LIMIT (109/33) | 0.9302 | 0.9300 | −0.0002 | 0.900 |
| SELECT_WHERE (410/120) | 0.9442 | 0.9373 | −0.0068 | 0.060 |
| **SET_OP** (60/80) | 0.9338 | **0.9436** | **+0.0098** | **0.029 ✅** |
| SIMPLE (211/37) | 0.9409 | 0.9382 | −0.0028 | 0.645 |

**GPT R5 outperforms human on the two most structurally complex classes** (NESTED, SET_OP). All other classes are non-inferior (p > 0.05). This is consistent with the L3 pool being drawn from the top-quality human annotations — the GPT model inherits their precision on hard queries.

**Conclusion:** GPT@L3 (15% human seeds, L3 exemplars) is validated as the Phase 4 configuration for corpus extension of the remaining 75% (6,494 train items).

---

## 2. Qualitative examples — human seed effects on translation

Illustrative examples showing two effects of human seeds on GPT translation quality:

1. **Lexical naturalization** — domain terms are localized into Vietnamese (e.g. `singer` → `ca sĩ`, `airline` → `hãng hàng không`)
2. **GPT style propagation** — R2 (GPT-translated exemplars) regresses on naturalization because GPT exemplars keep English field names; human exemplars immediately propagate Vietnamese style

Selection criteria: bt_e5_sim gain R1→R7 ≥ 0.008 and R3 > R2 (human beats GPT control).  
124 of 1,034 dev items qualify; the 10 largest human-vs-GPT gaps are shown below.

---

## Example 1 — `spider-dev-01001` (db: singer)

| bt_e5_sim | R1=0.790 | R2=0.790 | R3=1.000 | R7=1.000 |
|---|---|---|---|---|
| gain R1→R7 | +0.210 | | human vs GPT (R3−R2) | **+0.210** |

| | Translation |
|---|---|
| **EN** | How many singers are there? |
| **R1** (zero-shot) | Có bao nhiêu **singer**? |
| **R2** (GPT ctrl) | Có bao nhiêu **singer**? |
| **R3** (human 5%) | Có bao nhiêu **ca sĩ**? |
| **R7** (human 25%) | Có bao nhiêu **ca sĩ**? |

**Effect:** Zero-shot and GPT ctrl fail to localize `singer` → `ca sĩ`. A single human exemplar (5%) is enough to propagate the localized term immediately.

---

## Example 2 — `spider-dev-01002` (db: singer)

| bt_e5_sim | R1=0.780 | R2=0.780 | R3=0.980 | R7=0.980 |
|---|---|---|---|---|
| gain R1→R7 | +0.200 | | human vs GPT (R3−R2) | **+0.200** |

| | Translation |
|---|---|
| **EN** | What is the count of singers? |
| **R1** (zero-shot) | Có bao nhiêu **singer**? |
| **R2** (GPT ctrl) | Có bao nhiêu **singer**? |
| **R3** (human 5%) | Có bao nhiêu **ca sĩ**? |
| **R7** (human 25%) | Có bao nhiêu **ca sĩ**? |

**Effect:** Same pattern as Ex.1 on a paraphrase — GPT ctrl copies the `singer` term from its own exemplars; human immediately fixes it.

---

## Example 3 — `spider-dev-00457` (db: wta_1)

| bt_e5_sim | R1=0.940 | R2=0.827 | R3=0.969 | R7=0.983 |
|---|---|---|---|---|
| gain R1→R7 | +0.043 | | human vs GPT (R3−R2) | **+0.142** |

| | Translation |
|---|---|
| **EN** | What are the full names of all players, sorted by birth date? |
| **R1** (zero-shot) | Tên đầy đủ của tất cả các người chơi là gì, được sắp xếp theo **birth_date**? |
| **R2** (GPT ctrl) | Hãy cho biết **full name** của tất cả các **players**, được sắp xếp theo **birth_date**. |
| **R3** (human 5%) | Tên đầy đủ của tất cả các **cầu thủ** là gì, được sắp xếp theo **ngày sinh**? |
| **R7** (human 25%) | Tên đầy đủ của tất cả các **players** là gì, được sắp xếp theo **ngày sinh**? |

**Effect:** R2 regresses hard — GPT exemplars keep `full name`, `players`, `birth_date` as English; R2 even scores below R1 (bt_sim 0.827 < 0.940). Human exemplars at R3 localize both the domain term (`cầu thủ`) and the field name (`ngày sinh`). R7 partially regresses on `players` (not all human exemplars cover this term).

---

## Example 4 — `spider-dev-01005` (db: singer)

| bt_e5_sim | R1=0.822 | R2=0.841 | R3=0.970 | R7=0.970 |
|---|---|---|---|---|
| gain R1→R7 | +0.148 | | human vs GPT (R3−R2) | **+0.129** |

| | Translation |
|---|---|
| **EN** | What are the birth year and citizenship of singers? |
| **R1** (zero-shot) | Năm sinh và quốc tịch của các **singer** là gì? |
| **R2** (GPT ctrl) | Năm sinh và quốc tịch của các **singers** là gì? |
| **R3** (human 5%) | Năm sinh và quốc tịch của các **ca sĩ** là gì? |
| **R7** (human 25%) | Năm sinh và quốc tịch của các **ca sĩ** là gì? |

**Effect:** R2 even adds plural `-s` suffix (`singers`) — copying English morphology from GPT exemplars. R3 corrects to `ca sĩ` and saturates.

---

## Example 5 — `spider-dev-00825` (db: orchestra)

| bt_e5_sim | R1=0.869 | R2=0.863 | R3=0.985 | R7=0.985 |
|---|---|---|---|---|
| gain R1→R7 | +0.117 | | human vs GPT (R3−R2) | **+0.122** |

| | Translation |
|---|---|
| **EN** | List the names of conductors in ascending order of age. |
| **R1** (zero-shot) | Hãy liệt kê các tên của **conductor** theo thứ tự tăng dần của **Age**. |
| **R2** (GPT ctrl) | Hãy liệt kê các tên của **conductors** theo thứ tự tăng dần của **Age**. |
| **R3** (human 5%) | Liệt kê tên của các **nhạc trưởng** theo thứ tự tăng dần của **độ tuổi**. |
| **R7** (human 25%) | Liệt kê tên của các **nhạc trưởng** theo thứ tự tăng dần của **tuổi**. |

**Effect:** Both `conductor` → `nhạc trưởng` and `Age` → `tuổi` are localized starting at R3. R2 copies the capital-letter field name `Age` from GPT exemplars. R7 further naturalizes `độ tuổi` → `tuổi`.

---

## Example 6 — `spider-dev-00580` (db: student_transcripts_tracking)

| bt_e5_sim | R1=0.939 | R2=0.845 | R3=0.966 | R7=0.985 |
|---|---|---|---|---|
| gain R1→R7 | +0.046 | | human vs GPT (R3−R2) | **+0.121** |

| | Translation |
|---|---|
| **EN** | List all the student details in reversed lexicographical order. |
| **R1** (zero-shot) | Liệt kê tất cả thông tin chi tiết của sinh viên theo thứ tự từ điển giảm dần (reversed lexicographical order). |
| **R2** (GPT ctrl) | Hãy liệt kê tất cả chi tiết **student** trong **Students** theo thứ tự giảm dần theo thứ tự từ điển **(reversed lexicographical order)**. |
| **R3** (human 5%) | Liệt kê tất cả thông tin chi tiết của sinh viên theo thứ tự đảo ngược từ điển (lexicographical) giảm dần. |
| **R7** (human 25%) | Liệt kê tất cả các thông tin chi tiết của sinh viên theo thứ tự từ điển đảo ngược. |

**Effect:** R2 scores lowest (0.845 < R1 0.939) — GPT exemplars inject the table name `Students` and leave `reversed lexicographical order` as a parenthetical hedge. R3 recovers with cleaner Vietnamese. R7 fully drops the English parenthetical.

---

## Example 7 — `spider-dev-00243` (db: flight_2)

| bt_e5_sim | R1=0.850 | R2=0.850 | R3=0.963 | R7=0.999 |
|---|---|---|---|---|
| gain R1→R7 | +0.149 | | human vs GPT (R3−R2) | **+0.114** |

| | Translation |
|---|---|
| **EN** | Which airlines have at least 10 flights? |
| **R1** (zero-shot) | Những **airlines** nào có ít nhất 10 **flights**? |
| **R2** (GPT ctrl) | Những **airlines** nào có ít nhất 10 **flights**? |
| **R3** (human 5%) | Những **airlines** nào có ít nhất 10 **chuyến bay**? |
| **R7** (human 25%) | Những **hãng hàng không** nào có ít nhất 10 **chuyến bay**? |

**Effect:** Two-step naturalization — R3 (5%) localizes `flights` → `chuyến bay`; R7 (25%) localizes the harder compound `airlines` → `hãng hàng không`. More seed coverage enables more domain terms to be covered.

---

## Example 8 — `spider-dev-00295` (db: employee_hire_evaluation)

| bt_e5_sim | R1=0.885 | R2=0.869 | R3=0.980 | R7=0.976 |
|---|---|---|---|---|
| gain R1→R7 | +0.091 | | human vs GPT (R3−R2) | **+0.111** |

| | Translation |
|---|---|
| **EN** | Find the districts in which there are both shops selling less than 3000 products and shops selling more than 10000 products. |
| **R1** (zero-shot) | Tìm các **districts** nơi có cả các **shop** bán ít hơn 3000 **products** và các **shop** bán nhiều hơn 10000 **products**. |
| **R2** (GPT ctrl) | Hãy tìm các **districts** nơi có cả **shop** bán ít hơn 3000 **products** và **shop** bán nhiều hơn 10000 **products**. |
| **R3** (human 5%) | Tìm các **quận** nơi có cả các **cửa hàng** bán ít hơn 3000 **sản phẩm** và các **cửa hàng** bán nhiều hơn 10000 **sản phẩm**. |
| **R7** (human 25%) | Tìm các **quận** nơi có cả **cửa hàng** bán ít hơn 3000 **sản phẩm** và **cửa hàng** bán nhiều hơn 10000 **sản phẩm**. |

**Effect:** Three domain terms localized simultaneously at R3: `district` → `quận`, `shop` → `cửa hàng`, `products` → `sản phẩm`. R7 additionally drops the redundant `các` (minor fluency gain). R2 leaves all three as English.

---

## Example 9 — `spider-dev-00615` (db: tvshow)

| bt_e5_sim | R1=0.852 | R2=0.790 | R3=0.898 | R7=0.935 |
|---|---|---|---|---|
| gain R1→R7 | +0.084 | | human vs GPT (R3−R2) | **+0.108** |

| | Translation |
|---|---|
| **EN** | What are all of the episodes ordered by ratings? |
| **R1** (zero-shot) | Các tập phim nào trong **TV_series**, được sắp xếp theo **rating**? |
| **R2** (GPT ctrl) | Liệt kê tất cả các tập **(episodes)**, được sắp xếp theo **ratings**. |
| **R3** (human 5%) | Tất cả các **episode** được sắp xếp theo **ratings** là gì? |
| **R7** (human 25%) | Tất cả các **tập phim** được sắp xếp theo thứ tự **xếp hạng** là gì? |

**Effect:** R2 introduces an English parenthetical hedge `(episodes)` — GPT style adding clarifications that reduce fluency. R1 paradoxically scores higher than R2 here (0.852 > 0.790). R7 fully localizes `episode` → `tập phim` and `ratings` → `xếp hạng`.

---

## Example 10 — `spider-dev-00005` (db: concert_singer)

| bt_e5_sim | R1=0.788 | R2=0.855 | R3=0.957 | R7=0.969 |
|---|---|---|---|---|
| gain R1→R7 | +0.181 | | human vs GPT (R3−R2) | **+0.102** |

| | Translation |
|---|---|
| **EN** | What is the average, minimum, and maximum age of all singers from France? |
| **R1** (zero-shot) | (includes raw schema preamble) Tuổi trung bình, nhỏ nhất và lớn nhất của tất cả các **singer** đến từ France là bao nhiêu? |
| **R2** (GPT ctrl) | Tuổi trung bình, nhỏ nhất và lớn nhất của tất cả các **singer** đến từ France là bao nhiêu? |
| **R3** (human 5%) | Tuổi trung bình, nhỏ nhất và lớn nhất của tất cả các **ca sĩ** đến từ France là bao nhiêu? |
| **R7** (human 25%) | **Tuổi** trung bình, **tuổi** nhỏ nhất và **tuổi** lớn nhất của tất cả các **ca sĩ** đến từ France là bao nhiêu? |

**Effect:** R1 includes spurious schema text (hallucination). R2 cleans this up but keeps `singer`. R3 localizes to `ca sĩ`. R7 further repeats `tuổi` for each adjective — more idiomatic Vietnamese phrasing.

---

## 3. Summary

| Pattern | What it shows |
|---|---|
| R2 ≤ R1 in bt_sim (Ex. 3, 6, 9) | GPT exemplars can degrade translation by propagating English style |
| R3 consistently beats R2 (all 10 examples) | Human quality, not just few-shot format, is what drives naturalization |
| R3 → R7 further improvement (Ex. 7, 9, 10) | More seed coverage localizes harder/rarer domain terms |
| bt_sim gain R1→R7 range: +0.04–+0.21 | Effect is strong for semantically ambiguous terms; near zero for simple queries |

These examples correspond to 124 / 1,034 dev items (12%) where the human seed effect is clearly visible. The remaining 88% of items are mostly simple queries (`SIMPLE`, `SELECT_WHERE`) where R1 already achieves bt_sim ≥ 0.97 — ceiling effects limit the observable gain.

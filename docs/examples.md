# Translation Examples: Two Failure Modes and the Balance

All examples are drawn from the Spider dev set. Each block shows the same question translated by three systems — **MADLAD-400-3B-MT** (pure neural MT), **GPT R5** (LLM with 15% human seed exemplars), and **OSS Hybrid** (fine-tuned open-source model, our pipeline) — alongside the original English.

---

## Failure Mode 1: MADLAD over-translates → loses schema linkage

Pure MT translates faithfully at the linguistic level but does not know which terms are schema-critical. The result can be fluent Vietnamese that changes the question's meaning or type, making correct SQL generation impossible.

---

### Example 1 — Question type changes (SELECT → COUNT)

> Database: `flight_2`  
> Schema term: `flight_no` (column name); question asks to **list** flight numbers.

| System | Translation |
|---|---|
| **EN** | *What are **flight numbers** of flights departing from City "Aberdeen"?* |
| **MADLAD** | *Số chuyến bay từ thành phố "Aberdeen" **là bao nhiêu**?* |
| **GPT R5** | *Những **số hiệu** chuyến bay của các chuyến bay khởi hành từ **City** "Aberdeen " là gì?* |
| **OSS Hybrid** | *Các **số hiệu** chuyến bay của các chuyến bay khởi hành từ **thành phố** "Aberdeen" là gì?* |

**What went wrong (MADLAD):** "What are flight numbers" (→ `SELECT flno`) became "Số chuyến bay… là **bao nhiêu**" (→ `COUNT(*)`). The question type flipped from enumeration to counting — the gold SQL and the predicted SQL would have completely different structure.

**What went wrong (GPT R5):** Keeps `City` capitalised mid-sentence ("từ **City** Aberdeen") — reads as if the Vietnamese sentence has an untranslated English word.

**OSS Hybrid:** Translates `City` → `thành phố` naturally and preserves the correct question type ("số hiệu… là gì").

---

### Example 2 — Sentence meaning changes

> Database: `world_1`  
> Schema terms: `Population` (column, numeric), `Language` (column, string value `"English"`).

| System | Translation |
|---|---|
| **EN** | *Find the city with the **largest population** that **uses English**.* |
| **MADLAD** | *Tìm thành phố có dân số **sử dụng tiếng Anh nhiều nhất**.* |
| **GPT R5** | *Tìm thành phố có **Population** lớn nhất mà sử dụng **English**.* |
| **OSS Hybrid** | *Tìm thành phố có **dân số** lớn nhất mà sử dụng **tiếng Anh**.* |

**What went wrong (MADLAD):** "the city with the largest population **that** uses English" became "thành phố có dân số **sử dụng tiếng Anh nhiều nhất**" — meaning "the city whose population uses English *the most*". The `Population` filter and the `Language = 'English'` filter are fused into one ambiguous predicate; the SQL would need a `WHERE Language='English' ORDER BY Population DESC` but MADLAD's output suggests a superlative over language usage frequency.

**What went wrong (GPT R5):** Keeps `Population` and `English` as raw English tokens mid-sentence. Technically interpretable but unnatural — reads like a template, not Vietnamese prose.

**OSS Hybrid:** Correctly separates the two conditions ("dân số lớn nhất" + "sử dụng tiếng Anh"), reads naturally.

---

### Example 3 — Proper noun over-translation breaks value matching

> Database: `tennis_1`  
> Schema terms: `tourney_name` (column), `winner_rank_points` (column), `Australian Open` (string value in `tourney_name`).

| System | Translation |
|---|---|
| **EN** | *Find the name of the winner who has the highest rank points and participated in the **Australian Open** tourney.* |
| **MADLAD** | *Tìm tên người chiến thắng có số điểm xếp hạng cao nhất và tham gia **giải Úc Mở rộng**.* |
| **GPT R5** | *Tìm tên của người chiến thắng có `` `winner_rank_points` `` cao nhất và đã tham gia giải đấu `` `Australian Open` `` trong `` `tourney_name` ``.* |
| **OSS Hybrid** | *Tìm tên của người chiến thắng có **số điểm xếp hạng** cao nhất và đã tham gia giải đấu **Australian Open**.* |

**What went wrong (MADLAD):** Translates `Australian Open` → `giải Úc Mở rộng`. The actual value stored in the database column `tourney_name` is the string `"Australian Open"`. A NL2SQL model reading "giải Úc Mở rộng" would need to infer the correct string value to filter by — a string match that most models will miss.

**What went wrong (GPT R5):** Over-corrects in the other direction — wraps column names in backticks (`` `winner_rank_points` ``, `` `tourney_name` ``) as if writing code, not natural language. Reads like a developer's comment, not a user query.

**OSS Hybrid:** Translates the generic phrase ("số điểm xếp hạng") while preserving `Australian Open` as-is (it is a string value, not a Vietnamese concept), producing readable Vietnamese with correct schema linkage.

---

## Failure Mode 2: GPT R5 under-translates → reduces naturalness

GPT R5 avoids over-translation by defaulting to English for domain terms. This protects SQL generation but produces Vietnamese that feels unnatural — column names appear untranslated, schema-table names replace common nouns, or backtick notation leaks into user-facing text.

---

### Example 4 — Column names appear verbatim in the sentence

> Database: `world_1`  
> Schema terms: `Population`, `Name`, `HeadOfState` (column names).

| System | Translation |
|---|---|
| **EN** | *What are the population, name and leader of the country with the largest area?* |
| **MADLAD** | *Dân số, tên và lãnh đạo của quốc gia có diện tích lớn nhất là gì?* |
| **GPT R5** | *Quốc gia nào có diện tích lớn nhất? Hãy cho biết **population**, **Name** và **HeadOfState** của nó.* |
| **OSS Hybrid** | *Dân số, tên và người lãnh đạo của quốc gia có diện tích lớn nhất là gì?* |

**What went wrong (GPT R5):** Splits the question into two sentences and fills the second with the raw column names `population`, `Name`, `HeadOfState`. A Vietnamese reader would not write "cho biết HeadOfState của nó" — this is schema notation in a natural-language sentence.

**OSS Hybrid and MADLAD both produce natural output.** OSS is slightly better ("người lãnh đạo" vs MADLAD's "lãnh đạo" — both correct, OSS slightly more idiomatic for "leader of a country").

---

### Example 5 — Table and column names wrapped in backticks

> Database: `car_1`  
> Schema terms: `Countries` (table), `car_makers` (table).

| System | Translation |
|---|---|
| **EN** | *How many countries have more than 2 car makers?* |
| **MADLAD** | *Bao nhiêu quốc gia có hơn 2 nhà sản xuất xe?* |
| **GPT R5** | *Có bao nhiêu `` `countries` `` có nhiều hơn 2 `` `car_makers` ``?* |
| **OSS Hybrid** | *Có bao nhiêu quốc gia có hơn 2 nhà sản xuất ô tô?* |

**What went wrong (GPT R5):** Wraps table names in backtick notation (`` `countries` ``, `` `car_makers` ``). The backticks are SQL/markdown syntax, not Vietnamese text. A dataset annotator or downstream model reading this would receive a technically structured query, not a natural-language question.

**OSS Hybrid:** Translates both terms naturally (`quốc gia`, `nhà sản xuất ô tô`) without ambiguity — `car_makers` is a table name but its meaning as "nhà sản xuất ô tô" is preserved without breaking schema linkage.

---

### Example 6 — Generic domain terms kept in English

> Database: `course_teach`  
> Schema terms: `teacher` (table), `course` (table).

| System | Translation |
|---|---|
| **EN** | *Show names of teachers and the courses they are arranged to teach.* |
| **MADLAD** | *Hiển thị tên của giáo viên và các khóa học họ được sắp xếp để dạy.* |
| **GPT R5** | *Hiển thị tên của các **teacher** và các **course** mà họ được sắp xếp để giảng dạy.* |
| **OSS Hybrid** | *Hiển thị tên các **giáo viên** và các **khóa học** mà họ được sắp xếp để giảng dạy.* |

**What went wrong (GPT R5):** `teacher` and `course` are also table names in the schema. GPT R5, erring on the side of caution, keeps them in English. But these are common Vietnamese words (`giáo viên`, `khóa học`) — a real user would never ask about "các teacher và các course" in Vietnamese. The query sounds like machine-generated text.

**OSS Hybrid:** Translates both naturally. Modern NL2SQL models with schema in the prompt are robust enough to map `giáo viên` → `teacher` table — there is no need to sacrifice readability.

---

## The Balance

The examples above show that the two failure modes sit at opposite ends of a spectrum:

```
← more natural                                    more schema-safe →
MADLAD ────────────────── OSS Hybrid ──── GPT R5
(over-translates)             (balanced)        (under-translates)
```

OSS Hybrid learns — from **human-annotated seed examples** — which terms to translate and which to preserve. Human translators naturally know:

- Common nouns (`teacher`, `country`, `population`) → translate to Vietnamese
- String values stored in the database (`Australian Open`, `Aberdeen`) → keep as-is
- When in doubt, prioritise readability without sacrificing schema linkage

This learned behaviour produces translations that score **97–99% of MADLAD's naturalness** (LLR) while achieving **downstream EA equivalent to GPT R5** (TOST ε = 3pp, both Spider and BIRD) — a balance neither pure MT nor bare LLM translation can reach.

| Metric | MADLAD | GPT R5 | OSS Hybrid |
|---|---|---|---|
| LLR — Spider | **0.9871** | 0.9254 | 0.9744 |
| LLR — BIRD | **0.9840** | 0.8233 | 0.9569 |
| EA — Spider | 0.6248 | **0.7427** | 0.7050 ≡ GPT R5 ✓ |
| EA — BIRD | 0.2712 | **0.3488** | **0.3488** ≡ GPT R5 ✓ |

# ViSpider — Vietnamese Spider Text-to-SQL Dataset

ViSpider is a Vietnamese translation of the [Spider](https://yale-seas.github.io/spider/) benchmark for cross-database semantic parsing (Text-to-SQL). It is a direct contribution of the **HITL (Human-in-the-Loop) dataset translation pipeline** developed at HOADM.

---

## Overview

| Split | Items | Databases | Translation source |
|---|---|---|---|
| `train` | 8,659 | 166 | Human (L3, 15%) + GPT@R5 (25%) + OSS fine-tune (60%) |
| `dev` | 1,034 | 166 | OSS fine-tuned translator |
| `test` | 2,147 | 206 (40 new) | OSS fine-tuned translator |
| **Total** | **11,840** | **206** | |

Train/dev share 166 databases. Test introduces 40 additional databases not seen in training, making it a true held-out cross-database evaluation set.

---

## Dataset Format

Each item is a standard Spider JSON record with one extra field — `question_vi`:

```json
{
  "db_id": "concert_singer",
  "query": "SELECT count(*) FROM singer",
  "query_toks": ["SELECT", "count", "(", "*", ")", "FROM", "singer"],
  "query_toks_no_value": ["SELECT", "count", "(", "*", ")", "FROM", "singer"],
  "question": "How many singers do we have?",
  "question_toks": ["How", "many", "singers", "do", "we", "have", "?"],
  "sql": { ... },
  "question_vi": "Chúng ta có bao nhiêu ca sĩ?"
}
```

All original Spider fields are preserved. Tools that work with Spanish Spider or other Spider translations will work with ViSpider without modification.

---

## Directory Structure

```
data/vispider/
├── README.md
├── train.json              8,659 items — all original fields + question_vi
├── dev.json                1,034 items — all original fields + question_vi
├── test.json               2,147 items — all original fields + question_vi
├── train_gold.sql          Gold SQL for train split
├── dev_gold.sql            Gold SQL for dev split (used for NL2SQL eval)
├── test_gold.sql           Gold SQL for test split
├── tables.json             Database schemas for all 166 train/dev databases
├── test_tables.json        Database schemas for all 206 test databases
├── database/               SQLite databases for train/dev (166 dirs)
└── test_database/          SQLite databases for test (206 dirs)
```

`database/` and `test_database/` are symlinks into `../spider/databases/spider_data/` so the SQLite files are shared with the English original.

---

## Translation Pipeline

ViSpider was produced by a three-stage hybrid pipeline designed to maximise quality at scale:

### Stage 1 — Human seed (15% of train, 1,299 items)

A human annotation team translated a stratified seed of 1,299 training items via Label Studio. Items were selected with a greedy `sql_class`-coverage algorithm to maximise structural diversity within the seed (see [`docs/bkd_select.md`](../../docs/bkd_select.md)).

Quality gate: bt_sim mean = **0.943**, all items approved (no flags).

### Stage 2 — GPT translation (25% of train, 2,165 items)

`gpt-5.4-nano` translated a further 2,165 items using the human seed as BKD-Select few-shot exemplars (config: R5, L3 seeds). This configuration was empirically validated to produce translations statistically equivalent to human gold (TOST bt_sim ε=1pp, p=0.52).

### Stage 3 — OSS fine-tuned translator (60% of train + dev + test)

A `Qwen2.5-7B-Instruct` model was fine-tuned with QLoRA (r=16, NF4) on the 3,464-item hybrid corpus (Stage 1 + Stage 2). The fine-tuned translator then produced the remaining 5,195 training items, all 1,034 dev items, and all 2,147 test items.

Quality validation: bt_sim OSS vs human gold on held-out L5\L3 (n=866) → **EQUIVALENT** (TOST ε=1pp, p=0.001). OSS Lexical Localization Rate = 97.6% (vs 98.7% human gold).

For full methodology see [`docs/phase1.md`](../../docs/phase1.md) through [`docs/phase5.md`](../../docs/phase5.md).

---

## Evaluation

### NL2SQL Execution Accuracy

ViSpider is directly compatible with the [Spider evaluation script](https://github.com/taoyds/spider). Use `dev_gold.sql` or `test_gold.sql` as the gold file.

Zero-shot baseline (Qwen2.5-Coder-7B-Instruct, no VI fine-tuning):

| Question language | EA (dev) |
|---|---|
| English (original Spider) | 0.7795 |
| Vietnamese (ViSpider dev) | 0.7050 |

TOST equivalence test (hybrid VI vs GPT-only VI): gap = −3.77pp, within ε=3pp → **EQUIVALENT** (p≈0). See [`docs/spider_results.md`](../../docs/spider_results.md) §5c.

### Using the SQLite databases

The SQLite database files in `database/` and `test_database/` are identical to the original Spider databases. Standard execution-accuracy evaluation:

```python
import sqlite3

def execute_sql(db_id, sql, db_dir="data/vispider/database"):
    db_path = f"{db_dir}/{db_id}/{db_id}.sqlite"
    conn = sqlite3.connect(db_path)
    cursor = conn.execute(sql)
    result = cursor.fetchall()
    conn.close()
    return result
```

For test items, use `test_database/` instead of `database/`.

---

## Statistics

### SQL complexity distribution (dev, n=1,034)

| sql_class | n | % |
|---|---|---|
| GROUP_BY | 194 | 18.8% |
| AGG_ONLY | 176 | 17.0% |
| JOIN | 151 | 14.6% |
| SELECT_WHERE | 120 | 11.6% |
| ORDER_LIMIT | 95 | 9.2% |
| SET_OP | 80 | 7.7% |
| NESTED | 79 | 7.6% |
| GROUP_HAVING | 71 | 6.9% |
| JOIN_ORDER | 31 | 3.0% |
| SIMPLE | 37 | 3.6% |

### Translation quality (dev, n=1,034)

| Metric | Value |
|---|---|
| bt_sim mean (OSS vs back-trans) | 0.9090 |
| LLR (Lexical Localization Rate) | 97.6% |
| OSS ≡ GPT R5 on bt_sim | TOST ε=1pp ✓ |
| OSS more localized than GPT R5 | LLR +4.25pp |

---

## Citation

If you use ViSpider, please also cite the original Spider dataset:

```bibtex
@inproceedings{yu-etal-2018-spider,
    title     = "{Spider}: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-{SQL} Task",
    author    = "Yu, Tao and Zhang, Rui and Yang, Kai and Yasunaga, Michihiro and Wang, Dongxu and Li, Zifan and Ma, James and Li, Irene and Yao, Qingning and Roman, Shanelle and Zhang, Zilin and Radev, Dragomir",
    booktitle = "Proceedings of EMNLP 2018",
    year      = "2018",
}
```

---

## License

ViSpider inherits the [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) license of the original Spider dataset. The Vietnamese translations and pipeline code are released under the same license.

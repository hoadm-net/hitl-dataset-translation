# Phase 1 — BIRD Data Preparation ✅

**Status:** COMPLETE

## Overview

Extract BIRD train/dev data and partition the training set into nested seed pools for downstream HITL pipeline. BIRD differs from Spider with larger databases, evidence field, and manual difficulty labels.

## Scripts

### 01_extract.py

Converts raw BIRD data into standardized format with metadata enrichment.

**Input:**
- `data/bird/train/train.json` (9,428 items)
- `data/bird/dev/dev.json` (1,534 items)
- `data/bird/train/train_tables.json` (69 databases)
- `data/bird/dev/dev_tables.json` (11 databases)

**Output:**
- `data/bird/extracted/train.json` (9,428 items)
- `data/bird/extracted/dev.json` (1,534 items)

**Enrichment:**
- Assign unique IDs: `bird-train-{id:05d}`, `bird-dev-{id:05d}`
- Add `sql_patterns`, `sql_class`, `hardness` metadata
- Normalize `difficulty` (simple/moderate/challenging) from dev set
- Preserve `evidence` field (93.1% non-empty in train, 90.4% in dev)

**Usage:**
```bash
python 01_extract.py
```

---

### 02_sample_seeds.py

Partition training set into nested seed pools using greedy stratified sampling.

**Input:**
- `data/bird/extracted/train.json` (9,428 items)

**Output:**
- `data/bird/extracted/seeds/L1_greedy.json` (471 items, 5%)
- `data/bird/extracted/seeds/L2_greedy.json` (943 items, 10%)
- `data/bird/extracted/seeds/L3_greedy.json` (1,414 items, 15%)
- `data/bird/extracted/seeds/L4_greedy.json` (1,886 items, 20%)
- `data/bird/extracted/seeds/L5_greedy.json` (2,357 items, 25%)
- `data/bird/extracted/seeds/L{1-5}_random_{42,123,456}.json` (random baselines)
- `data/bird/extracted/seeds/remaining.json` (7,071 items, 75%)

**Stratification criteria:**
1. **`sql_class`** coverage (10 classes): `SET_OP`, `NESTED`, `GROUP_HAVING`, `GROUP_BY`, `JOIN_ORDER`, `JOIN`, `ORDER_LIMIT`, `AGG_ONLY`, `SELECT_WHERE`, `SIMPLE`
2. **Database diversity:** Spread across 69 training databases
3. **Hardness distribution:** Proportional to train set (easy/moderate/hard)
4. **Nesting guarantee:** L1 ⊂ L2 ⊂ L3 ⊂ L4 ⊂ L5 (verified)

**Usage:**
```bash
python 02_sample_seeds.py
```

---

## Phase 1 Statistics

| File | Items | Coverage |
|------|-------|----------|
| `train.json` | 9,428 | 100% |
| `L5_greedy.json` (Pool) | 2,357 | 25% |
| `remaining.json` | 7,071 | 75% |
| `dev.json` | 1,534 | - |

**sql_class coverage @ L1 (5%):** 10/10 ✅  
**Database coverage @ L5 (25%):** 69/69 ✅

**Evidence field distribution:**

| Split | Empty evidence | Non-empty evidence | % non-empty |
|-------|----------------|-------------------|-------------|
| Train | 645 | 8,783 | 93.1% |
| Dev | 148 | 1,386 | 90.4% |
| L5_greedy | 149 | 2,208 | 93.7% |

> **Note:** Empty evidence is valid in BIRD (unlike Spider which has no evidence field). Parser and downstream scripts must handle both cases.

---

## Verification

```bash
# Check nesting
python -c "
import json
paths = ['data/bird/extracted/seeds/L{}_greedy.json'.format(i) for i in range(1, 6)]
sets = [set(json.load(open(p))['id'] for item in json.load(open(p))] for p in paths]
assert all(sets[i].issubset(sets[i+1]) for i in range(4)), 'Nesting violated'
print('✓ Nesting verified: L1 ⊂ L2 ⊂ L3 ⊂ L4 ⊂ L5')
"

# Check sql_class coverage
python -c "
import json
from collections import Counter
L1 = json.load(open('data/bird/extracted/seeds/L1_greedy.json'))
classes = Counter(item['sql_class'] for item in L1)
print(f'sql_class coverage @ L1: {len(classes)}/10')
print(classes)
"
```

---

## Next Phase

Phase 2: Manual annotation of L5_greedy (2,357 items) → `L5_vi.json` with Vietnamese translations for `question` + `evidence`.

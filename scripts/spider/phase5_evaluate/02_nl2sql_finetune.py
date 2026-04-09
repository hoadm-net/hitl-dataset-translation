"""
Phase 5b — Spider: NL2SQL Downstream Fine-tune (VI Hybrid Corpus)

Fine-tunes Qwen2.5-Coder-7B-Instruct on the full VI hybrid train corpus
(8,659 items = L3 1,299 + GPT25 2,165 + OSS 5,195) for the NL2SQL task:
  input  → database schema + Vietnamese question
  output → SQL query

Then evaluates Execution Accuracy (EX) on the full dev set (1,034 items):
  Run VI   : fine-tuned model on oss_dev.json (hybrid VI questions)
  Run EN   : same fine-tuned model on extracted/dev.json (EN questions, baseline)

TOST equivalence test (ε = 3pp) on EX(VI) vs EX(EN) confirms the VI dataset
enables NL2SQL training that is statistically equivalent to the English baseline.

Outputs → data/spider/phase5/
  nl2sql_vi_report.json   summary EA + TOST results
  nl2sql_vi_items.json    per-item EA × {vi, en}

Adapters → models/qwen25_spider_nl2sql/adapter/

Usage:
  python scripts/spider/phase5_evaluate/02_nl2sql_finetune.py
  python scripts/spider/phase5_evaluate/02_nl2sql_finetune.py --skip-train  # re-eval only
  python scripts/spider/phase5_evaluate/02_nl2sql_finetune.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))

# ── Paths ──────────────────────────────────────────────────────────────────────
L3_PATH   = ROOT / "data/spider/manual/L3_greedy_vi.json"
GPT25_PATH = ROOT / "data/spider/gpt/gpt_train_25pct.json"
OSS_TRAIN_PATH = ROOT / "data/spider/oss/oss_train_remaining.json"
TRAIN_ALL_PATH = ROOT / "data/spider/extracted/train.json"

OSS_DEV_PATH  = ROOT / "data/spider/oss/oss_dev.json"
EN_DEV_PATH   = ROOT / "data/spider/extracted/dev.json"
TABLES_PATH   = ROOT / "data/spider/tables.json"

DB_DIR_CANDIDATES = [
    ROOT / "data/spider/database",
    ROOT / "data/spider/databases/spider_data/database",
    ROOT / "data/spider/databases",
]

PHASE5_DIR   = ROOT / "data/spider/phase5"
ITEMS_PATH   = PHASE5_DIR / "nl2sql_vi_items.json"
REPORT_PATH  = PHASE5_DIR / "nl2sql_vi_report.json"
ADAPTER_DIR  = ROOT / "models/qwen25_spider_nl2sql/adapter"

QWEN_MODEL   = "Qwen/Qwen2.5-Coder-7B-Instruct"
BATCH_SIZE   = 8
SQL_WORKERS  = 16
EXEC_TIMEOUT = 30
EQUIV_MARGIN = 0.03

# ── System prompt ──────────────────────────────────────────────────────────────
_SYSTEM_SQL = (
    "You are an expert Text-to-SQL translator. "
    "Given a database schema and a question (which may be in Vietnamese), "
    "write a correct SQLite SQL query to answer it. "
    "Return ONLY the SQL query — no explanation, no markdown, no code fence."
)

# ── Schema formatter ───────────────────────────────────────────────────────────
_TYPE_MAP = {
    "text": "TEXT", "number": "REAL", "time": "TEXT",
    "boolean": "INT", "others": "TEXT",
}


def _compact_ddl(schemas: dict, db_id: str) -> str:
    s = schemas[db_id]
    tables    = s["table_names_original"]
    cols      = s["column_names_original"]
    col_types = s["column_types"]
    tbl_cols: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for i, (tbl_idx, col_name) in enumerate(cols):
        if tbl_idx < 0:
            continue
        tbl_cols[tbl_idx].append((col_name, _TYPE_MAP.get(col_types[i], "TEXT")))
    fks: set[tuple[int, int]] = set()
    for fk_from, fk_to in s.get("foreign_keys", []):
        ti_from = cols[fk_from][0]
        ti_to   = cols[fk_to][0]
        fks.add((ti_from, ti_to))
    pks: set[str] = set()
    for pk_col in s.get("primary_keys", []):
        if 0 <= pk_col < len(cols):
            pks.add(cols[pk_col][1])
    lines = []
    for ti, tbl in enumerate(tables):
        col_defs = []
        for col_name, col_type in tbl_cols[ti]:
            pk_hint = " PRIMARY KEY" if col_name in pks else ""
            col_defs.append(f"  {col_name} {col_type}{pk_hint}")
        lines.append(f"CREATE TABLE {tbl} (\n" + ",\n".join(col_defs) + "\n);")
    return "\n\n".join(lines)


# ── SQL helpers ────────────────────────────────────────────────────────────────

def _postprocess_sql(raw: str) -> str:
    raw = re.sub(r"```(?:sql)?", "", raw, flags=re.IGNORECASE).replace("```", "")
    lines = [ln for ln in raw.splitlines() if not ln.strip().startswith("--")]
    return " ".join(lines).strip().rstrip(";")


def _execute_sql(db_path: str, sql: str) -> tuple[bool, list]:
    result_holder: list = []
    def _run():
        try:
            con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=EXEC_TIMEOUT)
            con.row_factory = sqlite3.Row
            cur = con.execute(sql)
            result_holder.append(("ok", [list(r) for r in cur.fetchall()]))
            con.close()
        except Exception as exc:
            result_holder.append(("err", str(exc)))
    t = threading.Thread(target=_run, daemon=True)
    t.start(); t.join(EXEC_TIMEOUT + 2)
    if not result_holder:
        return False, []
    status, payload = result_holder[0]
    return status == "ok", (payload if status == "ok" else [])


def _result_eq(gold: list, pred: list, order_matters: bool) -> bool:
    if not gold and not pred:
        return True
    if len(gold) != len(pred):
        return False
    if not gold or not gold[0]:
        return False
    num_cols = len(gold[0])
    if not pred or len(pred[0]) != num_cols:
        return False
    def _unorder(row):
        return tuple(sorted(str(x) for x in row))
    g = [_unorder(r) for r in gold]
    p = [_unorder(r) for r in pred]
    if order_matters:
        return g == p
    return sorted(g) == sorted(p)


# ── NL2SQL prompt ──────────────────────────────────────────────────────────────

def _nl2sql_messages(question: str, schema: str) -> list[dict]:
    return [
        {"role": "system", "content": _SYSTEM_SQL},
        {"role": "user",   "content": f"Schema:\n{schema}\n\nQuestion: {question}\n\nSQL:"},
    ]


# ── Model loader ───────────────────────────────────────────────────────────────

def _load_qwen(model_id_or_path: str | Path, is_local_adapter: bool = False):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    model_id = str(model_id_or_path)
    print(f"[model] Loading {model_id} (4-bit NF4) …")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if is_local_adapter:
        from peft import PeftModel
        base_model = AutoModelForCausalLM.from_pretrained(
            QWEN_MODEL,
            quantization_config=bnb_cfg,
            device_map="auto",
            trust_remote_code=True,
        )
        base_model.eval()
        model = PeftModel.from_pretrained(base_model, model_id)
        model.eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_cfg,
            device_map="auto",
            trust_remote_code=True,
        )
        model.eval()
    print("[model] Ready.")
    return tokenizer, model


# ── Batch SQL generation ───────────────────────────────────────────────────────

def _generate_sql_batch(
    tokenizer, model, questions_schemas: list[tuple[str, str]]
) -> list[str]:
    import torch
    texts = [
        tokenizer.apply_chat_template(
            _nl2sql_messages(q, s), tokenize=False, add_generation_prompt=True
        )
        for q, s in questions_schemas
    ]
    inputs = tokenizer(
        texts, return_tensors="pt", padding=True,
        truncation=True, max_length=1024,
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.eos_token_id,
        )
    input_len = inputs["input_ids"].shape[1]
    return [
        tokenizer.decode(out[i][input_len:], skip_special_tokens=True).strip()
        for i in range(len(texts))
    ]


# ── Statistics ─────────────────────────────────────────────────────────────────

def _tost_wilcoxon(a_vec: list[int], b_vec: list[int], margin: float = EQUIV_MARGIN):
    diff = np.array(b_vec, dtype=float) - np.array(a_vec, dtype=float)
    try:
        shifted_lower = diff + margin
        _, p_lower = (wilcoxon(shifted_lower, alternative="greater")
                      if any(shifted_lower != 0) else (0.0, 0.0))
    except Exception:
        p_lower = 1.0
    try:
        shifted_upper = diff - margin
        _, p_upper = (wilcoxon(shifted_upper, alternative="less")
                      if any(shifted_upper != 0) else (0.0, 0.0))
    except Exception:
        p_upper = 1.0
    return max(p_lower, p_upper), p_lower, p_upper


def _bootstrap_ci(vec: list[int], n: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    a   = np.array(vec, dtype=float)
    means = [rng.choice(a, size=len(a), replace=True).mean() for _ in range(n)]
    return {
        "mean":     round(float(a.mean()), 4),
        "ci_lower": round(float(np.percentile(means, 2.5)), 4),
        "ci_upper": round(float(np.percentile(means, 97.5)), 4),
    }


# ── Checkpoint ─────────────────────────────────────────────────────────────────

def _load_items() -> dict[tuple[str, str], dict]:
    if not ITEMS_PATH.exists():
        return {}
    data = json.loads(ITEMS_PATH.read_text())
    return {(r["id"], r["run"]): r for r in data}


def _save_items(done: dict) -> None:
    PHASE5_DIR.mkdir(parents=True, exist_ok=True)
    ITEMS_PATH.write_text(
        json.dumps(list(done.values()), ensure_ascii=False, indent=2)
    )


# ── NL2SQL training corpus ─────────────────────────────────────────────────────

def _build_vi_train_corpus() -> list[dict]:
    """Assemble 8,659-item VI NL2SQL train corpus (L3 → GPT25 → OSS order)."""
    train_all = json.loads(TRAIN_ALL_PATH.read_text())
    l3_map    = {x["id"]: x["question_vi"] for x in json.loads(L3_PATH.read_text())}
    gpt25_map = {x["id"]: x["question_vi"] for x in json.loads(GPT25_PATH.read_text())}
    oss_map   = {x["id"]: x["question_vi"] for x in json.loads(OSS_TRAIN_PATH.read_text())}

    corpus = []
    missing = 0
    for item in train_all:
        qid = item["id"]
        vi = l3_map.get(qid) or gpt25_map.get(qid) or oss_map.get(qid)
        if vi:
            corpus.append({**item, "question_vi": vi})
        else:
            missing += 1
    if missing:
        print(f"[warn] {missing} train items have no VI translation (skipped)")
    print(f"[corpus] VI NL2SQL train: {len(corpus)} items")
    return corpus


# ── Fine-tuning ────────────────────────────────────────────────────────────────

def _finetune(
    corpus: list[dict],
    schemas: dict,
    epochs: int = 3,
    batch_size: int = 4,
    grad_accum: int = 8,
    lr: float = 2e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    max_length: int = 768,
):
    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, prepare_model_for_kbit_training
    from trl import SFTTrainer, SFTConfig

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

    print(f"[train] Loading base model {QWEN_MODEL} …")
    tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base_model = AutoModelForCausalLM.from_pretrained(
        QWEN_MODEL,
        quantization_config=bnb_cfg,
        device_map="auto",
        trust_remote_code=True,
    )
    base_model = prepare_model_for_kbit_training(base_model)

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # Build HF dataset
    def _fmt(item):
        schema = _compact_ddl(schemas, item["db_id"])
        messages = _nl2sql_messages(item["question_vi"], schema)
        messages.append({"role": "assistant", "content": _postprocess_sql(item["query"])})
        text = tokenizer.apply_chat_template(messages, tokenize=False)
        return {"text": text}

    samples = [_fmt(it) for it in corpus]
    n_val   = max(1, int(len(samples) * 0.02))
    ds_val  = Dataset.from_list(samples[:n_val])
    ds_train = Dataset.from_list(samples[n_val:])

    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)

    sft_cfg = SFTConfig(
        output_dir=str(ADAPTER_DIR),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        fp16=True,
        logging_steps=50,
        save_strategy="epoch",
        eval_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        max_seq_length=max_length,
        dataset_text_field="text",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=base_model,
        args=sft_cfg,
        train_dataset=ds_train,
        eval_dataset=ds_val,
        peft_config=lora_cfg,
    )

    print(f"[train] Fine-tuning on {len(ds_train)} items for {epochs} epochs …")
    result = trainer.train()
    print(f"[train] eval_loss={trainer.state.best_metric:.4f}" if trainer.state.best_metric else "")
    trainer.save_model(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))
    print(f"[train] Adapter saved → {ADAPTER_DIR}")
    return result


# ── EA evaluation ──────────────────────────────────────────────────────────────

def _eval_run(
    run_label: str,
    dev_items: list[dict],
    question_key: str,
    schemas: dict,
    db_dir: Path,
    tokenizer,
    model,
    done: dict,
) -> None:
    """Run NL2SQL inference on dev_items and exec-match against gold SQL."""

    tasks = [it for it in dev_items if (it["id"], run_label) not in done]
    if not tasks:
        print(f"[{run_label}] All {len(dev_items)} items already done.")
        return

    print(f"[{run_label}] Generating SQL for {len(tasks)} items …")
    # Batch generation
    predictions: dict[str, str] = {}
    for start in tqdm(range(0, len(tasks), BATCH_SIZE), desc=f"NL2SQL {run_label}"):
        batch = tasks[start: start + BATCH_SIZE]
        qs_schemas = []
        for it in batch:
            schema = _compact_ddl(schemas, it["db_id"])
            question = it.get(question_key, it.get("question", ""))
            qs_schemas.append((question, schema))
        raw_preds = _generate_sql_batch(tokenizer, model, qs_schemas)
        for it, raw in zip(batch, raw_preds):
            predictions[it["id"]] = raw

    print(f"[{run_label}] Executing {len(predictions)} SQL predictions …")

    exec_tasks = []
    for it in tasks:
        db_path = db_dir / it["db_id"] / f"{it['db_id']}.sqlite"
        exec_tasks.append({
            "id":         it["id"],
            "run_label":  run_label,
            "db_path":    str(db_path),
            "gold_sql":   it["query"],
            "sql_pred_raw": predictions.get(it["id"], ""),
            "sql_class":  it.get("sql_class", "unknown"),
        })

    def _exec(t: dict) -> dict:
        sql_pred = _postprocess_sql(t["sql_pred_raw"])
        gold     = _postprocess_sql(t["gold_sql"])
        order_matters = "order by" in gold.lower()
        ok_p, pred_rows = _execute_sql(t["db_path"], sql_pred)
        ok_g, gold_rows = _execute_sql(t["db_path"], gold)
        if ok_p and ok_g:
            ea = int(_result_eq(gold_rows, pred_rows, order_matters))
            exec_error = False
        else:
            ea = 0
            exec_error = True
        return {
            "id":        t["id"],
            "run":       t["run_label"],
            "ea":        ea,
            "exec_error": exec_error,
            "sql_class": t["sql_class"],
            "sql_pred":  sql_pred,
        }

    with ThreadPoolExecutor(max_workers=SQL_WORKERS) as ex:
        for res in tqdm(ex.map(_exec, exec_tasks), total=len(exec_tasks), desc=f"exec {run_label}"):
            done[(res["id"], res["run"])] = res

    _save_items(done)
    ea_mean = np.mean([v["ea"] for v in done.values() if v["run"] == run_label])
    print(f"[{run_label}] EA = {ea_mean:.4f}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",     type=int,   default=3)
    parser.add_argument("--batch-size", type=int,   default=4)
    parser.add_argument("--grad-accum", type=int,   default=8)
    parser.add_argument("--lr",         type=float, default=2e-4)
    parser.add_argument("--lora-r",     type=int,   default=16)
    parser.add_argument("--lora-alpha", type=int,   default=32)
    parser.add_argument("--max-length", type=int,   default=768)
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip fine-tuning; load existing adapter for eval.")
    parser.add_argument("--dry-run",    action="store_true",
                        help="Build corpus, sample prompts, then exit.")
    args = parser.parse_args()

    # ── DB dir ────────────────────────────────────────────────────────────
    db_dir = None
    for p in DB_DIR_CANDIDATES:
        if p.is_dir():
            db_dir = p; break
    if not db_dir:
        raise FileNotFoundError(f"SQLite DB dir not found. Checked: {DB_DIR_CANDIDATES}")
    print(f"[db] {db_dir}")

    # ── Schema + Dev ─────────────────────────────────────────────────────
    tables  = json.loads(TABLES_PATH.read_text())
    schemas = {t["db_id"]: t for t in tables}

    oss_dev = json.loads(OSS_DEV_PATH.read_text())
    en_dev  = json.loads(EN_DEV_PATH.read_text())
    print(f"[data] VI dev: {len(oss_dev)}, EN dev: {len(en_dev)}")

    # ── Train corpus ──────────────────────────────────────────────────────
    corpus = _build_vi_train_corpus()

    if args.dry_run:
        sample = corpus[0]
        schema_snippet = _compact_ddl(schemas, sample["db_id"])
        msgs = _nl2sql_messages(sample["question_vi"], schema_snippet)
        msgs.append({"role": "assistant", "content": sample["query"]})
        import transformers  # just to test template
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(QWEN_MODEL, trust_remote_code=True)
        rendered = tok.apply_chat_template(msgs, tokenize=False)
        print(f"\n[dry-run] Train corpus size: {len(corpus)}")
        print(f"[dry-run] Sample prompt (first 600 chars):\n{rendered[:600]}\n")
        return

    # ── Fine-tune ─────────────────────────────────────────────────────────
    if not args.skip_train:
        _finetune(
            corpus=corpus,
            schemas=schemas,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            max_length=args.max_length,
        )
    else:
        if not ADAPTER_DIR.exists():
            raise FileNotFoundError(f"--skip-train but adapter not found: {ADAPTER_DIR}")
        print(f"[train] Skipping fine-tune, using existing adapter at {ADAPTER_DIR}")

    # ── Load fine-tuned model ─────────────────────────────────────────────
    done = _load_items()
    tokenizer, model = _load_qwen(str(ADAPTER_DIR), is_local_adapter=True)

    # ── Run VI eval ───────────────────────────────────────────────────────────
    _eval_run(
        run_label="vi_hybrid",
        dev_items=oss_dev,
        question_key="question_vi",
        schemas=schemas,
        db_dir=db_dir,
        tokenizer=tokenizer,
        model=model,
        done=done,
    )

    # ── Run EN baseline eval ───────────────────────────────────────────────
    _eval_run(
        run_label="en_baseline",
        dev_items=en_dev,
        question_key="question",
        schemas=schemas,
        db_dir=db_dir,
        tokenizer=tokenizer,
        model=model,
        done=done,
    )

    # ── Stats ─────────────────────────────────────────────────────────────
    vi_items  = sorted([v for v in done.values() if v["run"] == "vi_hybrid"],  key=lambda x: x["id"])
    en_items  = sorted([v for v in done.values() if v["run"] == "en_baseline"], key=lambda x: x["id"])

    vi_ea_vec  = [r["ea"] for r in vi_items]
    en_ea_vec  = [r["ea"] for r in en_items]

    vi_ea  = float(np.mean(vi_ea_vec))
    en_ea  = float(np.mean(en_ea_vec))

    # Align by id for TOST
    vi_map = {r["id"]: r["ea"] for r in vi_items}
    en_map = {r["id"]: r["ea"] for r in en_items}
    common_ids = sorted(set(vi_map) & set(en_map))
    vi_paired = [vi_map[i] for i in common_ids]
    en_paired = [en_map[i] for i in common_ids]

    equiv_p, p_lo, p_hi = _tost_wilcoxon(en_paired, vi_paired)
    vi_ci = _bootstrap_ci(vi_ea_vec)
    en_ci = _bootstrap_ci(en_ea_vec)

    report = {
        "n_dev_vi":      len(vi_items),
        "n_dev_en":      len(en_items),
        "vi_hybrid_ea":  vi_ci,
        "en_baseline_ea": en_ci,
        "gap_vi_minus_en": round(vi_ea - en_ea, 4),
        "tost": {
            "n_paired":     len(common_ids),
            "margin":       EQUIV_MARGIN,
            "p_tost":       round(equiv_p, 6),
            "p_lower":      round(p_lo, 6),
            "p_upper":      round(p_hi, 6),
            "equivalent_at_05": bool(equiv_p < 0.05),
        },
        "phase3_gpt_r5_reference": {
            "ea": 0.7427,
            "note": "zero-shot NL2SQL on GPT-R5 VI dev (Phase 3 baseline)",
        },
        "adapter_path": str(ADAPTER_DIR),
    }

    PHASE5_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2))

    print(f"""
─── Phase 5b NL2SQL Downstream (n_vi={len(vi_items)}, n_en={len(en_items)}) ───

  EX(VI hybrid): {vi_ea:.4f}  [{vi_ci['ci_lower']:.4f}, {vi_ci['ci_upper']:.4f}]
  EX(EN baseline): {en_ea:.4f}  [{en_ci['ci_lower']:.4f}, {en_ci['ci_upper']:.4f}]
  Gap (VI − EN): {vi_ea - en_ea:+.4f}

  TOST ε={EQUIV_MARGIN} (n_paired={len(common_ids)}):
    p_tost = {equiv_p:.4f} → {'EQUIVALENT ✓' if equiv_p < 0.05 else 'NOT equivalent'}

  Phase 3 GPT R5 zero-shot reference: EA=0.7427

  Report → {REPORT_PATH}
""")


if __name__ == "__main__":
    main()

"""
G3 / G4 / G5 — fine-tune and run OSS translator students (GPU).

  train     : QLoRA SFT with the configuration actually used for the vi models (P5):
              4-bit NF4 base, LoRA r16/α32/dropout 0.05 on all attention+MLP projections,
              lr 2e-4, cosine, warmup 100 steps, 3 epochs, paged AdamW 8-bit, 5% validation,
              best-eval checkpoint. Spider: batch 4 × accum 4; BIRD: batch 8 × accum 4.
  translate : greedy decoding with base (bf16) + adapter; Spider max_new_tokens 128, BIRD 256.

Prompt format = phase-4 scripts (spider|bird/phase4_finetune/02_finetune.py). vi keeps the
original Vietnamese system prompt; es/tr use an English system prompt naming the language.
Qwen uses the original ChatML string; Llama uses its tokenizer chat template.

  python scripts/revision/gpu/student.py train --dataset spider --lang es --base qwen \
      --corpus data/spider/multilingual/es/corpus_A.json --out models/revision/spider_es_qwen_A
  python scripts/revision/gpu/student.py translate --dataset spider --lang es --base qwen \
      --adapter models/revision/spider_es_qwen_A --targets dev remaining \
      --out-dir data/spider/multilingual/es/oss/qwen_A
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASES = {"qwen": "Qwen/Qwen2.5-7B-Instruct", "llama": "meta-llama/Llama-3.1-8B-Instruct"}
LANG = {"vi": "Vietnamese", "es": "Spanish", "tr": "Turkish"}
SYS_EN = {
    "spider": ("You are a professional translation assistant. Your task is to translate database query "
               "questions from English into {L}. The translation must be natural, accurate in meaning and "
               "faithful to the corresponding SQL query."),
    "bird": ("You are a professional translation assistant. Your task is to translate database query "
             "questions and evidence from English into {L}. The translation must be natural, accurate in "
             "meaning and terminologically consistent between question and evidence."),
}


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def J(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


class Fmt:
    def __init__(self, ds: str, lang: str, base: str, tokenizer=None):
        self.ds, self.lang, self.base, self.tok = ds, lang, base, tokenizer
        self.ft = _load_module(ROOT / f"scripts/{ds}/phase4_finetune/02_finetune.py", f"ft_{ds}")
        tables = J(ROOT / ("data/spider/tables.json" if ds == "spider" else "data/bird/train/train_tables.json"))
        self.tables = {t["db_id"]: t for t in tables}
        if ds == "bird":
            dev_t = J(ROOT / "data/bird/dev/dev_tables.json")
            self.tables.update({t["db_id"]: t for t in dev_t})
        self.system = self.ft.SYSTEM_PROMPT if lang == "vi" else SYS_EN[ds].format(L=LANG[lang])

    def user_and_target(self, item: dict) -> tuple[str, str]:
        user, target = self.ft._make_prompt(item, self.tables)
        if self.lang != "vi":
            user = user.replace("to Vietnamese:", f"to {LANG[self.lang]}:")
            if self.ds == "bird":
                target = target.replace("Question VI:", f"Question {self.lang.upper()}:") \
                               .replace("Evidence VI:", f"Evidence {self.lang.upper()}:")
        return user, target

    def train_text(self, item: dict) -> str:
        user, target = self.user_and_target(item)
        if self.base == "qwen":
            return self.ft._format_chatml(self.system, user, target)
        msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": user},
                {"role": "assistant", "content": target}]
        text = self.tok.apply_chat_template(msgs, tokenize=False)
        # TRL tokenizes the text with special tokens, adding BOS again → keep a single BOS (as at inference)
        bos = self.tok.bos_token
        return text[len(bos):] if bos and text.startswith(bos) else text

    def infer_text(self, item: dict) -> str:
        # the user prompt does not depend on the target; _make_prompt (spider) requires the key
        user, _ = self.user_and_target({"question_vi": "", **item})
        if self.base == "qwen":
            return (f"<|im_start|>system\n{self.system}<|im_end|>\n"
                    f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
        msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": user}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def cmd_train(a):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    base_id = BASES[a.base]
    tok = AutoTokenizer.from_pretrained(base_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    fmt = Fmt(a.dataset, a.lang, a.base, tok)
    corpus = J(ROOT / a.corpus)
    samples = [{"text": fmt.train_text(it), "id": it["id"]} for it in corpus]
    random.seed(42)
    random.shuffle(samples)
    val_n = max(1, int(len(samples) * 0.05))
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "sample_text.txt").write_text(samples[0]["text"], encoding="utf-8")
    print(f"[data] train={len(samples) - val_n} val={val_n}  base={base_id}")
    if a.dry_run:
        print(samples[0]["text"][:1200])
        return
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(base_id, quantization_config=bnb, device_map="auto")
    model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    bs, ga = (4, 4) if a.dataset == "spider" else (8, 4)
    cfg = SFTConfig(output_dir=str(out), num_train_epochs=3, per_device_train_batch_size=bs,
                    per_device_eval_batch_size=bs, gradient_accumulation_steps=ga, optim="paged_adamw_8bit",
                    learning_rate=2e-4, lr_scheduler_type="cosine", warmup_steps=100, bf16=True,
                    logging_steps=20, eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
                    metric_for_best_model="eval_loss", report_to="none", dataset_text_field="text",
                    max_length=512 if a.dataset == "spider" else 640,
                    eos_token="<|im_end|>" if a.base == "qwen" else "<|eot_id|>", seed=42)
    trainer = SFTTrainer(model=model, train_dataset=Dataset.from_list(samples[val_n:]),
                         eval_dataset=Dataset.from_list(samples[:val_n]), processing_class=tok, args=cfg,
                         peft_config=lora)
    resume = any(p.name.startswith("checkpoint-") for p in out.iterdir())
    trainer.train(resume_from_checkpoint=resume or None)
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    (out / "DONE").write_text("ok")
    print(f"[save] adapter → {out}")


def targets(ds: str, which: str) -> list[dict]:
    if ds == "spider":
        if which == "dev":
            return J(ROOT / "data/spider/extracted/dev.json")
        train = J(ROOT / "data/spider/extracted/train.json")
        used = {x["id"] for x in J(ROOT / "data/spider/extracted/seeds/L3_greedy.json")}
        used |= {x["id"] for x in J(ROOT / "data/spider/gpt/gpt_train_25pct.json")}
        return [r for r in train if r["id"] not in used]
    if which == "dev":
        return [{**r, "query": r["SQL"]} for r in J(ROOT / "data/bird/extracted/dev.json")]
    raise ValueError("BIRD students translate dev only")


def cmd_translate(a):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_id = BASES[a.base]
    tok = AutoTokenizer.from_pretrained(base_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto")
    model = PeftModel.from_pretrained(model, str(ROOT / a.adapter))
    model.eval()
    fmt = Fmt(a.dataset, a.lang, a.base, tok)
    eos = tok.convert_tokens_to_ids("<|im_end|>" if a.base == "qwen" else "<|eot_id|>")
    max_new = 128 if a.dataset == "spider" else 256
    bird_parse = None
    if a.dataset == "bird":
        bird_parse = _load_module(ROOT / "scripts/bird/phase4_finetune/03_translate_oss.py", "bo")._parse_dual_field
    for which in a.targets:
        items = targets(a.dataset, which)
        if a.limit:
            items = items[: a.limit]
        od = ROOT / a.out_dir / which
        od.mkdir(parents=True, exist_ok=True)
        path = od / "translations.jsonl"
        done = set()
        if path.exists():
            done = {json.loads(l)["id"] for l in open(path, encoding="utf-8")}
        todo = [it for it in items if it["id"] not in done]
        print(f"[translate:{which}] {len(items)} items, {len(done)} done, {len(todo)} to run")
        with open(path, "a", encoding="utf-8") as fo:
            for i in range(0, len(todo), a.batch_size):
                batch = todo[i:i + a.batch_size]
                enc = tok([fmt.infer_text(it) for it in batch], return_tensors="pt", padding=True,
                          truncation=True, max_length=768, add_special_tokens=(a.base == "qwen")).to(model.device)
                with torch.inference_mode():
                    out = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                         pad_token_id=tok.pad_token_id, eos_token_id=eos)
                L = enc["input_ids"].shape[1]
                for j, it in enumerate(batch):
                    text = tok.decode(out[j][L:], skip_special_tokens=True).strip()
                    rec = {"id": it["id"], "db_id": it["db_id"], "question": it["question"],
                           "query": it.get("query", ""), "sql_class": it.get("sql_class", ""), "raw": text}
                    if a.dataset == "spider":
                        rec["question_tgt"] = text
                    else:
                        q, e = bird_parse(text)
                        rec.update(evidence=it.get("evidence", ""), question_vi=q, evidence_vi=e)
                    fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fo.flush()
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        if not a.limit and len(rows) >= len(items):
            order = {it["id"]: k for k, it in enumerate(items)}
            rows.sort(key=lambda r: order.get(r["id"], 1e9))
            (od / "translations.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"[done] → {od / 'translations.json'}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ["train", "translate"]:
        p = sub.add_parser(name)
        p.add_argument("--dataset", choices=["spider", "bird"], required=True)
        p.add_argument("--lang", choices=["vi", "es", "tr"], default="vi")
        p.add_argument("--base", choices=list(BASES), default="qwen")
        if name == "train":
            p.add_argument("--corpus", required=True)
            p.add_argument("--out", required=True)
            p.add_argument("--dry-run", action="store_true")
        else:
            p.add_argument("--adapter", required=True)
            p.add_argument("--targets", nargs="+", default=["dev"])
            p.add_argument("--out-dir", required=True)
            p.add_argument("--batch-size", type=int, default=16)
            p.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    (cmd_train if a.cmd == "train" else cmd_translate)(a)


if __name__ == "__main__":
    main()

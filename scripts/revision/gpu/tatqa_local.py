"""
G8 — TAT-QA zero-shot QA with a local model (default Qwen/Qwen2.5-Math-7B-Instruct, 4-bit NF4),
using exactly the prompt, answer cleaning and official scoring of the GPT-backbone run
(scripts/tat_qa/phase5_evaluate/02_qa_eval_gpt.py). Conditions: mt, zeroshot, gpt_r5, oss.
Empty translations fall back to the English question (same as the GPT run).

  python scripts/revision/gpu/tatqa_local.py --model Qwen/Qwen2.5-Math-7B-Instruct
Output: results/revision/G8/{model_tag}/{condition}.jsonl  {id, pred, raw, em, f1, numeric_em}
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Math-7B-Instruct")
    ap.add_argument("--conditions", nargs="+", default=["mt", "zeroshot", "gpt_r5", "oss"])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--max-input", type=int, default=3072)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    g = _load_module(ROOT / "scripts/tat_qa/phase5_evaluate/02_qa_eval_gpt.py", "tat_gpt")
    dev = json.loads(g.DEV_PATH.read_text(encoding="utf-8"))
    if a.limit:
        dev = dev[: a.limit]
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=bnb, device_map="auto").eval()
    tag = a.model.split("/")[-1]
    od = ROOT / "results/revision/G8" / tag
    od.mkdir(parents=True, exist_ok=True)

    for cond in a.conditions:
        trans = {r["id"]: r for r in json.loads(g.COND_PATHS[cond].read_text(encoding="utf-8"))}
        path = od / f"{cond}.jsonl"
        done = {json.loads(l)["id"] for l in open(path, encoding="utf-8")} if path.exists() else set()
        todo = [it for it in dev if it["id"] not in done]
        print(f"[{cond}] {len(dev)} items, {len(done)} done, {len(todo)} to run")
        with open(path, "a", encoding="utf-8") as fo:
            for i in range(0, len(todo), a.batch_size):
                batch = todo[i:i + a.batch_size]
                texts = []
                for it in batch:
                    q = (trans.get(it["id"]) or {}).get("question_vi") or it["question"]
                    msgs = [{"role": "system", "content": g.SYSTEM_PROMPT},
                            {"role": "user", "content": g._build_user_prompt(it, q)}]
                    texts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
                enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
                          max_length=a.max_input).to(model.device)
                with torch.inference_mode():
                    out = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False,
                                         pad_token_id=tok.pad_token_id)
                L = enc["input_ids"].shape[1]
                for j, it in enumerate(batch):
                    raw = tok.decode(out[j][L:], skip_special_tokens=True).strip()
                    pred = g._clean_pred(raw)
                    sc = g._score_item(pred, it)
                    fo.write(json.dumps({"id": it["id"], "pred": pred, "raw": raw, **sc}, ensure_ascii=False) + "\n")
                fo.flush()
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        print(f"[{cond}] EM={sum(r['em'] for r in rows) / len(rows):.4f} F1={sum(r['f1'] for r in rows) / len(rows):.4f}")


if __name__ == "__main__":
    main()

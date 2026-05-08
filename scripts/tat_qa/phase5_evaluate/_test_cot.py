"""Quick test: Qwen3-8B with enable_thinking=True on 9 representative TAT-QA items."""
import json, sys, re, torch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from tatqa_metric import get_metrics, extract_gold_answers, get_answer_str
from tatqa_utils import to_number

dev = json.loads((ROOT / "data/tat_qa/extracted/dev.json").read_text())
mt  = json.loads((ROOT / "data/tat_qa/baselines/madlad_dev.json").read_text())
dev_map = {it["id"]: it for it in dev}
mt_map  = {r["id"]: r for r in mt}

QA_MODEL = "Qwen/Qwen3-8B"
print(f"[load] {QA_MODEL} ...")
bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
tokenizer = AutoTokenizer.from_pretrained(QA_MODEL, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(QA_MODEL, quantization_config=bnb_cfg,
    device_map="auto", trust_remote_code=True)
model.eval()
print("[loaded]")

SYSTEM = (
    "You are a financial question answering assistant. "
    "The context (table and paragraphs) is always in English. "
    "The question may be in English or Vietnamese — always answer in English.\n\n"
    "Answer rules based on question type:\n"
    "• SPAN: Copy the exact phrase from the table or paragraphs. Do not paraphrase.\n"
    "• MULTI-SPAN: List each answer separated by ' | ', e.g. 'Item A | Item B | Item C'.\n"
    "• ARITHMETIC: Identify the relevant numbers, compute step by step "
    "(difference, ratio, percentage change, etc.), "
    "then output only the final number (e.g. -12.6 or 23.5).\n\n"
    "End your response with the answer only — no label, no units unless the question asks for them."
)

def fmt_table(t):
    if not t: return "(no table)"
    cw = [0] * max(len(r) for r in t)
    for row in t:
        for i, c in enumerate(row): cw[i] = max(cw[i], len(str(c)))
    return "\n".join(" | ".join(str(c).ljust(cw[i]) for i, c in enumerate(r)) for r in t)

def fmt_para(paragraphs, rel=None):
    ps = sorted(paragraphs, key=lambda p: p.get("order", 0))
    if rel: ps = [p for p in ps if str(p.get("order", "")) in rel]
    return "\n\n".join(f"[P{i+1}] {p['text']}" for i, p in enumerate(ps)) if ps else "(none)"

def build(item, qvi):
    rel = set(item.get("rel_paragraphs") or [])
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content":
            f"Table:\n{fmt_table(item.get('table') or [])}\n\n"
            f"Paragraphs:\n{fmt_para(item.get('paragraphs') or [], rel or None)}\n\n"
            f"Question: {qvi}\n\nAnswer:"},
    ]
    return tokenizer.apply_chat_template(msgs, tokenize=False,
        add_generation_prompt=True, enable_thinking=True)

def extract(pred):
    pred = pred.strip()
    think_end = pred.rfind("</think>")
    if think_end != -1:
        after = pred[think_end + 8:].strip()
        lines = [l.strip() for l in after.split("\n") if l.strip()]
        if lines:
            return re.sub(r'^(answer|the answer is|result)[\:\s]+', '',
                          lines[0], flags=re.I).strip()
    lines = [l.strip() for l in pred.split("\n") if l.strip()]
    for line in lines:
        if len(line) < 200:
            return re.sub(r'^(answer|the answer is|result)[\:\s]+', '',
                          line, flags=re.I).strip()
    return lines[-1].strip() if lines else ""

def score(pred, item):
    answer_type, gold_answers, gold_scale = extract_gold_answers(item)
    if not pred or not gold_answers: return 0.0
    gs = get_answer_str(gold_answers, gold_scale)
    parts = [p.strip() for p in pred.split(" | ") if p.strip()] if " | " in pred else [pred]
    if len(parts) == 1:
        pn = to_number(parts[0])
        ps = get_answer_str(parts, gold_scale) if pn is not None and gold_scale else get_answer_str(parts, "")
    else:
        ps = get_answer_str(parts, "")
    em, f1 = get_metrics(ps, gs)
    if answer_type in ("arithmetic", "count"): f1 = em
    return float(f1)

test_ids = [
    "tatqa-dev-00001", "tatqa-dev-00002", "tatqa-dev-00004",  # span
    "tatqa-dev-00003", "tatqa-dev-00008", "tatqa-dev-00009",  # multi-span
    "tatqa-dev-00005", "tatqa-dev-00006", "tatqa-dev-00011",  # arithmetic
]
no_cot_f1 = {
    "tatqa-dev-00001": 0.330, "tatqa-dev-00002": 1.0, "tatqa-dev-00004": 1.0,
    "tatqa-dev-00003": 0.330, "tatqa-dev-00008": 1.0, "tatqa-dev-00009": 1.0,
    "tatqa-dev-00005": 0.0,   "tatqa-dev-00006": 0.0, "tatqa-dev-00011": 0.0,
}

print(f"\n{'─'*85}")
print(f"{'ID':<20} {'Type':<12} {'Gold':<28} {'no-CoT':>8} {'CoT':>8}")
print("─"*85)
for iid in test_ids:
    item = dev_map[iid]
    qvi  = mt_map.get(iid, {}).get("question_vi", item["question"])
    prompt = build(item, qvi)
    inp = tokenizer([prompt], return_tensors="pt", truncation=True, max_length=2048).to(model.device)
    with torch.inference_mode():
        out = model.generate(**inp, max_new_tokens=2048, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
    raw = tokenizer.decode(out[0][inp.input_ids.shape[1]:], skip_special_tokens=True).strip()
    pred = extract(raw)
    f1   = score(pred, item)
    prev = no_cot_f1.get(iid, 0.0)
    delta = "↑" if f1 > prev + 0.01 else ("↓" if f1 < prev - 0.01 else "=")
    gold_short = str(item.get("answer"))[:25]
    think_end = raw.rfind("</think>")
    think_len = think_end if think_end != -1 else 0
    print(f"{iid:<20} {item['answer_type']:<12} {gold_short:<28} {prev:>8.3f} {f1:>8.3f} {delta}")
    print(f"  think={think_len}chars  pred={repr(pred[:70])}")

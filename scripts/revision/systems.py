"""
Registry of every dev-set translation system used in the revision.

    load_system(ds, lang, name) -> list[dict(key, id, db_id, question, evidence, tgt_q, tgt_e, gold)]
    list_systems(ds, lang)      -> names whose source files exist

`key` = EN question(+evidence) lower-cased — the only safe join key across id schemes.
Spider: lang ∈ {vi, es, tr}; BIRD: lang = vi.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ML = ROOT / "data/spider/multilingual"
MSV = ROOT / "data/external/multispider/dataset/multispider/with_english_value"
ADDENDUM_SEED_N = (87, 173)  # 1% and 2% of Spider train (8,659), first items of L1 in greedy order


def qkey(q: str, e: str = "") -> str:
    return (q.strip() + " || " + (e or "").strip()).lower()


def _J(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _jsonl_or_json(d: Path) -> list[dict] | None:
    if (d / "translations.json").exists():
        return _J(d / "translations.json")
    if (d / "translations.jsonl").exists():
        return [json.loads(l) for l in open(d / "translations.jsonl", encoding="utf-8")]
    return None


def _spider_dev():
    return _J(ROOT / "data/spider/extracted/dev.json")


def _bird_dev():
    return _J(ROOT / "data/bird/extracted/dev.json")


def _sources(ds: str, lang: str) -> dict[str, tuple]:
    """name -> (kind, path, q_field, e_field)."""
    s: dict[str, tuple] = {"en": ("en", None, None, None)}
    if ds == "spider" and lang == "vi":
        for k in range(1, 8):
            s[f"r{k}"] = ("file", ROOT / f"data/spider/gpt/dev_rounds/round_{k}/translations.json", "question_vi", None)
        s["madlad"] = ("file", ROOT / "data/spider/baselines/madlad_dev.json", "question_vi", None)
        s["oss"] = ("file", ROOT / "data/spider/oss/oss_dev.json", "question_vi", None)
        s["human_ms_vi"] = ("multispider", MSV / "dev_vi.json", "question", None)
    if ds == "spider":
        base = ML / lang
        if lang != "vi":
            s["r1"] = ("dir", base / "gpt/dev/r1", "question_tgt", None)
            s["r2"] = ("dir", base / "gpt/dev/r2", "question_tgt", None)
            s["madlad"] = ("dir", base / "madlad/dev", "question_tgt", None)
            for v in "AB":
                for k in range(3, 8):
                    s[f"r{k}_{v}"] = ("dir", base / f"gpt/dev/r{k}_{v}", "question_tgt", None)
                s[f"human_{v}"] = ("human", base / "dev.json", f"question_tgt_{v}", None)
                s[f"oss_qwen_{v}"] = ("dir", base / f"oss/qwen_{v}/dev", "question_tgt", None)
                s[f"oss_llama_{v}"] = ("dir", base / f"oss/llama_{v}/dev", "question_tgt", None)
        else:
            s["oss_llama"] = ("dir", base / "oss/llama/dev", "question_tgt", None)
            s["oss_e5_zeroshot"] = ("dir", base / "oss/qwen_e5/dev", "question_tgt", None)
        sfx = [""] if lang == "vi" else ["_A", "_B"]
        for v in sfx:
            for sel in ["random42", "random123", "random456", "rbm25"]:
                s[f"r5{v}_sel-{sel}"] = ("dir", base / f"gpt/dev/r5{v}_sel-{sel}", "question_tgt", None)
        # prereg-v2 addendum: A = neutral prompt (rule 2 removed), B = 1% / 2% greedy-prefix seeds
        for r in ("r1", "r2"):
            s[f"{r}_neutral"] = ("dir", base / f"gpt/dev/{r}_neutral", "question_tgt", None)
        for v in sfx:
            for k in (3, 5):
                s[f"r{k}{v}_neutral"] = ("dir", base / f"gpt/dev/r{k}{v}_neutral", "question_tgt", None)
            for n in ADDENDUM_SEED_N:
                s[f"seed{n}{v}"] = ("dir", base / f"gpt/dev/seed{n}{v}", "question_tgt", None)
    if ds == "spider":
        vf = ML / lang / "valuefix"
        for d in sorted(vf.iterdir()) if vf.exists() else []:
            s[d.name] = ("dir", d, "question_tgt", None)      # C29 value-restored variants
    if ds == "bird":
        for k in range(1, 8):
            s[f"r{k}"] = ("file", ROOT / f"data/bird/gpt/dev_rounds/round_{k}/translations.json", "question_vi", "evidence_vi")
        s["madlad"] = ("file", ROOT / "data/bird/baselines/madlad_dev.json", "question_vi", "evidence_vi")
        s["oss"] = ("file", ROOT / "data/bird/oss/oss_dev.json", "question_vi", "evidence_vi")
        for sel in ["random42", "random123", "random456", "rbm25"]:
            s[f"r5_sel-{sel}"] = ("dir", ROOT / f"data/bird/revision/gpt/dev/r5_sel-{sel}", "question_vi", "evidence_vi")
        s["oss_e5_zeroshot"] = ("dir", ROOT / "data/bird/revision/oss/qwen_e5/dev", "question_vi", "evidence_vi")
    return s


def list_systems(ds: str, lang: str = "vi") -> list[str]:
    """Systems whose translation file is complete (dir kinds need translations.json)."""
    out = []
    for name, (kind, path, *_rest) in _sources(ds, lang).items():
        if kind == "en" or (kind == "dir" and path and (path / "translations.json").exists()) \
                or (kind in ("file", "human", "multispider") and path and path.exists()):
            out.append(name)
    return out


def load_system(ds: str, lang: str, name: str) -> list[dict]:
    kind, path, qf, ef = _sources(ds, lang)[name]
    dev = _spider_dev() if ds == "spider" else _bird_dev()
    gold_field = "query" if ds == "spider" else "SQL"
    by_key = {qkey(r["question"], r.get("evidence", "") if ds == "bird" else ""): r for r in dev}

    def row(src_q, src_e, tq, te):
        k = qkey(src_q, src_e if ds == "bird" else "")
        d = by_key.get(k)
        if d is None:
            return None
        return {"key": k, "id": d["id"], "db_id": d["db_id"], "question": d["question"],
                "evidence": d.get("evidence", ""), "tgt_q": tq or "", "tgt_e": te or "",
                "gold": d[gold_field], "sql_class": d.get("sql_class"), "difficulty": d.get("difficulty")}

    rows = []
    if kind == "en":
        rows = [row(d["question"], d.get("evidence", ""), d["question"], d.get("evidence", "")) for d in dev]
    elif kind == "multispider":
        rows = [row(d["question"], "", m["question"], "") for d, m in zip(dev, _J(path))]
    elif kind == "human":
        rows = [row(r["question"], "", r[qf], "") for r in _J(path) if r.get("aligned", True)]
    else:
        data = _J(path) if kind == "file" else _jsonl_or_json(path)
        rows = [row(r["question"], r.get("evidence", ""), r.get(qf), r.get(ef) if ef else "") for r in data or []]
    return [r for r in rows if r is not None]

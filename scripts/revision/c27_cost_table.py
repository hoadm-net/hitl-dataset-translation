"""
C27 — Cost table for R2, reconstructed without the original invoices.

API (gpt-5.4-nano, OpenRouter prices as logged):
  * every revision call is logged exactly (logs/llm_calls) → actual spend of the revision
  * original-paper calls are reconstructed as (number of calls) × (mean $ per call of a logged run
    with the identical prompt template): Spider/BIRD zero-shot ← C13 ft40 r1 runs, few-shot ← C13
    held-out r5 runs. TAT-QA has no logged analogue → tokens counted with tiktoken (o200k_base)
    on the rebuilt prompts, with the tokenizer/logged ratio measured on Spider zero-shot prompts.
Manual translation (no time records): words per item measured on the data; hours under three
  throughput assumptions (low/mid/high words per hour, `--wph`), replaced by the timed study when
  results/revision/C27/timing_study_result.json exists ({"spider": items_per_hour, ...}).
GPU: hours per job from results/revision/C27/gpu_runtime.json if supplied (A6000 run of 2026-11-30;
  es/tr students use the same configuration and corpus size as the vi student), else placeholders.

Scenarios (Spider and BIRD train sets): full manual · full GPT (15% human seed + 85% GPT R5) ·
hybrid (15% human + 25% GPT R5 + student for 60%) · as actually run (25% human for the saturation study).

Output: results/revision/C27/cost_table.json
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/revision/C27"
N = {"spider": {"train": 8659, "dev": 1034, "L1": 433, "L3": 1299, "L5": 2165, "t25": 2165},
     "bird": {"train": 9428, "dev": 1534, "L1": 472, "L3": 1415, "L5": 2357, "t25": 2357},
     "tat_qa": {"train": 13215, "dev": 1668, "L5": 3304, "t25": 3304}}


def J(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def logged_units() -> dict[str, dict]:
    agg = defaultdict(lambda: [0, 0, 0, 0.0])
    for f in glob.glob(str(ROOT / "logs/llm_calls/*.jsonl")):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            a = agg[r.get("run") or "-"]
            a[3] += r.get("cost_usd") or 0.0            # all attempts are billed
            if r.get("status") == "ok":
                a[0] += 1; a[1] += r.get("prompt_tokens") or 0; a[2] += r.get("completion_tokens") or 0
    units = {}
    for name, run in [("spider_zs", "C13-vi-ft40-r1"), ("spider_fs", "C13-vi-heldout-r5"),
                      ("bird_zs", "C13b-bird-ft40-r1"), ("bird_fs", "C13b-bird-heldout-r5")]:
        a = agg[run]
        units[name] = {"run": run, "calls": a[0], "in": a[1] / a[0], "out": a[2] / a[0], "usd": a[3] / a[0]}
    total = {"calls": sum(a[0] for a in agg.values()), "usd": round(sum(a[3] for a in agg.values()), 2)}
    return units, total


def tat_units(price_in: float, price_out: float) -> dict:
    import tiktoken
    enc = tiktoken.get_encoding("o200k_base")
    spec = importlib.util.spec_from_file_location("tat_td", ROOT / "scripts/tat_qa/phase3_gpt/01_translate_dev.py")
    td = importlib.util.module_from_spec(spec); spec.loader.exec_module(td)
    tm = td._load_templates()
    dev = J(ROOT / "data/tat_qa/extracted/dev.json")
    r1 = J(ROOT / "data/tat_qa/gpt/dev_rounds/round_1/translations.json")
    zs_in = [len(enc.encode("".join(td._build_prompt({**it, "few_shot_examples": []}, tm)))) for it in dev[:400]]
    out_tok = [len(enc.encode(r.get("question_vi") or "")) for r in r1[:400]]
    ex = [{"question": r["question"], "question_vi": r.get("question_vi") or "", "answer_type": "span"} for r in r1[:3]]
    fs_in = [len(enc.encode("".join(td._build_prompt({**it, "few_shot_examples": ex}, tm)))) for it in dev[:400]]
    g = importlib.util.spec_from_file_location("tat_qa_gpt", ROOT / "scripts/tat_qa/phase5_evaluate/02_qa_eval_gpt.py")
    gm = importlib.util.module_from_spec(g); g.loader.exec_module(gm)
    qa_in = [len(enc.encode(gm.SYSTEM_PROMPT + gm._build_user_prompt(it, it["question"]))) for it in dev[:400]]
    mean = lambda v: sum(v) / len(v)
    # calibration: tokenizer count vs logged prompt tokens on Spider zero-shot prompts
    spec2 = importlib.util.spec_from_file_location("sp_td", ROOT / "scripts/spider/phase3_gpt/01_translate_dev.py")
    sp = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(sp)
    stm = sp._load_templates()
    train = {r["id"]: r for r in J(ROOT / "data/spider/extracted/train.json")}
    ids = [x["id"] for x in J(ROOT / "data/spider/extracted/seeds/L3_greedy.json")][:300]
    sp_tok = mean([len(enc.encode("".join(sp._build_prompt({**train[i], "few_shot_examples": []}, stm)))) for i in ids])
    return {"tok_zs_in": mean(zs_in), "tok_fs_in": mean(fs_in), "tok_out": mean(out_tok), "tok_qa_in": mean(qa_in),
            "spider_zs_tokenizer_mean": sp_tok, "price_in": price_in, "price_out": price_out}


def words(ds: str) -> float:
    if ds == "spider":
        rows = J(ROOT / "data/spider/extracted/train.json")
        return sum(len(r["question"].split()) for r in rows) / len(rows)
    if ds == "bird":
        rows = J(ROOT / "data/bird/extracted/train.json")
        return sum(len(r["question"].split()) + len((r.get("evidence") or "").split()) for r in rows) / len(rows)
    rows = J(ROOT / "data/tat_qa/extracted/train.json")
    return sum(len(r["question"].split()) for r in rows) / len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wph", nargs=3, type=float, default=[250, 400, 600],
                    help="translator words per hour: low mid high (default 250/400/600)")
    ap.add_argument("--hourly-usd", type=float, default=10.0, help="annotator cost per hour (USD)")
    ap.add_argument("--gpu-usd-hour", type=float, default=0.0, help="GPU rental price per hour (USD)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    units, revision_total = logged_units()
    tat = tat_units(0.20e-6, 1.25e-6)
    ratio = units["spider_zs"]["in"] / tat["spider_zs_tokenizer_mean"]
    tat_usd = {k: (tat[f"tok_{k}_in"] * ratio * tat["price_in"] + tat["tok_out"] * tat["price_out"]) for k in ["zs", "fs", "qa"]}

    # original-paper API spend (reconstructed)
    orig = {
        "spider": units["spider_zs"]["usd"] * (N["spider"]["dev"] + N["spider"]["L1"])
        + units["spider_fs"]["usd"] * (6 * N["spider"]["dev"] + N["spider"]["t25"]),
        "bird": units["bird_zs"]["usd"] * (N["bird"]["dev"] + N["bird"]["L1"])
        + units["bird_fs"]["usd"] * (6 * N["bird"]["dev"] + N["bird"]["t25"]),
        "tat_qa": tat_usd["zs"] * N["tat_qa"]["dev"] + tat_usd["fs"] * (N["tat_qa"]["dev"] + N["tat_qa"]["t25"])
        + tat_usd["qa"] * 4 * N["tat_qa"]["dev"],
    }
    # timed study: results/revision/C27/timing_study/timing*.json → items per hour (mean over translators)
    timing, per = {}, defaultdict(list)
    for f in sorted((OUT / "timing_study").glob("timing*.json")):
        t = J(f)
        for ds, n_items in [("spider", 30), ("bird", 20), ("tat_qa", 20)]:
            if t.get(f"{ds}_minutes"):
                per[ds].append(n_items / (t[f"{ds}_minutes"] / 60))
    timing = {ds: sum(v) / len(v) for ds, v in per.items()}
    gpu_p = OUT / "gpu_runtime.json"
    gpu = J(gpu_p) if gpu_p.exists() else {}

    scen = {}
    for ds in ["spider", "bird"]:
        n, w = N[ds], words(ds)
        fs = units[f"{ds}_fs"]["usd"]
        if ds in timing:
            hrs = lambda items: {"measured": items / timing[ds]}
        else:
            hrs = lambda items: {lbl: items * w / r for lbl, r in zip(["low_wph", "mid_wph", "high_wph"], a.wph)}
        gh = gpu.get(f"{ds}_student_hours")          # train + translate remaining 60% + dev
        rows = {
            "full_manual": {"human_items": n["train"], "gpt_calls": 0, "gpu_hours": 0},
            "full_gpt_r5": {"human_items": n["L3"], "gpt_calls": n["train"] - n["L3"], "gpu_hours": 0},
            "hybrid": {"human_items": n["L3"], "gpt_calls": n["t25"], "gpu_hours": gh},
            "as_run": {"human_items": n["L5"], "gpt_calls": n["t25"] + 7 * n["dev"], "gpu_hours": gh},
        }
        for k, r in rows.items():
            r["human_hours"] = {lbl: round(v, 1) for lbl, v in hrs(r["human_items"]).items()}
            r["human_usd"] = {lbl: round(v * a.hourly_usd, 0) for lbl, v in r["human_hours"].items()}
            r["api_usd"] = round(r["gpt_calls"] * fs, 2)
            r["gpu_usd"] = round(r["gpu_hours"] * a.gpu_usd_hour, 2) if (r["gpu_hours"] and a.gpu_usd_hour) else 0.0
        scen[ds] = {"words_per_item": round(w, 1), "scenarios": rows}

    rep = {"api_units_logged": units, "tat_tokenizer": tat, "tokenizer_to_logged_ratio": round(ratio, 3),
           "original_paper_api_usd_reconstructed": {k: round(v, 2) for k, v in orig.items()},
           "revision_api_usd_logged": revision_total, "assumptions": {"wph": a.wph, "hourly_usd": a.hourly_usd,
           "gpu_usd_hour": a.gpu_usd_hour, "timing_study": bool(timing), "gpu_runtime": bool(gpu)},
           "scenarios": scen}
    (OUT / "cost_table.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ["original_paper_api_usd_reconstructed", "revision_api_usd_logged",
                                          "tokenizer_to_logged_ratio"]}, indent=1))
    for ds, s in scen.items():
        print(f"== {ds} ({s['words_per_item']} words/item)")
        for k, r in s["scenarios"].items():
            print(f"  {k:12s} human_items={r['human_items']:5d} hours={r['human_hours']} api=${r['api_usd']} gpu_h={r['gpu_hours']}")


if __name__ == "__main__":
    main()

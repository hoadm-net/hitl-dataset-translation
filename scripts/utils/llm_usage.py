"""
Summarise LLM call logs (logs/llm_calls/*.jsonl): calls, tokens, cost — by script/run/day.

Usage:
  python scripts/utils/llm_usage.py                 # all logs
  python scripts/utils/llm_usage.py --by run        # group by LLM_RUN_TAG
  python scripts/utils/llm_usage.py --since 2026-11-29
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parents[2] / "logs" / "llm_calls"
PRICE_IN, PRICE_OUT, PRICE_CACHED = 0.20e-6, 1.25e-6, 0.02e-6  # fallback if cost missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--by", choices=["script", "run", "day", "model"], default="script")
    ap.add_argument("--since", default="")
    a = ap.parse_args()

    agg = defaultdict(lambda: defaultdict(float))
    for f in sorted(LOG_DIR.glob("*.jsonl")):
        if a.since and f.stem < a.since:
            continue
        for line in f.open(encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = {"script": r.get("script"), "run": r.get("run") or "-",
                   "day": f.stem, "model": r.get("model")}[a.by]
            g = agg[key]
            g["attempts"] += 1
            g["ok"] += r.get("status") == "ok"
            g["errors"] += r.get("status") != "ok"
            pt, ct = r.get("prompt_tokens") or 0, r.get("completion_tokens") or 0
            cached = r.get("cached_tokens") or 0
            g["in_tok"] += pt
            g["out_tok"] += ct
            cost = r.get("cost_usd")
            if cost is None:
                cost = (pt - cached) * PRICE_IN + cached * PRICE_CACHED + ct * PRICE_OUT
            g["cost"] += cost

    tot = defaultdict(float)
    print(f"{a.by:<40} {'ok':>8} {'err':>6} {'in_tok':>12} {'out_tok':>11} {'cost$':>9}")
    for k, g in sorted(agg.items(), key=lambda kv: -kv[1]["cost"]):
        print(f"{str(k)[:40]:<40} {int(g['ok']):>8} {int(g['errors']):>6} "
              f"{int(g['in_tok']):>12} {int(g['out_tok']):>11} {g['cost']:>9.3f}")
        for c in g:
            tot[c] += g[c]
    print(f"{'TOTAL':<40} {int(tot['ok']):>8} {int(tot['errors']):>6} "
          f"{int(tot['in_tok']):>12} {int(tot['out_tok']):>11} {tot['cost']:>9.3f}")


if __name__ == "__main__":
    main()

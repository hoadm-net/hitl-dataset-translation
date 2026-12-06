"""
prereg-v2 checks for the addendum (experiments A and B).

  prompts : (offline) with --prompt-variant orig the runner's templates are byte-identical to the
            phase-3 templates (vi) and to the v1 prompts saved next to es/tr R1; the neutral system
            prompts differ from the original only by the removed rule 2 line and the renumbering.
            Also checks that the 1% / 2% pools are prefixes of L1 in greedy order and reports their
            sizes per language.
  repro   : compares the 50-item R1 vi reproduction (data/spider/multilingual/vi/gpt/dev/r1_repro50)
            with the stored phase-3 R1: exact-match rate, mean char-level similarity, LLR difference.
  counts  : n = 1,034 for every addendum system in translations, G6 EA files and LLR items.

  python scripts/revision/addendum_checks.py prompts
  python scripts/revision/addendum_checks.py repro
  python scripts/revision/addendum_checks.py counts
Output: results/revision/addendum_checks/{prompts,repro,counts}.json; exit 1 if a hard check fails.
"""
from __future__ import annotations

import difflib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/revision"))
import systems as S  # noqa: E402

OUT = ROOT / "results/revision/addendum_checks"
ML = ROOT / "data/spider/multilingual"
LANGS = ["vi", "es", "tr"]


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def addendum_systems(lang: str) -> list[str]:
    v = "" if lang == "vi" else "_A"
    return (["r1_neutral", "r2_neutral", f"r3{v}_neutral", f"r5{v}_neutral"]
            + [f"seed{n}{v}" for n in S.ADDENDUM_SEED_N])


def check_prompts() -> tuple[dict, bool]:
    C13 = _load_module(ROOT / "scripts/revision/c13_translate_spider_ml.py", "c13")
    rep, ok = {}, True
    with tempfile.TemporaryDirectory() as tmp:
        for lang in LANGS:
            orig = C13.templates(lang, Path(tmp) / f"{lang}_o", "orig")
            neut = C13.templates(lang, Path(tmp) / f"{lang}_n", "neutral")
            if lang == "vi":
                ref = C13.TD._load_templates()
                ref_src = "scripts/spider/phase3_gpt/prompts"
            else:
                d = ML / lang / "gpt/dev/r1/prompts"
                ref = {f.stem: f.read_text(encoding="utf-8") for f in d.glob("*.txt")}
                ref_src = str(d.relative_to(ROOT))
            same = {k: orig[k] == ref.get(k) for k in orig}
            r = {"orig_identical_to": ref_src, "orig_identical": same}
            ok &= all(same.values())
            for k in ("system_fs", "system_zs"):
                diff = [l for l in difflib.ndiff(orig[k].splitlines(), neut[k].splitlines())
                        if l[:2] in ("- ", "+ ")]
                removed = [l[2:] for l in diff if l.startswith("- ")]
                added = [l[2:] for l in diff if l.startswith("+ ")]
                # allowed: rule 2 removed; "3. X"→"2. X", "4. X"→"3. X"
                renum_ok = all(any(a == f"{int(rm[0]) - 1}{rm[1:]}" for rm in removed if rm[:1].isdigit())
                               for a in added)
                rule2_gone = any(rm.startswith("2. Keep ALL technical terms in English") for rm in removed)
                extra = len(removed) - len(added) == 1
                r[f"{k}_neutral_diff"] = {"removed": removed, "added": added,
                                          "ok": bool(rule2_gone and renum_ok and extra)}
                ok &= r[f"{k}_neutral_diff"]["ok"]
            for k in ("user_fs", "user_zs", "example_block"):
                r[f"{k}_unchanged_in_neutral"] = neut[k] == orig[k]
                ok &= neut[k] == orig[k]
            # 1% / 2% pools: prefixes of L1 greedy order
            l1 = [x["id"] for x in C13.J(ROOT / "data/spider/extracted/seeds/L1_greedy.json")]
            pools = {}
            for n in S.ADDENDUM_SEED_N:
                seed = C13.human_seed(lang, "A", 1, n)
                ids = [s["id"] for s in seed]
                prefix = set(ids) <= set(l1[:n])
                pools[f"seed{n}"] = {"n_requested": n, "n_pool": len(ids), "prefix_of_L1": prefix,
                                     "n_sql_classes": len({s.get("sql_class") for s in seed})}
                ok &= prefix
            pools["nested_87_in_173"] = {s["id"] for s in C13.human_seed(lang, "A", 1, 87)} <= \
                {s["id"] for s in C13.human_seed(lang, "A", 1, 173)}
            ok &= pools["nested_87_in_173"]
            r["pools"] = pools
            rep[lang] = r
    return rep, ok


def check_repro() -> tuple[dict, bool]:
    from utils.llr import item_llr
    new_dir = ML / "vi/gpt/dev/r1_repro50"
    new = [json.loads(l) for l in open(new_dir / "translations.jsonl", encoding="utf-8")]
    old = {r["question"]: r["question_vi"] for r in
           json.loads((ROOT / "data/spider/gpt/dev_rounds/round_1/translations.json").read_text(encoding="utf-8"))}
    rows = []
    for r in new:
        o = old[r["question"]]
        n = r["question_tgt"]
        lo, ln = item_llr(r["question"], o, "spider42")["llr"], item_llr(r["question"], n, "spider42")["llr"]
        rows.append({"id": r["id"], "exact": o.strip() == n.strip(),
                     "char_sim": round(difflib.SequenceMatcher(None, o, n).ratio(), 4),
                     "llr_old": lo, "llr_new": ln, "old": o, "new": n})
    defined = [x for x in rows if x["llr_old"] == x["llr_old"] and x["llr_new"] == x["llr_new"]]
    rep = {"n": len(rows), "exact_match_rate": round(sum(x["exact"] for x in rows) / len(rows), 4),
           "mean_char_sim": round(sum(x["char_sim"] for x in rows) / len(rows), 4),
           "llr_old_mean": round(sum(x["llr_old"] for x in defined) / max(1, len(defined)), 4),
           "llr_new_mean": round(sum(x["llr_new"] for x in defined) / max(1, len(defined)), 4),
           "n_llr_defined": len(defined), "items": rows,
           "note": "teacher is sampled; descriptive check, not a gate (prereg-v2)"}
    return rep, True


def check_counts() -> tuple[dict, bool]:
    rep, ok = {}, True
    llr = {}
    p = ROOT / "results/revision/C5/llr_registry_items.jsonl"
    if p.exists():
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            if r["inv"] == "spider42" and r["schema"] == "A" and r["ds"] == "spider":
                llr.setdefault((r["lang"], r["system"]), set()).add(r["key"])
    for lang in LANGS:
        for name in addendum_systems(lang):
            tr = len(S.load_system("spider", lang, name)) if name in S.list_systems("spider", lang) else 0
            ea_p = ROOT / f"results/revision/G6/spider_{lang}/{name}.jsonl"
            ea = len({json.loads(l)["key"] for l in open(ea_p, encoding="utf-8")}) if ea_p.exists() else 0
            n_llr = len(llr.get((lang, name), ()))
            good = tr == ea == n_llr == 1034
            rep[f"{lang}/{name}"] = {"translations": tr, "ea": ea, "llr": n_llr, "ok": good}
            ok &= good
    return rep, ok


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "prompts"
    fn = {"prompts": check_prompts, "repro": check_repro, "counts": check_counts}[what]
    rep, ok = fn()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{what}.json").write_text(json.dumps({"ok": ok, **rep}, ensure_ascii=False, indent=1), encoding="utf-8")
    summary = {k: v for k, v in rep.items() if k != "items"}
    print(json.dumps({"ok": ok, **summary}, ensure_ascii=False, indent=1)[:4000])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

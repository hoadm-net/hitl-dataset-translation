"""
Generate every table of the Supplementary Material (S1–S16) from the released result files.

    python scripts/make_supplement.py           # write tables
    python scripts/make_supplement.py --check   # also compare with the numbers printed in the PDF

Outputs (results/revision/supplement/):
    tables/S{n}.tex   one booktabs tabular per table
    tables.md         the same tables in Markdown
    check_report.md   (--check) every cell whose generated value differs from the PDF

Pure CPU; reads committed result files only; never writes outside results/revision/supplement/.
Conventions: EA in per cent (1 decimal); differences in points, first − second system, with the
95% Newcombe interval for paired proportions; LLR / similarity metrics 3 decimals.

Table → source
  S1  exemplar selection           EA_qwen_summary.json, EA_gpt_summary.json
                                   (paired "r5*_sel-*__vs__r5*", i.e. alternative − QF-BKD)
  S2  EA by evaluator              per-item jsonl: G6/{ds}_{lang}/ (Qwen), C21/ (GPT),
                                   G7/llama31_8b/spider_{lang}/ (Llama; BIRD not run).
                                   Turkish Llama: the 1,023 items present for every system.
  S3  student comparisons          Qwen/GPT: paired entries of EA_{qwen,gpt}_summary.json;
                                   Llama: utils.paired_stats.paired_binary on G7 items (same item set as S2)
  S4  unified vs official BIRD     G6_official/{ds}_{lang}/*.jsonl (fields ours, bird_off)
  S5  student comparisons, S4 rule paired_binary on the same G6_official items, paired by id
  S6  metric system means          C22/metric_agreement.json → system_means
  S7  system-level Spearman        C22/metric_agreement.json → system_level (EA = Qwen evaluator)
  S8  metrics vs human meaning     H2/analysis.json → {spider,bird}_vi.C26_metric_vs_meaning
  S9  held-out R5 vs human         C16/heldout_human_vs_gpt.json (paired t CI, TOST ε = 0.01)
  S10 saturation                   C24/saturation_ml.json (k* = step rule ε = 0.002)
  S11 RQ1 tests es/tr              C7/round_tests_llr_ml.json (own inventory = {lang}_auto20)
  S12 contamination                C18/contamination.json
  S13 human error labels           H2/analysis.json → by_system (mean of human1, human2)
  S14 label logit                  H2/analysis.json → C25b_logit
  S15 value restoration            C29/value_restore.json
  S16 fine-tuning configuration    P5/finetune_config_actual.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from utils.paired_stats import paired_binary  # noqa: E402

R = ROOT / "results/revision"
OUT = R / "supplement"
MINUS = "−"   # typographic minus, as printed in the PDF
DASH = "–"    # en dash = "not available"

# setting label, dataset/lang key used in summaries, variant suffix
SETTINGS = [
    ("Spider vi", "spider", "vi", ""),
    ("Spider es, orig-val", "spider", "es", "_A"),
    ("Spider es, en-val", "spider", "es", "_B"),
    ("Spider tr, orig-val", "spider", "tr", "_A"),
    ("Spider tr, en-val", "spider", "tr", "_B"),
    ("BIRD vi", "bird", "vi", ""),
]


# ── formatting helpers ─────────────────────────────────────────────────────────

def _m(s: str) -> str:
    return s.replace("-", MINUS)


def num(x, d: int = 3) -> str:
    """Unsigned number, d decimals."""
    return DASH if x is None else _m(f"{x:.{d}f}")


def sgn(x, d: int = 1) -> str:
    """Signed number, d decimals (keeps the sign of a rounded −0.0, as in the PDF)."""
    return DASH if x is None else _m(f"{x:+.{d}f}")


def pct(x, d: int = 1) -> str:
    return DASH if x is None else f"{100 * x:.{d}f}"


def ci(lo, hi, d: int = 1, scale: float = 1.0) -> str:
    return f"[{sgn(lo * scale, d)}, {sgn(hi * scale, d)}]"


def diff_ci(p: dict | None, level: str = "95") -> str:
    """Paired-binary result → '−2.6 [−4.7, −0.5]' in points with the Newcombe interval."""
    if p is None:
        return DASH
    lo, hi = p["ci"][level]["newcombe"]
    return f"{sgn(100 * p['diff'])} {ci(lo, hi, 1, 100)}"


def pval(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# ── loading ────────────────────────────────────────────────────────────────────

def J(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def ea_items(path: Path, key: str = "key", field: str = "ea") -> dict[str, int]:
    return {r[key]: int(r[field]) for r in jsonl(path)} if path.exists() else {}


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs)


_CACHE: dict = {}


def summary(ev: str) -> dict:
    if ev not in _CACHE:
        _CACHE[ev] = J(R / f"EA_{ev}_summary.json")
    return _CACHE[ev]


def eval_dir(ev: str, ds: str, lang: str) -> Path:
    if ev == "qwen":
        return R / "G6" / f"{ds}_{lang}"
    if ev == "gpt":
        return R / "C21" / (ds if lang == "vi" else f"{ds}_{lang}")
    return R / "G7/llama31_8b" / f"{ds}_{lang}"


def llama_items(ds: str, lang: str) -> dict[str, dict[str, int]]:
    """Llama evaluator items restricted to the keys present for every system (1,023 for tr)."""
    d = eval_dir("llama", ds, lang)
    if not d.exists():
        return {}
    sysm = {f.stem: ea_items(f) for f in sorted(d.glob("*.jsonl"))}
    common = set.intersection(*(set(m) for m in sysm.values()))
    return {s: {k: m[k] for k in common} for s, m in sysm.items()}


def paired_from(sysm: dict[str, dict[str, int]], a: str, b: str) -> dict | None:
    if a not in sysm or b not in sysm:
        return None
    ks = sorted(set(sysm[a]) & set(sysm[b]))
    return paired_binary([sysm[a][k] for k in ks], [sysm[b][k] for k in ks])


def systems_for(ds: str, lang: str, v: str) -> dict[str, str]:
    """Display label → registry name for the main systems of one setting."""
    if ds == "bird":
        return {"English": "en", "R1 zero-shot": "r1", "R2 LLM exemplars": "r2", "R5 full-GPT": "r5",
                "Student (Qwen)": "oss", "Student (Llama)": None, "MADLAD": "madlad", "Published human": None}
    if lang == "vi":
        return {"English": "en", "R1 zero-shot": "r1", "R2 LLM exemplars": "r2", "R5 full-GPT": "r5",
                "Student (Qwen)": "oss", "Student (Llama)": "oss_llama", "MADLAD": "madlad",
                "Published human": "human_ms_vi"}
    return {"English": "en", "R1 zero-shot": "r1", "R2 LLM exemplars": "r2", "R5 full-GPT": f"r5{v}",
            "Student (Qwen)": f"oss_qwen{v}", "Student (Llama)": f"oss_llama{v}", "MADLAD": "madlad",
            "Published human": f"human{v}"}


# ── table container ────────────────────────────────────────────────────────────

class Table:
    def __init__(self, tid: str, caption: str, columns: list[str]):
        self.id, self.caption, self.columns = tid, caption, columns
        self.groups: list[tuple[str | None, list[tuple[str, list[str]]]]] = []
        self.notes: list[str] = []

    def group(self, title: str | None):
        self.groups.append((title, []))

    def row(self, label: str, cells: list[str]):
        if not self.groups:
            self.group(None)
        assert len(cells) == len(self.columns) - 1, (self.id, label, cells)
        self.groups[-1][1].append((label, cells))

    def cells(self) -> dict[tuple[str, str], str]:
        out = {}
        for g, rows in self.groups:
            for label, cells in rows:
                rk = f"{g} / {label}" if g else label
                for col, c in zip(self.columns[1:], cells):
                    out[(rk, col)] = c
        return out

    # renderers
    def to_tex(self) -> str:
        def esc(s: str) -> str:
            s = s.replace("\\", r"\textbackslash{}")
            for a, b in [("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")]:
                s = s.replace(a, b)
            return (s.replace(MINUS, "$-$").replace(DASH, "--").replace("<", "$<$").replace(">", "$>$")
                    .replace("−", "$-$"))
        n = len(self.columns)
        lines = [f"% {self.id}. {self.caption}", f"% generated by scripts/make_supplement.py — do not edit",
                 r"\begin{tabular}{l" + "r" * (n - 1) + "}", r"\toprule",
                 " & ".join(esc(c) for c in self.columns) + r" \\", r"\midrule"]
        for i, (g, rows) in enumerate(self.groups):
            if g:
                if i:
                    lines.append(r"\midrule")
                lines.append(rf"\multicolumn{{{n}}}{{l}}{{\emph{{{esc(g)}}}}} \\")
            for label, cells in rows:
                lines.append(" & ".join([esc(label)] + [esc(c) for c in cells]) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", ""]
        return "\n".join(lines)

    def to_md(self) -> str:
        lines = [f"### {self.id}. {self.caption}", ""]
        lines.append("| " + " | ".join(self.columns) + " |")
        lines.append("|" + "---|" * len(self.columns))
        for g, rows in self.groups:
            if g:
                lines.append(f"| **{g}** |" + " |" * (len(self.columns) - 1))
            for label, cells in rows:
                lines.append("| " + " | ".join([label] + cells) + " |")
        for note in self.notes:
            lines += ["", f"_Note: {note}_"]
        return "\n".join(lines) + "\n"


# ── S1 ─────────────────────────────────────────────────────────────────────────

def table_s1() -> Table:
    sels = [("Random42", "random42"), ("Random123", "random123"), ("Random456", "random456"), ("R-BM25", "rbm25")]
    t = Table("S1", "EA of R5 with QF-BKD exemplars (%) and alternative − QF-BKD (points, 95% Newcombe CI).",
              ["Setting", "QF-BKD"] + [s for s, _ in sels])
    for ev, name in [("qwen", "Evaluator: Qwen2.5-Coder-7B"), ("gpt", "Evaluator: gpt-5.4-nano")]:
        t.group(name)
        for label, ds, lang, v in SETTINGS:
            rep = summary(ev)[f"{ds}/{lang}"]
            r5 = f"r5{v}"
            ps = [rep["paired"][f"{r5}_sel-{s}__vs__{r5}"] for _, s in sels]
            t.row(label, [pct(ps[0]["mean_b"])] + [diff_ci(p) for p in ps])
    return t


# ── S2 ─────────────────────────────────────────────────────────────────────────

def table_s2() -> Table:
    t = Table("S2", "EA (%) by evaluator. es/tr: R5, students and published translations in the stated "
                    "variant; R1/R2 do not depend on it. Turkish Llama: the 1,023 items common to all systems.",
              ["System", "Qwen2.5-Coder-7B", "gpt-5.4-nano", "Llama-3.1-8B"])
    for label, ds, lang, v in SETTINGS:
        t.group(label)
        llama = llama_items(ds, lang)
        for disp, name in systems_for(ds, lang, v).items():
            if name is None:
                continue
            vals = []
            for ev in ("qwen", "gpt"):
                m = ea_items(eval_dir(ev, ds, lang) / f"{name}.jsonl")
                vals.append(pct(mean(m.values())) if m else DASH)
            vals.append(pct(mean(llama[name].values())) if name in llama else DASH)
            t.row(disp, vals)
    t.notes.append("The BIRD rows fall below the printed page area of the PDF; they are generated here.")
    return t


# ── S3 ─────────────────────────────────────────────────────────────────────────

def _student_pairs(ds, lang, v):
    if ds == "bird":
        return [("Qwen-R5", "oss", "r5"), ("Qwen-MT", "oss", "madlad")]
    q, l = ("oss", "oss_llama") if lang == "vi" else (f"oss_qwen{v}", f"oss_llama{v}")
    r5 = f"r5{v}"
    return [("Qwen-R5", q, r5), ("Qwen-MT", q, "madlad"), ("Llama-R5", l, r5), ("Llama-MT", l, "madlad")]


def table_s3() -> Table:
    t = Table("S3", "Paired EA differences (points, 95% Newcombe CI) between students, R5 and MT, by evaluator.",
              ["Comparison", "Qwen2.5-Coder-7B", "gpt-5.4-nano", "Llama-3.1-8B"])
    for label, ds, lang, v in SETTINGS:
        t.group(label)
        llama = llama_items(ds, lang)
        for disp, a, b in _student_pairs(ds, lang, v):
            cells = [diff_ci(summary(ev)[f"{ds}/{lang}"]["paired"].get(f"{a}__vs__{b}")) for ev in ("qwen", "gpt")]
            cells.append(diff_ci(paired_from(llama, a, b)))
            t.row(disp.replace("-", MINUS), cells)
    return t


# ── S4 / S5 ────────────────────────────────────────────────────────────────────

def _official(ds: str, lang: str, name: str) -> list[dict]:
    p = R / "G6_official" / f"{ds}_{lang}" / f"{name}.jsonl"
    return jsonl(p) if p.exists() else []


def table_s4() -> Table:
    t = Table("S4", "EA (%, Qwen evaluator) under the unified rule and the official BIRD rule, re-executed predictions.",
              ["System", "Unified rule", "Official BIRD rule"])
    for label, ds, lang, v in SETTINGS:
        t.group(label)
        names = {"English": "en", "R1": "r1", "R2": "r2", "R5": "r5" + v, "MADLAD": "madlad"}
        if ds == "bird":
            names |= {"Student (Qwen)": "oss", "No-seed student": "oss_e5_zeroshot"}
        elif lang == "vi":
            names |= {"Student (Qwen)": "oss", "Student (Llama)": "oss_llama", "No-seed student": "oss_e5_zeroshot",
                      "Published human": "human_ms_vi"}
        else:
            names |= {"Student (Qwen)": f"oss_qwen{v}", "Student (Llama)": f"oss_llama{v}", "Published human": f"human{v}"}
        for disp, name in names.items():
            rows = _official(ds, lang, name)
            t.row(disp, [pct(mean(r["ours"] for r in rows)), pct(mean(r["bird_off"] for r in rows))])
    return t


def table_s5() -> Table:
    t = Table("S5", "Student comparisons (points, 95% Newcombe CI) under the unified and the official BIRD rule.",
              ["Comparison", "Unified rule", "Official BIRD rule"])
    for label, ds, lang, v in SETTINGS:
        t.group(label)
        for disp, a, b in _student_pairs(ds, lang, v):
            A = {r["id"]: r for r in _official(ds, lang, a)}
            B = {r["id"]: r for r in _official(ds, lang, b)}
            ks = sorted(set(A) & set(B))
            cells = [diff_ci(paired_binary([A[k][f] for k in ks], [B[k][f] for k in ks])) for f in ("ours", "bird_off")]
            t.row(disp.replace("-", MINUS), cells)
    return t


# ── S6 / S7 / S8 ───────────────────────────────────────────────────────────────

def table_s6() -> Table:
    c22 = J(R / "C22/metric_agreement.json")
    t = Table("S6", "System means of translation metrics and EA (Spider dev). chrF++/COMET vs published human "
                    "translations; EA_Q / EA_G = Qwen / GPT evaluator (%).",
              ["System", "BtSim opus", "BtSim nllb", "e5", "chrF++", "COMET", "LLR all", "EA_Q", "EA_G"])
    spec = {"vi": ("Vietnamese", ["r1", "r2", "r3", "r5", "r7", "madlad", "oss", "oss_llama", "oss_e5_zeroshot"]),
            "es": ("Spanish (orig-val)", ["r1", "r2", "r3_A", "r5_A", "r7_A", "madlad", "oss_qwen_A", "oss_llama_A"]),
            "tr": ("Turkish (orig-val)", ["r1", "r2", "r3_A", "r5_A", "r7_A", "madlad", "oss_qwen_A", "oss_llama_A"])}
    disp = {"r1": "R1", "r2": "R2", "r3": "R3", "r5": "R5", "r7": "R7", "madlad": "MADLAD", "oss": "Student (Qwen)",
            "oss_qwen": "Student (Qwen)", "oss_llama": "Student (Llama)", "oss_e5_zeroshot": "No-seed student"}
    for lang, (title, names) in spec.items():
        t.group(title)
        for s in names:
            m = c22[lang]["system_means"][s]
            g = m.get
            t.row(disp[re.sub(r"_[AB]$", "", s)],
                  [num(g("btsim_opus")), num(g("btsim_nllb")), num(g("e5sim")), num(g("chrf"), 1), num(g("comet22")),
                   num(g("llr")), pct(g("ea_qwen")) if g("ea_qwen") is not None else DASH,
                   pct(g("ea_gpt")) if g("ea_gpt") is not None else DASH])
    return t


def table_s7() -> Table:
    c22 = J(R / "C22/metric_agreement.json")
    t = Table("S7", "Spearman correlations across systems between each metric and LLR_all or EA (Qwen evaluator), Spider dev.",
              ["Metric", "vi LLR", "vi EA", "es LLR", "es EA", "tr LLR", "tr EA"])
    for disp, m in [("BtSim opus", "btsim_opus"), ("BtSim nllb", "btsim_nllb"), ("e5", "e5sim"),
                    ("chrF++", "chrf"), ("COMET", "comet22"), ("LLR all", "llr")]:
        cells = []
        for lang in ("vi", "es", "tr"):
            sl = c22[lang]["system_level"]
            cells.append(DASH if m == "llr" else sgn(sl[f"{m}~llr"]["rho"], 2))
            cells.append(sgn(sl[f"{m}~ea_qwen"]["rho"], 2))
        t.row(disp, cells)
    return t


def table_s8() -> Table:
    h2 = J(R / "H2/analysis.json")
    t = Table("S8", "Spearman correlation of item-level metrics with the mean human meaning rating (Vietnamese).",
              ["Metric", "Spider vi", "BIRD vi"])
    for disp, m in [("BtSim opus", "btsim_opus"), ("BtSim nllb", "btsim_nllb"), ("e5", "e5sim"), ("COMET", "comet22")]:
        t.row(disp, [sgn(h2[d]["C26_metric_vs_meaning"][m]["spearman_vs_meaning"], 2)
                     if m in h2[d]["C26_metric_vs_meaning"] else DASH for d in ("spider_vi", "bird_vi")])
    return t


# ── S9 ─────────────────────────────────────────────────────────────────────────

def table_s9() -> Table:
    c16 = J(R / "C16/heldout_human_vs_gpt.json")
    t = Table("S9", "Held-out comparison of R5 and human translations (L5 \\ L3). Diff. = R5 − human, 95% t CI; "
                    "Equiv. = TOST at ε = 0.01.",
              ["Metric", "n", "R5", "Human", "Diff.", "95% CI", "Equiv."])
    sets = [("Spider vi", "spider/vi", "gpt_r5_vs_human", "q"),
            ("Spider es (orig-val)", "spider/es", "gpt_r5_A_vs_human_A", "q"),
            ("Spider es (en-val)", "spider/es", "gpt_r5_B_vs_human_B", "q"),
            ("Spider tr (orig-val)", "spider/tr", "gpt_r5_A_vs_human_A", "q"),
            ("Spider tr (en-val)", "spider/tr", "gpt_r5_B_vs_human_B", "q"),
            ("BIRD vi (question)", "bird/vi", "gpt_r5_vs_human", "q")]
    mets = [("BtSim opus", "btsim_opus_{f}", True), ("BtSim nllb", "btsim_nllb_{f}", True), ("e5", "e5sim_{f}", True),
            ("LLR all", "llr_spider42_A", False), ("LLR no-schema", "llr_spider42_B", False)]
    for title, base, pair, f in sets:
        t.group(title)
        for disp, m, tost in mets:
            e = c16.get(f"{base}/{m.format(f=f)}/{pair}")
            if e is None:
                continue
            p = e["paired"]
            lo, hi = p["ci"]["95"]["t"]
            eq = ("yes" if e["tost_eps0.01"]["equivalent"] else "no") if tost else DASH
            t.row(disp, [str(p["n"]), num(p["mean_x"]), num(p["mean_y"]), sgn(p["diff"], 3), ci(lo, hi, 3), eq])
    return t


# ── S10 ────────────────────────────────────────────────────────────────────────

def _k90(e: dict) -> str:
    f = e["fit"]
    if not f.get("identifiable"):
        return "n.i."
    if f["k90"] > 25:
        return ">25"
    lo, hi = e["k90_ci95"]
    b = lambda x: ">25" if x > 25 else f"{x:.1f}"  # noqa: E731
    return f"{f['k90']:.1f} [{b(lo)}, {b(hi)}]"


def table_s10() -> Table:
    c24 = J(R / "C24/saturation_ml.json")
    rounds = ["r1", "r3", "r4", "r5", "r6", "r7"]
    t = Table("S10", "Saturation of localisation and EA with the human seed. LLR as a proportion, EA in %; "
                     "k* (step rule, ε = 0.002) and k90 in % of the training split.",
              ["Measure", "R1", "R3 (5%)", "R4 (10%)", "R5 (15%)", "R6 (20%)", "R7 (25%)", "k*", "k90 [95% CI]"])
    sets = [("Spider vi", "spider/vi", "q"), ("Spider es, orig-val", "spider/es_A", "q"),
            ("Spider es, en-val", "spider/es_B", "q"), ("Spider tr, orig-val", "spider/tr_A", "q"),
            ("Spider tr, en-val", "spider/tr_B", "q"), ("BIRD vi", "bird/vi", "qe")]
    for title, base, f in sets:
        t.group(title)
        for disp, key, is_ea in [("LLR all", f"llr_spider42_A_{f}", False), ("LLR no-schema", f"llr_spider42_B_{f}", False),
                                 ("EA (Qwen)", "ea_qwen", True), ("EA (GPT)", "ea_gpt", True)]:
            e = c24[f"{base}/{key}"]
            vals = [pct(e["means"][r]) if is_ea else num(e["means"][r]) for r in rounds]
            t.row(disp, vals + [str(e["kstar_step"]["0.002"]), _k90(e)])
    return t


# ── S11 / S12 ──────────────────────────────────────────────────────────────────

def table_s11() -> Table:
    c7 = J(R / "C7/round_tests_llr_ml.json")
    t = Table("S11", "RQ1 tests for Spanish and Turkish by seed variant and lexeme inventory. R2 − R1 with two-sided "
                     "Wilcoxon p; R3 − R2 with one-sided Wilcoxon p (H1). n: items with at least one lexeme.",
              ["Setting / inventory", "n", "R2 − R1", "p", "R3 − R2", "p (one-sided)"])
    for lang in ("es", "tr"):
        for v, vn in (("A", "orig-val"), ("B", "en-val")):
            t.group(f"{lang}, {vn}")
            for disp, inv in [("LLR all", "spider42_A"), ("LLR no-schema", "spider42_B"),
                              ("own inventory", f"{lang}_auto20_A"), ("own inventory, no-schema", f"{lang}_auto20_B")]:
                e = c7[f"spider/{lang}_{v}/{inv}_q"]
                a, b = e["H1b_r2_vs_r1"], e["H1_r3_vs_r2"]
                t.row(disp, [str(a["n"]), sgn(a["diff"], 3), pval(a["wilcoxon_two_sided_p"]),
                             sgn(b["diff"], 3), pval(b["wilcoxon_greater_p"])])
    return t


def table_s12() -> Table:
    c18 = J(R / "C18/contamination.json")
    t = Table("S12", "Distance of zero-shot LLM output (R1) and MADLAD from the published human translations "
                     "(Spider dev): chrF++ and exact-match share (%).",
              ["Reference", "n", "chrF++ R1-ref", "chrF++ MADLAD-ref", "chrF++ R1-MADLAD", "Exact R1", "Exact MADLAD"])
    for disp, k in [("Vietnamese, MultiSpider", "vi/human_ms_vi"), ("Spanish, MultiSpider (orig-val)", "es/human_A"),
                    ("Spanish, MultiSpider (en-val)", "es/human_B"), ("Turkish, TURSpider (orig-val)", "tr/human_A"),
                    ("Turkish, TURSpider (en-val)", "tr/human_B")]:
        e = c18[k]
        t.row(disp, [str(e["n"]), num(e["chrf_r1_vs_ref"], 1), num(e["chrf_other_vs_ref"], 1),
                     num(e["chrf_r1_vs_other"], 1), pct(e["exact_r1_eq_ref"]), pct(e["exact_other_eq_ref"])])
    return t


# ── S13 / S14 ──────────────────────────────────────────────────────────────────

LABELS = [("Over-translation", "over_translation"), ("Schema leakage", "schema_leakage"),
          ("Question type changed", "question_type_change"), ("Quantity/comparison", "quantity_or_comparison_error"),
          ("Missing condition", "missing_condition"), ("Broken match value", "broken_match_value"),
          ("Other", "other"), ("References usable", "refs_ok")]


def table_s13() -> Table:
    h2 = J(R / "H2/analysis.json")
    t = Table("S13", "Human error labels by system (Vietnamese; % of rated items, mean of two raters).",
              ["Label", "MADLAD", "R1", "R5", "Student"])
    for ds, title in [("spider_vi", "Spider vi"), ("bird_vi", "BIRD vi")]:
        t.group(title)
        bs = h2[ds]["by_system"]
        for disp, lab in LABELS:
            t.row(disp, [pct(mean(bs[r][s][lab] for r in ("human1", "human2"))) for s in ("madlad", "r1", "r5", "oss")])
    return t


def table_s14() -> Table:
    h2 = J(R / "H2/analysis.json")
    t = Table("S14", "Logistic regression of execution success (Qwen evaluator) on human error labels, controlling "
                     "for system. –: < 5 occurrences, not in the model; not estimable: |coef| > 10 (separation).",
              ["Label", "Spider coef.", "Spider p", "BIRD coef.", "BIRD p"])
    for disp, lab in LABELS:
        cells = []
        for ds in ("spider_vi", "bird_vi"):
            lg = h2[ds]["C25b_logit"]
            if lab not in lg["coef"]:
                cells += [DASH, DASH]
            elif abs(lg["coef"][lab]) > 10:
                cells += ["not estimable", ""]
            else:
                cells += [sgn(lg["coef"][lab], 2), f"{lg['p'][lab]:.3f}"]
        t.row(disp, cells)
    return t


# ── S15 / S16 ──────────────────────────────────────────────────────────────────

def table_s15() -> Table:
    c29 = J(R / "C29/value_restore.json")
    t = Table("S15", "Value restoration for the Qwen students (gpt-5.4-nano evaluator). Gain with 95% Newcombe CI; "
                     "gaps = student − R5 before/after repair (points).",
              ["Student / values / method", "Changed", "EA before", "EA after", "Gain", "Gap before", "Gap after"])
    for lang, s, title in [("vi", "oss", "vi Qwen"), ("es", "oss_qwen_A", "es Qwen, orig-val"),
                           ("es", "oss_qwen_B", "es Qwen, en-val"), ("tr", "oss_qwen_A", "tr Qwen, orig-val"),
                           ("tr", "oss_qwen_B", "tr Qwen, en-val")]:
        t.group(title)
        for vals in ("oracle", "dbmatch"):
            for meth in ("append", "postedit"):
                e = c29[f"{lang}/{s}/{vals}-{meth}"]
                fo, fr = e["fixed_vs_orig"], e["fixed_vs_gpt_r5"]
                changed = sum(n for k, n in e["fix_counts"].items() if k != "unchanged")
                t.row(f"{vals} {meth}", [str(changed), pct(fo["mean_b"]), pct(fo["mean_a"]), diff_ci(fo),
                                         sgn(100 * e["orig_vs_gpt_r5_diff"]), sgn(100 * fr["diff"])])
    return t


def table_s16() -> Table:
    p5 = J(R / "P5/finetune_config_actual.json")
    t = Table("S16", "Fine-tuning configuration of the Vietnamese Qwen students, read from the released checkpoints.",
              ["Model", "LoRA r", "alpha", "Dropout", "Batch/device", "Eff. batch", "Epochs", "Steps", "Peak LR", "Peak step"])
    for disp, k in [("Spider vi", "hoadm/qwen25-spider-translator-vi"), ("BIRD vi", "hoadm/qwen25-bird-translator-vi")]:
        e = p5[k]
        t.row(disp, [str(e["lora_r"]), str(e["lora_alpha"]), f"{e['lora_dropout']:.2f}",
                     str(e["train_batch_size_per_device"]), str(int(e["implied_eff_batch"])), str(e["epochs"]),
                     str(e["max_steps"]), f"{e['peak_lr']:.1e}", str(e["peak_step"])])
    return t


TABLES = [table_s1, table_s2, table_s3, table_s4, table_s5, table_s6, table_s7, table_s8,
          table_s9, table_s10, table_s11, table_s12, table_s13, table_s14, table_s15, table_s16]


# ── values printed in the PDF (transcribed; "group / row | cell | cell ...") ───────

PDF = {
"S1": """
Evaluator: Qwen2.5-Coder-7B / Spider vi | 74.4 | −1.0 [−2.8,+0.9] | +0.1 [−1.8,+1.9] | −1.1 [−3.0,+0.9] | +0.0 [−1.9,+1.9]
Evaluator: Qwen2.5-Coder-7B / Spider es, orig-val | 74.7 | +0.0 [−1.2,+1.2] | +0.0 [−1.3,+1.3] | +0.9 [−0.5,+2.3] | −0.8 [−2.1,+0.6]
Evaluator: Qwen2.5-Coder-7B / Spider es, en-val | 74.4 | +1.3 [−0.1,+2.6] | +0.9 [−0.5,+2.3] | +0.7 [−0.6,+1.9] | +0.2 [−1.3,+1.7]
Evaluator: Qwen2.5-Coder-7B / Spider tr, orig-val | 66.0 | +0.9 [−1.2,+3.0] | +1.5 [−0.6,+3.5] | +0.0 [−2.1,+2.1] | −0.8 [−2.9,+1.3]
Evaluator: Qwen2.5-Coder-7B / Spider tr, en-val | 66.5 | −0.2 [−2.3,+2.0] | +1.5 [−0.6,+3.5] | −0.8 [−2.9,+1.4] | +0.5 [−1.6,+2.5]
Evaluator: Qwen2.5-Coder-7B / BIRD vi | 34.7 | +0.1 [−1.5,+1.6] | −0.5 [−2.1,+1.0] | +0.0 [−1.5,+1.5] | −1.1 [−2.6,+0.4]
Evaluator: gpt-5.4-nano / Spider vi | 70.2 | −2.5 [−5.0,−0.1] | −3.5 [−5.9,−1.1] | −2.4 [−4.7,−0.1] | −2.9 [−5.2,−0.6]
Evaluator: gpt-5.4-nano / Spider es, orig-val | 71.4 | −1.3 [−3.3,+0.8] | −0.6 [−2.7,+1.6] | −0.3 [−2.5,+1.9] | −0.5 [−2.7,+1.7]
Evaluator: gpt-5.4-nano / Spider es, en-val | 71.0 | −0.2 [−2.4,+2.0] | −0.1 [−2.3,+2.1] | −0.4 [−2.5,+1.7] | −0.4 [−2.5,+1.8]
Evaluator: gpt-5.4-nano / Spider tr, orig-val | 65.4 | −0.8 [−3.5,+1.9] | +0.1 [−2.5,+2.6] | −0.9 [−3.4,+1.7] | −1.4 [−3.9,+1.2]
Evaluator: gpt-5.4-nano / Spider tr, en-val | 66.3 | −1.4 [−4.0,+1.3] | −0.1 [−2.7,+2.5] | −1.5 [−4.1,+1.2] | −0.6 [−3.0,+1.8]
Evaluator: gpt-5.4-nano / BIRD vi | 37.7 | +0.7 [−1.3,+2.6] | +0.1 [−1.8,+2.0] | +0.5 [−1.5,+2.5] | −0.5 [−2.4,+1.5]
""",
"S2": """
Spider vi / English | 78.2 | 72.0 | 65.3
Spider vi / R1 zero-shot | 75.3 | 69.4 | 61.5
Spider vi / R2 LLM exemplars | 76.7 | 70.1 | 62.0
Spider vi / R5 full-GPT | 74.4 | 70.2 | 59.8
Spider vi / Student (Qwen) | 71.8 | 66.9 | 58.1
Spider vi / Student (Llama) | 71.5 | 65.9 | –
Spider vi / MADLAD | 64.6 | 56.6 | 48.6
Spider vi / Published human | 63.5 | 56.7 | –
Spider es, orig-val / English | 78.2 | 72.0 | 65.3
Spider es, orig-val / R1 zero-shot | 75.0 | 70.5 | 63.1
Spider es, orig-val / R2 LLM exemplars | 77.3 | 73.1 | 63.5
Spider es, orig-val / R5 full-GPT | 74.7 | 71.4 | 62.5
Spider es, orig-val / Student (Qwen) | 71.7 | 67.2 | 59.1
Spider es, orig-val / Student (Llama) | 72.4 | 68.1 | 60.7
Spider es, orig-val / MADLAD | 68.6 | 64.6 | 57.5
Spider es, orig-val / Published human | 66.9 | 61.7 | 55.4
Spider es, en-val / English | 78.2 | 72.0 | 65.3
Spider es, en-val / R1 zero-shot | 75.0 | 70.5 | 63.1
Spider es, en-val / R2 LLM exemplars | 77.3 | 73.1 | 63.5
Spider es, en-val / R5 full-GPT | 74.4 | 71.0 | 63.1
Spider es, en-val / Student (Qwen) | 72.0 | 67.2 | 60.0
Spider es, en-val / Student (Llama) | 72.2 | 69.9 | 61.1
Spider es, en-val / MADLAD | 68.6 | 64.6 | 57.5
Spider es, en-val / Published human | 70.2 | 64.8 | 59.8
Spider tr, orig-val / English | 78.2 | 72.7 | 65.4
Spider tr, orig-val / R1 zero-shot | 67.8 | 66.0 | 53.8
Spider tr, orig-val / R2 LLM exemplars | 69.9 | 66.4 | 55.8
Spider tr, orig-val / R5 full-GPT | 66.0 | 65.4 | 52.1
Spider tr, orig-val / Student (Qwen) | 59.4 | 58.2 | 47.7
Spider tr, orig-val / Student (Llama) | 60.1 | 58.1 | 48.9
Spider tr, orig-val / MADLAD | 55.1 | 55.1 | 45.1
Spider tr, orig-val / Published human | 55.6 | 53.9 | 44.3
Spider tr, en-val / English | 78.2 | 72.7 | 65.4
Spider tr, en-val / R1 zero-shot | 67.8 | 66.0 | 53.8
Spider tr, en-val / R2 LLM exemplars | 69.9 | 66.4 | 55.8
Spider tr, en-val / R5 full-GPT | 66.5 | 66.3 | 54.9
Spider tr, en-val / Student (Qwen) | 61.0 | 58.7 | 50.3
Spider tr, en-val / Student (Llama) | 62.7 | 60.2 | 50.1
Spider tr, en-val / MADLAD | 55.1 | 55.1 | 45.1
Spider tr, en-val / Published human | 57.5 | 57.9 | 46.1
BIRD vi / English | 36.8 | 41.7 | –
BIRD vi / R1 zero-shot | 35.7 | 39.8 | –
BIRD vi / R2 LLM exemplars | 35.9 | 38.7 | –
BIRD vi / R5 full-GPT | 34.7 | 37.7 | –
BIRD vi / Student (Qwen) | 33.6 | 37.3 | –
BIRD vi / MADLAD | 26.9 | 31.0 | –
""",
"S3": """
Spider vi / Qwen−R5 | −2.6 [−4.7,−0.5] | −3.3 [−5.7,−0.8] | −1.6 [−4.0,+0.7]
Spider vi / Qwen−MT | +7.2 [+4.8,+9.5] | +10.3 [+7.5,+13.2] | +9.5 [+6.9,+12.0]
Spider vi / Llama−R5 | −2.9 [−4.9,−0.9] | −4.4 [−6.8,−1.9] | –
Spider vi / Llama−MT | +6.9 [+4.6,+9.1] | +9.3 [+6.6,+12.0] | –
Spider es, orig-val / Qwen−R5 | −3.0 [−4.7,−1.3] | −4.2 [−6.5,−1.8] | −3.4 [−5.3,−1.5]
Spider es, orig-val / Qwen−MT | +3.1 [+1.4,+4.8] | +2.6 [+0.2,+5.0] | +1.5 [−0.5,+3.5]
Spider es, orig-val / Llama−R5 | −2.2 [−3.7,−0.7] | −3.3 [−5.6,−1.0] | −1.7 [−3.6,+0.2]
Spider es, orig-val / Llama−MT | +3.9 [+2.3,+5.5] | +3.5 [+1.0,+5.9] | +3.2 [+1.3,+5.1]
Spider es, en-val / Qwen−R5 | −2.3 [−4.0,−0.7] | −3.8 [−6.1,−1.4] | −3.1 [−5.1,−1.1]
Spider es, en-val / Qwen−MT | +3.5 [+1.7,+5.3] | +2.6 [+0.2,+5.1] | +2.4 [+0.4,+4.5]
Spider es, en-val / Llama−R5 | −2.1 [−3.6,−0.7] | −1.1 [−3.4,+1.3] | −1.9 [−4.0,+0.1]
Spider es, en-val / Llama−MT | +3.7 [+2.0,+5.4] | +5.3 [+2.9,+7.7] | +3.6 [+1.6,+5.6]
Spider tr, orig-val / Qwen−R5 | −6.7 [−9.3,−4.1] | −7.2 [−10.0,−4.3] | −4.4 [−6.8,−1.9]
Spider tr, orig-val / Qwen−MT | +4.3 [+1.7,+6.8] | +3.1 [+0.2,+6.0] | +2.6 [+0.0,+5.2]
Spider tr, orig-val / Llama−R5 | −6.0 [−8.4,−3.6] | −7.3 [−9.9,−4.5] | −3.2 [−5.7,−0.8]
Spider tr, orig-val / Llama−MT | +4.9 [+2.5,+7.4] | +3.0 [+0.2,+5.8] | +3.8 [+1.2,+6.4]
Spider tr, en-val / Qwen−R5 | −5.5 [−8.0,−3.0] | −7.6 [−10.4,−4.8] | −4.6 [−7.1,−2.0]
Spider tr, en-val / Qwen−MT | +5.9 [+3.1,+8.7] | +3.6 [+0.4,+6.7] | +5.3 [+2.5,+8.0]
Spider tr, en-val / Llama−R5 | −3.9 [−6.2,−1.6] | −6.1 [−8.7,−3.5] | −4.8 [−7.3,−2.3]
Spider tr, en-val / Llama−MT | +7.5 [+4.9,+10.1] | +5.1 [+2.3,+8.0] | +5.1 [+2.3,+7.8]
BIRD vi / Qwen−R5 | −1.0 [−2.7,+0.6] | −0.5 [−2.5,+1.6] | –
BIRD vi / Qwen−MT | +6.8 [+4.8,+8.7] | +6.3 [+4.1,+8.6] | –
""",
"S4": """
Spider vi / English | 78.2 | 77.5
Spider vi / R1 | 75.3 | 73.8
Spider vi / R2 | 76.7 | 74.7
Spider vi / R5 | 74.4 | 73.1
Spider vi / MADLAD | 64.6 | 63.6
Spider vi / Student (Qwen) | 71.8 | 71.0
Spider vi / Student (Llama) | 71.5 | 70.2
Spider vi / No-seed student | 75.6 | 74.3
Spider vi / Published human | 63.5 | 61.7
Spider es, orig-val / English | 78.2 | 77.5
Spider es, orig-val / R1 | 75.0 | 74.0
Spider es, orig-val / R2 | 77.3 | 75.7
Spider es, orig-val / R5 | 74.7 | 73.3
Spider es, orig-val / MADLAD | 68.6 | 67.5
Spider es, orig-val / Student (Qwen) | 71.7 | 70.5
Spider es, orig-val / Student (Llama) | 72.4 | 71.2
Spider es, orig-val / Published human | 66.9 | 65.8
Spider es, en-val / English | 78.2 | 77.5
Spider es, en-val / R1 | 75.0 | 74.0
Spider es, en-val / R2 | 77.3 | 75.7
Spider es, en-val / R5 | 74.4 | 73.4
Spider es, en-val / MADLAD | 68.6 | 67.5
Spider es, en-val / Student (Qwen) | 72.1 | 71.3
Spider es, en-val / Student (Llama) | 72.2 | 71.4
Spider es, en-val / Published human | 70.2 | 69.4
Spider tr, orig-val / English | 78.2 | 77.5
Spider tr, orig-val / R1 | 67.8 | 66.7
Spider tr, orig-val / R2 | 69.9 | 68.1
Spider tr, orig-val / R5 | 66.1 | 64.9
Spider tr, orig-val / MADLAD | 55.1 | 55.5
Spider tr, orig-val / Student (Qwen) | 59.4 | 58.8
Spider tr, orig-val / Student (Llama) | 60.1 | 59.6
Spider tr, orig-val / Published human | 55.6 | 55.9
Spider tr, en-val / English | 78.2 | 77.5
Spider tr, en-val / R1 | 67.8 | 66.7
Spider tr, en-val / R2 | 69.9 | 68.1
Spider tr, en-val / R5 | 66.5 | 65.3
Spider tr, en-val / MADLAD | 55.1 | 55.5
Spider tr, en-val / Student (Qwen) | 61.0 | 60.6
Spider tr, en-val / Student (Llama) | 62.7 | 62.8
Spider tr, en-val / Published human | 57.5 | 58.2
BIRD vi / English | 36.9 | 40.0
BIRD vi / R1 | 35.7 | 38.1
BIRD vi / R2 | 35.9 | 38.5
BIRD vi / R5 | 34.7 | 37.8
BIRD vi / MADLAD | 26.9 | 29.3
BIRD vi / Student (Qwen) | 33.6 | 36.1
BIRD vi / No-seed student | 35.5 | 38.0
""",
"S5": """
Spider vi / Qwen−R5 | −2.6 [−4.7,−0.5] | −2.1 [−4.2,−0.0]
Spider vi / Qwen−MT | +7.2 [+4.8,+9.5] | +7.4 [+4.9,+9.7]
Spider vi / Llama−R5 | −2.9 [−4.9,−0.9] | −2.9 [−4.9,−0.9]
Spider vi / Llama−MT | +6.9 [+4.6,+9.1] | +6.6 [+4.3,+8.8]
Spider es, orig-val / Qwen−R5 | −3.0 [−4.7,−1.3] | −2.8 [−4.5,−1.1]
Spider es, orig-val / Qwen−MT | +3.1 [+1.4,+4.8] | +3.0 [+1.3,+4.7]
Spider es, orig-val / Llama−R5 | −2.2 [−3.7,−0.7] | −2.1 [−3.7,−0.6]
Spider es, orig-val / Llama−MT | +3.9 [+2.3,+5.5] | +3.7 [+2.1,+5.3]
Spider es, en-val / Qwen−R5 | −2.3 [−4.0,−0.7] | −2.1 [−3.8,−0.5]
Spider es, en-val / Qwen−MT | +3.5 [+1.7,+5.3] | +3.8 [+1.9,+5.7]
Spider es, en-val / Llama−R5 | −2.1 [−3.6,−0.7] | −2.0 [−3.6,−0.5]
Spider es, en-val / Llama−MT | +3.7 [+2.0,+5.4] | +3.9 [+2.1,+5.6]
Spider tr, orig-val / Qwen−R5 | −6.7 [−9.3,−4.1] | −6.1 [−8.6,−3.5]
Spider tr, orig-val / Qwen−MT | +4.3 [+1.7,+6.8] | +3.3 [+0.7,+5.8]
Spider tr, orig-val / Llama−R5 | −6.0 [−8.4,−3.6] | −5.3 [−7.6,−3.0]
Spider tr, orig-val / Llama−MT | +4.9 [+2.5,+7.4] | +4.1 [+1.6,+6.5]
Spider tr, en-val / Qwen−R5 | −5.5 [−8.0,−3.0] | −4.6 [−7.1,−2.2]
Spider tr, en-val / Qwen−MT | +5.9 [+3.1,+8.7] | +5.1 [+2.4,+7.8]
Spider tr, en-val / Llama−R5 | −3.9 [−6.2,−1.6] | −2.5 [−4.7,−0.3]
Spider tr, en-val / Llama−MT | +7.5 [+4.9,+10.1] | +7.3 [+4.7,+9.8]
BIRD vi / Qwen−R5 | −1.1 [−2.7,+0.5] | −1.7 [−3.3,−0.0]
BIRD vi / Qwen−MT | +6.8 [+4.8,+8.7] | +6.8 [+4.9,+8.8]
""",
"S6": """
Vietnamese / R1 | 0.932 | 0.968 | 0.918 | 45.1 | 0.808 | 0.857 | 75.3 | 69.4
Vietnamese / R2 | 0.928 | 0.975 | 0.927 | 36.7 | 0.782 | 0.694 | 76.7 | 70.1
Vietnamese / R3 | 0.939 | 0.971 | 0.917 | 47.9 | 0.833 | 0.897 | 73.6 | 67.3
Vietnamese / R5 | 0.941 | 0.972 | 0.917 | 49.4 | 0.839 | 0.926 | 74.4 | 70.2
Vietnamese / R7 | 0.942 | 0.971 | 0.916 | 50.1 | 0.841 | 0.918 | 72.4 | 68.2
Vietnamese / MADLAD | 0.947 | 0.960 | 0.901 | 54.2 | 0.867 | 0.985 | 64.6 | 56.6
Vietnamese / Student (Qwen) | 0.946 | 0.968 | 0.909 | 55.7 | 0.866 | 0.977 | 71.8 | 66.9
Vietnamese / Student (Llama) | 0.947 | 0.968 | 0.911 | 55.4 | 0.866 | – | 71.5 | –
Vietnamese / No-seed student | 0.940 | 0.973 | 0.919 | 47.7 | 0.829 | – | 75.6 | –
Spanish (orig-val) / R1 | 0.980 | 0.979 | 0.932 | 63.1 | 0.853 | 0.914 | 75.0 | 70.5
Spanish (orig-val) / R2 | 0.980 | 0.980 | 0.936 | 55.7 | 0.824 | 0.697 | 77.3 | 73.1
Spanish (orig-val) / R3 | 0.984 | 0.981 | 0.932 | 67.6 | 0.870 | 0.944 | 75.1 | 70.6
Spanish (orig-val) / R5 | 0.984 | 0.981 | 0.932 | 67.5 | 0.870 | 0.946 | 74.7 | 71.4
Spanish (orig-val) / R7 | 0.984 | 0.980 | 0.932 | 68.1 | 0.872 | 0.960 | 75.2 | 70.7
Spanish (orig-val) / MADLAD | 0.982 | 0.980 | 0.926 | 74.4 | 0.896 | – | 68.6 | 64.6
Spanish (orig-val) / Student (Qwen) | 0.983 | 0.979 | 0.928 | 74.2 | 0.895 | – | 71.7 | 67.2
Spanish (orig-val) / Student (Llama) | 0.983 | 0.980 | 0.928 | 73.1 | 0.894 | – | 72.4 | 68.1
Turkish (orig-val) / R1 | 0.961 | 0.968 | 0.914 | 44.8 | 0.847 | 0.879 | 67.8 | 66.0
Turkish (orig-val) / R2 | 0.957 | 0.968 | 0.917 | 39.1 | 0.813 | 0.763 | 69.9 | 66.4
Turkish (orig-val) / R3 | 0.963 | 0.968 | 0.913 | 48.9 | 0.869 | 0.904 | 66.8 | 63.7
Turkish (orig-val) / R5 | 0.964 | 0.969 | 0.913 | 49.8 | 0.872 | 0.907 | 66.0 | 65.4
Turkish (orig-val) / R7 | 0.964 | 0.969 | 0.912 | 50.1 | 0.874 | 0.917 | 65.4 | 64.9
Turkish (orig-val) / MADLAD | 0.965 | 0.967 | 0.904 | 53.2 | 0.906 | – | 55.1 | –
Turkish (orig-val) / Student (Qwen) | 0.954 | 0.959 | 0.903 | 54.3 | 0.883 | – | 59.4 | –
Turkish (orig-val) / Student (Llama) | 0.962 | 0.967 | 0.908 | 56.2 | 0.893 | – | 60.1 | –
""",
"S7": """
BtSim opus | +0.87 | −0.74 | +0.80 | +0.01 | +0.62 | −0.14
BtSim nllb | −0.41 | +0.62 | +0.52 | +0.12 | +0.48 | +0.20
e5 | −0.90 | +0.75 | −0.49 | +0.65 | −0.12 | +0.59
chrF++ | +0.92 | −0.81 | +0.93 | −0.59 | +0.83 | −0.80
COMET | +0.90 | −0.84 | +0.91 | −0.60 | +0.84 | −0.82
LLR all | – | −0.73 | – | −0.37 | – | −0.59
""",
"S8": """
BtSim opus | +0.04 | +0.06
BtSim nllb | +0.22 | +0.20
e5 | +0.23 | +0.13
COMET | +0.09 | –
""",
"S9": """
Spider vi / BtSim opus | 865 | 0.942 | 0.939 | +0.003 | [+0.000,+0.005] | yes
Spider vi / BtSim nllb | 865 | 0.966 | 0.955 | +0.012 | [+0.010,+0.014] | no
Spider vi / e5 | 865 | 0.916 | 0.901 | +0.015 | [+0.014,+0.017] | no
Spider vi / LLR all | 493 | 0.931 | 0.989 | −0.057 | [−0.077,−0.038] | –
Spider vi / LLR no-schema | 240 | 0.990 | 0.996 | −0.006 | [−0.015,+0.003] | –
Spider es (orig-val) / BtSim opus | 865 | 0.982 | 0.977 | +0.005 | [+0.003,+0.006] | yes
Spider es (orig-val) / BtSim nllb | 865 | 0.979 | 0.974 | +0.006 | [+0.004,+0.007] | yes
Spider es (orig-val) / e5 | 865 | 0.934 | 0.926 | +0.008 | [+0.007,+0.009] | yes
Spider es (orig-val) / LLR all | 493 | 0.953 | 1.000 | −0.047 | [−0.064,−0.029] | –
Spider es (orig-val) / LLR no-schema | 240 | 0.983 | 1.000 | −0.017 | [−0.033,+0.000] | –
Spider es (en-val) / BtSim opus | 865 | 0.981 | 0.976 | +0.005 | [+0.003,+0.006] | yes
Spider es (en-val) / BtSim nllb | 865 | 0.979 | 0.974 | +0.005 | [+0.004,+0.007] | yes
Spider es (en-val) / e5 | 865 | 0.933 | 0.926 | +0.006 | [+0.005,+0.008] | yes
Spider es (en-val) / LLR all | 493 | 0.958 | 0.992 | −0.034 | [−0.049,−0.019] | –
Spider es (en-val) / LLR no-schema | 240 | 0.985 | 0.988 | −0.002 | [−0.014,+0.010] | –
Spider tr (orig-val) / BtSim opus | 850 | 0.958 | 0.956 | +0.003 | [+0.001,+0.005] | yes
Spider tr (orig-val) / BtSim nllb | 850 | 0.965 | 0.956 | +0.009 | [+0.007,+0.011] | no
Spider tr (orig-val) / e5 | 850 | 0.913 | 0.900 | +0.013 | [+0.012,+0.015] | no
Spider tr (orig-val) / LLR all | 487 | 0.932 | 0.998 | −0.066 | [−0.087,−0.046] | –
Spider tr (orig-val) / LLR no-schema | 235 | 0.991 | 0.996 | −0.004 | [−0.013,+0.004] | –
Spider tr (en-val) / BtSim opus | 850 | 0.959 | 0.955 | +0.004 | [+0.001,+0.006] | yes
Spider tr (en-val) / BtSim nllb | 850 | 0.966 | 0.956 | +0.010 | [+0.007,+0.012] | no
Spider tr (en-val) / e5 | 850 | 0.914 | 0.902 | +0.012 | [+0.010,+0.014] | no
Spider tr (en-val) / LLR all | 487 | 0.941 | 0.995 | −0.054 | [−0.072,−0.035] | –
Spider tr (en-val) / LLR no-schema | 235 | 0.987 | 0.991 | −0.004 | [−0.013,+0.004] | –
BIRD vi (question) / BtSim opus | 942 | 0.945 | 0.943 | +0.002 | [+0.000,+0.004] | yes
BIRD vi (question) / BtSim nllb | 942 | 0.971 | 0.964 | +0.008 | [+0.006,+0.009] | yes
BIRD vi (question) / e5 | 942 | 0.922 | 0.911 | +0.011 | [+0.010,+0.013] | no
""",
"S10": """
Spider vi / LLR all | 0.857 | 0.897 | 0.908 | 0.926 | 0.913 | 0.918 | 15 | 11.0 [4.5,>25]
Spider vi / LLR no-schema | 0.956 | 0.994 | 0.994 | 0.995 | 0.992 | 0.989 | 5 | 0.6 [0.5,6.5]
Spider vi / EA (Qwen) | 75.3 | 73.6 | 73.3 | 74.4 | 74.4 | 72.4 | 0 | n.i.
Spider vi / EA (GPT) | 69.4 | 67.3 | 68.8 | 70.2 | 69.9 | 68.2 | 0 | >25
Spider es, orig-val / LLR all | 0.914 | 0.944 | 0.958 | 0.946 | 0.959 | 0.960 | 10 | 9.4 [2.1,>25]
Spider es, orig-val / LLR no-schema | 0.951 | 0.981 | 0.981 | 0.965 | 0.990 | 0.986 | 5 | n.i.
Spider es, orig-val / EA (Qwen) | 75.0 | 75.1 | 75.7 | 74.7 | 74.8 | 75.2 | 0 | 1.0 [0.5,>25]
Spider es, orig-val / EA (GPT) | 70.5 | 70.6 | 71.3 | 71.4 | 70.5 | 70.7 | 0 | 7.8 [0.5,>25]
Spider es, en-val / LLR all | 0.914 | 0.944 | 0.955 | 0.949 | 0.952 | 0.954 | 10 | 6.9 [0.5,>25]
Spider es, en-val / LLR no-schema | 0.951 | 0.971 | 0.981 | 0.983 | 0.983 | 0.981 | 10 | 10.0 [0.5,>25]
Spider es, en-val / EA (Qwen) | 75.0 | 74.2 | 74.2 | 74.4 | 75.0 | 75.8 | 0 | n.i.
Spider es, en-val / EA (GPT) | 70.5 | 69.9 | 70.4 | 71.0 | 70.0 | 71.5 | 0 | n.i.
Spider tr, orig-val / LLR all | 0.879 | 0.904 | 0.914 | 0.908 | 0.913 | 0.917 | 10 | 8.4 [0.5,>25]
Spider tr, orig-val / LLR no-schema | 0.983 | 0.995 | 0.995 | 0.981 | 0.994 | 0.995 | 5 | n.i.
Spider tr, orig-val / EA (Qwen) | 67.8 | 66.8 | 66.1 | 66.1 | 65.5 | 65.4 | 0 | n.i.
Spider tr, orig-val / EA (GPT) | 66.0 | 63.7 | 64.2 | 65.4 | 66.0 | 64.9 | 0 | n.i.
Spider tr, en-val / LLR all | 0.879 | 0.919 | 0.912 | 0.910 | 0.901 | 0.919 | 5 | 0.6 [0.5,10.4]
Spider tr, en-val / LLR no-schema | 0.983 | 0.994 | 0.990 | 0.994 | 0.984 | 0.986 | 5 | n.i.
Spider tr, en-val / EA (Qwen) | 67.8 | 65.5 | 67.7 | 66.5 | 65.6 | 65.7 | 0 | n.i.
Spider tr, en-val / EA (GPT) | 66.0 | 64.5 | 64.7 | 66.3 | 64.8 | 66.0 | 0 | n.i.
BIRD vi / LLR all | 0.449 | 0.478 | 0.485 | 0.478 | 0.471 | 0.467 | 10 | 0.6 [0.5,9.6]
BIRD vi / LLR no-schema | 0.672 | 0.740 | 0.742 | 0.720 | 0.706 | 0.708 | 5 | 0.5 [0.5,4.2]
BIRD vi / EA (Qwen) | 35.7 | 34.7 | 35.4 | 34.7 | 33.8 | 34.9 | 0 | n.i.
BIRD vi / EA (GPT) | 39.8 | 38.1 | 38.0 | 37.7 | 37.4 | 37.7 | 0 | n.i.
""",
"S11": """
es, orig-val / LLR all | 678 | −0.217 | <0.001 | +0.246 | <0.001
es, orig-val / LLR no-schema | 315 | −0.157 | <0.001 | +0.188 | <0.001
es, orig-val / own inventory | 673 | −0.219 | <0.001 | +0.248 | <0.001
es, orig-val / own inventory, no-schema | 315 | −0.157 | <0.001 | +0.188 | <0.001
es, en-val / LLR all | 678 | −0.217 | <0.001 | +0.247 | <0.001
es, en-val / LLR no-schema | 315 | −0.157 | <0.001 | +0.178 | <0.001
es, en-val / own inventory | 673 | −0.219 | <0.001 | +0.248 | <0.001
es, en-val / own inventory, no-schema | 315 | −0.157 | <0.001 | +0.178 | <0.001
tr, orig-val / LLR all | 678 | −0.116 | <0.001 | +0.142 | <0.001
tr, orig-val / LLR no-schema | 315 | −0.013 | 0.378 | +0.025 | 0.009
tr, orig-val / own inventory | 678 | −0.116 | <0.001 | +0.142 | <0.001
tr, orig-val / own inventory, no-schema | 315 | −0.013 | 0.378 | +0.025 | 0.009
tr, en-val / LLR all | 678 | −0.116 | <0.001 | +0.156 | <0.001
tr, en-val / LLR no-schema | 315 | −0.013 | 0.378 | +0.024 | 0.012
tr, en-val / own inventory | 678 | −0.116 | <0.001 | +0.156 | <0.001
tr, en-val / own inventory, no-schema | 315 | −0.013 | 0.378 | +0.024 | 0.012
""",
"S12": """
Vietnamese, MultiSpider | 1034 | 42.9 | 53.1 | 49.0 | 1.2 | 2.0
Spanish, MultiSpider (orig-val) | 1034 | 64.5 | 78.6 | 70.0 | 6.8 | 17.7
Spanish, MultiSpider (en-val) | 1034 | 61.9 | 73.7 | 70.0 | 4.3 | 9.7
Turkish, TURSpider (orig-val) | 1023 | 44.2 | 53.9 | 46.8 | 0.6 | 2.5
Turkish, TURSpider (en-val) | 1023 | 44.3 | 52.9 | 46.8 | 0.6 | 2.1
""",
"S13": """
Spider vi / Over-translation | 0.0 | 0.0 | 0.0 | 0.0
Spider vi / Schema leakage | 1.0 | 80.0 | 71.3 | 35.3
Spider vi / Question type changed | 1.0 | 0.0 | 0.0 | 0.0
Spider vi / Quantity/comparison | 2.0 | 0.7 | 2.3 | 0.7
Spider vi / Missing condition | 3.3 | 0.0 | 0.7 | 1.0
Spider vi / Broken match value | 11.0 | 4.0 | 3.0 | 10.3
Spider vi / Other | 14.7 | 3.3 | 0.7 | 4.7
Spider vi / References usable | 78.3 | 95.7 | 94.0 | 85.7
BIRD vi / Over-translation | 5.0 | 0.5 | 0.0 | 0.5
BIRD vi / Schema leakage | 58.5 | 75.0 | 73.0 | 24.0
BIRD vi / Question type changed | 2.0 | 1.0 | 0.5 | 0.0
BIRD vi / Quantity/comparison | 5.5 | 0.5 | 0.5 | 1.0
BIRD vi / Missing condition | 4.5 | 0.0 | 0.5 | 1.0
BIRD vi / Broken match value | 18.0 | 4.0 | 5.0 | 5.5
BIRD vi / Other | 16.5 | 10.0 | 3.5 | 8.5
BIRD vi / References usable | 67.5 | 93.0 | 93.5 | 91.5
""",
"S14": """
Over-translation | – | – | +0.04 | 0.954
Schema leakage | −0.40 | 0.114 | +0.42 | 0.106
Question type changed | – | – | not estimable |
Quantity/comparison | not estimable |  | −1.95 | 0.085
Missing condition | −1.55 | 0.024 | −1.97 | 0.079
Broken match value | −1.15 | 0.053 | −0.87 | 0.120
Other | −0.70 | 0.026 | −0.14 | 0.665
References usable | −0.04 | 0.956 | −1.46 | 0.042
""",
"S15": """
vi Qwen / oracle append | 92 | 66.9 | 67.4 | +0.5 [−0.5,+1.4] | −3.3 | −2.8
vi Qwen / oracle postedit | 92 | 66.9 | 68.2 | +1.3 [+0.4,+2.1] | −3.3 | −2.0
vi Qwen / dbmatch append | 89 | 66.9 | 67.8 | +0.9 [−0.0,+1.8] | −3.3 | −2.4
vi Qwen / dbmatch postedit | 89 | 66.9 | 67.7 | +0.8 [+0.0,+1.5] | −3.3 | −2.5
es Qwen, orig-val / oracle append | 114 | 67.2 | 68.4 | +1.2 [+0.2,+2.2] | −4.2 | −3.0
es Qwen, orig-val / oracle postedit | 114 | 67.2 | 68.1 | +0.9 [−0.2,+1.9] | −4.2 | −3.3
es Qwen, orig-val / dbmatch append | 108 | 67.2 | 68.1 | +0.9 [−0.1,+1.9] | −4.2 | −3.3
es Qwen, orig-val / dbmatch postedit | 108 | 67.2 | 67.8 | +0.6 [−0.4,+1.6] | −4.2 | −3.6
es Qwen, en-val / oracle append | 65 | 67.2 | 68.3 | +1.1 [+0.3,+1.9] | −3.8 | −2.7
es Qwen, en-val / oracle postedit | 65 | 67.2 | 67.6 | +0.4 [−0.4,+1.2] | −3.8 | −3.4
es Qwen, en-val / dbmatch append | 64 | 67.2 | 67.4 | +0.2 [−0.5,+0.9] | −3.8 | −3.6
es Qwen, en-val / dbmatch postedit | 64 | 67.2 | 67.8 | +0.6 [−0.1,+1.3] | −3.8 | −3.2
tr Qwen, orig-val / oracle append | 121 | 58.2 | 59.8 | +1.5 [+0.6,+2.5] | −7.2 | −5.6
tr Qwen, orig-val / oracle postedit | 121 | 58.2 | 60.5 | +2.3 [+1.2,+3.4] | −7.2 | −4.8
tr Qwen, orig-val / dbmatch append | 114 | 58.2 | 60.1 | +1.8 [+0.8,+2.9] | −7.2 | −5.3
tr Qwen, orig-val / dbmatch postedit | 114 | 58.2 | 60.7 | +2.5 [+1.3,+3.7] | −7.2 | −4.6
tr Qwen, en-val / oracle append | 83 | 58.7 | 59.5 | +0.8 [−0.0,+1.6] | −7.6 | −6.9
tr Qwen, en-val / oracle postedit | 83 | 58.7 | 59.5 | +0.8 [−0.1,+1.6] | −7.6 | −6.9
tr Qwen, en-val / dbmatch append | 76 | 58.7 | 59.7 | +1.0 [+0.2,+1.7] | −7.6 | −6.7
tr Qwen, en-val / dbmatch postedit | 76 | 58.7 | 59.1 | +0.4 [−0.2,+1.0] | −7.6 | −7.3
""",
"S16": """
Spider vi | 16 | 32 | 0.05 | 4 | 16 | 3 | 618 | 2.0e-04 | 120
BIRD vi | 16 | 32 | 0.05 | 8 | 32 | 3 | 336 | 2.0e-04 | 100
""",
}

# Rows present only in the PDF's text layer (they run off the printed page).
PDF_HIDDEN = {"S2": "BIRD vi / "}


def parse_pdf(tid: str, columns: list[str]) -> dict[tuple[str, str], str]:
    out = {}
    for line in PDF[tid].strip("\n").splitlines():
        parts = [p.strip() for p in line.split("|")]
        rk, cells = parts[0], parts[1:]
        assert len(cells) == len(columns) - 1, (tid, line)
        rk = rk.replace("−", MINUS)
        for col, c in zip(columns[1:], cells):
            out[(rk, col)] = c
    return out


# ── check ─────────────────────────────────────────────────────────────────────

_TOK = re.compile(r"<0\.001|>\d+|n\.i\.|not estimable|yes|no|" + DASH +
                  r"|[+\-−]?\d+(?:\.\d+)?(?:e[+\-−]?\d+)?")


def _tokens(s: str) -> list[str]:
    return _TOK.findall(s)


def _float(tok: str):
    try:
        return float(tok.replace(MINUS, "-"))
    except ValueError:
        return None


def _unit(tok: str) -> float:
    t = tok.replace(MINUS, "-").lstrip("+-")
    mant, _, exp = t.partition("e")
    dec = len(mant.split(".")[1]) if "." in mant else 0
    return 10.0 ** (-dec) * (10.0 ** int(exp) if exp else 1.0)


def compare(tid: str, gen: dict, pdf: dict) -> list[dict]:
    """Return one record per differing sub-value: kind ∈ {rounding, mismatch, missing}."""
    out = []
    for (rk, col), pv in pdf.items():
        gv = gen.get((rk, col))
        rec = {"table": tid, "row": rk, "col": col, "pdf": pv, "gen": gv,
               "hidden": bool(PDF_HIDDEN.get(tid) and rk.startswith(PDF_HIDDEN[tid]))}
        if gv is None:
            out.append(rec | {"kind": "missing", "part": ""})
            continue
        pt, gt = _tokens(pv), _tokens(gv)
        if len(pt) != len(gt):
            out.append(rec | {"kind": "mismatch", "part": ""})
            continue
        names = {3: ["est", "lo", "hi"], 2: ["lo", "hi"]}.get(len(pt), [""] * len(pt))
        if len(pt) == 2 and "[" not in pv:
            names = ["", ""]
        for name, a, b in zip(names, pt, gt):
            if a == b:
                continue
            fa, fb = _float(a), _float(b)
            kind = "mismatch"
            if fa is not None and fb is not None and abs(fa - fb) <= _unit(a) * 1.0001:
                kind = "rounding"
            out.append(rec | {"kind": kind, "part": name, "pdf_tok": a, "gen_tok": b})
    return out


def write_check(tables: list[Table], path: Path) -> tuple[int, int]:
    recs = []
    n_cells = 0
    for t in tables:
        if t.id in PDF:
            pdf = parse_pdf(t.id, t.columns)
            n_cells += len(pdf)
            recs += compare(t.id, t.cells(), pdf)
    mism = [r for r in recs if r["kind"] in ("mismatch", "missing")]
    rnd = [r for r in recs if r["kind"] == "rounding"]

    def line(r):
        part = f" ({r['part']})" if r.get("part") else ""
        hid = " [PDF text layer only]" if r["hidden"] else ""
        return (f"| {r['table']} | {r['row']}{hid} | {r['col']}{part} | {r['pdf']} | "
                f"{r['gen'] if r['gen'] is not None else '(not generated)'} |")

    hdr = ["| Table | Row | Column | PDF | Generated |", "|---|---|---|---|---|"]
    md = ["# Supplement check: generated tables vs numbers printed in the PDF", "",
          f"Cells compared: {n_cells}. Non-rounding mismatches: {len(mism)}. "
          f"Rounding-only differences (±1 in the last printed digit, or sign of a rounded zero): {len(rnd)}.", "",
          "Generated values are never adjusted to match the PDF. Rows marked [PDF text layer only] are "
          "present in the PDF's text but fall below the printed page area (Table S2, BIRD).", "",
          "## Mismatches", ""] + (hdr + [line(r) for r in mism] if mism else ["None."]) + \
         ["", "## Rounding", ""] + (hdr + [line(r) for r in rnd] if rnd else ["None."]) + [""]
    path.write_text("\n".join(md), encoding="utf-8")
    return len(mism), len(rnd)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="compare with the values printed in the PDF")
    a = ap.parse_args()
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    tables = [f() for f in TABLES]
    for t in tables:
        (OUT / "tables" / f"{t.id}.tex").write_text(t.to_tex(), encoding="utf-8")
    (OUT / "tables.md").write_text("# Supplementary tables (generated by scripts/make_supplement.py)\n\n"
                                   + "\n".join(t.to_md() for t in tables), encoding="utf-8")
    print(f"wrote {len(tables)} tables to {OUT.relative_to(ROOT)}/")
    if a.check:
        nm, nr = write_check(tables, OUT / "check_report.md")
        print(f"check: {nm} mismatches, {nr} rounding-only differences → "
              f"{(OUT / 'check_report.md').relative_to(ROOT)}")


if __name__ == "__main__":
    main()

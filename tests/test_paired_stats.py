"""C2 — unit tests for scripts/utils/paired_stats.py."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from utils.paired_stats import (align, holm, mcnemar, newcombe_paired,  # noqa: E402
                                noninferiority, paired_binary, tost_paired)


def _sim(n, p11, p10, p01, seed=0):
    """Paired binary sample with exact cell counts (a=system A, b=system B)."""
    c11, c10, c01 = round(n * p11), round(n * p10), round(n * p01)
    c00 = n - c11 - c10 - c01
    a = [1] * c11 + [1] * c10 + [0] * c01 + [0] * c00
    b = [1] * c11 + [0] * c10 + [1] * c01 + [0] * c00
    return np.array(a), np.array(b)


def test_15pp_gap_not_equivalent_nor_noninferior():
    a, b = _sim(1000, 0.55, 0.05, 0.20)  # 60% vs 75%
    res = noninferiority(a, b, delta=0.03)
    assert res["result"]["diff"] == pytest.approx(-0.15, abs=0.01)
    assert not any(v for lv in res["noninferior"].values() for v in lv.values())
    for cis in res["result"]["ci"].values():
        assert all(ci[1] < 0 for ci in cis.values())


def test_identical_systems_ci_contains_zero():
    a = np.array([1, 0] * 500)
    r = paired_binary(a, a)
    assert r["diff"] == 0
    assert r["mcnemar"]["p"] == 1.0
    for cis in r["ci"].values():
        for lo, hi in cis.values():
            assert lo <= 0 <= hi


def test_reproduces_spider_phase5_numbers():
    a_items = [r for r in json.loads((ROOT / "data/spider/phase5/nl2sql_vi_items.json").read_text())
               if r["run"] == "vi_hybrid"]
    b_items = [r for r in json.loads((ROOT / "data/spider/gpt/eval/ea_items.json").read_text())
               if r["round"] == "r5"]
    pairs = align(a_items, b_items, key=lambda r: r["id"])
    a = [p[0]["ea"] for p in pairs]
    b = [p[1]["ea"] for p in pairs]
    r = paired_binary(a, b)
    assert r["n"] == 1034
    assert r["diff"] == pytest.approx(-0.0377, abs=1e-4)
    lo, hi = r["ci"]["90"]["wald"]
    assert lo == pytest.approx(-0.0565, abs=2e-4) and hi == pytest.approx(-0.0189, abs=2e-4)
    nlo, nhi = r["ci"]["90"]["newcombe"]
    assert abs(nlo - lo) < 0.003 and abs(nhi - hi) < 0.003
    assert hi < 0  # not equivalent at any margin test that requires CI to contain 0


def test_newcombe_coverage():
    rng = np.random.default_rng(0)
    P, n, R, cov = [.55, .05, .15, .25], 300, 2000, 0
    for _ in range(R):
        c = rng.multinomial(n, P)
        a = [1] * (c[0] + c[1]) + [0] * (c[2] + c[3])
        b = [1] * c[0] + [0] * c[1] + [1] * c[2] + [0] * c[3]
        lo, hi = newcombe_paired(a, b, 0.95)
        cov += lo <= P[1] - P[2] <= hi
    assert 0.935 <= cov / R <= 0.965


def test_mcnemar_exact_small():
    a = [1] * 5 + [0] * 5
    b = [0] * 5 + [0] * 5
    assert mcnemar(a, b)["method"] == "exact"


def test_tost_paired_continuous():
    rng = np.random.default_rng(1)
    x = rng.normal(0.9, 0.03, 1000)
    assert tost_paired(x, x + 0.001, 0.01)["equivalent"]
    assert not tost_paired(x, x + 0.05, 0.01)["equivalent"]


def test_holm_monotone():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03)
    assert adj["c"] == pytest.approx(0.06)
    assert adj["b"] == pytest.approx(0.06)


def test_align_detects_offset():
    a = [{"id": f"x{i}", "q": f"q{i}"} for i in range(1, 11)]
    b = [{"id": f"x{i}", "q": f"q{i - 1}"} for i in range(1, 11)]
    with pytest.raises(ValueError):
        align(a, b, key=lambda r: r["id"], check=lambda r: r["q"])

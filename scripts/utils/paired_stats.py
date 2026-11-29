"""
Paired statistics shared by every revision analysis.

Binary paired outcomes (EA, EM per item):
    paired_binary(a, b)          -> diff = mean(a) - mean(b), CIs (Newcombe, bootstrap, Wald)
                                    at 90% and 95%, McNemar p, discordant counts
    noninferiority(a, b, delta)  -> lower CI bound of (a - b) vs -delta, at 90% and 95%
Continuous paired outcomes (BtSim, F1 per item):
    paired_continuous(x, y)      -> diff, t-CI and bootstrap CI (90/95), Wilcoxon two-sided p
    tost_paired(x, y, eps)       -> paired-t TOST
Multiple comparisons:
    holm(pvals)
Alignment guard:
    align(a_items, b_items, key, check=None) -> paired lists; raises if check-field mismatch
"""
from __future__ import annotations

import math
from typing import Callable, Iterable, Sequence

import numpy as np
from scipy import stats

LEVELS = (0.90, 0.95)
N_BOOT = 10_000
SEED = 42


# ── helpers ────────────────────────────────────────────────────────────────────

def _wilson(k: int, n: int, z: float) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def _z(level: float) -> float:
    return float(stats.norm.ppf(1 - (1 - level) / 2))


def _boot_ci(d: np.ndarray, level: float, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return (float(lo), float(hi))


def _r(x: float, k: int = 6) -> float:
    return round(float(x), k)


# ── binary paired ─────────────────────────────────────────────────────────────

def newcombe_paired(a: Sequence[int], b: Sequence[int], level: float) -> tuple[float, float]:
    """Newcombe (1998) method 10 CI for p_a - p_b with paired binary data."""
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    n = len(a)
    n11 = int(((a == 1) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    n00 = n - n11 - n10 - n01
    z = _z(level)
    p1, p2 = (n11 + n10) / n, (n11 + n01) / n
    l1, u1 = _wilson(n11 + n10, n, z)
    l2, u2 = _wilson(n11 + n01, n, z)
    A = (n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00)
    phi = 0.0 if A == 0 else (n11 * n00 - n10 * n01) / math.sqrt(A)
    d = p1 - p2
    lo = d - math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    hi = d + math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return (lo, hi)


def wald_paired(a: Sequence[int], b: Sequence[int], level: float) -> tuple[float, float]:
    d = np.asarray(a, float) - np.asarray(b, float)
    se = d.std(ddof=1) / math.sqrt(len(d))
    t = float(stats.t.ppf(1 - (1 - level) / 2, len(d) - 1))
    return (float(d.mean() - t * se), float(d.mean() + t * se))


def mcnemar(a: Sequence[int], b: Sequence[int]) -> dict:
    a = np.asarray(a, int)
    b = np.asarray(b, int)
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    m = n10 + n01
    if m == 0:
        p = 1.0
        method = "none"
    elif m < 25:
        p = float(stats.binomtest(n10, m, 0.5).pvalue)
        method = "exact"
    else:
        chi2 = (abs(n10 - n01) - 1) ** 2 / m
        p = float(stats.chi2.sf(chi2, 1))
        method = "chi2_cc"
    return {"n10_a_only": n10, "n01_b_only": n01, "p": p, "method": method}


def paired_binary(a: Sequence[int], b: Sequence[int], levels: Iterable[float] = LEVELS) -> dict:
    a = np.asarray([int(bool(x)) for x in a])
    b = np.asarray([int(bool(x)) for x in b])
    if len(a) != len(b) or len(a) == 0:
        raise ValueError(f"paired_binary needs equal non-empty lengths ({len(a)} vs {len(b)})")
    d = a - b
    out = {"n": int(len(a)), "mean_a": _r(a.mean()), "mean_b": _r(b.mean()), "diff": _r(d.mean()),
           "mcnemar": mcnemar(a, b), "ci": {}}
    for lv in levels:
        out["ci"][f"{int(lv * 100)}"] = {
            "newcombe": [_r(x) for x in newcombe_paired(a, b, lv)],
            "bootstrap": [_r(x) for x in _boot_ci(d.astype(float), lv)],
            "wald": [_r(x) for x in wald_paired(a, b, lv)],
        }
    return out


def noninferiority(a: Sequence[int], b: Sequence[int], delta: float,
                   levels: Iterable[float] = LEVELS) -> dict:
    """H0: p_a - p_b <= -delta. Non-inferior at one-sided alpha=(1-level)/2 if lower bound > -delta."""
    res = paired_binary(a, b, levels)
    verdicts = {}
    for lv, cis in res["ci"].items():
        verdicts[lv] = {m: bool(ci[0] > -delta) for m, ci in cis.items()}
    return {"delta": delta, "result": res, "noninferior": verdicts}


# ── continuous paired ─────────────────────────────────────────────────────────

def paired_continuous(x: Sequence[float], y: Sequence[float], levels: Iterable[float] = LEVELS) -> dict:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    d = x - y
    n = len(d)
    se = d.std(ddof=1) / math.sqrt(n)
    out = {"n": n, "mean_x": _r(x.mean()), "mean_y": _r(y.mean()), "diff": _r(d.mean()), "ci": {}}
    for lv in levels:
        t = float(stats.t.ppf(1 - (1 - lv) / 2, n - 1))
        out["ci"][f"{int(lv * 100)}"] = {
            "t": [_r(d.mean() - t * se), _r(d.mean() + t * se)],
            "bootstrap": [_r(v) for v in _boot_ci(d, lv)],
        }
    nz = d[d != 0]
    out["wilcoxon_two_sided_p"] = float(stats.wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0
    out["wilcoxon_greater_p"] = float(stats.wilcoxon(nz, alternative="greater").pvalue) if len(nz) > 0 else 1.0
    return out


def tost_paired(x: Sequence[float], y: Sequence[float], eps: float) -> dict:
    d = np.asarray(x, float) - np.asarray(y, float)
    n = len(d)
    se = d.std(ddof=1) / math.sqrt(n)
    m = d.mean()
    if se == 0:
        p_lo = 0.0 if m > -eps else 1.0
        p_hi = 0.0 if m < eps else 1.0
    else:
        p_lo = float(stats.t.sf((m + eps) / se, n - 1))
        p_hi = float(stats.t.cdf((m - eps) / se, n - 1))
    t90 = float(stats.t.ppf(0.95, n - 1))
    return {"n": n, "diff": _r(m), "eps": eps, "p_lower": p_lo, "p_upper": p_hi,
            "p_tost": max(p_lo, p_hi), "ci90": [_r(m - t90 * se), _r(m + t90 * se)],
            "equivalent": bool(max(p_lo, p_hi) < 0.05)}


# ── multiple comparisons ──────────────────────────────────────────────────────

def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


# ── alignment guard ───────────────────────────────────────────────────────────

def align(a_items: Sequence[dict], b_items: Sequence[dict], key: Callable[[dict], str],
          check: Callable[[dict], str] | None = None, max_mismatch: float = 0.0):
    """Pair items by key; if `check` is given, the check field must agree on paired items."""
    bm = {key(x): x for x in b_items}
    pairs, bad = [], []
    for x in a_items:
        y = bm.get(key(x))
        if y is None:
            continue
        if check is not None and check(x).strip().lower() != check(y).strip().lower():
            bad.append(key(x))
            continue
        pairs.append((x, y))
    if a_items and len(bad) / max(1, len(pairs) + len(bad)) > max_mismatch:
        raise ValueError(f"alignment check failed on {len(bad)} items, e.g. {bad[:5]}")
    return pairs

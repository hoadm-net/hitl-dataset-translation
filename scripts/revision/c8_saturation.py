"""
C8 — Saturation curves per dataset × metric:  m(k) = c + a (1 - exp(-b k)),  k ∈ {0,5,10,15,20,25}
(R1, R3..R7). Reports fit params, R², k90/k95 (fraction of asymptotic gain a), step gains,
and item-bootstrap 95% CIs for k90/k95 (1,000 resamples). Also k* by the step rule
(first k whose next step gain < eps_sat) for eps_sat ∈ {0.001, 0.002, 0.005}.

Inputs: same metric dictionaries as C7 (BtSim phase-3 items or C19 jsonl; LLR from C5).
Output: results/revision/C8/saturation[_c19].json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/revision"))
from c7_round_tests import btsim_default, btsim_from_jsonl, llr_items  # noqa: E402

OUT = ROOT / "results/revision/C8"
K = {"r1": 0, "r3": 5, "r4": 10, "r5": 15, "r6": 20, "r7": 25}
N_BOOT = int(__import__("os").getenv("SAT_NBOOT", "1000"))


def f(k, c, a, b):
    return c + a * (1 - np.exp(-b * k))


def fit(ks: np.ndarray, ys: np.ndarray) -> dict | None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p, _ = curve_fit(f, ks, ys, p0=[ys[0], ys[-1] - ys[0], 0.2],
                             bounds=([-np.inf, -np.inf, 1e-4], [np.inf, np.inf, 5.0]), maxfev=20000)
    except Exception:
        return None
    c, a, b = p
    pred = f(ks, *p)
    ss_res = float(((ys - pred) ** 2).sum())
    ss_tot = float(((ys - ys.mean()) ** 2).sum())
    return {"c": float(c), "a": float(a), "b": float(b),
            "r2": 1 - ss_res / ss_tot if ss_tot > 0 else None,
            "k90": float(-math.log(0.10) / b), "k95": float(-math.log(0.05) / b),
            "identifiable": bool(a > 0 and 1e-3 < b < 4.9)}


def step_kstar(means: list[float], eps: float) -> int | None:
    ks = list(K.values())
    for i in range(len(ks) - 1):
        if means[i + 1] - means[i] < eps:
            return ks[i]
    return None


def analyse(rounds: dict[str, dict[str, float]]) -> dict | None:
    if not all(r in rounds for r in K):
        return None
    keys = sorted(set.intersection(*[set(rounds[r]) for r in K]))
    M = np.array([[rounds[r][k] for r in K] for k in keys])   # items × rounds
    ks = np.array(list(K.values()), float)
    means = M.mean(0)
    base = fit(ks, means)
    rng = np.random.default_rng(42)
    k90, k95 = [], []
    for _ in range(N_BOOT):
        fb = fit(ks, M[rng.integers(0, len(M), len(M))].mean(0))
        if fb and fb["identifiable"]:
            k90.append(fb["k90"]); k95.append(fb["k95"])
    pct = lambda v: [round(float(x), 2) for x in np.percentile(v, [2.5, 97.5])] if v else None
    return {"n": len(keys), "means": dict(zip(K, [round(float(x), 6) for x in means])),
            "step_gain": dict(zip(list(K)[1:], [round(float(x), 6) for x in np.diff(means)])),
            "fit": base, "k90_ci95": pct(k90), "k95_ci95": pct(k95),
            "n_boot_identifiable": len(k90), "n_boot": N_BOOT,
            "kstar_step": {str(e): step_kstar(list(means), e) for e in (0.001, 0.002, 0.005)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--btsim", default="")
    a = ap.parse_args()
    bt = btsim_from_jsonl(Path(a.btsim)) if a.btsim else btsim_default()
    ll = llr_items()
    rep = {}
    for ds in ["spider", "bird"]:
        for m, rounds in {**bt[ds], **ll[ds]}.items():
            r = analyse(rounds)
            if r:
                rep.setdefault(ds, {})[m] = r
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ("saturation_c19.json" if a.btsim else "saturation.json")).write_text(json.dumps(rep, indent=1))
    for ds, ms in rep.items():
        for m in ["bt_q", "bt_e", "llr_spider42_A_q", "llr_spider42_A_qe", "llr_spider42_B_q"]:
            r = ms.get(m)
            if r and r["fit"]:
                ft = r["fit"]
                print(f"{ds:6s} {m:18s} a={ft['a']:+.4f} b={ft['b']:.3f} R2={ft['r2']:.3f} "
                      f"k90={ft['k90']:.1f} {r['k90_ci95']} k95={ft['k95']:.1f} {r['k95_ci95']} k*={r['kstar_step']}")


if __name__ == "__main__":
    main()

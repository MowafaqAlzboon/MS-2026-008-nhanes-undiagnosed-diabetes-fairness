"""MS-2026-008, «Who Is Still Missed?»: the confirmation analyses of the locked protocol (methodology section 11).

    python confirm.py <out_dir> [--boot B] [--synthetic]

Uses the cohort, predictors, models, mitigation, operating point, estimands and Rao-Wu bootstrap of power.py unchanged
(power.py is loaded from the same folder; its SHA-256 is written to the output). What this file adds, and nothing more:
1. The primary pair is fitted afresh, by five-fold cross-fitting, in Confirmation A (1999 to 2010) and Confirmation B
   (2021 to 2023) separately; the two partitions are never pooled at the row level (section 2).
2. In each partition: point estimates, and B Rao-Wu replicates that refit the models, the mitigation and the threshold.
3. Pooled confirmation: inverse-variance combination of the two partition estimates, with its standard error.
4. H2 (primary, confirmatory): two one-sided tests of equivalence at margin 0.05 (90% interval inside (-0.05, 0.05)),
   and the three-way reading of section 7 (reduction, no meaningful change, increase) from the 95% interval.
5. H1 (estimate only): the pooled estimate and its 95% interval; no test of significance is made.
6. H3 (estimate only): the share of the lowest-income change in TPR_any coming from the undiagnosed and the diagnosed parts.
Writes confirm.json.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("power", HERE / "power.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)

MARGIN = 0.05          # equivalence margin for H2, fixed in section 11 before any confirmation result
PARTS = {"A": "1999-2010", "B": "2021-2023"}
KEYS = ("H1_DiD_U", "H2_Rany_minus_Rdx", "delta_low_u", "delta_high_u", "H3_low_from_u", "H3_low_from_dx")
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def estimands(d, w, s_base, s_mit) -> dict:
    """power.estimands, plus H3: TPR_any,low = s * TPR_dx,low + (1 - s) * TPR_U,low on the same people, so the change in
    TPR_any,low splits exactly into s * change(TPR_dx) and (1 - s) * change(TPR_U)."""
    out = P.estimands(d, w, s_base, s_mit)
    m = (d.inc == "low").values
    a = d.y_any.values[m] == 1
    s = float((w[m][a] * d.y_dx.values[m][a]).sum() / w[m][a].sum())
    out["s_low"] = s
    out["H3_low_from_dx"] = s * (out["mit_low_dx"] - out["base_low_dx"])
    out["H3_low_from_u"] = (1 - s) * (out["mit_low_u"] - out["base_low_u"])
    out["delta_low_any"] = out["mit_low_any"] - out["base_low_any"]
    out["leveling"] = ("down" if out["mit_low_any"] < out["base_low_any"] else "not down") + " / " + \
                      ("up" if out["mit_high_any"] > out["base_high_any"] else "not up")
    return out


def one_partition(d, part, boot, seed0):
    sub = d[(d.part == part) & (d.inc != "not reported")].reset_index(drop=True)
    X = P.design(sub)
    w = sub.w.values.astype(float)
    log(part, "rows", len(sub), "undiagnosed low/high", int(sub[sub.inc == "low"].und.sum()), int(sub[sub.inc == "high"].und.sum()))
    point = estimands(sub, w, P.crossfit(X, sub, w, seed0, False), P.crossfit(X, sub, w, seed0, True))
    rng = np.random.default_rng(seed0 + 2026)
    reps = []
    for b in range(boot):
        wb = w * P.raowu(sub, rng)
        keep = wb > 0
        s, Xs, ws = sub[keep].reset_index(drop=True), X[keep].reset_index(drop=True), wb[keep]
        try:
            reps.append(estimands(s, ws, P.crossfit(Xs, s, ws, seed0 + b + 1, False), P.crossfit(Xs, s, ws, seed0 + b + 1, True)))
        except Exception as e:  # a replicate with no undiagnosed adult in a group cannot give a rate; it is counted
            log(part, "replicate", b, "failed:", repr(e)[:120])
        if (b + 1) % 10 == 0:
            log(f"{part} bootstrap {b + 1}/{boot}")
    B = pd.DataFrame(reps)
    se = {k: float(B[k].std(ddof=1)) for k in KEYS}
    return {"rows": len(sub), "point": point, "replicates": len(B), "failed_replicates": boot - len(B), "se": se,
            "percentile_95": {k: [float(B[k].quantile(.025)), float(B[k].quantile(.975))] for k in KEYS},
            "percentile_90": {k: [float(B[k].quantile(.05)), float(B[k].quantile(.95))] for k in KEYS}}


def pooled(res):
    out = {}
    for k in KEYS:
        est = [(res[p]["point"][k], res[p]["se"][k]) for p in res if res[p]["se"][k] > 0]
        wts = [1 / s ** 2 for _, s in est]
        e = sum(v * q for (v, _), q in zip(est, wts)) / sum(wts)
        se = (1 / sum(wts)) ** 0.5
        out[k] = {"estimate": e, "se": se, "ci95": [e - 1.96 * se, e + 1.96 * se], "ci90": [e - 1.645 * se, e + 1.645 * se]}
    return out


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rep = {"plan": "MS-2026-008 methodology section 11 (protocol locked 2026-12-18); confirmation analyses",
           "power.py_sha256": hashlib.sha256((HERE / "power.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
           "confirm.py_sha256": hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
           "margin_H2": MARGIN}
    if a.synthetic:
        d = P.synthetic()
        d = pd.concat([d.assign(part="A"), P.synthetic(seed=2).assign(part="B", SEQN=lambda x: x.SEQN + 10 ** 6)])
        d = P.prepare(d)
    else:
        d = P.prepare(pd.concat([P.cohort_cycle(c) for c in P.CYCLES if P.CYCLES[c][4] in PARTS], ignore_index=True))
    d = d.reset_index(drop=True)
    res = {}
    for i, part in enumerate(PARTS):
        res[part] = one_partition(d, part, a.boot, 100 * (i + 1))
    rep["partitions"] = {PARTS[p]: r for p, r in res.items()}
    pool = pooled(res)
    rep["pooled"] = pool
    h2 = pool["H2_Rany_minus_Rdx"]
    lo, hi = h2["ci95"]
    rep["H2_decision"] = {
        "equivalent_within_margin": bool(-MARGIN < h2["ci90"][0] and h2["ci90"][1] < MARGIN),
        "three_way": "reduction larger for the cleaner label" if lo > 0 else
                     ("reduction smaller for the cleaner label" if hi < 0 else "no meaningful difference shown"),
        "rule": "TOST at 0.05: equivalent if the 90% interval of the pooled estimate lies inside (-0.05, 0.05)"}
    rep["H1_estimate_only"] = pool["H1_DiD_U"]
    rep["seconds"] = round(time.time() - T0, 1)
    (out / "confirm.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    log("DONE", json.dumps({"H2": rep["H2_decision"], "H1": rep["H1_estimate_only"]}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

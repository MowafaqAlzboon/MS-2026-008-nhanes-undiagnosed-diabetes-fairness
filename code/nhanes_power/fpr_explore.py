"""MS-2026-008, exploratory (not part of the locked confirmatory tests, section 11 point 5): the false positive rate side of
equalized odds. Same cohort, models, mitigation, operating point and Rao-Wu bootstrap as confirm.py (loaded unchanged).

    python fpr_explore.py <out_dir> [--boot B]

For each confirmation partition and the development partition: survey-weighted FPR by income (low, high) before and after
mitigation, against reported diagnosis (dx) and against any diabetes (diagnosis or HbA1c >= 6.5%), the gap reduction
R_fpr = |gap_base| - |gap_mit| for both labels and their difference, with bootstrap SE and percentile intervals; pooled over the
two confirmation partitions by inverse variance. Writes fpr.json."""
import argparse, hashlib, importlib.util, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("confirm", HERE / "confirm.py"); C = importlib.util.module_from_spec(_s); _s.loader.exec_module(C)
P = C.P
KEYS = ("Rfpr_dx", "Rfpr_any", "Rfpr_any_minus_dx", "base_gap_fpr_dx", "mit_gap_fpr_dx", "base_gap_fpr_any", "mit_gap_fpr_any")
T0 = time.time()


def wfpr(flag, y, w):
    m = y == 0
    return float((flag[m] * w[m]).sum() / w[m].sum()) if m.any() and w[m].sum() > 0 else np.nan


def estimands(d, w, s_base, s_mit):
    out = {}
    for name, s in (("base", s_base), ("mit", s_mit)):
        f = (s >= P.threshold_for(s, d.y_dx.values, w)).astype(int)
        for g in ("low", "high"):
            m = (d.inc == g).values
            out[f"{name}_{g}_fpr_dx"] = wfpr(f[m], d.y_dx.values[m], w[m])
            out[f"{name}_{g}_fpr_any"] = wfpr(f[m], d.y_any.values[m], w[m])
    for a in ("base", "mit"):
        for k in ("dx", "any"):
            out[f"{a}_gap_fpr_{k}"] = out[f"{a}_low_fpr_{k}"] - out[f"{a}_high_fpr_{k}"]
    for k in ("dx", "any"):
        out[f"Rfpr_{k}"] = abs(out[f"base_gap_fpr_{k}"]) - abs(out[f"mit_gap_fpr_{k}"])
    out["Rfpr_any_minus_dx"] = out["Rfpr_any"] - out["Rfpr_dx"]
    return out


def one(d, part, boot, seed0):
    sub = d[(d.part == part) & (d.inc != "not reported")].reset_index(drop=True)
    X = P.design(sub); w = sub.w.values.astype(float)
    point = estimands(sub, w, P.crossfit(X, sub, w, seed0, False), P.crossfit(X, sub, w, seed0, True))
    rng = np.random.default_rng(seed0 + 2026); reps = []
    for b in range(boot):
        wb = w * P.raowu(sub, rng); keep = wb > 0
        s, Xs, ws = sub[keep].reset_index(drop=True), X[keep].reset_index(drop=True), wb[keep]
        try:
            reps.append(estimands(s, ws, P.crossfit(Xs, s, ws, seed0 + b + 1, False), P.crossfit(Xs, s, ws, seed0 + b + 1, True)))
        except Exception as e:
            print(part, b, repr(e)[:100], flush=True)
        if (b + 1) % 20 == 0:
            print(f"[{time.time() - T0:7.1f}s] {part} {b + 1}/{boot}", flush=True)
    B = pd.DataFrame(reps)
    return {"rows": len(sub), "point": point, "replicates": len(B), "se": {k: float(B[k].std(ddof=1)) for k in KEYS},
            "percentile_95": {k: [float(B[k].quantile(.025)), float(B[k].quantile(.975))] for k in KEYS}}


def main(argv):
    ap = argparse.ArgumentParser(); ap.add_argument("out_dir"); ap.add_argument("--boot", type=int, default=200)
    a = ap.parse_args(argv); out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    parts = {"A": "1999-2010", "B": "2021-2023", "D": "2011-March 2020 (development)"}
    d = P.prepare(pd.concat([P.cohort_cycle(c) for c in P.CYCLES if P.CYCLES[c][4] in parts], ignore_index=True)).reset_index(drop=True)
    res = {p: one(d, p, a.boot, 100 * (i + 1)) for i, p in enumerate(parts)}
    conf = {p: res[p] for p in ("A", "B")}
    pool = {}
    for k in KEYS:
        est = [(conf[p]["point"][k], conf[p]["se"][k]) for p in conf if conf[p]["se"][k] > 0]
        wts = [1 / s ** 2 for _, s in est]; e = sum(v * q for (v, _), q in zip(est, wts)) / sum(wts); se = (1 / sum(wts)) ** 0.5
        pool[k] = {"estimate": e, "se": se, "ci95": [e - 1.96 * se, e + 1.96 * se]}
    rep = {"plan": "MS-2026-008 exploratory FPR side of equalized odds (section 11 point 5)",
           "sha256": {n: hashlib.sha256((HERE / n).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for n in ("power.py", "confirm.py", "fpr_explore.py")},
           "partitions": {parts[p]: r for p, r in res.items()}, "pooled_confirmation": pool, "seconds": round(time.time() - T0, 1)}
    (out / "fpr.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print("DONE", json.dumps(pool, default=str)[:600], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

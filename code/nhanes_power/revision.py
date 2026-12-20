"""MS-2026-008, revision after the review round (19/12/2026). EXPLORATORY and DESCRIPTIVE additions; the locked
confirmatory analyses (confirm.py) are not changed. Same cohort, predictors, models, mitigation, threshold rule and Rao-Wu
bootstrap (power.py and confirm.py loaded unchanged).

    python revision.py <out_dir> main  [--boot 1000]   R1-M4/M6, R2-M3/M4, R2-m1/m3, R3-M1/M3: extended estimands with intervals
    python revision.py <out_dir> sens  [--boot 100]    R1-M1 seeds, R1-M5 missing income, R2-M2 borderline, R1-m3 prevalence,
                                                        R1-M4 strata and PSU counts
Writes revision_main.json or revision_sens.json."""
import argparse, hashlib, importlib.util, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("confirm", HERE / "confirm.py"); C = importlib.util.module_from_spec(_s); _s.loader.exec_module(C)
P = C.P
PARTS = {"A": "1999-2010", "B": "2021-2023"}
GROUPS = ("low", "mid", "high")
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def wmean(x, w):
    return float((x * w).sum() / w.sum()) if w.sum() > 0 else np.nan


def wauc(y, s, w):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s, sample_weight=w)) if 0 < y.sum() < len(y) else np.nan


def calib(y, s, w):
    """Calibration slope (weighted logistic regression of y on logit(score)) and calibration-in-the-large
    (logit of the weighted mean outcome minus logit of the weighted mean score)."""
    from sklearn.linear_model import LogisticRegression
    s = np.clip(s, 1e-6, 1 - 1e-6)
    z = np.log(s / (1 - s)).reshape(-1, 1)
    m = LogisticRegression(C=1e6, max_iter=2000).fit(z, y, sample_weight=w)
    lg = lambda p: np.log(p / (1 - p))
    return float(m.coef_[0][0]), float(lg(wmean(y, w)) - lg(wmean(s, w)))


def extended(d, w, s_base, s_mit) -> dict:
    out = C.estimands(d, w, s_base, s_mit)                  # H1, H2, H3 and their parts, unchanged
    for arm, s in (("base", s_base), ("mit", s_mit)):
        f = (s >= P.threshold_for(s, d.y_dx.values, w)).astype(int)
        for g in GROUPS:
            m = (d.inc == g).values
            ww, ff = w[m], f[m]
            for k, y in (("dx", d.y_dx.values[m]), ("any", d.y_any.values[m]), ("u", d.und.values[m])):
                out[f"{arm}_{g}_tpr_{k}"] = P.wtpr(ff, y, ww)
            for k, y in (("dx", d.y_dx.values[m]), ("any", d.y_any.values[m])):
                neg = y == 0
                out[f"{arm}_{g}_fpr_{k}"] = wmean(ff[neg], ww[neg]) if neg.any() else np.nan
            out[f"{arm}_{g}_flag_rate"] = wmean(ff, ww)
            fl = ff == 1
            out[f"{arm}_{g}_ppv_any"] = wmean(d.y_any.values[m][fl], ww[fl]) if fl.any() else np.nan
            out[f"{arm}_{g}_u_found_per_1000"] = 1000 * float((ww * ff * d.und.values[m]).sum() / ww.sum())
        for k in ("dx", "any", "u"):
            out[f"{arm}_gap_{k}"] = out[f"{arm}_low_tpr_{k}"] - out[f"{arm}_high_tpr_{k}"]
        for k in ("dx", "any"):
            out[f"{arm}_gap_fpr_{k}"] = out[f"{arm}_low_fpr_{k}"] - out[f"{arm}_high_fpr_{k}"]
        out[f"{arm}_auc_dx"] = wauc(d.y_dx.values, s, w)
        out[f"{arm}_auc_any"] = wauc(d.y_any.values, s, w)
        out[f"{arm}_calib_slope_dx"], out[f"{arm}_citl_dx"] = calib(d.y_dx.values, s, w)
    for k in ("dx", "any"):
        out[f"R_{k}"] = abs(out[f"base_gap_{k}"]) - abs(out[f"mit_gap_{k}"])
        out[f"Rfpr_{k}"] = abs(out[f"base_gap_fpr_{k}"]) - abs(out[f"mit_gap_fpr_{k}"])
    return {k: v for k, v in out.items() if isinstance(v, (int, float, np.floating))}


def boot_partition(sub, boot, seed0, fn):
    X = P.design(sub); w = sub.w.values.astype(float)
    point = fn(sub, w, P.crossfit(X, sub, w, seed0, False), P.crossfit(X, sub, w, seed0, True))
    rng = np.random.default_rng(seed0 + 2026); reps = []
    for b in range(boot):
        wb = w * P.raowu(sub, rng); keep = wb > 0
        s, Xs, ws = sub[keep].reset_index(drop=True), X[keep].reset_index(drop=True), wb[keep]
        try:
            reps.append(fn(s, ws, P.crossfit(Xs, s, ws, seed0 + b + 1, False), P.crossfit(Xs, s, ws, seed0 + b + 1, True)))
        except Exception as e:
            log("replicate", b, "failed", repr(e)[:100])
        if (b + 1) % 25 == 0:
            log(f"bootstrap {b + 1}/{boot}")
    return point, pd.DataFrame(reps)


def summarise(point, B, mc_keys=()):
    out = {}
    rng = np.random.default_rng(7)
    for k in point:
        if k not in B:
            continue
        col = B[k].dropna()
        r = {"estimate": point[k], "se": float(col.std(ddof=1)), "ci95": [float(col.quantile(.025)), float(col.quantile(.975))],
             "ci90": [float(col.quantile(.05)), float(col.quantile(.95))], "replicates": int(len(col))}
        if k in mc_keys:                                   # Monte Carlo error of the interval limits: bootstrap of the replicates
            lo, hi = [], []
            v = col.values
            for _ in range(500):
                x = rng.choice(v, len(v), replace=True); lo.append(np.quantile(x, .025)); hi.append(np.quantile(x, .975))
            r["mc_error_ci95"] = [float(np.std(lo, ddof=1)), float(np.std(hi, ddof=1))]
        out[k] = r
    return out


def pooled(res, keys):
    out = {}
    for k in keys:
        est = [(res[p][k]["estimate"], res[p][k]["se"]) for p in res if k in res[p] and res[p][k]["se"] > 0]
        if len(est) < 2:
            continue
        wt = [1 / s ** 2 for _, s in est]; e = sum(v * q for (v, _), q in zip(est, wt)) / sum(wt); se = (1 / sum(wt)) ** 0.5
        Q = sum(q * (v - e) ** 2 for (v, _), q in zip(est, wt))
        out[k] = {"estimate": e, "se": se, "ci95": [e - 1.96 * se, e + 1.96 * se], "ci90": [e - 1.645 * se, e + 1.645 * se], "cochran_Q": Q}
    return out


def load():
    return P.prepare(pd.concat([P.cohort_cycle(c) for c in P.CYCLES if P.CYCLES[c][4] in PARTS], ignore_index=True)).reset_index(drop=True)


def main_run(d, boot):
    res = {}
    for i, part in enumerate(PARTS):
        sub = d[(d.part == part) & (d.inc != "not reported")].reset_index(drop=True)
        log(part, "rows", len(sub))
        point, B = boot_partition(sub, boot, 100 * (i + 1), extended)
        res[PARTS[part]] = summarise(point, B, mc_keys=C.KEYS)
    keys = [k for k in next(iter(res.values()))]
    return {"partitions": res, "pooled": pooled(res, keys)}


def sens_run(d, boot):
    out = {"design": {}, "prevalence": {}, "seeds": {}, "variants": {}}
    for part in PARTS:
        x = d[d.part == part]
        out["design"][PARTS[part]] = {"adults": int(len(x)), "strata": int(x.strata.nunique()), "psus": int(x.psu_id.nunique()),
                                      "adults_income_reported": int((x.inc != "not reported").sum())}
        for g in ("low", "mid", "high", "not reported"):
            m = x[x.inc == g]
            out["prevalence"][f"{PARTS[part]} {g}"] = {"n": int(len(m)), "weighted_diagnosed": wmean(m.y_dx.values, m.w.values),
                                                       "weighted_undiagnosed": wmean(m.und.values, m.w.values)}
    log("design and prevalence done")
    for i, part in enumerate(PARTS):                         # R1-M1: spread over seeds of fold assignment and resampling
        sub = d[(d.part == part) & (d.inc != "not reported")].reset_index(drop=True)
        X = P.design(sub); w = sub.w.values.astype(float); rows = []
        for sd in range(10):
            seed = 100 * (i + 1) + 1000 * (sd + 1)
            rows.append(C.estimands(sub, w, P.crossfit(X, sub, w, seed, False), P.crossfit(X, sub, w, seed, True)))
        B = pd.DataFrame(rows)
        out["seeds"][PARTS[part]] = {k: {"mean": float(B[k].mean()), "sd": float(B[k].std(ddof=1)), "min": float(B[k].min()),
                                         "max": float(B[k].max())} for k in C.KEYS}
        log(part, "seeds done")
    variants = {
        "borderline excluded": lambda x: x[x.DIQ010 != 3],
        "borderline as diagnosed": lambda x: x.assign(y_dx=x.DIQ010.isin([1, 3]).astype(int)).assign(
            und=lambda z: ((z.y_dx == 0) & (z.LBXGH >= P.RULE)).astype(int), y_any=lambda z: ((z.y_dx == 1) | (z.LBXGH >= P.RULE)).astype(int)),
        "missing income set to low": lambda x: x.assign(inc=x.inc.replace("not reported", "low")),
        "missing income set to high": lambda x: x.assign(inc=x.inc.replace("not reported", "high")),
    }
    for name, fn in variants.items():
        dv = fn(d.copy())
        res = {}
        for i, part in enumerate(PARTS):
            sub = dv[(dv.part == part) & (dv.inc != "not reported")].reset_index(drop=True)
            point, B = boot_partition(sub, boot, 100 * (i + 1), C.estimands)
            res[PARTS[part]] = summarise({k: point[k] for k in C.KEYS}, B)
        out["variants"][name] = {"partitions": res, "pooled": pooled(res, C.KEYS)}
        log(name, "done")
    return out


def main(argv):
    ap = argparse.ArgumentParser(); ap.add_argument("out_dir"); ap.add_argument("what", choices=["main", "sens"])
    ap.add_argument("--boot", type=int, default=None)
    a = ap.parse_args(argv); out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    d = load()
    rep = {"plan": "MS-2026-008 revision after review (exploratory/descriptive; locked confirmatory analyses unchanged)",
           "sha256": {n: hashlib.sha256((HERE / n).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for n in ("power.py", "confirm.py", "revision.py")}}
    if a.what == "main":
        rep["boot"] = a.boot or 1000; rep.update(main_run(d, rep["boot"]))
    else:
        rep["boot"] = a.boot or 100; rep.update(sens_run(d, rep["boot"]))
    rep["seconds"] = round(time.time() - T0, 1)
    (out / f"revision_{a.what}.json").write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")
    log("DONE", a.what)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

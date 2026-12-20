"""MS-2026-008, «Who Is Still Missed?»: step 1 of section 10, «power comes first».

    python power.py <out_dir> [--boot B] [--synthetic]

What it does, and nothing more (no model is fitted to a confirmation cycle):
1. Builds the NHANES adult cohort of the methodology (section 2) from the public CDC files of 1999 to 2023.
2. Counts, for every partition and income group, the adults, the diagnosed (DIQ010 = 1) and the undiagnosed (no diagnosis, HbA1c >= 6.5%).
   For the confirmation partitions these counts are the only thing read (as the plan allows).
3. On the development partition (2011 to March 2020) only: the primary pair of section 10 (survey-weighted logistic regression, and
   exponentiated gradient for equalized odds over income whose mixture averages predicted probabilities), five-fold cross-fitting with
   folds that keep strata and PSUs together, both set at 80% overall sensitivity for reported diagnosis, and a Rao-Wu rescaled bootstrap of
   strata and PSUs that refits the models, the mitigation and the threshold in every replicate. It reports H1 (DiD_U) and H2 (R_any - R_dx)
   with their bootstrap standard errors.
4. The expected interval width of H1 and H2 in each confirmation partition, scaled from the development standard error by the square root of
   the ratio of undiagnosed counts in the two income groups (published counts only).
Writes power.json.
"""
import argparse
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

T0 = time.time()
RULE = 6.5
CYCLES = {  # cycle: (first year, years covered, file suffix, weight column, partition)
    "1999-2000": (1999, 2, "", "WTMEC4YR", "A"), "2001-2002": (2001, 2, "_B", "WTMEC4YR", "A"),
    "2003-2004": (2003, 2, "_C", "WTMEC2YR", "A"), "2005-2006": (2005, 2, "_D", "WTMEC2YR", "A"),
    "2007-2008": (2007, 2, "_E", "WTMEC2YR", "A"), "2009-2010": (2009, 2, "_F", "WTMEC2YR", "A"),
    "2011-2012": (2011, 2, "_G", "WTMEC2YR", "D"), "2013-2014": (2013, 2, "_H", "WTMEC2YR", "D"),
    "2015-2016": (2015, 2, "_I", "WTMEC2YR", "D"), "2017-2020": (2017, 3.2, "P", "WTMECPRP", "D"),
    "2021-2023": (2021, 2, "_L", "WTMEC2YR", "B")}
# file stems; the 1999-2000 HbA1c file is LAB10, then L10_B, L10_C, then GHB_*
GHB = {"1999-2000": "LAB10", "2001-2002": "L10_B", "2003-2004": "L10_C"}
BP_OSC = {"2017-2020", "2021-2023"}             # oscillometric blood pressure (BPXO) in these releases


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def stem(cycle: str, name: str) -> str:
    y, _, suf, _, _ = CYCLES[cycle]
    if suf == "P":
        return f"P_{name}"
    if name == "GHB" and cycle in GHB:
        return GHB[cycle]
    return name + suf


def fetch(cycle: str, name: str) -> pd.DataFrame:
    y = CYCLES[cycle][0]
    f = stem(cycle, name)
    urls = [f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{y}/DataFiles/{f}.xpt",
            f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{y}/DataFiles/{f}.XPT",
            f"https://wwwn.cdc.gov/Nchs/Nhanes/{cycle}/{f}.XPT"]
    for u in urls:
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=120) as r:
                raw = r.read()
            if raw[:6] == b"HEADER":
                return pd.read_sas(io.BytesIO(raw), format="xport", encoding="latin-1")
        except Exception:  # noqa: BLE001 - try the next form of the address
            continue
    log("MISSING", cycle, f)
    return pd.DataFrame({"SEQN": []})


def cohort_cycle(cycle: str) -> pd.DataFrame:
    _, years, _, wcol, part = CYCLES[cycle]
    demo = fetch(cycle, "DEMO")
    if wcol not in demo:                                   # 2001-2002 also carries 2-year weights; 4-year is used for 1999-2002
        wcol = "WTMEC2YR"
    d = pd.DataFrame({"SEQN": demo.SEQN, "age": demo.RIDAGEYR, "sex": demo.RIAGENDR,
                      "preg": demo.get("RIDEXPRG"), "pir": demo.INDFMPIR, "edu": demo.get("DMDEDUC2"),
                      "race": demo.get("RIDRETH1"), "w": demo[wcol], "strata": demo.SDMVSTRA, "psu": demo.SDMVPSU})
    for name, cols in (("GHB", ["LBXGH"]), ("DIQ", ["DIQ010"]), ("BMX", ["BMXBMI", "BMXWAIST"]),
                       ("MCQ", ["MCQ300C"]), ("SMQ", ["SMQ020"]), ("HIQ", ["HIQ011"]), ("HUQ", ["HUQ030"])):
        t = fetch(cycle, name)
        keep = ["SEQN"] + [c for c in cols if c in t]
        d = d.merge(t[keep], on="SEQN", how="left")
    bp = fetch(cycle, "BPXO" if cycle in BP_OSC else "BPX")
    sys_cols = [c for c in bp if c.startswith("BPXOSY" if cycle in BP_OSC else "BPXSY")]
    d = d.merge(pd.DataFrame({"SEQN": bp.SEQN, "sbp": bp[sys_cols].mean(axis=1)}) if sys_cols else bp[["SEQN"]], on="SEQN", how="left")
    d["cycle"], d["part"] = cycle, part
    total = sum(CYCLES[c][1] for c in CYCLES if CYCLES[c][4] == part)
    if cycle in ("1999-2000", "2001-2002") and wcol == "WTMEC4YR":
        d["w"] = d["w"] * 4 / total                      # the 4-year weight stands for 1999-2002: 4 of the partition's years
    else:
        d["w"] = d["w"] * years / total
    d["strata"] = d["cycle"] + ":" + d["strata"].astype(str)
    return d


def prepare(d: pd.DataFrame) -> pd.DataFrame:
    d = d[(d.age >= 20) & d.LBXGH.notna() & d.DIQ010.isin([1, 2, 3])].copy()
    d = d[~(d.preg == 1)]
    d["y_dx"] = (d.DIQ010 == 1).astype(int)
    d["y_any"] = ((d.y_dx == 1) | (d.LBXGH >= RULE)).astype(int)
    d["und"] = ((d.y_dx == 0) & (d.LBXGH >= RULE)).astype(int)
    d["inc"] = pd.cut(d.pir, [-np.inf, 1.3, 3.5, np.inf], right=False, labels=["low", "mid", "high"]).astype(str)
    d.loc[d.pir.isna(), "inc"] = "not reported"
    d["psu_id"] = d.strata + ":" + d.psu.astype(str)
    return d


FEAT_NUM = ["age", "bmi", "waist", "sbp"]


def design(d: pd.DataFrame) -> pd.DataFrame:
    """Primary predictors (section 4 and 10): age, sex, BMI, waist, blood pressure, family history, smoking, education;
    a missing value is its own category (section 10)."""
    X = pd.DataFrame(index=d.index)
    for c, src in (("age", "age"), ("bmi", "BMXBMI"), ("waist", "BMXWAIST"), ("sbp", "sbp")):
        v = d[src].astype(float)
        X[c + "_miss"] = v.isna().astype(int)
        X[c] = (v.fillna(v.median()) - v.median()) / (v.std() or 1)
    X["female"] = (d.sex == 2).astype(int)
    for c, src in (("famhx", "MCQ300C"), ("smoke", "SMQ020")):
        X[c + "_yes"] = (d[src] == 1).astype(int)
        X[c + "_miss"] = (~d[src].isin([1, 2])).astype(int)
    e = d.edu.where(d.edu.isin([1, 2, 3, 4, 5]), 0)
    for k in (1, 2, 3, 4, 0):
        X[f"edu_{k}"] = (e == k).astype(int)
    return X


def wtpr(flag, y, w):
    m = y == 1
    return float((flag[m] * w[m]).sum() / w[m].sum()) if m.any() and w[m].sum() > 0 else np.nan


def threshold_for(score, y, w, target=0.8):
    """The threshold at which the weighted share of positives flagged is the target."""
    m = y == 1
    s, ww = score[m], w[m]
    o = np.argsort(-s)
    c = np.cumsum(ww[o]) / ww.sum()
    return float(s[o][min(np.searchsorted(c, target), len(o) - 1)])


def crossfit(X, d, w, seed, mitigate: bool):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    score = np.zeros(len(d))
    groups = d.psu_id.values
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    perm = dict(zip(uniq, rng.permutation(len(uniq))))
    gk = GroupKFold(n_splits=5)
    for tr, te in gk.split(X, d.y_dx, [perm[g] for g in groups]):
        base = LogisticRegression(max_iter=2000)
        if not mitigate:
            base.fit(X.iloc[tr], d.y_dx.iloc[tr], sample_weight=w[tr])
            score[te] = base.predict_proba(X.iloc[te])[:, 1]
        else:
            from fairlearn.reductions import EqualizedOdds, ExponentiatedGradient
            eg = ExponentiatedGradient(base, EqualizedOdds(), eps=0.02, max_iter=50)
            # fairlearn's constraints take no sample weights: the survey weights enter through a weighted draw of the
            # training rows (same size, with replacement, probability proportional to the weight); stated in the paper
            pick = rng.choice(tr, size=len(tr), replace=True, p=w[tr] / w[tr].sum())
            eg.fit(X.iloc[pick], d.y_dx.iloc[pick], sensitive_features=d.inc.iloc[pick])
            ws = np.asarray(eg.weights_)
            score[te] = sum(wi * p.predict_proba(X.iloc[te])[:, 1] for wi, p in zip(ws, eg.predictors_) if wi > 0)
    return score


def estimands(d, w, s_base, s_mit) -> dict:
    out = {}
    flags = {}
    for name, s in (("base", s_base), ("mit", s_mit)):
        t = threshold_for(s, d.y_dx.values, w)
        flags[name] = (s >= t).astype(int)
    for arm, f in flags.items():
        for g in ("low", "high"):
            m = (d.inc == g).values
            out[f"{arm}_{g}_dx"] = wtpr(f[m], d.y_dx.values[m], w[m])
            out[f"{arm}_{g}_any"] = wtpr(f[m], d.y_any.values[m], w[m])
            out[f"{arm}_{g}_u"] = wtpr(f[m], d.und.values[m], w[m])
    out["H1_DiD_U"] = (out["mit_low_u"] - out["base_low_u"]) - (out["mit_high_u"] - out["base_high_u"])
    gap = lambda a, k: out[f"{a}_low_{k}"] - out[f"{a}_high_{k}"]
    R = lambda k: abs(gap("base", k)) - abs(gap("mit", k))
    out["H2_Rany_minus_Rdx"] = R("any") - R("dx")
    out["delta_low_u"] = out["mit_low_u"] - out["base_low_u"]
    out["delta_high_u"] = out["mit_high_u"] - out["base_high_u"]
    return out


def raowu(d: pd.DataFrame, rng) -> np.ndarray:
    """Rao-Wu rescaled bootstrap: in each stratum of n_h PSUs, n_h - 1 are drawn with replacement; weights * n_h/(n_h-1) * draws."""
    mult = np.zeros(len(d))
    for _, g in d.groupby("strata"):
        psus = g.psu_id.unique()
        n = len(psus)
        if n < 2:
            mult[d.index.get_indexer(g.index)] = 1.0
            continue
        draws = pd.Series(rng.choice(psus, n - 1, replace=True)).value_counts()
        for p in psus:
            mult[d.index.get_indexer(g.index[g.psu_id == p])] = n / (n - 1) * draws.get(p, 0)
    return mult


def synthetic(n=6000, seed=1) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    d = pd.DataFrame({"SEQN": np.arange(n), "age": r.integers(20, 80, n), "sex": r.integers(1, 3, n), "preg": 2,
                      "pir": r.uniform(0, 5, n), "edu": r.integers(1, 6, n), "race": r.integers(1, 6, n),
                      "w": r.uniform(1e3, 5e4, n), "strata": r.integers(1, 15, n), "psu": r.integers(1, 3, n),
                      "BMXBMI": r.normal(29, 6, n), "BMXWAIST": r.normal(100, 15, n), "sbp": r.normal(125, 18, n),
                      "MCQ300C": r.integers(1, 3, n), "SMQ020": r.integers(1, 3, n), "HIQ011": 1, "HUQ030": 1})
    risk = -6 + 0.05 * d.age + 0.08 * (d.BMXBMI - 29) + 0.6 * (d.MCQ300C == 1)
    sick = r.uniform(size=n) < 1 / (1 + np.exp(-risk))
    dx = sick & (r.uniform(size=n) < np.where(d.pir < 1.3, 0.6, 0.8))
    d["DIQ010"] = np.where(dx, 1, 2)
    d["LBXGH"] = np.where(sick, r.normal(7.2, 0.8, n), r.normal(5.4, 0.4, n))
    d["cycle"], d["part"] = "syn", "D"
    d["strata"] = "syn:" + d.strata.astype(str)
    return d


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--boot", type=int, default=100)
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rep = {"plan": "MS-2026-008 section 10, step «power comes first»; no model is fitted to a confirmation cycle"}
    if a.synthetic:
        d = prepare(synthetic())
    else:
        d = prepare(pd.concat([cohort_cycle(c) for c in CYCLES], ignore_index=True))
    d = d.reset_index(drop=True)
    cnt = (d.groupby(["part", "inc"]).agg(adults=("y_dx", "size"), diagnosed=("y_dx", "sum"), undiagnosed=("und", "sum"))
           .reset_index())
    rep["counts"] = cnt.to_dict("records")
    rep["counts_by_cycle"] = d.groupby("cycle").agg(adults=("y_dx", "size"), undiagnosed=("und", "sum")).reset_index().to_dict("records")
    log("counts", cnt.to_string())
    dev = d[(d.part == "D") & (d.inc != "not reported")].reset_index(drop=True)
    X = design(dev)
    w = dev.w.values.astype(float)
    log("development rows", len(dev), "weighted undiagnosed low/high:", int(dev[(dev.inc == 'low')].und.sum()), int(dev[(dev.inc == 'high')].und.sum()))
    sb, sm = crossfit(X, dev, w, 0, False), crossfit(X, dev, w, 0, True)
    point = estimands(dev, w, sb, sm)
    rep["development_point"] = point
    log("point", {k: round(v, 4) for k, v in point.items() if k.startswith(("H", "delta"))})
    rng = np.random.default_rng(2026)
    boots = []
    for b in range(a.boot):
        wb = w * raowu(dev, rng)
        keep = wb > 0
        sub, Xs, ws = dev[keep].reset_index(drop=True), X[keep].reset_index(drop=True), wb[keep]
        sb_, sm_ = crossfit(Xs, sub, ws, b + 1, False), crossfit(Xs, sub, ws, b + 1, True)
        boots.append(estimands(sub, ws, sb_, sm_))
        if (b + 1) % 10 == 0:
            log(f"bootstrap {b + 1}/{a.boot}")
    B = pd.DataFrame(boots)
    se = {k: float(B[k].std(ddof=1)) for k in ("H1_DiD_U", "H2_Rany_minus_Rdx", "delta_low_u", "delta_high_u")}
    rep["development_bootstrap"] = {"replicates": len(B), "se": se,
                                    "percentile_95": {k: [float(B[k].quantile(.025)), float(B[k].quantile(.975))] for k in se}}
    u = {(r["part"], r["inc"]): r["undiagnosed"] for r in rep["counts"]}
    proj = {}
    for part, label in (("A", "1999-2010"), ("B", "2021-2023"), ("AB", "1999-2010 and 2021-2023")):
        ps = list(part)
        nl, nh = sum(u.get((p, "low"), 0) for p in ps), sum(u.get((p, "high"), 0) for p in ps)
        dl, dh = u.get(("D", "low"), 0), u.get(("D", "high"), 0)
        if nl and nh:
            scale = np.sqrt((1 / nl + 1 / nh) / (1 / dl + 1 / dh))
            proj[label] = {"undiagnosed_low": int(nl), "undiagnosed_high": int(nh), "scale": float(scale),
                           **{f"{k}_expected_95_width": float(2 * 1.96 * se[k] * scale) for k in ("H1_DiD_U", "H2_Rany_minus_Rdx")}}
    rep["confirmation_expected_widths"] = proj
    rep["seconds"] = round(time.time() - T0, 1)
    (out / "power.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    log("DONE", json.dumps(proj))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

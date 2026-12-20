"""MS-2026-008: the table of answer codes for gate 4.1, built from the official CDC codebook (2021-2023 release, exported to CSV from the
codebook pages) and set to the treatment the analysis scripts apply (power.py prepare/design, confirm.py). Approval stays a button."""
import hashlib, json, sys, types
from pathlib import Path
R = Path(sys.argv[1]); sys.path.insert(0, str(R)); sys.modules.setdefault("ollama", types.ModuleType("ollama"))
sys.modules.setdefault("streamlit", types.ModuleType("streamlit"))
from core.storage import load_project, save_project
from core import survey as SV
slug = "undiagnosed-diabetes-and-fairness-nhanes"
p = load_project(slug, fresh=True)
src = R / "research/MS-2026-008_undiagnosed-diabetes-and-fairness-nhanes/05_references/nhanes_codebook_2021_2023.csv"
data = src.read_bytes(); name = src.name
folder = R / "projects" / slug / "data" / "codebooks"; folder.mkdir(parents=True, exist_ok=True); (folder / name).write_bytes(data)
book = SV.read_codebook(name, data)
want = ["DIQ010", "LBXGH", "RIDAGEYR", "RIAGENDR", "RIDEXPRG", "INDFMPIR", "DMDEDUC2", "BMXBMI", "BMXWAIST", "MCQ300C", "SMQ020",
        "BPXOSY1", "BPXOSY2", "BPXOSY3", "HIQ011", "HUQ030", "SDMVSTRA", "SDMVPSU", "WTMEC2YR"]
codes = SV.propose_codes(book, want)
T = {("LBXGH", "0"): "missing", ("WTMEC2YR", "0"): "missing", ("RIDAGEYR", "80"): "valid", ("INDFMPIR", "5"): "valid"}
for v, c in codes.items():
    for r in c["rows"]:
        k = T.get((v, str(r["code"]).strip()))
        if k: r["kind"] = k
        if not r.get("kind"):
            lab = r["label"].lower()
            r["kind"] = "refused" if "refused" in lab else "dont_know" if "know" in lab else "missing" if "missing" in lab else "valid"
    c["source"] = ("CDC NHANES 2021-2023 codebook; the same codes in earlier cycles; read on Kaggle from the public XPT files by power.py "
                   "and confirm.py (MS-2026-008/02_code/nhanes_power)")
left = SV.waiting(codes)
SV.put(p, spec="CDC public XPT files 1999-2023, read on Kaggle (no local copy)", paths={},
       codebooks=[{"name": name, "sha256": hashlib.sha256(data).hexdigest()}], codes=codes, identity={})
save_project(p)
print("waiting:", left)
for v, c in codes.items(): print(v, [(r["code"], r["kind"]) for r in c["rows"]])
# the files are read on Kaggle, so no local pass gives counts: an empty profile with the columns lets the table and the design be decided
p = load_project(slug, fresh=True)
SV.put(p, profile={"rows": 0, "counts": {}, "cover": {}, "state": None, "year": {}, "too_many": [],
                   "columns": want + ["WTMEC4YR", "WTMECPRP"]})
save_project(p); print("profile set")

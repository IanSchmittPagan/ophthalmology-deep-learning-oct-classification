"""QC for FINAL_MANUSCRIPT.md: numbers vs. the verified ledger, citations vs. bibliography, length.

Reads only text files; runs no model or probe. Usage: python3 qc_manuscript.py
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
text = (HERE / "FINAL_MANUSCRIPT.md").read_text()
text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
body, refs = text.split("## REFERENCES")

# Every numeric token allowed in the body, with its ledger source (FINAL_CLAIM_CHECKLIST).
ALLOWED = {
    # dataset facts (manifests / folder counts / leakage_results.json)
    "4": "Kermany classes", "7": "OCTDL classes / RVO ±? (n)", "2,064": "OCTDL images", "820": "OCTDL patients",
    "266": "AMD early", "248": "AMD intermediate", "717": "AMD late", "53": "myopic NO",
    "882": "median width", "321": "median height", "59.6": "AMD share", "1.1": "RAO share",
    "83,484": "Kermany train", "968": "Kermany test", "37,205": "", "11,348": "", "8,616": "", "26,315": "",
    "242": "per-class test", "4,590": "train patients", "609": "test patients", "546": "overlap patients",
    "574": "identical test imgs", "59": "574/968", "228": "CNV identical", "233": "drusen identical",
    "225": "conflicting groups", "1,231": "", "421": "", "147": "", "107": "", "155": "", "71": "",
    "332": "", "110": "", "22": "", "11": "", "101": "", "50": "", "76": "", "51": "",
    "1,732": "pathological n", "78": "patient overlap frac", "620": "test n",
    # model / training
    "12": "ViT blocks", "192": "width", "16": "patch", "5": "lr mantissa", "10": "seeds/neighbors/rotation",
    "8": "batch", "0.766": "Kermany test acc (rounded .7655)", "224": "input", "2064": "X rows",
    "1": "epoch/C", "15": "UMAP neighbors", "0.1": "min_dist", "30": "perplexity", "70": "split", "42": "seed",
    "128": "VICReg dim", "45.55": "loss floor", "45.57": "recorded plateau", "2": "2-D / two",
    # results
    "67.9": "EVR1", "17.7": "EVR2", "0.679": "", "0.177": "", "2.03": "PR bound",
    "0.750": "", "0.017": "", "0.910": "", "0.012": "", "0.884": "", "0.839": "binary majority",
    "0.681": "", "0.596": "7-class majority", "0.316": "bal acc", "0.34": "macro-F1",
    "0.92": "AMD recall", "0.62": "NO recall", "0.20": "max minority recall",
    "57": "DME->AMD", "52": "ERM->AMD", "71": "RAO->AMD", "47": "RVO->AMD", "26": "ERM->NO", "35": "VID->NO",
    "0.033": "", "0.568": "", "0.396": "chance NP", "151": "CH", "209": "CH UMAP rounded", "0.44": "Fisher",
    "0.61": "Fisher UMAP", "0.040": "metric sil", "0.91": "", "0.32": "",
    ".884": "", ".007": "", ".750": "", ".017": "", ".769": "", ".016": "", ".910": "", ".012": "",
    ".863": "", ".665": "", ".022": "", ".694": "", ".025": "", ".870": "", ".014": "",
    ".868": "", ".008": "", ".678": "", ".708": "", ".018": "", ".872": "", ".013": "",
    ".78": "", ".32": "", ".19": "", ".58": "", ".50": "", ".30": "", ".17": "",
    ".033": "", "7.43": "", "151.3": "", ".568": "", ".441": "", ".035": "", ".001": "", "8.94": "", ".19 ": "",
    "208.5": "", "2.0": "", ".560": "", ".002": "", ".608": "", ".006": "", ".020": "", "7.47": "", "176.0": "",
    ".564": "", ".513": "", ".040": "", "7.22": "", "89.5": "", ".565": "", ".261": "",
    # exploratory disclosure (verbatim user text)
    "0.80": "ImageNet-only disclosure", "0.62 ": "",
    # structural tokens
    "3": "", "6": "", "9": "", "14": "", "17": "", "18": "", "19": "", "13": "",
    "0": "", "1.": "",
}
tokens = re.findall(r"(?<![\w^])(?:\d{1,3}(?:,\d{3})+|\d*\.\d+|\d+)", body)
unknown = sorted({t for t in tokens if t not in ALLOWED and t.strip(".") not in ALLOWED})
print("numeric tokens:", len(tokens), "| not on allowlist:", unknown or "none")

# Citations
cited = []
for grp in re.findall(r"\[(\d+(?:\s*[,–-]\s*\d+)*)\]", body):
    for part in re.split(r"\s*,\s*", grp):
        if re.search(r"[–-]", part):
            a, b = map(int, re.split(r"[–-]", part)); cited += list(range(a, b + 1))
        else:
            cited.append(int(part))
order = list(dict.fromkeys(cited))
bib = [int(n) for n in re.findall(r"^\[(\d+)\]", refs, flags=re.M)]
print("bibliography entries:", bib)
print("uncited entries:", sorted(set(bib) - set(cited)) or "none")
print("citations with no entry:", sorted(set(cited) - set(bib)) or "none")
print("first-citation order is sequential:", order == sorted(order), order)

# Length
prose = [l for l in body.splitlines() if not l.startswith("|") and not l.startswith("![")]
tables = [l for l in body.splitlines() if l.startswith("|")]
print("body words (prose, incl. captions):", len(" ".join(prose).split()),
      "| table words:", len(" ".join(tables).split()), "| reference words:", len(refs.split()))

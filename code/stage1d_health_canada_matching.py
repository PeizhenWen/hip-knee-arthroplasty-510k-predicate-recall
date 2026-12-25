#!/usr/bin/env python3
"""
Stage 1D: Health Canada Hip & Knee Arthroplasty Recall Extraction & Deterministic
Cross-Border US-FDA vs Health Canada Recall Lag / Discordance Analysis (Article 25 / O04).

Uses ONLY the official Open Government Canada bulk open-data CSV (HCRSAMOpenData.csv)
plus polite HTTP 200 public notice metadata retrieval for confirmed hip/knee arthroplasty recalls.
Strict Hip & Knee Arthroplasty firewall (excludes trauma nails, ACL guides, spine, shoulder, ankle, bone cement).
"""
import concurrent.futures
import datetime
import gzip
import json
import pathlib
import re
import time
from collections import Counter

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from scipy import stats

ARTICLE_DIR = pathlib.Path(__file__).resolve().parents[2]
RAW_DIR = ARTICLE_DIR / "_WORK" / "01_raw_data"
PRI_DIR = RAW_DIR / "primary"
VAL_DIR = RAW_DIR / "validation"
RES_DIR = ARTICLE_DIR / " _WORK".replace(" ", "") / "03_results"
RES_DIR.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AcademicOrthoSafety/1.0"})

# Specific hip & knee arthroplasty implant brand / component vocabulary
HIP_BRANDS = [
    "pinnacle", "asr", "corail", "summit", "s-rom", "srom", "bantam", "trilock", "tri-lock", "actis", "c-stem",
    "durom", "kinectiv", "m/l taper", "ml taper", "cpt", "g7", "taperloc", "ringloc", "continuum", "trilogy",
    "zca", "allofit", "cls", "metasul", "fitmore", "avenir", "echo bi-metric", "bi-metric", "arcos", "wagner",
    "m2a", "magnum", "mallory", "exceed", "rejuvenate", "abg", "lfit", "accolade", "trident", "exeter",
    "restoration", "mdm", "adm", "omnifit", "secur-fit", "polarstem", "r3", "bhr", "birmingham", "anthology",
    "synergy", "redapt", "tandem", "reflection", "echelon", "connexion", "acumatch", "novation", "alteon",
    "profemur", "dynasty", "conserve", "avantage", "serf", "novae", "polarcup", "metafix", "trinity", "corin",
    "masterloc", "mathys", "rm pressfit", "link mp", "lubinus", "quadra", "amistem", "versafit",
]
KNEE_BRANDS = [
    "attune", "pfc", "sigma", "lcs", "tc3", "s-rom noiles", "persona", "nexgen", "natural-knee", "vanguard",
    "oxford", "maxim", "agc", "oss", "triathlon", "scorpio", "duracon", "mako knee", "legion", "genesis",
    "journey", "anthem", "rt-plus", "profax", "optetrak", "truliant", "logic", "advance", "evolution",
    "gmK", "gmk", "balansys", "physica", "unity knee", "saiph", "columbus", "vega", "emotion", "freedom knee",
    "iTotal", "itotal", "iuni", "conformis", "prolong", "durasul", "longevity",
]
ALL_BRANDS = sorted(set([b.lower() for b in HIP_BRANDS + KNEE_BRANDS]), key=len, reverse=True)

ARTH_INCL_RE = re.compile(
    r"\b(?:hip\s+(?:prosthes|implant|system|stem|cup|liner|head|replacement|arthroplasty|acetabular|femoral)|"
    r"knee\s+(?:prosthes|implant|system|femoral|tibial|patell|insert|bearing|replacement|arthroplasty|tray|baseplate|base\s+plate)|"
    r"acetabular\s+(?:cup|shell|liner|component|system|implant|ring|augment)|"
    r"tibial\s+(?:tray|baseplate|base\s+plate|insert|bearing|stem|cone|augment|component|construct)|"
    r"femoral\s+(?:stem|head|component|condyle|neck|sleeve|augment|prosthes)|"
    r"patellar?\s+(?:component|implant|button|prosthes)|"
    r"bipolar\s+(?:head|cup|shell|acetabular|hip)|unipolar\s+(?:head|hip)|hemiarthroplasty|arthroplasty|"
    r"total\s+(?:hip|knee)|partial\s+knee|unicondylar|unicompartmental|"
    r"pinnacle|attune|persona|nexgen|triathlon|trident|rejuvenate|lfit|durom|kinectiv|taperloc|ringloc|"
    r"optetrak|truliant|connexion\s+gxl|oxford\s+(?:partial|unicompartmental|fixed|knee)|genesis\s+ii|legion\s+(?:knee|tibial|femoral|revision)|"
    r"journey\s+(?:ii|bcs|uni)|vanguard\s+(?:knee|ps|cr|xp|complete)|corail|exeter\s+(?:hip|stem|v40)|accolade|summit\s+(?:hip|stem)|"
    r"p\.?f\.?c\.?\s*sigma|r3\s+acetabular|r3\s+constrained|r3\s+ceramic|r3\s+liner|profemur|polarstem|allofit|continuum\s+acetabular|"
    r"trilogy\s+(?:acetabular|cup|liner)|zca\s+all|scorpio\s+(?:knee|patella|nrg|ts)|natural-knee|restoration\s+modular|cpt\s+(?:12/14|hip|stem))\b",
    re.I,
)

# Strict exclusion of non-arthroplasty orthopaedics (trauma nails/plates/screws, spine, ACL/arthroscopy, shoulder/ankle/elbow, robots, bone cement)
NON_ARTH_EXCL_RE = re.compile(
    r"\b(?:intramedullary\s+nail|tibial\s+nail|femoral\s+nail|gamma3|t2\s+tibial|locking\s+screw|bone\s+screw|"
    r"plate\s+system|compression\s+plate|external\s+fixat|hoffmann|acl\s+|pcl\s+|menisc|arthroscop|cannula|"
    r"suture\s+anchor|interference\s+screw|pedicle\s+screw|spinal|cervical|lumbar|thoracic|interbody|cage|"
    r"shoulder\s+|humeral|glenoid|reverse\s+shoulder|ankle\s+|talar|elbow\s+|radial\s+head|wrist\s+|finger\s+|toe\s+|"
    r"bone\s+cement|pmma|palacos|simplex\s+p|kyphoplasty|vertebroplasty|robotic|mako\s+system|rosa\s+knee\s+system|"
    r"saw\s+blade|drill\s+bit|burr|reamer\s+handle|tourniquet|blood\s+warmer|drape|sponge|syringe|catheter|stent|pacemaker)\b",
    re.I,
)


def norm_mfr(text: str) -> str:
    s = (text or "").upper()
    if any(k in s for k in ["DEPUY", "JOHNSON & JOHNSON", "SYNTHES", "CODMAN"]):
        return "DePuy Synthes"
    if any(k in s for k in ["ZIMMER", "BIOMET", "SULZER", "CENTERPULSE"]):
        return "Zimmer Biomet"
    if any(k in s for k in ["STRYKER", "HOWMEDICA", "OSTEONICS", "WRIGHT MEDICAL", "TORNIER"]):
        return "Stryker"
    if any(k in s for k in ["SMITH & NEPHEW", "SMITH AND NEPHEW", "PLUS ORTHOPEDICS", "RICHARDS"]):
        return "Smith & Nephew"
    if "EXACTECH" in s:
        return "Exactech"
    if "MICROPORT" in s:
        return "MicroPort"
    if any(k in s for k in ["AESCULAP", "B. BRAUN", "B BRAUN"]):
        return "Aesculap"
    if any(k in s for k in ["LIMA", "ENOVIS", "DJO", "ENCORE", "MATHYS"]):
        return "Enovis/Lima/Mathys"
    if "CORIN" in s:
        return "Corin"
    if "MEDACTA" in s:
        return "Medacta"
    if "LINK" in s:
        return "Waldemar Link"
    if "CONFORMIS" in s:
        return "Conformis"
    if "UNITED ORTHOPEDIC" in s:
        return "United Orthopedic"
    return "Other"


def infer_joint(text: str) -> str:
    low = (text or "").lower()
    has_hip = bool(re.search(r"\b(?:hip|acetabul|femoral\s+(?:stem|head|neck)|bipolar|unipolar|hemiarthroplasty|pinnacle|asr|durom|rejuvenate|lfit|kinectiv|corail|trident|exeter|accolade|taperloc|ringloc|r3|connexion|cpt|zca|continuum|trilogy|allofit|polarstem|profemur|avantage)\b", low))
    has_knee = bool(re.search(r"\b(?:knee|tibia|patell|condylar|unicondylar|unicompartmental|attune|persona|nexgen|triathlon|oxford|vanguard|genesis|legion|journey|optetrak|truliant|pfc|sigma|scorpio|natural-knee|advance\s+ii|lcs)\b", low))
    if has_hip and has_knee:
        return "Both"
    if has_hip:
        return "Hip"
    if has_knee:
        return "Knee"
    return "Unspecified"


def extract_brands(text: str) -> set[str]:
    low = (text or "").lower()
    found = set()
    for b in ALL_BRANDS:
        if re.search(r"(?<![a-z0-9])" + re.escape(b) + r"(?![a-z0-9])", low):
            found.add(b)
    return found


def fetch_hc_page_details(row):
    url = row.get("URL") or ""
    out = dict(row)
    out["hc_ra_id"] = ""
    out["hc_start_date"] = ""
    out["hc_pub_date"] = ""
    out["hc_companies"] = ""
    out["hc_brands_field"] = ""
    out["hc_issue_full"] = str(row.get("Issue") or "")
    out["page_fetched"] = 0

    # Extract embedded date from Title if present, e.g., "(2021-07-07)"
    tm = re.search(r"\((\d{4}-\d{2}-\d{2})\)", str(row.get("Title") or ""))
    title_date = tm.group(1) if tm else ""

    if not url or not url.startswith("http"):
        out["hc_start_date"] = title_date or str(row.get("Last updated") or "")[:10]
        return out

    for att in range(2):
        try:
            r = SESSION.get(url, timeout=20)
            if r.status_code == 200:
                soup = BeautifulSoup(r.text, "html.parser")
                main = soup.find("main") or soup
                text = "\n".join(ln.strip() for ln in main.get_text("\n").splitlines() if ln.strip())

                def grab(pat):
                    m = re.search(pat + r"\s*\n\s*([^\n]+)", text, re.I)
                    return m.group(1).strip() if m else ""

                out["hc_ra_id"] = grab(r"Identification number")
                out["hc_companies"] = grab(r"Companies")
                out["hc_brands_field"] = grab(r"Brand\(s\)")
                orig_pub = grab(r"Original published date:?")
                if orig_pub and re.match(r"\d{4}-\d{2}-\d{2}", orig_pub):
                    out["hc_pub_date"] = orig_pub[:10]

                sm = re.search(r"Recall start date:\s*([A-Za-z]+\s+\d{1,2},\s+\d{4}|\d{4}-\d{2}-\d{2})", text, re.I)
                if sm:
                    raw_d = sm.group(1).strip()
                    for fmt in ("%B %d, %Y", "%b %d, %Y", "%Y-%m-%d"):
                        try:
                            out["hc_start_date"] = datetime.datetime.strptime(raw_d, fmt).strftime("%Y-%m-%d")
                            break
                        except Exception:
                            pass
                im = re.search(r"\nIssue\n(.+?)(?:\nRecall start date|\nAdditional information|\nWhat to do)", text, re.S)
                if im:
                    out["hc_issue_full"] = re.sub(r"\s+", " ", im.group(1)).strip()[:1200]
                out["page_fetched"] = 1
                break
        except Exception:
            time.sleep(0.8 * (att + 1))

    if not out["hc_start_date"]:
        out["hc_start_date"] = title_date or out["hc_pub_date"] or str(row.get("Last updated") or "")[:10]
    if not out["hc_pub_date"]:
        out["hc_pub_date"] = str(row.get("Last updated") or "")[:10]
    return out


def main():
    cache_hc = VAL_DIR / "health_canada_arthroplasty_enriched.json.gz"
    if cache_hc.exists() and cache_hc.stat().st_size > 10_000:
        with gzip.open(cache_hc, "rt", encoding="utf-8") as f:
            hc_records = json.load(f)["records"]
        print(f"[Stage 1D] Loaded cached Health Canada arthroplasty recalls: {len(hc_records)}")
    else:
        df_hc = pd.read_csv(VAL_DIR / "HCRSAMOpenData.csv", low_memory=False)
        md = df_hc[
            (df_hc["Organization"] == "Medical devices")
            | (df_hc["Category"].fillna("").str.contains("Medical device|Orthop", case=False, na=False))
        ].copy()
        blob = md[["Title", "Product", "Issue"]].fillna("").astype(str).agg(" ".join, axis=1)
        cand = md[blob.str.contains(ARTH_INCL_RE) & (~blob.str.contains(NON_ARTH_EXCL_RE))].copy()
        print(f"[Stage 1D] Filtered HCRSAMOpenData.csv ({len(md):,} medical devices) -> {len(cand)} confirmed hip/knee arthroplasty candidates")

        rec_list = cand.to_dict(orient="records")
        hc_records = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
            for idx, res in enumerate(ex.map(fetch_hc_page_details, rec_list), 1):
                hc_records.append(res)
                if idx % 50 == 0 or idx == len(rec_list):
                    print(f"  Enriched {idx}/{len(rec_list)} Health Canada recall pages...")

        # Re-apply strict non-arthroplasty filter after seeing full Companies/Issue text
        cleaned = []
        for r in hc_records:
            full_txt = f"{r.get('Title','')} {r.get('Product','')} {r.get('hc_brands_field','')} {r.get('hc_companies','')} {r.get('hc_issue_full','')}"
            if NON_ARTH_EXCL_RE.search(str(r.get("Title", ""))):
                continue
            r["mfr_group"] = norm_mfr(full_txt)
            r["joint"] = infer_joint(full_txt)
            r["brands_extracted"] = sorted(extract_brands(full_txt))
            cleaned.append(r)
        hc_records = cleaned

        with gzip.open(cache_hc, "wt", encoding="utf-8") as f:
            json.dump({"pulled_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "records": hc_records}, f)
        print(f"[Stage 1D] Saved {len(hc_records)} confirmed Health Canada hip/knee arthroplasty recalls -> {cache_hc.name}")

    # ------------------------------------------------------------------
    # LOAD FROZEN FDA RECALL EVENTS (UNIQUE res_event_number, >=2003-01-01)
    # ------------------------------------------------------------------
    with gzip.open(PRI_DIR / "fda_recalls_arth_complete.json.gz", "rt", encoding="utf-8") as f:
        rc_all = json.load(f)["records"]

    fda_by_ev = {}
    for r in rc_all:
        ev = r["res_event_number"]
        dt = r.get("event_date_initiated") or ""
        if not ev or not dt or dt < "2003-01-01":
            continue
        if ev not in fda_by_ev:
            fda_by_ev[ev] = {
                "res_event_number": ev,
                "fda_init_date": dt,
                "fda_posted_date": r.get("event_date_posted") or "",
                "recall_class": r["recall_class"] if r.get("recall_class_source") == "openfda_enforcement" else "Pre-2012_Unclassed",
                "recalling_firm": r.get("recalling_firm") or "",
                "codes": set(),
                "joints": set(),
                "descs": [],
                "reasons": [],
                "roots": set(),
            }
        e = fda_by_ev[ev]
        if dt < e["fda_init_date"]:
            e["fda_init_date"] = dt
        e["codes"].add(r["product_code"])
        e["joints"].add(r["joint"])
        if len(e["descs"]) < 4:
            e["descs"].append(r.get("product_description") or "")
        if len(e["reasons"]) < 2:
            e["reasons"].append(r.get("reason_for_recall") or "")
        if r.get("root_cause_description"):
            e["roots"].add(r["root_cause_description"])

    fda_events = []
    for ev, e in fda_by_ev.items():
        blob = f"{e['recalling_firm']} {' '.join(e['descs'])} {' '.join(e['reasons'])}"
        fda_events.append({
            "res_event_number": ev,
            "fda_init_date": e["fda_init_date"],
            "fda_posted_date": e["fda_posted_date"],
            "recall_class": e["recall_class"],
            "recalling_firm": e["recalling_firm"],
            "mfr_group": norm_mfr(blob),
            "joint": "Both" if len(e["joints"]) > 1 else next(iter(e["joints"])),
            "codes": ",".join(sorted(e["codes"])),
            "brands_extracted": sorted(extract_brands(blob)),
            "desc_short": (e["descs"][0] if e["descs"] else "")[:180],
            "reason_short": (e["reasons"][0] if e["reasons"] else "")[:200],
            "text_tokens": set(re.findall(r"[a-z0-9]{4,}", blob.lower())) - {"product", "system", "implant", "device", "prosthesis", "recall", "recalled", "sterile", "component", "components", "intended", "patients", "size", "sizes", "number", "numbers", "catalog", "part", "used", "with", "that", "this", "from", "have", "been", "were", "which", "could", "there", "firm", "recalling", "potential", "orthopaedics", "orthopedics", "medical", "inc.", "corp"},
        })

    # ------------------------------------------------------------------
    # DETERMINISTIC CROSS-BORDER US-FDA vs HEALTH CANADA MATCHING
    # ------------------------------------------------------------------
    # Score all candidate pairs (HC notice, FDA event) within +-365 days (and sensitivity +-730 days)
    def run_matching(max_day_gap: int = 365):
        cand_pairs = []
        for hc in hc_records:
            hc_dt_s = hc.get("hc_start_date") or ""
            if len(hc_dt_s) < 10:
                continue
            hc_dt = pd.Timestamp(hc_dt_s)
            hc_mfr = hc.get("mfr_group", "Other")
            hc_joint = hc.get("joint", "Unspecified")
            hc_brands = set(hc.get("brands_extracted", []))
            hc_blob = f"{hc.get('Title','')} {hc.get('Product','')} {hc.get('hc_brands_field','')} {hc.get('hc_issue_full','')}"
            hc_toks = set(re.findall(r"[a-z0-9]{4,}", hc_blob.lower())) - {"product", "system", "implant", "device", "prosthesis", "recall", "recalled", "sterile", "component", "components", "intended", "patients", "size", "sizes", "number", "numbers", "catalog", "part", "used", "with", "that", "this", "from", "have", "been", "were", "which", "could", "there", "firm", "recalling", "potential", "orthopaedics", "orthopedics", "medical", "health", "canada"}

            for fda in fda_events:
                fda_dt = pd.Timestamp(fda["fda_init_date"])
                lag = int((hc_dt - fda_dt).days)
                if abs(lag) > max_day_gap:
                    continue
                # Manufacturer compatibility: exact parent match if both known (or allow brand match if HC company missing)
                mfr_match = (hc_mfr != "Other" and hc_mfr == fda["mfr_group"])
                brand_ov = hc_brands & set(fda["brands_extracted"])
                if not mfr_match and not brand_ov:
                    continue
                if hc_mfr != "Other" and fda["mfr_group"] != "Other" and hc_mfr != fda["mfr_group"]:
                    continue
                # Joint compatibility
                if hc_joint in ("Hip", "Knee") and fda["joint"] in ("Hip", "Knee") and hc_joint != fda["joint"]:
                    continue
                tok_ov = hc_toks & fda["text_tokens"]
                jaccard = len(tok_ov) / max(1, len(hc_toks | fda["text_tokens"]))
                # Require strong semantic anchor: >=1 shared brand OR (mfr_match and >=3 shared substantive tokens & jaccard >= 0.08)
                if not (len(brand_ov) >= 1 or (mfr_match and len(tok_ov) >= 4 and jaccard >= 0.08)):
                    continue
                # Also if brand_ov only, require either mfr_match or |lag| <= 180 or jaccard >= 0.06
                if not mfr_match and abs(lag) > 180 and jaccard < 0.06:
                    continue
                # Lag is an eligibility caliper only. Putting |lag| in the score
                # preferentially pairs short intervals and biases the lag distribution toward zero.
                score = (3.0 * len(brand_ov)) + (2.0 if mfr_match else 0.0) + (10.0 * jaccard)
                cand_pairs.append({
                    "score": round(score, 3),
                    "hc_nid": hc["NID"],
                    "hc_ra_id": hc.get("hc_ra_id", ""),
                    "hc_title": str(hc.get("Title", ""))[:120],
                    "hc_class": str(hc.get("Recall class", "")),
                    "hc_start_date": hc_dt_s,
                    "hc_pub_date": hc.get("hc_pub_date", ""),
                    "hc_mfr": hc_mfr,
                    "fda_event_id": fda["res_event_number"],
                    "fda_init_date": fda["fda_init_date"],
                    "fda_posted_date": fda["fda_posted_date"],
                    "fda_class": fda["recall_class"],
                    "fda_mfr": fda["mfr_group"],
                    "fda_codes": fda["codes"],
                    "joint": fda["joint"],
                    "shared_brands": ";".join(sorted(brand_ov)),
                    "jaccard": round(jaccard, 3),
                    "lag_days_hc_minus_fda": lag,
                })

        # Optimal greedy 1-to-1 matching by descending score
        cand_pairs.sort(key=lambda x: (-x["score"], -x["jaccard"], str(x["hc_nid"]), str(x["fda_event_id"])))
        used_hc = set()
        used_fda = set()
        matched = []
        for p in cand_pairs:
            if p["hc_nid"] in used_hc or p["fda_event_id"] in used_fda:
                continue
            used_hc.add(p["hc_nid"])
            used_fda.add(p["fda_event_id"])
            # Also compute posting lag if both dates present
            if len(p["hc_pub_date"]) == 10 and len(p["fda_posted_date"]) == 10:
                p["pub_lag_days_hc_minus_fda"] = int((pd.Timestamp(p["hc_pub_date"]) - pd.Timestamp(p["fda_posted_date"])).days)
            else:
                p["pub_lag_days_hc_minus_fda"] = None
            matched.append(p)
        return matched

    matched_365 = run_matching(365)
    matched_730 = run_matching(730)

    m_df = pd.DataFrame(matched_365)
    m_df.to_csv(RES_DIR / "us_canada_matched_recalls.csv", index=False)

    # Compute lag statistics & discordance during the overlapping Health Canada active era (2012-2026)
    hc_2012 = [r for r in hc_records if (r.get("hc_start_date") or "") >= "2012-01-01"]
    fda_2012 = [e for e in fda_events if e["fda_init_date"] >= "2012-01-01"]
    matched_fda_2012 = {p["fda_event_id"] for p in matched_365 if p["fda_init_date"] >= "2012-01-01"}
    matched_hc_2012 = {p["hc_nid"] for p in matched_365 if p["hc_start_date"] >= "2012-01-01"}

    lags = np.array([p["lag_days_hc_minus_fda"] for p in matched_365], dtype=float)
    pub_lags = np.array([p["pub_lag_days_hc_minus_fda"] for p in matched_365 if p["pub_lag_days_hc_minus_fda"] is not None], dtype=float)
    wilc_p = float(stats.wilcoxon(lags[lags != 0]).pvalue) if len(lags[lags != 0]) >= 5 else None
    wilc_pub_p = float(stats.wilcoxon(pub_lags[pub_lags != 0]).pvalue) if len(pub_lags[pub_lags != 0]) >= 5 else None

    summary = {
        "hc_total_confirmed_arthroplasty_recalls": len(hc_records),
        "hc_2012_2026_recalls": len(hc_2012),
        "hc_by_class": dict(Counter(str(r.get("Recall class", "")) for r in hc_records)),
        "hc_by_joint": dict(Counter(r.get("joint", "Unspecified") for r in hc_records)),
        "fda_unique_events_2003_2026": len(fda_events),
        "fda_unique_events_2012_2026": len(fda_2012),
        "matched_pairs_365d": len(matched_365),
        "matched_pairs_730d_sensitivity": len(matched_730),
        "hc_2012_2026_matched_pct": round(100.0 * len(matched_hc_2012) / max(1, len(hc_2012)), 1),
        "fda_2012_2026_matched_pct": round(100.0 * len(matched_fda_2012) / max(1, len(fda_2012)), 1),
        "fda_2012_2026_discordant_us_only_n": len(fda_2012) - len(matched_fda_2012),
        "hc_2012_2026_discordant_canada_only_n": len(hc_2012) - len(matched_hc_2012),
        "init_lag_days_hc_minus_fda": {
            "median": round(float(np.median(lags)), 1) if len(lags) else None,
            "q25": round(float(np.percentile(lags, 25)), 1) if len(lags) else None,
            "q75": round(float(np.percentile(lags, 75)), 1) if len(lags) else None,
            "mean": round(float(np.mean(lags)), 1) if len(lags) else None,
            "fda_first_n": int((lags > 0).sum()),
            "fda_first_pct": round(100.0 * (lags > 0).mean(), 1) if len(lags) else None,
            "same_day_n": int((lags == 0).sum()),
            "hc_first_n": int((lags < 0).sum()),
            "hc_first_pct": round(100.0 * (lags < 0).mean(), 1) if len(lags) else None,
            "wilcoxon_p": round(wilc_p, 5) if wilc_p is not None else None,
        },
        "pub_lag_days_hc_minus_fda": {
            "n_with_both_dates": int(len(pub_lags)),
            "median": round(float(np.median(pub_lags)), 1) if len(pub_lags) else None,
            "q25": round(float(np.percentile(pub_lags, 25)), 1) if len(pub_lags) else None,
            "q75": round(float(np.percentile(pub_lags, 75)), 1) if len(pub_lags) else None,
            "wilcoxon_p": round(wilc_pub_p, 5) if wilc_pub_p is not None else None,
        },
        "top_matched_examples": matched_365[:15],
    }
    (RES_DIR / "stage1d_health_canada_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== STAGE 1D US-FDA vs HEALTH CANADA RECALL LAG & DISCORDANCE ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "top_matched_examples"}, indent=2))
    print("\nTop 10 Matched US-Canada Recall Pairs:")
    for p in matched_365[:10]:
        print(f"  FDA {p['fda_event_id']} ({p['fda_init_date']}) <-> HC NID {p['hc_nid']} ({p['hc_start_date']}) | lag={p['lag_days_hc_minus_fda']:+4d}d | {p['fda_mfr']} | {p['shared_brands']} | {p['hc_title'][:55]}")


if __name__ == "__main__":
    main()

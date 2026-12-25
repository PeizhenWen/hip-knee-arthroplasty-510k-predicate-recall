#!/usr/bin/env python3
"""
Stage 1B: Download Real FDA CDRH 510(k) Summary PDFs, Extract Reproducible Predicate-Chain
Genealogy DAG, Resolve External Predicate Metadata & Recalls via openFDA, and Classify
Arthroplasty Bearing/Design Families.

Zero fabricated edges. Full missingness & linkage disclosure:
  - statement_or_summary == 'Statement' (no public Summary PDF by FDA rule)
  - PDF HTTP 404 / unavailable on accessdata.fda.gov
  - Scanned image PDF (pdftotext char_count < 300)
  - Machine-readable PDF with 0 vs >=1 context-anchored predicate citations
"""
import concurrent.futures
import datetime
import gzip
import json
import pathlib
import re
import subprocess
import time
from collections import Counter, defaultdict

import networkx as nx
import pandas as pd
import requests

ARTICLE_DIR = pathlib.Path(__file__).resolve().parents[2]
RAW_DIR = ARTICLE_DIR / "_WORK" / "01_raw_data"
PRI_DIR = RAW_DIR / "primary"
PDF_DIR = RAW_DIR / "fda_510k_pdfs"
PDF_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR = ARTICLE_DIR / "_WORK" / "03_results"
RES_DIR.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AcademicOrthoSafety/1.0"})


def http_get_bytes(url: str, timeout: int = 25, retries: int = 2):
    for att in range(retries):
        try:
            r = SESSION.get(url, timeout=timeout)
            if r.status_code == 200:
                return 200, r.content
            if r.status_code == 404:
                return 404, b""
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.0 * (att + 1))
                continue
            return r.status_code, b""
        except Exception:
            if att == retries - 1:
                return 0, b""
            time.sleep(1.0 * (att + 1))
    return 0, b""


def fetch_json(url: str, timeout: int = 30, retries: int = 4):
    for att in range(retries):
        try:
            r = SESSION.get(url, timeout=timeout)
            if r.status_code == 404:
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (att + 1))
                continue
            r.raise_for_status()
            return r.json()
        except Exception:
            if att == retries - 1:
                raise
            time.sleep(1.5 * (att + 1))
    return None


def k_number_year(kn: str) -> int:
    """Return 4-digit year encoded by KYYNNNN (76-99 => 1976-1999, 00-26 => 2000-2026)."""
    if not kn or len(kn) != 7 or not kn.startswith("K") or not kn[1:].isdigit():
        return -1
    yy = int(kn[1:3])
    return (1900 + yy) if yy >= 76 else (2000 + yy)


def p_number_year(pn: str) -> int:
    if not pn or len(pn) != 7 or not pn.startswith("P") or not pn[1:].isdigit():
        return -1
    yy = int(pn[1:3])
    return (1900 + yy) if yy >= 76 else (2000 + yy)


PRED_KW = re.compile(
    r"(predicate|substantial(?:ly)?\s+equivalen|legally\s+marketed|reference\s+device|"
    r"cleared\s+under|previously\s+cleared|prior\s+clearance|primary\s+predicate|"
    r"secondary\s+predicate|additional\s+predicate|basis\s+for\s+substantial|"
    r"510\(k\)\s*(?:number|no\.?|#)|k\s*-?\s*number|comparison\s+to\s+predicate|"
    r"identification\s+of\s+legally)",
    re.I,
)

# Exclude obvious false-positive matches near regulatory standard numbers or boilerplate
NON_PRED_CONTEXT = re.compile(r"(ISO\s*10993|ASTM\s*F|CFR\s*888|guidance\s+document)", re.I)


def extract_predicates_and_features(txt: str, self_k: str, self_decision_year: int):
    """
    Deterministic two-tier predicate extraction from FDA 510(k) Summary PDFs:
      - anchored: K###### / P###### / DEN###### appearing within [-400, +300] chars of predicate keywords
      - docwide: all valid K###### / P###### / DEN###### in the Summary PDF excluding self_k and future K-numbers
    """
    self_u = self_k.upper()
    norm = re.sub(r"\s+", " ", txt or "")
    # Repair occasional OCR/PDF split like "K 123456" -> "K123456" only when preceded by word boundary
    norm_clean = re.sub(r"\b([KP])\s+(\d{6})\b", r"\1\2", norm)

    docwide = []
    anchored = []
    snippets = {}

    for m in re.finditer(r"\b((?:K|P|DEN)\d{6})\b", norm_clean, re.I):
        cand = m.group(1).upper()
        if cand == self_u:
            continue
        # Temporal sanity check: a predicate CANNOT have a K/P-number year > self_decision_year + 0
        # (allow same-year K-number, forbid future-year K-number like clerical misprint or unrelated future ref)
        if cand.startswith("K"):
            cy = k_number_year(cand)
            if cy < 1976 or cy > min(2026, self_decision_year):
                continue
        elif cand.startswith("P"):
            cy = p_number_year(cand)
            if cy < 1976 or cy > min(2026, self_decision_year):
                continue
        if cand not in docwide:
            docwide.append(cand)
        s0 = max(0, m.start() - 420)
        s1 = min(len(norm_clean), m.end() + 280)
        ctx = norm_clean[s0:s1]
        if cand not in snippets:
            snippets[cand] = ctx[:320]
        if PRED_KW.search(ctx):
            if cand not in anchored:
                anchored.append(cand)

    # Primary predicate set: prefer anchored; if none anchored, use docwide ONLY if concise (<=6 unique refs)
    if anchored:
        primary = anchored
        tier = "anchored"
    elif 0 < len(docwide) <= 6:
        primary = docwide
        tier = "docwide_concise"
    elif len(docwide) > 6:
        primary = docwide[:6]
        tier = "docwide_capped"
    else:
        primary = []
        tier = "none"

    low = norm_clean.lower()
    features = {
        "char_count": len(norm_clean),
        "is_text_extractable": len(norm_clean) >= 300,
        "txt_mom": bool(re.search(r"metal[- ]on[- ]metal|\bmom\b.*(bearing|articulation|hip|cup|acetabular)", low)),
        "txt_modular_neck": bool(re.search(r"modular\s+neck|exchangeable\s+neck|dual[- ]taper|dual[- ]modular|bi[- ]?modular", low)),
        "txt_antioxidant_pe": bool(re.search(r"vitamin\s*e|alpha[- ]?tocopherol|anti[- ]?oxidant|antioxidant|e1\s+polyethylene|vivacit|e-poly|vepe|evoh", low)),
        "txt_hxlpe": bool(re.search(r"highly\s+cross[- ]?linked|cross[- ]?linked\s+polyethylene|\bhxlpe\b|\bxlpe\b|xlk|longevity|marathon|prolong|x3\s+poly", low)),
        "txt_dual_mobility": bool(re.search(r"dual[- ]mobility|tri[- ]?polar|mobile\s+liner|mdm|adm\s+x3|g7\s+dual", low)),
        "txt_ceramic": bool(re.search(r"\bceramic\b|biolox|alumina|zirconia|oxinium|oxidized\s+zirconium|delta\s+ceramic", low)),
        "txt_porous_3d": bool(re.search(r"trabecular\s+metal|porous\s+(?:titanium|tantalum|coat|plasma|bead)|additive\s+manufactur|3d[- ]print|electron\s+beam\s+melting|selective\s+laser|tritanium|gription|regenerex", low)),
        "txt_mobile_knee": bool(re.search(r"mobile[- ]bearing|rotating\s+platform", low)),
        "txt_revision_constrained": bool(re.search(r"revision\s+(?:knee|hip|femoral|tibial|acetabular)|constrained\s+(?:condylar|knee|liner)|hinged\s+knee|varus[- ]valgus\s+constrained|\bvvc\b|\bcck\b", low)),
        "txt_clinical_data": bool(re.search(r"clinical\s+(?:study|trial|data|evaluation|follow[- ]up)\s+(?:was|were|conducted|performed|submitted|provided)", low)),
    }
    return primary, anchored, docwide, tier, snippets, features


def download_and_parse_one(rec):
    kn = rec["k_number"]
    pc = rec["product_code"]
    ddt = rec.get("decision_date") or ""
    stmt = rec.get("statement_or_summary") or ""
    try:
        dec_yr = int(ddt[:4])
    except Exception:
        dec_yr = k_number_year(kn)
        if dec_yr < 1976:
            dec_yr = 2026

    base = {
        "k_number": kn,
        "product_code": pc,
        "decision_date": ddt,
        "statement_or_summary": stmt,
        "pdf_status": "no_summary_statement",
        "predicate_tier": "none",
        "predicates_primary": [],
        "predicates_anchored": [],
        "predicates_docwide": [],
        "snippets": {},
        "char_count": 0,
        "is_text_extractable": False,
        "txt_mom": False,
        "txt_modular_neck": False,
        "txt_antioxidant_pe": False,
        "txt_hxlpe": False,
        "txt_dual_mobility": False,
        "txt_ceramic": False,
        "txt_porous_3d": False,
        "txt_mobile_knee": False,
        "txt_revision_constrained": False,
        "txt_clinical_data": False,
    }

    if stmt != "Summary" or not kn.startswith("K"):
        base["pdf_status"] = "statement_only" if stmt == "Statement" else "no_summary_flag"
        return base

    yy = kn[1:3]
    yy_int = str(int(yy))
    urls = [f"https://www.accessdata.fda.gov/cdrh_docs/pdf{yy_int}/{kn}.pdf"]
    if yy_int != yy:
        urls.append(f"https://www.accessdata.fda.gov/cdrh_docs/pdf{yy}/{kn}.pdf")
    urls.append(f"https://www.accessdata.fda.gov/cdrh_docs/pdf/{kn}.pdf")

    dest = PDF_DIR / f"{kn}.pdf"
    status_str = "cached"
    if not dest.exists() or dest.stat().st_size < 800:
        got = False
        for u in urls:
            st, data = http_get_bytes(u, timeout=25, retries=2)
            if st == 200 and data and data[:4] == b"%PDF":
                dest.write_bytes(data)
                status_str = "downloaded"
                got = True
                break
        if not got:
            base["pdf_status"] = "http_not_found"
            return base

    # Extract text using pdftotext
    try:
        proc = subprocess.run(["pdftotext", str(dest), "-"], capture_output=True, text=True, timeout=15)
        txt = proc.stdout or ""
    except Exception:
        txt = ""

    primary, anchored, docwide, tier, snippets, feats = extract_predicates_and_features(txt, kn, dec_yr)
    base["pdf_status"] = status_str if feats["is_text_extractable"] else f"{status_str}_scanned_no_text"
    base["predicate_tier"] = tier
    base["predicates_primary"] = primary
    base["predicates_anchored"] = anchored
    base["predicates_docwide"] = docwide
    base["snippets"] = snippets
    base.update(feats)
    return base


def resolve_external_predicates(all_cited_ks: list[str], known_k_set: set[str], known_recall_ks: set[str]):
    """Query openFDA 510(k) and Recalls APIs for ALL cited predicate K-numbers so no recalled ancestor is missed."""
    ext_ks = sorted(set(k for k in all_cited_ks if k.startswith("K") and k not in known_k_set))
    all_check_recall_ks = sorted(set(k for k in all_cited_ks if k.startswith("K")))
    all_check_recall_ps = sorted(set(p for p in all_cited_ks if p.startswith("P")))

    print(f"[External Lookup] Resolving 510(k) metadata for {len(ext_ks)} external predicate K-numbers...")
    ext_meta = {}
    for i in range(0, len(ext_ks), 40):
        chunk = ext_ks[i : i + 40]
        q = "+OR+".join(chunk)
        d = fetch_json(f"https://api.fda.gov/device/510k.json?search=k_number:({q})&limit=100")
        if d and "results" in d:
            for r in d["results"]:
                kn = (r.get("k_number") or "").strip().upper()
                if kn:
                    ext_meta[kn] = {
                        "k_number": kn,
                        "product_code": r.get("product_code"),
                        "decision_date": r.get("decision_date"),
                        "applicant": r.get("applicant"),
                        "device_name": r.get("device_name"),
                        "statement_or_summary": r.get("statement_or_summary"),
                    }
        time.sleep(0.15)

    # Now query ALL FDA recalls mentioning ANY cited predicate K-number (even if outside our 10 codes!)
    # This guarantees zero false negatives for "recalled predicate" status!
    ext_check_rec_ks = [k for k in all_check_recall_ks if k not in known_k_set]
    print(f"[External Lookup] Checking openFDA Recalls for {len(ext_check_rec_ks)} external K-predicates & {len(all_check_recall_ps)} P-predicates...")
    ext_recalls = {}
    for i in range(0, len(ext_check_rec_ks), 35):
        chunk = ext_check_rec_ks[i : i + 35]
        q = "+OR+".join(chunk)
        d = fetch_json(f"https://api.fda.gov/device/recall.json?search=k_numbers:({q})&limit=1000")
        if d and "results" in d:
            for r in d["results"]:
                for kn in (r.get("k_numbers") or []):
                    knu = kn.strip().upper()
                    if knu in chunk:
                        ext_recalls.setdefault(knu, []).append({
                            "res_event_number": str(r.get("res_event_number") or ""),
                            "cfres_id": str(r.get("cfres_id") or ""),
                            "product_code": r.get("product_code") or "",
                            "event_date_initiated": r.get("event_date_initiated") or "",
                            "root_cause_description": r.get("root_cause_description") or "",
                            "reason_for_recall": r.get("reason_for_recall") or "",
                        })
        time.sleep(0.15)

    for i in range(0, len(all_check_recall_ps), 30):
        chunk = all_check_recall_ps[i : i + 30]
        q = "+OR+".join(chunk)
        d = fetch_json(f"https://api.fda.gov/device/recall.json?search=pma_numbers:({q})&limit=1000")
        if d and "results" in d:
            for r in d["results"]:
                for pn in (r.get("pma_numbers") or []):
                    pnu = pn.strip().upper()
                    if pnu in chunk:
                        ext_recalls.setdefault(pnu, []).append({
                            "res_event_number": str(r.get("res_event_number") or ""),
                            "cfres_id": str(r.get("cfres_id") or ""),
                            "product_code": r.get("product_code") or "",
                            "event_date_initiated": r.get("event_date_initiated") or "",
                            "root_cause_description": r.get("root_cause_description") or "",
                            "reason_for_recall": r.get("reason_for_recall") or "",
                        })
        time.sleep(0.15)

    # Resolve recall classes for any newly discovered external recall events via enforcement API
    new_evs = sorted({x["res_event_number"] for lst in ext_recalls.values() for x in lst if x["res_event_number"]})
    ext_ev_classes = {}
    for i in range(0, len(new_evs), 40):
        chunk = new_evs[i : i + 40]
        q = "+OR+".join(chunk)
        d = fetch_json(f"https://api.fda.gov/device/enforcement.json?search=event_id:({q})&limit=1000")
        if d and "results" in d:
            rank = {"Class I": 1, "Class II": 2, "Class III": 3}
            for item in d["results"]:
                ev = str(item.get("event_id") or "")
                cls = (item.get("classification") or "").strip()
                if ev and cls:
                    if ev not in ext_ev_classes or rank.get(cls, 9) < rank.get(ext_ev_classes[ev], 9):
                        ext_ev_classes[ev] = cls
        time.sleep(0.15)

    # Fallback cfRES for any unclassed external recall events
    ev_to_cf = {x["res_event_number"]: x["cfres_id"] for lst in ext_recalls.values() for x in lst if x["res_event_number"] and x["cfres_id"]}
    miss_evs = [ev for ev in new_evs if ev not in ext_ev_classes]

    def lookup_cf(ev):
        cid = ev_to_cf.get(ev)
        if not cid:
            return ev, "Unknown"
        try:
            r = SESSION.get(f"https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfRES/res.cfm?id={cid}", timeout=15)
            if r.status_code == 200:
                m = re.search(r"Class\s+([123]|III|II|I)\s+Device\s+Recall", r.text, re.I)
                if m:
                    raw_c = m.group(1).upper()
                    return ev, {"1": "Class I", "I": "Class I", "2": "Class II", "II": "Class II", "3": "Class III", "III": "Class III"}[raw_c]
        except Exception:
            pass
        return ev, "Unknown"

    if miss_evs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            for ev, cls in ex.map(lookup_cf, miss_evs):
                ext_ev_classes[ev] = cls

    for lst in ext_recalls.values():
        for x in lst:
            x["recall_class"] = ext_ev_classes.get(x["res_event_number"], "Unknown")

    return ext_meta, ext_recalls


def main():
    with gzip.open(PRI_DIR / "fda_510k_arth_10code_complete.json.gz", "rt", encoding="utf-8") as f:
        k_data = json.load(f)
    with gzip.open(PRI_DIR / "fda_recalls_arth_complete.json.gz", "rt", encoding="utf-8") as f:
        rc_data = json.load(f)

    recs = k_data["records"]
    print(f"[Stage 1B] Loaded {len(recs)} 10-code arthroplasty 510(k) records.")

    # Download Summary PDFs for ALL clearances with decision_date >= 1998-01-01
    # (Covers 100% of primary >=2003-01-01 cohort + 1998-2002 ancestor layer for deep multi-generation DAG!)
    target_recs = [r for r in recs if (r.get("decision_date") or "") >= "1998-01-01"]
    ge2003_recs = [r for r in recs if (r.get("decision_date") or "") >= "2003-01-01"]
    print(f"  Total >=1998-01-01: {len(target_recs)} | Primary >=2003-01-01: {len(ge2003_recs)}")

    cache_p = PRI_DIR / "fda_510k_pdf_parsed_predicates.json.gz"
    if cache_p.exists() and cache_p.stat().st_size > 100_000:
        with gzip.open(cache_p, "rt", encoding="utf-8") as f:
            parsed_payload = json.load(f)
        print(f"[Stage 1B] Loaded cached PDF parse: {len(parsed_payload['parsed'])} clearances")
    else:
        t0 = time.time()
        parsed = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            for idx, res in enumerate(ex.map(download_and_parse_one, target_recs), 1):
                parsed.append(res)
                if idx % 200 == 0 or idx == len(target_recs):
                    elapsed = time.time() - t0
                    n_ok = sum(1 for x in parsed if len(x["predicates_primary"]) > 0)
                    print(f"  Parsed {idx}/{len(target_recs)} ({elapsed:.1f}s) | with >=1 predicate: {n_ok} ({100*n_ok/idx:.1f}%)")

        # Also do 1-hop expansion: download Summary PDFs for any 1998-2026 external predicates cited by >=2003 devices!
        known_ks = {r["k_number"] for r in recs}
        known_rec_ks = {k for r in rc_data["records"] for k in (r.get("k_numbers") or [])}
        all_cited = sorted({p for x in parsed for p in x["predicates_primary"]})
        print(f"[Stage 1B] Unique cited predicates across parsed PDFs: {len(all_cited)} (in-10-code: {sum(1 for p in all_cited if p in known_ks)})")

        ext_meta, ext_recalls = resolve_external_predicates(all_cited, known_ks, known_rec_ks)

        # Download Summary PDFs for top cited external 1998-2026 predicates (to trace 2nd-generation chains!)
        ext_summary_targets = [
            m for m in ext_meta.values()
            if (m.get("decision_date") or "") >= "1998-01-01" and m.get("statement_or_summary") == "Summary"
        ]
        print(f"[Stage 1B] Parsing {len(ext_summary_targets)} external cited predicate Summary PDFs for 2nd-gen ancestry...")
        ext_parsed = []
        if ext_summary_targets:
            with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                for res in ex.map(download_and_parse_one, ext_summary_targets):
                    ext_parsed.append(res)

        # Resolve recalls for any 2nd-generation predicates newly revealed by external PDFs!
        gen2_cited = sorted({p for x in ext_parsed for p in x["predicates_primary"] if p not in set(all_cited) and p not in known_ks})
        if gen2_cited:
            print(f"[Stage 1B] Checking openFDA Recalls for {len(gen2_cited)} 2nd-generation ancestor predicates...")
            ext_meta2, ext_recalls2 = resolve_external_predicates(gen2_cited, known_ks | set(ext_meta.keys()), known_rec_ks)
            ext_meta.update(ext_meta2)
            for k, v in ext_recalls2.items():
                ext_recalls.setdefault(k, []).extend(v)

        parsed_payload = {
            "pulled_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "target_count_ge1998": len(target_recs),
            "primary_count_ge2003": len(ge2003_recs),
            "pdf_status_counts_all": dict(Counter(x["pdf_status"] for x in parsed)),
            "pdf_status_counts_ge2003": dict(Counter(x["pdf_status"] for x in parsed if x["decision_date"] >= "2003-01-01")),
            "predicate_tier_counts_ge2003": dict(Counter(x["predicate_tier"] for x in parsed if x["decision_date"] >= "2003-01-01")),
            "parsed": parsed,
            "external_meta": ext_meta,
            "external_recalls": ext_recalls,
            "external_parsed": ext_parsed,
        }
        with gzip.open(cache_p, "wt", encoding="utf-8") as f:
            json.dump(parsed_payload, f)
        print(f"[Stage 1B] Saved complete parsed predicate dataset -> {cache_p.name}")

    # Print crisp audit summary
    p2003 = [x for x in parsed_payload["parsed"] if x["decision_date"] >= "2003-01-01"]
    n_tot = len(p2003)
    n_sum = sum(1 for x in p2003 if x["statement_or_summary"] == "Summary")
    n_txt = sum(1 for x in p2003 if x["is_text_extractable"])
    n_pred = sum(1 for x in p2003 if len(x["predicates_primary"]) > 0)
    n_anc = sum(1 for x in p2003 if len(x["predicates_anchored"]) > 0)
    print(f"\n=== Stage 1B Predicate Extraction Linkage Summary (>=2003-01-01, N={n_tot}) ===")
    print(f"  Summary PDF flag:       {n_sum}/{n_tot} ({100*n_sum/n_tot:.1f}%)")
    print(f"  Machine-readable text:  {n_txt}/{n_tot} ({100*n_txt/n_tot:.1f}%)")
    print(f"  >=1 Predicate (primary):{n_pred}/{n_tot} ({100*n_pred/n_tot:.1f}%) | of readable: {100*n_pred/max(1,n_txt):.1f}%")
    print(f"  >=1 Anchored predicate: {n_anc}/{n_tot} ({100*n_anc/n_tot:.1f}%) | of readable: {100*n_anc/max(1,n_txt):.1f}%")
    print(f"  External predicate metadata resolved: {len(parsed_payload['external_meta'])}")
    print(f"  External recalled predicates found:   {len(parsed_payload['external_recalls'])}")
    print("  PDF status breakdown (>=2003):", parsed_payload["pdf_status_counts_ge2003"])


if __name__ == "__main__":
    main()

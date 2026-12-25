#!/usr/bin/env python3
"""
Stage 1A: Complete Official Public Data Acquisition for Article 25 (O04)
Hip & Knee Arthroplasty FDA 510(k) / PMA / Recalls / Enforcement + Health Canada + AOANJRR & UK NJR Annual Reports.

Strict Product-Code Firewall (ZERO overlap with OLO robots, NDN/LOD bone cement, or spine codes):
  - Hip 510(k) core (6 codes): JDI, LPH, MEH, LZO, KWA, KWY
  - Knee 510(k) core (4 codes): JWH, MBH, OIY, KRO
  - Hip/Knee PMA comparator codes: MRA, NXT, LPF, OVO, JDL, KWZ, NJL, NRA, MBD, HRY (+ any PMAs in core 10 codes)
"""
import concurrent.futures
import datetime
import gzip
import hashlib
import json
import pathlib
import re
import time
import urllib.parse
import requests
import pandas as pd

ARTICLE_DIR = pathlib.Path(__file__).resolve().parents[2]
RAW_DIR = ARTICLE_DIR / "_WORK" / "01_raw_data"
PRI_DIR = RAW_DIR / "primary"
VAL_DIR = RAW_DIR / "validation"
for d in (PRI_DIR, VAL_DIR):
    d.mkdir(parents=True, exist_ok=True)

HIP_510K_CODES = ["JDI", "LPH", "MEH", "LZO", "KWA", "KWY"]
KNEE_510K_CODES = ["JWH", "MBH", "OIY", "KRO"]
ALL_10_CODES = HIP_510K_CODES + KNEE_510K_CODES

HIP_PMA_CODES = ["MRA", "NXT", "LPF", "OVO", "JDL", "KWA", "KWZ"]
KNEE_PMA_CODES = ["NJL", "NRA", "MBD", "HRY"]
ALL_PMA_CODES = sorted(set(HIP_PMA_CODES + KNEE_PMA_CODES + ALL_10_CODES))

# Hard firewall assertion: never include excluded codes
FORBIDDEN_CODES = {"OLO", "NDN", "LOD", "MJO", "NKB", "MNH", "MNI", "MAX", "OVD", "MQP", "KWQ", "ODP", "NEK"}
assert not (set(ALL_10_CODES) & FORBIDDEN_CODES), "Firewall violation in 510(k) codes!"
assert not (set(ALL_PMA_CODES) & FORBIDDEN_CODES), "Firewall violation in PMA codes!"

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AcademicOrthoSafety/1.0"})


def fetch_json(url: str, timeout: int = 30, retries: int = 4):
    for attempt in range(retries):
        try:
            r = SESSION.get(url, timeout=timeout)
            if r.status_code == 404:
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    return None


def fetch_openfda_all_by_code(endpoint: str, codes: list[str], field: str = "product_code", page_size: int = 1000):
    """Fetch 100% of openFDA records iterating code-by-code so skip stays well below 25,000."""
    all_recs = []
    meta_dates = set()
    code_totals = {}
    for code in codes:
        skip = 0
        code_recs = []
        total = None
        while True:
            url = f"{endpoint}?search={field}:{code}&limit={page_size}&skip={skip}"
            d = fetch_json(url)
            if not d or "results" not in d:
                if total is None:
                    total = 0
                break
            if total is None:
                total = d.get("meta", {}).get("results", {}).get("total", 0)
                lu = d.get("meta", {}).get("last_updated")
                if lu:
                    meta_dates.add(lu)
            batch = d["results"]
            if not batch:
                break
            code_recs.extend(batch)
            skip += len(batch)
            if skip >= total or len(batch) < page_size:
                break
            time.sleep(0.18)
        code_totals[code] = {"api_total": total or 0, "fetched": len(code_recs)}
        all_recs.extend(code_recs)
        print(f"  [{endpoint.split('/')[-1]}] {code}: {len(code_recs)}/{total or 0}")
        time.sleep(0.12)
    return all_recs, code_totals, sorted(meta_dates)


def pull_510k():
    out_p = PRI_DIR / "fda_510k_arth_10code_complete.json.gz"
    if out_p.exists() and out_p.stat().st_size > 100_000:
        with gzip.open(out_p, "rt", encoding="utf-8") as f:
            d = json.load(f)
        print(f"[510(k)] Cached complete pull: {len(d['records'])} records")
        return d

    print("[510(k)] Pulling 100% of clearances across 10 strict hip/knee codes...")
    recs, totals, dates = fetch_openfda_all_by_code("https://api.fda.gov/device/510k.json", ALL_10_CODES)
    # Deduplicate by k_number
    by_k = {}
    for r in recs:
        kn = (r.get("k_number") or "").strip().upper()
        if not kn:
            continue
        by_k[kn] = {
            "k_number": kn,
            "product_code": r.get("product_code"),
            "joint": "Hip" if r.get("product_code") in HIP_510K_CODES else "Knee",
            "decision_date": r.get("decision_date"),
            "date_received": r.get("date_received"),
            "decision_code": r.get("decision_code"),
            "decision_description": r.get("decision_description"),
            "clearance_type": r.get("clearance_type"),
            "statement_or_summary": r.get("statement_or_summary"),
            "expedited_review_flag": r.get("expedited_review_flag"),
            "third_party_flag": r.get("third_party_flag"),
            "applicant": r.get("applicant"),
            "device_name": r.get("device_name"),
            "country_code": r.get("country_code"),
            "state": r.get("state"),
            "advisory_committee": r.get("advisory_committee"),
            "review_advisory_committee": r.get("review_advisory_committee"),
        }
    payload = {
        "pulled_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "last_updated": dates[-1] if dates else "",
        "codes": ALL_10_CODES,
        "code_totals": totals,
        "total_dedup": len(by_k),
        "records": list(by_k.values()),
    }
    with gzip.open(out_p, "wt", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"[510(k)] Saved {len(by_k)} unique 510(k) records -> {out_p.name}")
    return payload


def pull_pma():
    out_p = PRI_DIR / "fda_pma_arth_complete.json.gz"
    if out_p.exists() and out_p.stat().st_size > 20_000:
        with gzip.open(out_p, "rt", encoding="utf-8") as f:
            d = json.load(f)
        print(f"[PMA] Cached complete pull: {len(d['records'])} records ({len(d['originals'])} originals)")
        return d

    print("[PMA] Pulling 100% of hip/knee arthroplasty PMA records...")
    recs, totals, dates = fetch_openfda_all_by_code("https://api.fda.gov/device/pma.json", ALL_PMA_CODES)
    # Build original PMA table + supplement counts
    origs = {}
    supp_counts = {}
    clean_recs = []
    for r in recs:
        pn = (r.get("pma_number") or "").strip().upper()
        sn = (r.get("supplement_number") or "").strip()
        pc = r.get("product_code") or ""
        joint = "Hip" if pc in set(HIP_PMA_CODES + HIP_510K_CODES) else "Knee"
        row = {
            "pma_number": pn,
            "supplement_number": sn,
            "supplement_type": r.get("supplement_type") or "",
            "product_code": pc,
            "joint": joint,
            "decision_date": r.get("decision_date"),
            "date_received": r.get("date_received"),
            "decision_code": r.get("decision_code"),
            "applicant": r.get("applicant"),
            "trade_name": r.get("trade_name"),
            "generic_name": r.get("generic_name"),
            "expedited_review_flag": r.get("expedited_review_flag"),
        }
        clean_recs.append(row)
        if not sn:
            origs[pn] = row
        else:
            supp_counts[pn] = supp_counts.get(pn, 0) + 1

    # Also capture any PMA numbers where only supplements appeared in product_code search
    for row in clean_recs:
        pn = row["pma_number"]
        if pn not in origs:
            # Fetch base PMA directly
            d0 = fetch_json(f"https://api.fda.gov/device/pma.json?search=pma_number:{pn}&limit=50")
            if d0 and "results" in d0:
                base = [x for x in d0["results"] if not (x.get("supplement_number") or "").strip()]
                if base:
                    b = base[0]
                    pc = b.get("product_code") or row["product_code"]
                    origs[pn] = {
                        "pma_number": pn,
                        "supplement_number": "",
                        "supplement_type": "",
                        "product_code": pc,
                        "joint": "Hip" if pc in set(HIP_PMA_CODES + HIP_510K_CODES) else "Knee",
                        "decision_date": b.get("decision_date"),
                        "date_received": b.get("date_received"),
                        "decision_code": b.get("decision_code"),
                        "applicant": b.get("applicant"),
                        "trade_name": b.get("trade_name"),
                        "generic_name": b.get("generic_name"),
                        "expedited_review_flag": b.get("expedited_review_flag"),
                    }
            time.sleep(0.1)

    for pn, row in origs.items():
        row["supplement_count"] = supp_counts.get(pn, 0)

    payload = {
        "pulled_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "last_updated": dates[-1] if dates else "",
        "codes": ALL_PMA_CODES,
        "code_totals": totals,
        "total_records": len(clean_recs),
        "total_originals": len(origs),
        "originals": list(origs.values()),
        "records": clean_recs,
    }
    with gzip.open(out_p, "wt", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"[PMA] Saved {len(clean_recs)} total PMA rows / {len(origs)} original PMAs -> {out_p.name}")
    return payload


def pull_recalls_and_classes():
    out_p = PRI_DIR / "fda_recalls_arth_complete.json.gz"
    if out_p.exists() and out_p.stat().st_size > 100_000:
        with gzip.open(out_p, "rt", encoding="utf-8") as f:
            d = json.load(f)
        print(f"[Recalls] Cached complete pull: {len(d['records'])} records, {len(d['event_classes'])} events classed")
        return d

    print("[Recalls] Pulling 100% of FDA medical device recalls across 510(k) + PMA hip/knee codes...")
    recs, totals, dates = fetch_openfda_all_by_code("https://api.fda.gov/device/recall.json", ALL_PMA_CODES)

    # Deduplicate by (cfres_id, product_res_number)
    by_id = {}
    for r in recs:
        cid = str(r.get("cfres_id") or "")
        prn = str(r.get("product_res_number") or "")
        key = f"{cid}|{prn}"
        pc = r.get("product_code") or ""
        by_id[key] = {
            "cfres_id": cid,
            "res_event_number": str(r.get("res_event_number") or ""),
            "product_res_number": prn,
            "product_code": pc,
            "in_core_10_510k": pc in ALL_10_CODES,
            "joint": "Hip" if pc in set(HIP_510K_CODES + HIP_PMA_CODES) else "Knee",
            "event_date_initiated": r.get("event_date_initiated"),
            "event_date_posted": r.get("event_date_posted"),
            "event_date_terminated": r.get("event_date_terminated"),
            "recall_status": r.get("recall_status"),
            "recalling_firm": r.get("recalling_firm"),
            "root_cause_description": r.get("root_cause_description"),
            "reason_for_recall": r.get("reason_for_recall"),
            "product_description": r.get("product_description"),
            "product_quantity": r.get("product_quantity"),
            "distribution_pattern": r.get("distribution_pattern"),
            "action": r.get("action"),
            "k_numbers": [k.strip().upper() for k in (r.get("k_numbers") or []) if k],
            "pma_numbers": [p.strip().upper() for p in (r.get("pma_numbers") or []) if p],
            "openfda_k_numbers": [k.strip().upper() for k in ((r.get("openfda") or {}).get("k_number") or []) if k],
            "openfda_device_class": (r.get("openfda") or {}).get("device_class"),
        }

    records = list(by_id.values())
    print(f"[Recalls] Total deduplicated recall rows: {len(records)}")

    # Step 2: Obtain official FDA Recall Class (Class I / II / III) for every unique res_event_number
    # First batch-query openFDA device/enforcement.json by event_id (chunks of 40)
    ev_to_cfres = {}
    for r in records:
        ev = r["res_event_number"]
        if ev and ev not in ev_to_cfres:
            ev_to_cfres[ev] = r["cfres_id"]

    event_classes = {}
    unique_evs = sorted(ev_to_cfres.keys())
    print(f"[Recalls] Resolving official Recall Class for {len(unique_evs)} unique recall events via openFDA Enforcement + FDA cfRES...")

    for i in range(0, len(unique_evs), 40):
        chunk = unique_evs[i : i + 40]
        q = "+OR+".join(chunk)
        d = fetch_json(f"https://api.fda.gov/device/enforcement.json?search=event_id:({q})&limit=1000")
        if d and "results" in d:
            for item in d["results"]:
                ev = str(item.get("event_id") or "")
                cls = (item.get("classification") or "").strip()
                if ev and cls:
                    # If multiple rows for same event_id, keep most severe (Class I > Class II > Class III)
                    rank = {"Class I": 1, "Class II": 2, "Class III": 3}
                    if ev not in event_classes or rank.get(cls, 9) < rank.get(event_classes[ev]["classification"], 9):
                        event_classes[ev] = {
                            "classification": cls,
                            "source": "openfda_enforcement",
                            "voluntary_mandated": item.get("voluntary_mandated") or "",
                            "center_classification_date": item.get("center_classification_date") or "",
                        }
        time.sleep(0.18)

    missing_evs = [ev for ev in unique_evs if ev not in event_classes]
    print(f"[Recalls] Resolved {len(event_classes)}/{len(unique_evs)} via openFDA Enforcement; querying official FDA cfRES for remaining {len(missing_evs)} events...")

    def lookup_cfres(ev):
        cid = ev_to_cfres.get(ev)
        if not cid:
            return ev, None
        url = f"https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfRES/res.cfm?id={cid}"
        for att in range(3):
            try:
                resp = SESSION.get(url, timeout=20)
                if resp.status_code == 200:
                    m = re.search(r"Class\s+([123]|III|II|I)\s+Device\s+Recall", resp.text, re.I)
                    if not m:
                        m = re.search(r"Recall\s+Class[^<]{0,30}<[^>]+>\s*Class\s*([123]|III|II|I)", resp.text, re.I)
                    if m:
                        raw_c = m.group(1).upper()
                        norm_c = {"1": "Class I", "I": "Class I", "2": "Class II", "II": "Class II", "3": "Class III", "III": "Class III"}[raw_c]
                        return ev, {"classification": norm_c, "source": "fda_cfres_official"}
                    return ev, None
            except Exception:
                time.sleep(1.0 * (att + 1))
        return ev, None

    if missing_evs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            for ev, res in ex.map(lookup_cfres, missing_evs):
                if res:
                    event_classes[ev] = res

    # Attach recall_class to every recall row
    for r in records:
        info = event_classes.get(r["res_event_number"], {})
        r["recall_class"] = info.get("classification", "Unknown")
        r["recall_class_source"] = info.get("source", "unmatched")

    cls_counts = pd.Series([r["recall_class"] for r in records]).value_counts().to_dict()
    print(f"[Recalls] Final Recall Class distribution across {len(records)} rows: {cls_counts}")

    payload = {
        "pulled_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "last_updated": dates[-1] if dates else "",
        "codes": ALL_PMA_CODES,
        "code_totals": totals,
        "total_records": len(records),
        "unique_events": len(unique_evs),
        "events_classed": len(event_classes),
        "class_row_counts": cls_counts,
        "event_classes": event_classes,
        "records": records,
    }
    with gzip.open(out_p, "wt", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"[Recalls] Saved -> {out_p.name}")
    return payload


def download_binary(url: str, dest: pathlib.Path, label: str):
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"[{label}] Cached: {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
        return
    print(f"[{label}] Downloading {url} ...")
    with SESSION.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=131072):
                if chunk:
                    f.write(chunk)
    print(f"[{label}] Saved {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")


def main():
    pull_510k()
    pull_pma()
    pull_recalls_and_classes()

    # External validation bulk files
    download_binary(
        "https://recalls-rappels.canada.ca/sites/default/files/opendata-donneesouvertes/HCRSAMOpenData.csv",
        VAL_DIR / "HCRSAMOpenData.csv",
        "HealthCanada_OpenData_CSV",
    )
    download_binary(
        "https://registry.aoa.org.au/documents/63761d77-e896-43d6-80d1-4a84969d660b/AOANJRR%20Annual%20Report%202026.pdf",
        VAL_DIR / "AOANJRR_Annual_Report_2026.pdf",
        "AOANJRR_2026_PDF",
    )
    download_binary(
        "https://reports.njrcentre.org.uk/Portals/0/PDFdownloads/NJR%2023rd%20Annual%20Report%202026_Hips.pdf",
        VAL_DIR / "NJR_23rd_Annual_Report_2026_Hips.pdf",
        "UK_NJR_2026_Hips_PDF",
    )
    download_binary(
        "https://reports.njrcentre.org.uk/Portals/0/PDFdownloads/NJR%2023rd%20Annual%20Report%202026_Knees.pdf",
        VAL_DIR / "NJR_23rd_Annual_Report_2026_Knees.pdf",
        "UK_NJR_2026_Knees_PDF",
    )
    print("\n[Stage 1A] ALL COMPLETE!")


if __name__ == "__main__":
    main()

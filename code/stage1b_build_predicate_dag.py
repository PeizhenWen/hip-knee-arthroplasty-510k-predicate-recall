#!/usr/bin/env python3
"""
Stage 1B (v2): Reproducible Multi-Generation FDA 510(k) Predicate Genealogy DAG Reconstruction
for Hip & Knee Arthroplasty Implants (Article 25 / O04).

Data Provenance:
  1. Primary Cohort & Recall Truth: Live openFDA 510(k), PMA, Recalls, and Enforcement APIs
     (strict 10 hip/knee 510(k) codes + strict hip/knee PMA codes; zero OLO/NDN/LOD/spine overlap).
  2. Predicate Citation Edges: Open CC-BY-4.0 FDA 510(k) Lineage dataset (choiben314/510k-lineage,
     141,040 page-and-quote-verified predicate links across 80,869 FDA 510(k) Summary PDFs),
     independently cross-checked against locally downloaded CDRH 510(k) Summary PDFs.
  3. Complete Ancestor Recall Resolution: Direct openFDA Recalls & Enforcement lookup for 100%
     of upstream ancestor K-numbers (including pre-2003 and cross-code orthopedic ancestors).
  4. Anti-Leakage & Anti-Simultaneity Protection:
     - Baseline tainted lineage: ancestor recalled STRICTLY on or before device decision_date (r_a <= T0)
     - Time-varying tainted lineage: ancestor recalled STRICTLY prior to device recall date (r_a < r_i)
       AND from a DISTINCT FDA recall event (res_event_number(a) != res_event_number(i)), plus 180-day
       lag sensitivity so simultaneous manufacturer-wide recalls never induce artificial association.
"""
import datetime
import gzip
import json
import pathlib
import re
import time
from collections import Counter, defaultdict

import networkx as nx
import numpy as np
import pandas as pd
import requests

ARTICLE_DIR = pathlib.Path(__file__).resolve().parents[2]
RAW_DIR = ARTICLE_DIR / "_WORK" / "01_raw_data"
PRI_DIR = RAW_DIR / "primary"
RES_DIR = ARTICLE_DIR / "_WORK" / "03_results"
RES_DIR.mkdir(parents=True, exist_ok=True)

HIP_510K_CODES = {"JDI", "LPH", "MEH", "LZO", "KWA", "KWY"}
KNEE_510K_CODES = {"JWH", "MBH", "OIY", "KRO"}
ALL_10_CODES = HIP_510K_CODES | KNEE_510K_CODES

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AcademicOrthoSafety/1.0"})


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


def classify_recall_clinical_risk(root_cause: str, reason: str, recall_class: str) -> str:
    """
    Deterministic, reproducible FDA recall risk stratification across 2003-2026:
      - 'High_Clinical_Risk': Class I recall OR functional/design/material/wear/fracture/loosening/
        metallosis/sterility-breach/antioxidant-packaging-degradation recall.
      - 'Administrative_Labeling': Labeling/UDI/IFU/wrong-size-printed/mix-up/shipping/administrative
        recall without structural implant failure or sterility breach (unless Class I).
    """
    rc = (root_cause or "").lower()
    rs = (reason or "").lower()
    blob = f"{rc} {rs}"
    if recall_class == "Class I":
        return "High_Clinical_Risk"
    # High clinical risk structural, material, wear, corrosion, sterility, or oxidation-packaging defects
    high_kw = [
        "device design", "nonconforming material", "material", "wear", "fracture", "break", "crack",
        "loosen", "delaminat", "oxidat", "polyethylene", "evoh", "vacuum", "oxygen", "degrad",
        "corrosion", "metallosis", "metal ion", "trunnion", "taper", "fretting", "dislocat",
        "dissociat", "steril", "seal", "breach", "endotoxin", "bioburden", "debris", "particulate",
        "coating", "porous", "hydroxyapatite", "fatigue", "shear", "revision", "malfunction",
        "component design", "software", "cutting guide", "geometry", "dimension", "tolerance",
        "out of spec", "specification", "process control", "process design", "packaging",
    ]
    admin_kw = [
        "labeling", "label", "ifu", "instructions for use", "udi", "barcode", "typographical",
        "misprint", "incorrectly labeled", "wrong label", "mix-up", "mixed-up", "mixed up",
        "wrong size", "wrong part", "wrong component", "expiration date", "shelf life",
        "shipping", "distribution", "unapproved", "not cleared", "510(k)",
    ]
    # Note: oxidation/sterility packaging failures (like Exactech EVOH barrier bag or sterility seal breach)
    # are HIGH CLINICAL RISK even if root_cause says "Packaging" or "shelf life"!
    severe_clinical_override = any(
        w in rs for w in [
            "oxidat", "evoh", "oxygen", "vacuum bag", "barrier", "steril", "seal", "breach",
            "fracture", "wear", "osteolysis", "loosen", "corrosion", "metallosis", "revision",
            "debris", "endotoxin", "dissociat", "delaminat", "crack", "breakage", "fatigue",
            "higher than expected", "adverse tissue", "metal ion", "taper", "trunnion",
        ]
    )
    if severe_clinical_override:
        return "High_Clinical_Risk"
    if any(w in rc for w in ["labeling", "mixed-up", "mix-up", "employee error"]) or (
        any(w in rs for w in ["label", "ifu", "instructions for use", "barcode", "udi", "wrong size", "mislabel", "typo"])
        and not any(w in rc for w in ["device design", "nonconforming material", "component design"])
    ):
        return "Administrative_Labeling"
    if any(w in blob for w in high_kw):
        return "High_Clinical_Risk"
    return "Administrative_Labeling"


def harmonize_applicant(name: str) -> str:
    """Light legal-suffix cleanup for applicant-level cluster-robust variance.

    This is intentionally not the seven-group parent rollup. Shared corporate
    families remain a covariate (Big-4 indicator); dependence is clustered on the
    applicant string that filed the clearance.
    """
    s = re.sub(r"[^A-Z0-9& ]", " ", (name or "").upper())
    s = re.sub(
        r"\b(INCORPORATED|INC|L L C|LLC|LTD|LIMITED|CORPORATION|CORP|COMPANY|CO|GMBH|AG|SAS|PLC|LP|THE|PVT|SA)\b",
        " ",
        s,
    )
    s = re.sub(r"\s+", " ", s).strip()
    return s or "UNKNOWN APPLICANT"


_NONIMPLANT_RE = re.compile(
    r"cutting\s+guides?|cutting\s+blocks?|"
    r"\binstruments?\b|\binstrumentation\b|"
    r"\bplanners?\b|\bguides?\b|"
    r"\bbroaches?\b|reamer\s+guide|"
    r"\btrials?\b|alignment\s+guides?",
    re.I,
)
_IMPLANT_NOUN_RE = re.compile(
    r"\bprosthes[ei]s\b|\bimplants?\b|\bstems?\b|\bshells?\b|"
    r"\bcomponents?\b|\breplacement\b",
    re.I,
)


def implant_clearance_flag(device_name: str) -> int:
    """1 = implantable prosthesis clearance; 0 = instrument, guide, trial, or broach.

    FDA product-code families mix implants with patient-specific instruments.
    Mixed clearances that name a stem, shell, prosthesis, or component are retained.
    Pure cutting guides, planners, instrument sets, broaches, and trials are not.
    """
    n = (device_name or "").replace("™", "").replace("®", "")
    if _NONIMPLANT_RE.search(n) is None:
        return 1
    if re.search(r"\btrials?\b", n, re.I) and _IMPLANT_NOUN_RE.search(n) is None:
        return 0
    if re.search(r"cutting\s+guides?|cutting\s+blocks?|\bplanners?\b|\bbroaches?\b", n, re.I):
        return 0
    if re.search(r"\bguides?\b", n, re.I) and _IMPLANT_NOUN_RE.search(n) is None:
        return 0
    if re.search(r"\binstruments?\b|\binstrumentation\b", n, re.I):
        return 1 if _IMPLANT_NOUN_RE.search(n) else 0
    return 1


def select_own_recalls(evs: list, decision_date: str) -> list:
    """Recalls on or after clearance. Pre-2003 outcomes are retained so that
    left truncation can exclude devices that already failed before the landmark,
    rather than recoding them as event-free.
    """
    return [x for x in evs if (x.get("event_date_initiated") or "") >= decision_date]


def normalize_manufacturer(name: str) -> str:
    """Standardize major orthopaedic manufacturer parent groups for the Big-4 covariate."""
    s = (name or "").upper()
    if any(k in s for k in ["DEPUY", "JOHNSON & JOHNSON", "SYNTHES", "CODMAN"]):
        return "DePuy Synthes (J&J)"
    if any(k in s for k in ["ZIMMER", "BIOMET", "SULZER", "CENTERPULSE", "INTERMEDICS"]):
        return "Zimmer Biomet"
    if any(k in s for k in ["STRYKER", "HOWMEDICA", "OSTEONICS", "BENOIST", "WRIGHT MEDICAL", "TORNIER"]):
        return "Stryker (incl. Howmedica/Wright)"
    if any(k in s for k in ["SMITH & NEPHEW", "SMITH AND NEPHEW", "PLUS ORTHOPEDICS", "RICHARDS"]):
        return "Smith & Nephew"
    if "EXACTECH" in s:
        return "Exactech"
    if any(k in s for k in ["MICROPORT", "CORIN", "LIMA", "MATHYS", "WALDEMAR LINK", "LINK ORTHO", "AESCULAP", "B. BRAUN", "B BRAUN"]):
        return "Mid-Tier Global OEM"
    if any(k in s for k in ["DJO", "ENCORE", "ENOVIS", "CONFORMIS", "MEDACTA", "ORTHODEVELOPMENT", "UNITED ORTHOPEDIC", "OMNI", "GLOBAL ORTHO", "THINK SURGICAL"]):
        return "Mid-Tier Global OEM"
    return "Smaller / Boutique OEM"


def classify_design_family(pc: str, dname: str, quotes: str, joint: str) -> dict:
    """Deterministic arthroplasty bearing/fixation/design feature extraction from official FDA metadata + verbatim quotes."""
    dn = (dname or "").lower()
    qt = (quotes or "").lower()
    txt = f"{dn} {qt}"

    is_mom = (pc == "KWA") or bool(re.search(r"metal[- ]on[- ]metal|metasul|ultamet|\basr\b|durom|m2a|bhr|magnum|cocr.*acetabular", txt))
    is_mod_neck = bool(re.search(r"modular\s+neck|exchangeable\s+neck|dual[- ]taper|dual[- ]modular|rejuvenate|abg\s*ii|kinectiv|profemur|bimodular", txt))
    is_antiox_pe = (pc == "OIY") or bool(re.search(r"vitamin\s*e|alpha[- ]?tocopherol|anti[- ]?oxidant|antioxidant|vivacit|e1\s+poly|e-poly|vepe|connexion\s+gxl|optetrak|truliant", txt))
    is_hxlpe = is_antiox_pe or bool(re.search(r"highly\s+cross[- ]?linked|cross[- ]?linked\s+poly|\bhxlpe\b|\bxlpe\b|longevity|marathon|prolong|x3\s+|altrx|durasul|crossfire", txt))
    is_dual_mob = bool(re.search(r"dual[- ]mobility|tri[- ]?polar|\bmdm\b|\badm\b|avantage|serf|novae|polarcup|g7\s+dual", txt))
    is_ceramic = (pc == "LZO" and "ceramic" in txt) or bool(re.search(r"\bceramic\b|biolox|alumina|zirconia|oxinium|oxidized\s+zirconium", txt))
    # FDA generic names call nearly all hip and knee prostheses "semi-constrained".
    # Match true constraint language only. Word-internal hits (unconstrained, semi-constrained) are not hinges.
    is_constrained_rev = (pc == "KRO") or bool(re.search(
        r"(?<!un)(?<!semi-)(?<!semi )(?<!non-)(?<!non )constrained|\bhinged\b|rotating\s+hinge|"
        r"revision\s+(?:knee|hip|stem|femoral|tibial)|varus[- ]valgus|\bcck\b|\bvvc\b|"
        r"metaphyseal\s+(?:cone|sleeve)",
        txt,
    ))
    # Boilerplate "cemented or uncemented" is not evidence of a porous implant.
    is_uncemented_porous = (pc in {"LPH", "MEH", "MBH", "KWA"}) or bool(re.search(
        r"(?<!or )uncemented|cementless|porous|trabecular|hydroxyapatite|calcium\s+phosphate|"
        r"plasma\s+spray|tritanium|gription|3d[- ]print|additive\s+manufactur",
        txt,
    ))
    is_hemi = (pc == "KWY") or bool(re.search(r"hemi[- ]?arthroplasty|bipolar|unipolar|endoprosthesis", txt))

    # Mutually exclusive primary high-risk design taxonomy (hierarchical by biomechanical failure profile)
    if is_mom:
        family = "Metal-on-Metal / Metal Acetabular"
    elif is_mod_neck:
        family = "Modular-Neck / Dual-Taper Hip"
    elif is_dual_mob:
        family = "Dual-Mobility Hip"
    elif is_antiox_pe:
        family = "Antioxidant / Additive Polyethylene"
    elif is_constrained_rev:
        family = "Constrained / Revision Arthroplasty"
    elif is_ceramic and joint == "Hip":
        family = "Ceramic Bearing Hip"
    elif is_hemi:
        family = "Hemiarthroplasty / Bipolar Hip"
    elif is_uncemented_porous:
        family = f"Uncemented / Porous {joint}"
    else:
        family = f"Cemented Standard {joint}"

    return {
        "is_mom": int(is_mom),
        "is_mod_neck": int(is_mod_neck),
        "is_antiox_pe": int(is_antiox_pe),
        "is_hxlpe": int(is_hxlpe),
        "is_dual_mob": int(is_dual_mob),
        "is_ceramic": int(is_ceramic),
        "is_constrained_rev": int(is_constrained_rev),
        "is_uncemented_porous": int(is_uncemented_porous),
        "is_hemi": int(is_hemi),
        "design_family": family,
        "is_high_risk_bearing_or_design": int(
            is_mom or is_mod_neck or is_dual_mob or is_antiox_pe or is_constrained_rev
        ),
    }


def main():
    print("[Stage 1B v2] Loading frozen openFDA 510(k), PMA, Recalls, and CC-BY-4.0 510k-lineage edges...")
    with gzip.open(PRI_DIR / "fda_510k_arth_10code_complete.json.gz", "rt", encoding="utf-8") as f:
        k_payload = json.load(f)
    with gzip.open(PRI_DIR / "fda_pma_arth_complete.json.gz", "rt", encoding="utf-8") as f:
        pma_payload = json.load(f)
    with gzip.open(PRI_DIR / "fda_recalls_arth_complete.json.gz", "rt", encoding="utf-8") as f:
        rc_payload = json.load(f)

    links_df = pd.read_csv(PRI_DIR / "fda_510k_lineage_links.csv", low_memory=False)
    links_df["citing"] = links_df["citing"].astype(str).str.strip().str.upper()
    links_df["predicate"] = links_df["predicate"].astype(str).str.strip().str.upper()

    # ------------------------------------------------------------------
    # 1. INDEPENDENT CONCORDANCE AUDIT vs OUR 17 DIRECTLY DOWNLOADED FDA PDFs
    # ------------------------------------------------------------------
    local_audit_p = PRI_DIR / "fda_510k_pdf_parsed_predicates.json.gz"
    concordance_audit = {}
    if local_audit_p.exists():
        with gzip.open(local_audit_p, "rt", encoding="utf-8") as f:
            loc = json.load(f)
        loc_readable = [x for x in loc["parsed"] if x["is_text_extractable"] and x["decision_date"] >= "2003-01-01"]
        lin_by_citing = links_df.groupby("citing")["predicate"].apply(set).to_dict()
        exact_overlap_n = 0
        local_edges_total = 0
        local_edges_in_lineage = 0
        lineage_edges_total = 0
        lineage_edges_in_local = 0
        audit_rows = []
        for x in loc_readable:
            kn = x["k_number"]
            s_loc = set(x["predicates_anchored"] or x["predicates_primary"])
            s_lin = lin_by_citing.get(kn, set())
            if s_loc or s_lin:
                inter = s_loc & s_lin
                local_edges_total += len(s_loc)
                local_edges_in_lineage += len(inter)
                lineage_edges_total += len(s_lin)
                lineage_edges_in_local += len(inter)
                if len(inter) > 0:
                    exact_overlap_n += 1
                audit_rows.append({
                    "k_number": kn,
                    "local_n": len(s_loc),
                    "lineage_n": len(s_lin),
                    "overlap_n": len(inter),
                    "local_preds": ";".join(sorted(s_loc)),
                    "lineage_preds": ";".join(sorted(s_lin)),
                })
        concordance_audit = {
            "n_local_readable_pdfs": len(loc_readable),
            "n_devices_with_edge_overlap": exact_overlap_n,
            "lineage_edges_replicated_by_direct_pdftotext": f"{lineage_edges_in_local}/{lineage_edges_total}",
            "lineage_edge_replication_pct": round(100.0 * lineage_edges_in_local / max(1, lineage_edges_total), 1),
            "local_anchored_edges_in_lineage": f"{local_edges_in_lineage}/{local_edges_total}",
            "local_edge_precision_vs_lineage_pct": round(100.0 * local_edges_in_lineage / max(1, local_edges_total), 1),
            "sample_rows": audit_rows,
        }
        print(f"[Concordance Audit] Direct pdftotext vs CC-BY-4.0 lineage on {len(loc_readable)} local PDFs: "
              f"{lineage_edges_in_local}/{lineage_edges_total} ({concordance_audit['lineage_edge_replication_pct']}%) lineage edges replicated in raw PDF text")

    # ------------------------------------------------------------------
    # 2. BUILD COMPLETE MULTI-GENERATION DIRECTED GRAPH (predicate -> citing)
    # ------------------------------------------------------------------
    G_all = nx.DiGraph()
    G_knum_only = nx.DiGraph()
    quote_map = defaultdict(list)
    edge_meta = {}

    for row in links_df.itertuples(index=False):
        c, p, mb = row.citing, row.predicate, row.matched_by
        if c == p:
            continue
        G_all.add_edge(p, c, matched_by=mb)
        if mb == "k_number":
            G_knum_only.add_edge(p, c)
        if isinstance(row.quote, str) and row.quote:
            if len(quote_map[c]) < 8:
                quote_map[c].append(row.quote)

    # Break any rare erroneous cycles (should be 0 because links.csv enforces predicate cleared earlier)
    is_dag_raw = nx.is_directed_acyclic_graph(G_all)
    print(f"[DAG] Global FDA 510(k) graph: {G_all.number_of_nodes():,} nodes, {G_all.number_of_edges():,} edges, is_DAG={is_dag_raw}")
    if not is_dag_raw:
        # Remove back-edges deterministically if any exist
        for cyc in list(nx.simple_cycles(G_all)):
            if len(cyc) >= 2 and G_all.has_edge(cyc[-1], cyc[0]):
                G_all.remove_edge(cyc[-1], cyc[0])

    k_df = pd.DataFrame(k_payload["records"])
    cohort_ks = set(k_df["k_number"])

    # Discover ALL unique upstream ancestors (every generation!) of our 3,211 arthroplasty devices
    all_ancestors = set()
    direct_preds_map = {}
    all_ancestors_map = {}
    all_ancestors_konly_map = {}
    progeny_count_map = {}

    for kn in cohort_ks:
        if kn in G_all:
            d_preds = sorted(G_all.predecessors(kn))
            ancs = nx.ancestors(G_all, kn)
            desc = nx.descendants(G_all, kn)
        else:
            d_preds = []
            ancs = set()
            desc = set()
        direct_preds_map[kn] = d_preds
        all_ancestors_map[kn] = ancs
        progeny_count_map[kn] = len(desc)
        all_ancestors |= ancs

        if kn in G_knum_only:
            all_ancestors_konly_map[kn] = nx.ancestors(G_knum_only, kn)
        else:
            all_ancestors_konly_map[kn] = set()

    ext_ancestors = sorted(a for a in all_ancestors if a not in cohort_ks and a.startswith("K"))
    print(f"[DAG] Total unique upstream ancestors of 3,211 arthroplasty devices: {len(all_ancestors):,} "
          f"(in-10-code: {len(all_ancestors & cohort_ks):,}, external: {len(ext_ancestors):,})")

    # ------------------------------------------------------------------
    # 3. RESOLVE LIVE openFDA METADATA & RECALLS FOR 100% OF EXTERNAL ANCESTORS
    # ------------------------------------------------------------------
    ext_cache_p = PRI_DIR / "fda_external_ancestors_openfda.json.gz"
    if ext_cache_p.exists() and ext_cache_p.stat().st_size > 20_000:
        with gzip.open(ext_cache_p, "rt", encoding="utf-8") as f:
            ext_cache = json.load(f)
        print(f"[External Lookup] Loaded cached openFDA ancestor metadata ({len(ext_cache['meta'])}) & recalls ({len(ext_cache['recalls'])})")
    else:
        print(f"[External Lookup] Querying live openFDA 510(k) for {len(ext_ancestors)} external ancestors...")
        ext_meta = {}
        for i in range(0, len(ext_ancestors), 40):
            chunk = ext_ancestors[i : i + 40]
            q = "+OR+".join(chunk)
            d = fetch_json(f"https://api.fda.gov/device/510k.json?search=k_number:({q})&limit=100")
            if d and "results" in d:
                for r in d["results"]:
                    kn = (r.get("k_number") or "").strip().upper()
                    if kn:
                        ext_meta[kn] = {
                            "k_number": kn,
                            "product_code": r.get("product_code") or "",
                            "decision_date": r.get("decision_date") or "",
                            "applicant": r.get("applicant") or "",
                            "device_name": r.get("device_name") or "",
                        }
            time.sleep(0.14)

        print(f"[External Lookup] Querying live openFDA Recalls for {len(ext_ancestors)} external ancestors...")
        ext_recalls = defaultdict(list)
        ext_events = set()
        for i in range(0, len(ext_ancestors), 35):
            chunk = ext_ancestors[i : i + 35]
            q = "+OR+".join(chunk)
            d = fetch_json(f"https://api.fda.gov/device/recall.json?search=k_numbers:({q})&limit=1000")
            if d and "results" in d:
                for r in d["results"]:
                    ev = str(r.get("res_event_number") or "")
                    if ev:
                        ext_events.add(ev)
                    for kn in (r.get("k_numbers") or []):
                        knu = kn.strip().upper()
                        if knu in chunk:
                            ext_recalls[knu].append({
                                "res_event_number": ev,
                                "product_code": r.get("product_code") or "",
                                "event_date_initiated": r.get("event_date_initiated") or "",
                                "root_cause_description": r.get("root_cause_description") or "",
                                "reason_for_recall": r.get("reason_for_recall") or "",
                            })
            time.sleep(0.14)

        # Resolve official openFDA Enforcement class (100% sanctioned API, zero cfRES HTML scraping!)
        ext_ev_class = {}
        ev_list = sorted(ext_events)
        print(f"[External Lookup] Resolving openFDA Enforcement class for {len(ev_list)} external recall events...")
        for i in range(0, len(ev_list), 40):
            chunk = ev_list[i : i + 40]
            q = "+OR+".join(chunk)
            d = fetch_json(f"https://api.fda.gov/device/enforcement.json?search=event_id:({q})&limit=1000")
            if d and "results" in d:
                rank = {"Class I": 1, "Class II": 2, "Class III": 3}
                for item in d["results"]:
                    ev = str(item.get("event_id") or "")
                    cls = (item.get("classification") or "").strip()
                    if ev and cls:
                        if ev not in ext_ev_class or rank.get(cls, 9) < rank.get(ext_ev_class[ev], 9):
                            ext_ev_class[ev] = cls
            time.sleep(0.14)

        for knu, lst in ext_recalls.items():
            for x in lst:
                x["recall_class"] = ext_ev_class.get(x["res_event_number"], "Unknown")

        ext_cache = {
            "pulled_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "meta": ext_meta,
            "recalls": dict(ext_recalls),
            "ev_class": ext_ev_class,
        }
        with gzip.open(ext_cache_p, "wt", encoding="utf-8") as f:
            json.dump(ext_cache, f)
        print(f"[External Lookup] Saved -> {ext_cache_p.name}: {len(ext_meta)} meta, {len(ext_recalls)} recalled external ancestors")

    # ------------------------------------------------------------------
    # 4. BUILD UNIFIED RECALL REGISTRY (STRICTLY SANCTIONED openFDA ENFORCEMENT CLASS ONLY!)
    # ------------------------------------------------------------------
    # Re-sanitize recall class: keep ONLY openfda_enforcement (drop the 46 partial cfres rows for 100% consistent API provenance!)
    k_to_recalls = defaultdict(list)
    pma_to_recalls = defaultdict(list)

    for r in rc_payload["records"]:
        # Enforce clean sanctioned openFDA Enforcement-only class
        enf_cls = r["recall_class"] if r.get("recall_class_source") == "openfda_enforcement" else "Not_in_Post2012_Enforcement"
        risk_tier = classify_recall_clinical_risk(
            r.get("root_cause_description", ""),
            r.get("reason_for_recall", ""),
            enf_cls,
        )
        ev_info = {
            "res_event_number": r["res_event_number"],
            "event_date_initiated": r.get("event_date_initiated") or "",
            "product_code": r.get("product_code") or "",
            "recall_class": enf_cls,
            "clinical_risk_tier": risk_tier,
            "root_cause_description": r.get("root_cause_description") or "",
            "reason_for_recall": r.get("reason_for_recall") or "",
            "recalling_firm": r.get("recalling_firm") or "",
        }
        # Only use explicit recall.k_numbers (not openfda.k_number which attaches ALL device K-numbers of a product code!)
        for kn in (r.get("k_numbers") or []):
            k_to_recalls[kn.strip().upper()].append(ev_info)
        for pn in (r.get("pma_numbers") or []):
            pma_to_recalls[pn.strip().upper()].append(ev_info)

    # Merge external ancestor recalls
    for kn, lst in ext_cache["recalls"].items():
        for x in lst:
            enf_cls = x.get("recall_class") if x.get("recall_class") in ("Class I", "Class II", "Class III") else "Not_in_Post2012_Enforcement"
            risk_tier = classify_recall_clinical_risk(
                x.get("root_cause_description", ""),
                x.get("reason_for_recall", ""),
                enf_cls,
            )
            ev_info = {
                "res_event_number": x["res_event_number"],
                "event_date_initiated": x.get("event_date_initiated") or "",
                "product_code": x.get("product_code") or "",
                "recall_class": enf_cls,
                "clinical_risk_tier": risk_tier,
                "root_cause_description": x.get("root_cause_description") or "",
                "reason_for_recall": x.get("reason_for_recall") or "",
                "recalling_firm": "",
            }
            # Avoid duplicating same (kn, res_event_number)
            existing_evs = {z["res_event_number"] for z in k_to_recalls[kn]}
            if ev_info["res_event_number"] not in existing_evs:
                k_to_recalls[kn].append(ev_info)

    # Deduplicate each K-number's recall events by res_event_number (keeping earliest date and highest risk)
    def dedup_device_recalls(ev_list):
        by_ev = {}
        for x in ev_list:
            ev = x["res_event_number"]
            dt = x["event_date_initiated"]
            if not dt or len(dt) < 10:
                continue
            if ev not in by_ev:
                by_ev[ev] = x
            else:
                if dt < by_ev[ev]["event_date_initiated"]:
                    by_ev[ev]["event_date_initiated"] = dt
                if x["clinical_risk_tier"] == "High_Clinical_Risk":
                    by_ev[ev]["clinical_risk_tier"] = "High_Clinical_Risk"
                if x["recall_class"] == "Class I":
                    by_ev[ev]["recall_class"] = "Class I"
        return sorted(by_ev.values(), key=lambda z: z["event_date_initiated"])

    for kn in list(k_to_recalls.keys()):
        k_to_recalls[kn] = dedup_device_recalls(k_to_recalls[kn])
    for pn in list(pma_to_recalls.keys()):
        pma_to_recalls[pn] = dedup_device_recalls(pma_to_recalls[pn])

    # Build unified node metadata (clearance date & product code for all cohort + external ancestors)
    node_meta = {}
    for r in k_payload["records"]:
        node_meta[r["k_number"]] = {
            "decision_date": r.get("decision_date") or "",
            "product_code": r.get("product_code") or "",
        }
    for kn, m in ext_cache["meta"].items():
        if kn not in node_meta:
            node_meta[kn] = {
                "decision_date": m.get("decision_date") or "",
                "product_code": m.get("product_code") or "",
            }

    # Compute exact longest upstream path depth (lineage generation depth) on subgraph induced by cohort + ancestors
    sub_nodes = cohort_ks | all_ancestors
    G_sub = G_all.subgraph(sub_nodes).copy()
    # Dynamic programming over topological sort for longest path length from root
    depth_map = {}
    for n in nx.topological_sort(G_sub):
        preds = list(G_sub.predecessors(n))
        depth_map[n] = 0 if not preds else (1 + max(depth_map[p] for p in preds))

    # ------------------------------------------------------------------
    # 5. ASSEMBLE DEVICE-LEVEL ANALYTIC COHORT (510(k) + PMA COMPARATOR)
    # ------------------------------------------------------------------
    # Determine exact administrative censoring date from frozen recalls dataset
    all_recall_dates = [r["event_date_initiated"] for r in rc_payload["records"] if r.get("event_date_initiated")]
    ADMIN_CENSOR_DATE = max(all_recall_dates)  # e.g., 2026-10-28
    print(f"[Analytic Cohort] Administrative recall censoring date: {ADMIN_CENSOR_DATE}")

    # Compute manufacturer scale (clearance count in >=2003 cohort)
    mfr_counts_2003 = Counter(
        normalize_manufacturer(r.get("applicant", ""))
        for r in k_payload["records"]
        if (r.get("decision_date") or "") >= "2003-01-01"
    )
    print("[Manufacturer groups >=2003]:", dict(mfr_counts_2003))

    rows = []
    for r in k_payload["records"]:
        kn = r["k_number"]
        ddt = r.get("decision_date") or ""
        if not ddt or len(ddt) < 10:
            continue
        pc = r["product_code"]
        joint = r["joint"]
        mfr_group = normalize_manufacturer(r.get("applicant", ""))
        applicant_cluster = harmonize_applicant(r.get("applicant", ""))
        is_large_oem = int(mfr_group in {"DePuy Synthes (J&J)", "Zimmer Biomet", "Stryker (incl. Howmedica/Wright)", "Smith & Nephew"})
        is_implant = implant_clearance_flag(r.get("device_name") or "")

        # Own recall events on or after clearance, including pre-2003 failures.
        own_evs = select_own_recalls(k_to_recalls.get(kn, []), ddt)
        own_high_evs = [x for x in own_evs if x["clinical_risk_tier"] == "High_Clinical_Risk"]
        own_admin_evs = [x for x in own_evs if x["clinical_risk_tier"] == "Administrative_Labeling"]
        own_c12_evs = [x for x in own_evs if x["recall_class"] in ("Class I", "Class II")]

        first_any = own_evs[0] if own_evs else None
        first_high = own_high_evs[0] if own_high_evs else None
        first_admin = own_admin_evs[0] if own_admin_evs else None
        first_c12 = own_c12_evs[0] if own_c12_evs else None

        own_ev_ids = {x["res_event_number"] for x in own_evs}
        first_any_ev_id = first_any["res_event_number"] if first_any else None
        first_any_date = first_any["event_date_initiated"] if first_any else None

        # Predicate & ancestor genealogy metrics
        d_preds = direct_preds_map.get(kn, [])
        ancs = all_ancestors_map.get(kn, set())
        ancs_konly = all_ancestors_konly_map.get(kn, set())
        depth = depth_map.get(kn, 0) if d_preds else 0

        # Oldest ancestor clearance year & cross-code jumping
        anc_years = []
        cross_code = 0
        cites_kwa_mom = 0
        for a in ancs:
            am = node_meta.get(a, {})
            adt = am.get("decision_date", "")
            apc = am.get("product_code", "")
            if adt and len(adt) >= 4 and adt[:4].isdigit():
                anc_years.append(int(adt[:4]))
            elif a.startswith("K") and len(a) == 7 and a[1:].isdigit():
                yy = int(a[1:3])
                anc_years.append((1900 + yy) if yy >= 76 else (2000 + yy))
            if apc == "KWA":
                cites_kwa_mom = 1
        for p in d_preds:
            pm = node_meta.get(p, {})
            ppc = pm.get("product_code", "")
            if ppc and ppc != pc:
                cross_code = 1

        dec_yr = int(ddt[:4])
        oldest_anc_yr = min(anc_years) if anc_years else np.nan
        lineage_age_yrs = (dec_yr - oldest_anc_yr) if not np.isnan(oldest_anc_yr) else np.nan

        # Collect ancestor recall events (STRICT ANTI-SIMULTANEITY GUARD!)
        # For each ancestor recall event, exclude events sharing the EXACT SAME res_event_number as the device's own first recall
        # so simultaneous manufacturer-wide lot recalls cannot fabricate a "prior ancestor recall"!
        def collect_ancestor_recalls(anc_set, high_only=False):
            baseline_dates = []      # strictly <= decision_date (known at FDA clearance!)
            distinct_all_dates = []  # from a distinct res_event_number != own first recall event
            all_raw_dates = []       # even including same event (for transparency audit only)
            n_recalled_ancs_at_t0 = 0
            n_recalled_ancs_ever = 0
            for a in anc_set:
                a_evs = k_to_recalls.get(a, [])
                if high_only:
                    a_evs = [x for x in a_evs if x["clinical_risk_tier"] == "High_Clinical_Risk"]
                valid_a_evs = [x for x in a_evs if x["event_date_initiated"] >= "2002-09-01"]
                if not valid_a_evs:
                    continue
                if any(x["event_date_initiated"] <= ddt for x in valid_a_evs):
                    n_recalled_ancs_at_t0 += 1
                # Exclude events that are the exact same recall event as device's own recall(s)
                dist_evs = [x for x in valid_a_evs if x["res_event_number"] not in own_ev_ids]
                if dist_evs:
                    n_recalled_ancs_ever += 1
                    distinct_all_dates.extend(x["event_date_initiated"] for x in dist_evs)
                for x in valid_a_evs:
                    all_raw_dates.append(x["event_date_initiated"])
                    if x["event_date_initiated"] <= ddt and x["res_event_number"] not in own_ev_ids:
                        baseline_dates.append(x["event_date_initiated"])
            return {
                "earliest_baseline": min(baseline_dates) if baseline_dates else "",
                "earliest_distinct": min(distinct_all_dates) if distinct_all_dates else "",
                "earliest_raw": min(all_raw_dates) if all_raw_dates else "",
                "n_recalled_at_t0": n_recalled_ancs_at_t0,
                "n_recalled_distinct_ever": n_recalled_ancs_ever,
            }

        anc_any = collect_ancestor_recalls(ancs, high_only=False)
        anc_high = collect_ancestor_recalls(ancs, high_only=True)
        dir_any = collect_ancestor_recalls(set(d_preds), high_only=False)
        anc_konly_any = collect_ancestor_recalls(ancs_konly, high_only=False)

        quotes_joined = " ".join(quote_map.get(kn, []))
        design = classify_design_family(pc, r.get("device_name", ""), quotes_joined, joint)

        # Era grouping for >=2003 cohort
        if dec_yr < 2003:
            era = "Pre-2003"
        elif dec_yr <= 2008:
            era = "2003-2008"
        elif dec_yr <= 2014:
            era = "2009-2014"
        elif dec_yr <= 2020:
            era = "2015-2020"
        else:
            era = "2021-2026"

        rows.append({
            "device_id": kn,
            "pathway": "510(k)",
            "product_code": pc,
            "joint": joint,
            "decision_date": ddt,
            "decision_year": dec_yr,
            "era": era,
            "applicant": r.get("applicant") or "",
            "applicant_cluster": applicant_cluster,
            "mfr_group": mfr_group,
            "is_large_oem": is_large_oem,
            "is_implant": is_implant,
            "device_name": r.get("device_name") or "",
            "statement_or_summary": r.get("statement_or_summary") or "",
            "clearance_type": r.get("clearance_type") or "",
            # Genealogy
            "has_predicate_link": int(len(d_preds) > 0),
            "n_direct_predicates": len(d_preds),
            "n_total_ancestors": len(ancs),
            "lineage_depth": depth,
            "oldest_ancestor_year": oldest_anc_yr,
            "lineage_age_years": lineage_age_yrs,
            "cross_code_jump": cross_code,
            "cites_kwa_mom_ancestor": cites_kwa_mom,
            "downstream_progeny_count": progeny_count_map.get(kn, 0),
            # Tainted lineage (anti-leakage + anti-simultaneity!)
            "baseline_tainted_ancestor": int(bool(anc_any["earliest_baseline"])),
            "baseline_tainted_direct": int(bool(dir_any["earliest_baseline"])),
            "baseline_tainted_high_risk_anc": int(bool(anc_high["earliest_baseline"])),
            "baseline_tainted_konly": int(bool(anc_konly_any["earliest_baseline"])),
            "n_baseline_recalled_ancestors": anc_any["n_recalled_at_t0"],
            "earliest_distinct_anc_recall_date": anc_any["earliest_distinct"],
            "earliest_distinct_dir_recall_date": dir_any["earliest_distinct"],
            "earliest_distinct_high_anc_recall_date": anc_high["earliest_distinct"],
            "earliest_distinct_konly_anc_recall_date": anc_konly_any["earliest_distinct"],
            "n_ever_recalled_ancestors_distinct": anc_any["n_recalled_distinct_ever"],
            # Own outcomes
            "recalled_any": int(first_any is not None),
            "first_recall_date": first_any["event_date_initiated"] if first_any else "",
            "first_recall_event_id": first_any["res_event_number"] if first_any else "",
            "first_recall_class": first_any["recall_class"] if first_any else "",
            "first_recall_risk_tier": first_any["clinical_risk_tier"] if first_any else "",
            "first_recall_root_cause": first_any["root_cause_description"] if first_any else "",
            "n_own_recall_events": len(own_evs),
            "recalled_high_risk": int(first_high is not None),
            "first_high_risk_recall_date": first_high["event_date_initiated"] if first_high else "",
            "recalled_admin_only": int(first_any is not None and first_high is None),
            "first_admin_recall_date": first_admin["event_date_initiated"] if first_admin else "",
            "recalled_class12_post2012": int(first_c12 is not None),
            "first_class12_date": first_c12["event_date_initiated"] if first_c12 else "",
            **design,
        })

    # Add Original Hip & Knee Arthroplasty PMAs as regulatory-pathway comparator!
    for p in pma_payload["originals"]:
        pn = p["pma_number"]
        ddt = p.get("decision_date") or ""
        if not ddt or len(ddt) < 10:
            continue
        pc = p["product_code"]
        joint = p["joint"]
        mfr_group = normalize_manufacturer(p.get("applicant", ""))
        applicant_cluster = harmonize_applicant(p.get("applicant") or "")
        is_large_oem = int(mfr_group in {"DePuy Synthes (J&J)", "Zimmer Biomet", "Stryker (incl. Howmedica/Wright)", "Smith & Nephew"})
        dec_yr = int(ddt[:4])
        if dec_yr < 2003:
            era = "Pre-2003"
        elif dec_yr <= 2008:
            era = "2003-2008"
        elif dec_yr <= 2014:
            era = "2009-2014"
        elif dec_yr <= 2020:
            era = "2015-2020"
        else:
            era = "2021-2026"

        own_evs = select_own_recalls(pma_to_recalls.get(pn, []), ddt)
        own_high_evs = [x for x in own_evs if x["clinical_risk_tier"] == "High_Clinical_Risk"]
        own_admin_evs = [x for x in own_evs if x["clinical_risk_tier"] == "Administrative_Labeling"]
        own_c12_evs = [x for x in own_evs if x["recall_class"] in ("Class I", "Class II")]
        first_any = own_evs[0] if own_evs else None
        first_high = own_high_evs[0] if own_high_evs else None
        first_admin = own_admin_evs[0] if own_admin_evs else None
        first_c12 = own_c12_evs[0] if own_c12_evs else None

        dname = f"{p.get('trade_name') or ''} {p.get('generic_name') or ''}".strip()
        design = classify_design_family(pc, dname, "", joint)
        if pc == "NXT":
            design["is_mom"] = 1
            design["design_family"] = "Metal-on-Metal / Metal Acetabular"
            design["is_high_risk_bearing_or_design"] = 1

        rows.append({
            "device_id": pn,
            "pathway": "PMA",
            "product_code": pc,
            "joint": joint,
            "decision_date": ddt,
            "decision_year": dec_yr,
            "era": era,
            "applicant": p.get("applicant") or "",
            "applicant_cluster": applicant_cluster,
            "mfr_group": mfr_group,
            "is_large_oem": is_large_oem,
            "is_implant": implant_clearance_flag(dname),
            "device_name": dname,
            "statement_or_summary": f"PMA ({p.get('supplement_count', 0)} supplements)",
            "clearance_type": "PMA",
            "has_predicate_link": 0,
            "n_direct_predicates": 0,
            "n_total_ancestors": 0,
            "lineage_depth": 0,
            "oldest_ancestor_year": np.nan,
            "lineage_age_years": np.nan,
            "cross_code_jump": 0,
            "cites_kwa_mom_ancestor": 0,
            "downstream_progeny_count": 0,
            "baseline_tainted_ancestor": 0,
            "baseline_tainted_direct": 0,
            "baseline_tainted_high_risk_anc": 0,
            "baseline_tainted_konly": 0,
            "n_baseline_recalled_ancestors": 0,
            "earliest_distinct_anc_recall_date": "",
            "earliest_distinct_dir_recall_date": "",
            "earliest_distinct_high_anc_recall_date": "",
            "earliest_distinct_konly_anc_recall_date": "",
            "n_ever_recalled_ancestors_distinct": 0,
            "recalled_any": int(first_any is not None),
            "first_recall_date": first_any["event_date_initiated"] if first_any else "",
            "first_recall_event_id": first_any["res_event_number"] if first_any else "",
            "first_recall_class": first_any["recall_class"] if first_any else "",
            "first_recall_risk_tier": first_any["clinical_risk_tier"] if first_any else "",
            "first_recall_root_cause": first_any["root_cause_description"] if first_any else "",
            "n_own_recall_events": len(own_evs),
            "recalled_high_risk": int(first_high is not None),
            "first_high_risk_recall_date": first_high["event_date_initiated"] if first_high else "",
            "recalled_admin_only": int(first_any is not None and first_high is None),
            "first_admin_recall_date": first_admin["event_date_initiated"] if first_admin else "",
            "recalled_class12_post2012": int(first_c12 is not None),
            "first_class12_date": first_c12["event_date_initiated"] if first_c12 else "",
            **design,
        })

    df = pd.DataFrame(rows)
    out_csv = RES_DIR / "arthroplasty_devices_analytic.csv"
    df.to_csv(out_csv, index=False)

    # Save subgraph edge list for Figure 1 network topology visualization!
    arth_edges = []
    for u, v, d in G_sub.edges(data=True):
        if v in cohort_ks:
            arth_edges.append({
                "predicate": u,
                "citing": v,
                "matched_by": d.get("matched_by", "k_number"),
                "pred_in_cohort": int(u in cohort_ks),
                "pred_recalled": int(len(k_to_recalls.get(u, [])) > 0),
                "citing_recalled": int(len(k_to_recalls.get(v, [])) > 0),
            })
    pd.DataFrame(arth_edges).to_csv(RES_DIR / "arthroplasty_predicate_edges.csv", index=False)

    # Save summary diagnostics
    df510_2003 = df[(df["pathway"] == "510(k)") & (df["decision_date"] >= "2003-01-01")]
    df510_linked = df510_2003[df510_2003["has_predicate_link"] == 1]
    dfpma_all = df[df["pathway"] == "PMA"]
    dfpma_2003 = df[(df["pathway"] == "PMA") & (df["decision_date"] >= "2003-01-01")]

    summary = {
        "admin_censor_date": ADMIN_CENSOR_DATE,
        "concordance_audit_local_pdfs": concordance_audit,
        "total_510k_all_time": int((df["pathway"] == "510(k)").sum()),
        "total_510k_ge2003": int(len(df510_2003)),
        "total_510k_ge2003_linked": int(len(df510_linked)),
        "linkage_rate_ge2003_pct": round(100.0 * len(df510_linked) / len(df510_2003), 1),
        "total_pma_originals_all_time": int(len(dfpma_all)),
        "total_pma_originals_ge2003": int(len(dfpma_2003)),
        "recalled_510k_ge2003_any": int(df510_2003["recalled_any"].sum()),
        "recalled_510k_ge2003_high_risk": int(df510_2003["recalled_high_risk"].sum()),
        "recalled_510k_ge2003_linked_any": int(df510_linked["recalled_any"].sum()),
        "recalled_pma_all_any": int(dfpma_all["recalled_any"].sum()),
        "recalled_pma_ge2003_any": int(dfpma_2003["recalled_any"].sum()),
        "baseline_tainted_ge2003_linked_n": int(df510_linked["baseline_tainted_ancestor"].sum()),
        "baseline_tainted_ge2003_linked_pct": round(100.0 * df510_linked["baseline_tainted_ancestor"].mean(), 1),
        "ever_distinct_tainted_ge2003_linked_n": int((df510_linked["earliest_distinct_anc_recall_date"] != "").sum()),
        "ever_distinct_tainted_ge2003_linked_pct": round(100.0 * (df510_linked["earliest_distinct_anc_recall_date"] != "").mean(), 1),
        "median_lineage_depth_linked": float(df510_linked["lineage_depth"].median()),
        "max_lineage_depth_linked": int(df510_linked["lineage_depth"].max()),
        "median_total_ancestors_linked": float(df510_linked["n_total_ancestors"].median()),
        "max_total_ancestors_linked": int(df510_linked["n_total_ancestors"].max()),
        "median_lineage_age_yrs_linked": float(df510_linked["lineage_age_years"].median()),
        "crude_recall_rate_by_baseline_tainted": {
            "clean_at_clearance": round(100.0 * df510_linked[df510_linked["baseline_tainted_ancestor"] == 0]["recalled_any"].mean(), 2),
            "tainted_at_clearance": round(100.0 * df510_linked[df510_linked["baseline_tainted_ancestor"] == 1]["recalled_any"].mean(), 2),
            "clean_n": int((df510_linked["baseline_tainted_ancestor"] == 0).sum()),
            "tainted_n": int((df510_linked["baseline_tainted_ancestor"] == 1).sum()),
            "clean_events": int(df510_linked[df510_linked["baseline_tainted_ancestor"] == 0]["recalled_any"].sum()),
            "tainted_events": int(df510_linked[df510_linked["baseline_tainted_ancestor"] == 1]["recalled_any"].sum()),
        },
        "crude_recall_rate_by_design_family_ge2003": (
            df510_2003.groupby("design_family")["recalled_any"]
            .agg(["count", "sum", "mean"])
            .assign(pct=lambda x: (x["mean"] * 100).round(2))
            .to_dict(orient="index")
        ),
        "crude_recall_rate_by_depth_ge2003_linked": (
            df510_linked.assign(depth_bin=pd.cut(df510_linked["lineage_depth"], bins=[0, 1, 2, 4, 99], labels=["Gen 1", "Gen 2", "Gen 3-4", "Gen >=5"]))
            .groupby("depth_bin", observed=False)["recalled_any"]
            .agg(["count", "sum", "mean"])
            .assign(pct=lambda x: (x["mean"] * 100).round(2))
            .to_dict(orient="index")
        ),
    }
    (RES_DIR / "stage1b_dag_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== STAGE 1B DAG & TAINTED LINEAGE SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

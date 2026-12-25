#!/usr/bin/env python3
"""
Stage 1C: Population-Complete openFDA MAUDE Surveillance, Active-Comparator Failure-Mode
Disproportionality, and Pre-Recall Early-Warning Lead Time / Post-Recall Reporting Echo Analysis
for Strict Hip & Knee Arthroplasty Product Codes (Article 25 / O04).

Strict Product-Code Firewall:
  Hip (6 codes): JDI, LPH, MEH, LZO, KWA, KWY
  Knee (4 codes): JWH, MBH, OIY, KRO
  PMA Hip/Knee context codes: MRA, NXT, NJL, NRA
  ZERO overlap with OLO robots, NDN/LOD bone cement, or spine codes!
"""
import datetime
import gzip
import json
import math
import pathlib
import time
import urllib.parse

import numpy as np
import pandas as pd
import requests

ARTICLE_DIR = pathlib.Path(__file__).resolve().parents[2]
RAW_DIR = ARTICLE_DIR / "_WORK" / "01_raw_data"
PRI_DIR = RAW_DIR / "primary"
RES_DIR = ARTICLE_DIR / "_WORK" / "03_results"
for d in (PRI_DIR, RES_DIR):
    d.mkdir(parents=True, exist_ok=True)

HIP_CODES = ["JDI", "LPH", "MEH", "LZO", "KWA", "KWY"]
KNEE_CODES = ["JWH", "MBH", "OIY", "KRO"]
ALL_10_CODES = HIP_CODES + KNEE_CODES
PMA_CODES = ["MRA", "NXT", "NJL", "NRA"]

EV_EP = "https://api.fda.gov/device/event.json"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AcademicOrthoSafety/1.0"})


def q_get(search: str, count: str = None, limit: int = 1000, timeout: int = 30, retries: int = 4):
    params = f"search={search}"
    if count:
        if count == "date_received":
            params += f"&count={count}"
        else:
            params += f"&count={count}&limit={limit}"
    else:
        params += "&limit=1"
    url = f"{EV_EP}?{params}"
    for att in range(retries):
        try:
            r = SESSION.get(url, timeout=timeout)
            if r.status_code == 404:
                return [] if count else 0
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (att + 1))
                continue
            r.raise_for_status()
            d = r.json()
            if count:
                return d.get("results", [])
            return d.get("meta", {}).get("results", {}).get("total", 0)
        except Exception:
            if att == retries - 1:
                raise
            time.sleep(2.0 * (att + 1))
    return [] if count else 0


def ror_ci(a: int, b: int, c: int, d: int):
    """Reporting Odds Ratio & 95% Wald CI with 0.5 Haldane correction only if any cell == 0."""
    if min(a, b, c, d) == 0:
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    ror = (a * d) / (b * c)
    se = math.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
    lo = math.exp(math.log(ror) - 1.96 * se)
    hi = math.exp(math.log(ror) + 1.96 * se)
    prr = (a / (a + b)) / (c / (c + d))
    return {"ror": round(ror, 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3), "prr": round(prr, 3)}


# 6 clinically anchored orthopaedic failure-mode queries (openFDA syntax)
FAILURE_DOMAINS = {
    "metallosis_alval": {
        "label": "Metallosis / ALVAL / Metal Ion",
        "query": '(mdr_text.text:metallosis+OR+mdr_text.text:alval+OR+mdr_text.text:pseudotumor+OR+mdr_text.text:cobalt+OR+mdr_text.text:chromium+OR+mdr_text.text:"metal+ion"+OR+mdr_text.text:"adverse+local+tissue"+OR+patient.patient_problems:"Metal+Related+Pathology")',
    },
    "trunnionosis_corrosion": {
        "label": "Trunnionosis / Taper Corrosion",
        "query": '(mdr_text.text:trunnion+OR+mdr_text.text:trunnionosis+OR+mdr_text.text:corrosion+OR+mdr_text.text:fretting+OR+mdr_text.text:"modular+neck"+OR+mdr_text.text:"taper+lock"+OR+mdr_text.text:"neck+fracture")',
    },
    "aseptic_loosening_osteolysis": {
        "label": "Aseptic Loosening / Osteolysis",
        "query": '(mdr_text.text:loosening+OR+mdr_text.text:osteolysis+OR+mdr_text.text:debonding+OR+mdr_text.text:subsidence+OR+device.device_problem:"Loosening"+OR+patient.patient_problems:"Osteolysis")',
    },
    "polyethylene_wear_fracture": {
        "label": "Polyethylene Wear / Oxidation / Fracture",
        "query": '(mdr_text.text:"polyethylene+wear"+OR+mdr_text.text:"poly+wear"+OR+mdr_text.text:"liner+wear"+OR+mdr_text.text:delamination+OR+mdr_text.text:oxidation+OR+mdr_text.text:"liner+dissociation"+OR+mdr_text.text:"liner+fracture"+OR+mdr_text.text:"insert+wear"+OR+device.device_problem:"Material+Wear")',
    },
    "dislocation_instability": {
        "label": "Dislocation / Instability",
        "query": '(mdr_text.text:dislocation+OR+mdr_text.text:subluxation+OR+mdr_text.text:instability+OR+patient.patient_problems:"Dislocation"+OR+patient.patient_problems:"Joint+Dislocation")',
    },
    "periprosthetic_infection": {
        "label": "Periprosthetic Joint Infection",
        "query": '(mdr_text.text:infection+OR+mdr_text.text:sepsis+OR+mdr_text.text:abscess+OR+patient.patient_problems:"Infection")',
    },
}

# 10 Landmark Real FDA Hip & Knee Arthroplasty Recall Cascades (exact event_id & date from frozen FDA Recalls!)
LANDMARK_CASCADES = [
    {
        "id": "depuy_asr_hip",
        "label": "DePuy ASR Acetabular System (MoM Hip)",
        "joint": "Hip",
        "mechanism": "Metallosis / ALVAL",
        "fda_event_id": "55575",
        "recall_date": "2010-03-05",
        "recall_class_label": "Class II (Pre-2012 Recall DB / Market Withdrawal Aug 2010)",
        "product_code_q": "device.device_report_product_code:(KWA+OR+LPH+OR+JDI)",
        "brand_q": '(device.brand_name:"ASR"+OR+mdr_text.text:"ASR+acetabular"+OR+mdr_text.text:"ASR+XL")',
    },
    {
        "id": "zimmer_durom_cup",
        "label": "Zimmer Durom Acetabular Cup (MoM Hip)",
        "joint": "Hip",
        "mechanism": "Metallosis / Loosening",
        "fda_event_id": "49079",
        "recall_date": "2008-07-22",
        "recall_class_label": "Class II (Pre-2012 Recall DB)",
        "product_code_q": "device.device_report_product_code:(KWA+OR+LPH+OR+LZO+OR+JDI)",
        "brand_q": '(device.brand_name:DUROM+OR+mdr_text.text:durom)',
    },
    {
        "id": "stryker_rejuvenate_abg2",
        "label": "Stryker Rejuvenate / ABG II Modular-Neck Hip",
        "joint": "Hip",
        "mechanism": "Trunnionosis / Taper Corrosion",
        "fda_event_id": "62456",
        "recall_date": "2012-04-30",
        "recall_class_label": "Class II",
        "product_code_q": "device.device_report_product_code:(MEH+OR+LPH+OR+LZO+OR+JDI)",
        "brand_q": '(device.brand_name:REJUVENATE+OR+device.brand_name:"ABG+II"+OR+mdr_text.text:rejuvenate)',
    },
    {
        "id": "zimmer_kinectiv_ml_taper",
        "label": "Zimmer M/L Taper with Kinectiv (Modular Neck)",
        "joint": "Hip",
        "mechanism": "Endotoxin / Taper Corrosion (Class I)",
        "fda_event_id": "71272",
        "recall_date": "2015-05-18",
        "recall_class_label": "Class I",
        "product_code_q": "device.device_report_product_code:(KWA+OR+LPH+OR+LZO+OR+JDI+OR+MEH)",
        "brand_q": '(device.brand_name:KINECTIV+OR+mdr_text.text:kinectiv)',
    },
    {
        "id": "zimmer_persona_tm_knee",
        "label": "Zimmer Persona Trabecular Metal Tibial Plate",
        "joint": "Knee",
        "mechanism": "Aseptic Loosening / Radiolucent Lines",
        "fda_event_id": "74148",
        "recall_date": "2016-05-11",
        "recall_class_label": "Class II",
        "product_code_q": "device.device_report_product_code:(MBH+OR+JWH)",
        "brand_q": '(device.brand_name:PERSONA+AND+(mdr_text.text:"trabecular"+OR+mdr_text.text:"tibial"+OR+device.brand_name:"TRABECULAR"))',
    },
    {
        "id": "microport_advance2_knee",
        "label": "MicroPort ADVANCE II HA-Coated Tibial Base",
        "joint": "Knee",
        "mechanism": "Aseptic Loosening (Class I)",
        "fda_event_id": "74785",
        "recall_date": "2016-06-21",
        "recall_class_label": "Class I",
        "product_code_q": "device.device_report_product_code:(MBH+OR+JWH+OR+KRO)",
        "brand_q": '(device.brand_name:ADVANCE+AND+(device.manufacturer_d_name:MICROPORT+OR+device.manufacturer_d_name:WRIGHT))',
    },
    {
        "id": "stryker_lfit_v40_head",
        "label": "Stryker LFIT Anatomic CoCr V40 Femoral Head",
        "joint": "Hip",
        "mechanism": "Trunnionosis / Taper Lock Failure",
        "fda_event_id": "75246",
        "recall_date": "2016-08-29",
        "recall_class_label": "Class II",
        "product_code_q": "device.device_report_product_code:(JDI+OR+LPH+OR+LZO+OR+MEH+OR+KWA+OR+KWY)",
        "brand_q": '(device.brand_name:LFIT+OR+mdr_text.text:"LFIT"+OR+mdr_text.text:"V40+head")',
    },
    {
        "id": "exactech_connexion_gxl",
        "label": "Exactech Connexion GXL Acetabular Liner",
        "joint": "Hip",
        "mechanism": "Polyethylene Oxidation / Edge Wear",
        "fda_event_id": "88126",
        "recall_date": "2021-06-29",
        "recall_class_label": "Class II",
        "product_code_q": "device.device_report_product_code:(LPH+OR+LZO+OR+JDI+OR+MEH)",
        "brand_q": '(device.brand_name:CONNEXION+OR+mdr_text.text:"Connexion+GXL"+OR+(device.manufacturer_d_name:EXACTECH+AND+mdr_text.text:liner))',
    },
    {
        "id": "exactech_optetrak_truliant",
        "label": "Exactech Optetrak / Truliant Knee Polyethylene",
        "joint": "Knee",
        "mechanism": "Polyethylene Oxidation (EVOH Barrier)",
        "fda_event_id": "88570",
        "recall_date": "2021-08-30",
        "recall_class_label": "Class II",
        "product_code_q": "device.device_report_product_code:(JWH+OR+MBH+OR+OIY+OR+KRO)",
        "brand_q": '(device.brand_name:OPTETRAK+OR+device.brand_name:TRULIANT+OR+device.manufacturer_d_name:EXACTECH)',
    },
    {
        "id": "zimmer_nexgen_stemmed_knee",
        "label": "Zimmer Biomet NexGen Stemmed Option Tibial",
        "joint": "Knee",
        "mechanism": "Aseptic Loosening / Revision",
        "fda_event_id": "91073",
        "recall_date": "2022-12-06",
        "recall_class_label": "Class II",
        "product_code_q": "device.device_report_product_code:(JWH+OR+MBH+OR+KRO)",
        "brand_q": '(device.brand_name:NEXGEN+AND+(mdr_text.text:"stemmed"+OR+mdr_text.text:"option+tibial"+OR+mdr_text.text:"loosening"))',
    },
]


def parse_daily_counts_to_monthly(daily_res: list[dict]) -> pd.Series:
    """Convert openFDA count=date_received daily results into a complete monthly pandas Series."""
    if not daily_res:
        return pd.Series(dtype=int)
    rows = []
    for item in daily_res:
        t = str(item.get("time") or "")
        if len(t) == 8 and t.isdigit():
            rows.append((f"{t[:4]}-{t[4:6]}", int(item["count"])))
    if not rows:
        return pd.Series(dtype=int)
    df = pd.DataFrame(rows, columns=["ym", "cnt"]).groupby("ym")["cnt"].sum()
    idx = pd.period_range(df.index.min(), df.index.max(), freq="M").astype(str)
    return df.reindex(idx, fill_value=0)


def compute_lead_time_and_echo(monthly: pd.Series, recall_date: str):
    """
    Objective, reproducible pre-recall statistical early-warning lead time & post-recall echo ratio:
      - Recall month M0 = recall_date[:7]
      - Window analyzed: [M0 - 60 months, M0 + 36 months]
      - Primary Early-Warning Alarm (CUSUM / Sustained Cluster Rule):
          First pre-recall month m < M0 where BOTH:
            (a) rolling 3-month MAUDE count >= 10 reports, AND
            (b) rolling 3-month rate >= 2.0x prior 12-month baseline (or >= 15 reports in 3 months if baseline == 0)
      - Sensitivity Early-Warning Alarm (Strict High-Volume Rule):
          First pre-recall month m < M0 where rolling 3-month MAUDE count >= 25 reports
      - Post-Recall Echo Surge Ratio:
          (mean monthly MAUDE reports in [M0+1, M0+12]) / (mean monthly MAUDE reports in [M0-12, M0-1])
    """
    m0 = pd.Period(recall_date[:7], freq="M")
    if monthly.empty:
        return {
            "total_reports_window": 0, "pre_recall_total_5yr": 0, "pre_recall_12m": 0,
            "post_recall_12m": 0, "post_recall_36m": 0,
            "lead_time_months_primary": None, "alarm_month_primary": None,
            "lead_time_months_strict25": None, "alarm_month_strict25": None,
            "echo_ratio_12m": None, "monthly_series": {},
        }

    # Reindex to [m0 - 60, m0 + 36]
    full_idx = pd.period_range(m0 - 60, m0 + 36, freq="M")
    s = monthly.copy()
    s.index = pd.PeriodIndex(s.index, freq="M")
    s = s.reindex(full_idx, fill_value=0)

    pre_5yr = s[(s.index >= m0 - 60) & (s.index < m0)]
    pre_12m = s[(s.index >= m0 - 12) & (s.index < m0)]
    post_12m = s[(s.index > m0) & (s.index <= m0 + 12)]
    post_36m = s[(s.index > m0) & (s.index <= m0 + 36)]

    # Compute rolling 3-month sum strictly before m0
    roll3 = s.rolling(3, min_periods=1).sum()
    alarm_primary = None
    alarm_strict = None
    for m in pre_5yr.index:
        r3 = float(roll3.loc[m])
        # Baseline: mean 3-month equivalent over the preceding 12 months [m-14 .. m-3]
        base_slice = s[(s.index >= m - 14) & (s.index <= m - 3)]
        base_3m = float(base_slice.mean() * 3.0) if len(base_slice) >= 3 else 0.0
        if alarm_primary is None:
            if (r3 >= 10 and base_3m > 0 and r3 >= 2.0 * base_3m) or (base_3m == 0 and r3 >= 15):
                alarm_primary = m
        if alarm_strict is None:
            if r3 >= 25:
                alarm_strict = m

    lt_primary = int((m0 - alarm_primary).n) if alarm_primary is not None else None
    lt_strict = int((m0 - alarm_strict).n) if alarm_strict is not None else None
    pre_12_sum = int(pre_12m.sum())
    post_12_sum = int(post_12m.sum())
    echo = round(post_12_sum / pre_12_sum, 2) if pre_12_sum > 0 else (round(post_12_sum / 0.5, 2) if post_12_sum > 0 else None)

    return {
        "total_reports_window": int(s.sum()),
        "pre_recall_total_5yr": int(pre_5yr.sum()),
        "pre_recall_12m": pre_12_sum,
        "post_recall_12m": post_12_sum,
        "post_recall_36m": int(post_36m.sum()),
        "lead_time_months_primary": lt_primary,
        "alarm_month_primary": str(alarm_primary) if alarm_primary is not None else None,
        "lead_time_months_strict25": lt_strict,
        "alarm_month_strict25": str(alarm_strict) if alarm_strict is not None else None,
        "echo_ratio_12m": echo,
        "monthly_series": {str(k): int(v) for k, v in s.items()},
    }


def main():
    out_p = PRI_DIR / "maude_arth_complete_surveillance.json.gz"
    if out_p.exists() and out_p.stat().st_size > 20_000:
        with gzip.open(out_p, "rt", encoding="utf-8") as f:
            d = json.load(f)
        print(f"[Stage 1C] Cached MAUDE surveillance loaded: THA={d['totals']['hip_total']:,}, TKA={d['totals']['knee_total']:,}")
        return d

    print("[Stage 1C] Pulling population-complete openFDA MAUDE hip & knee arthroplasty metrics...")
    hip_q = "device.device_report_product_code:(" + "+OR+".join(HIP_CODES) + ")"
    knee_q = "device.device_report_product_code:(" + "+OR+".join(KNEE_CODES) + ")"
    all_q = "device.device_report_product_code:(" + "+OR+".join(ALL_10_CODES) + ")"
    pma_q = "device.device_report_product_code:(" + "+OR+".join(PMA_CODES) + ")"

    # 1. Code-level totals & event_type breakdown (all time + >=2003-01-01)
    code_stats = {}
    for code in ALL_10_CODES + PMA_CODES:
        cq = f"device.device_report_product_code:{code}"
        cq03 = f"{cq}+AND+date_received:[20030101+TO+20261231]"
        tot_all = q_get(cq)
        tot_03 = q_get(cq03)
        ev_types = {x["term"]: x["count"] for x in q_get(cq03, count="event_type.exact", limit=20)}
        code_stats[code] = {
            "joint": "Hip" if code in set(HIP_CODES + ["MRA", "NXT"]) else "Knee",
            "pathway_group": "Core_510k_10Code" if code in ALL_10_CODES else "PMA_Comparator",
            "total_all_time": tot_all,
            "total_2003_2026": tot_03,
            "event_types_2003_2026": ev_types,
        }
        print(f"  MAUDE {code}: all={tot_all:,}, 2003-2026={tot_03:,}, Death={ev_types.get('Death',0):,}, Injury={ev_types.get('Injury',0):,}")
        time.sleep(0.12)

    hip_tot_all = q_get(hip_q)
    knee_tot_all = q_get(knee_q)
    all10_tot_all = q_get(all_q)
    hip_tot_03 = q_get(f"{hip_q}+AND+date_received:[20030101+TO+20261231]")
    knee_tot_03 = q_get(f"{knee_q}+AND+date_received:[20030101+TO+20261231]")
    all10_tot_03 = q_get(f"{all_q}+AND+date_received:[20030101+TO+20261231]")
    pma_tot_03 = q_get(f"{pma_q}+AND+date_received:[20030101+TO+20261231]")

    hip_ev03 = {x["term"]: x["count"] for x in q_get(f"{hip_q}+AND+date_received:[20030101+TO+20261231]", count="event_type.exact", limit=20)}
    knee_ev03 = {x["term"]: x["count"] for x in q_get(f"{knee_q}+AND+date_received:[20030101+TO+20261231]", count="event_type.exact", limit=20)}

    # 2. Annual MAUDE time series 2003-2026 (Hip vs Knee)
    print("[Stage 1C] Pulling annual MAUDE time series (2003-2026)...")
    annual_series = []
    for yr in range(2003, 2027):
        dr = f"date_received:[{yr}0101+TO+{yr}1231]"
        h_n = q_get(f"{hip_q}+AND+{dr}")
        k_n = q_get(f"{knee_q}+AND+{dr}")
        kwa_n = q_get(f"device.device_report_product_code:KWA+AND+{dr}")
        annual_series.append({"year": yr, "hip": h_n, "knee": k_n, "kwa_mom": kwa_n, "total_10code": h_n + k_n})
        time.sleep(0.08)

    # 3. Top structured device_problem & patient_problems terms
    top_dev_prob_hip = q_get(f"{hip_q}+AND+date_received:[20030101+TO+20261231]", count="device.device_problem.exact", limit=20)
    top_dev_prob_knee = q_get(f"{knee_q}+AND+date_received:[20030101+TO+20261231]", count="device.device_problem.exact", limit=20)
    top_pat_prob_hip = q_get(f"{hip_q}+AND+date_received:[20030101+TO+20261231]", count="patient.patient_problems.exact", limit=20)
    top_pat_prob_knee = q_get(f"{knee_q}+AND+date_received:[20030101+TO+20261231]", count="patient.patient_problems.exact", limit=20)

    # 4. 6 Core Clinical Failure Modes across Hip vs Knee & Product Codes (2003-2026) + Active-Comparator RORs
    print("[Stage 1C] Computing 6 core clinical failure domains across Hip vs Knee & high-risk product codes...")
    domain_results = {}
    for dkey, dinfo in FAILURE_DOMAINS.items():
        dq = dinfo["query"]
        dr03 = "date_received:[20030101+TO+20261231]"
        h_cnt = q_get(f"{hip_q}+AND+{dr03}+AND+{dq}")
        k_cnt = q_get(f"{knee_q}+AND+{dr03}+AND+{dq}")
        h_inj_d = q_get(f"{hip_q}+AND+{dr03}+AND+{dq}+AND+event_type:(Injury+OR+Death)")
        k_inj_d = q_get(f"{knee_q}+AND+{dr03}+AND+{dq}+AND+event_type:(Injury+OR+Death)")
        hip_vs_knee = ror_ci(h_cnt, hip_tot_03 - h_cnt, k_cnt, knee_tot_03 - k_cnt)

        by_code = {}
        for code in ALL_10_CODES:
            c_tot = code_stats[code]["total_2003_2026"]
            c_cnt = q_get(f"device.device_report_product_code:{code}+AND+{dr03}+AND+{dq}")
            by_code[code] = {"count": c_cnt, "pct_of_code": round(100.0 * c_cnt / max(1, c_tot), 2)}
            time.sleep(0.06)

        # Compute key active-comparator RORs within Hip (KWA vs JDI cemented; MEH vs JDI) and within Knee (KRO vs JWH; OIY vs JWH)
        jdi_tot = code_stats["JDI"]["total_2003_2026"]
        jdi_cnt = by_code["JDI"]["count"]
        kwa_tot = code_stats["KWA"]["total_2003_2026"]
        kwa_cnt = by_code["KWA"]["count"]
        meh_tot = code_stats["MEH"]["total_2003_2026"]
        meh_cnt = by_code["MEH"]["count"]
        jwh_tot = code_stats["JWH"]["total_2003_2026"]
        jwh_cnt = by_code["JWH"]["count"]
        kro_tot = code_stats["KRO"]["total_2003_2026"]
        kro_cnt = by_code["KRO"]["count"]
        mbh_tot = code_stats["MBH"]["total_2003_2026"]
        mbh_cnt = by_code["MBH"]["count"]

        domain_results[dkey] = {
            "label": dinfo["label"],
            "query": dq,
            "hip_count": h_cnt,
            "hip_pct": round(100.0 * h_cnt / max(1, hip_tot_03), 2),
            "hip_injury_death_count": h_inj_d,
            "knee_count": k_cnt,
            "knee_pct": round(100.0 * k_cnt / max(1, knee_tot_03), 2),
            "knee_injury_death_count": k_inj_d,
            "hip_vs_knee_ror": hip_vs_knee,
            "by_code": by_code,
            "kwa_vs_jdi_ror": ror_ci(kwa_cnt, kwa_tot - kwa_cnt, jdi_cnt, jdi_tot - jdi_cnt),
            "meh_vs_jdi_ror": ror_ci(meh_cnt, meh_tot - meh_cnt, jdi_cnt, jdi_tot - jdi_cnt),
            "kro_vs_jwh_ror": ror_ci(kro_cnt, kro_tot - kro_cnt, jwh_cnt, jwh_tot - jwh_cnt),
            "mbh_vs_jwh_ror": ror_ci(mbh_cnt, mbh_tot - mbh_cnt, jwh_cnt, jwh_tot - jwh_cnt),
        }
        print(f"  Domain {dkey:28s}: Hip={h_cnt:7,} ({domain_results[dkey]['hip_pct']:5.2f}%) | Knee={k_cnt:7,} ({domain_results[dkey]['knee_pct']:5.2f}%) | Hip/Knee ROR={hip_vs_knee['ror']}")

    # 5. Landmark Pre-Recall Early-Warning Lead Time & Post-Recall Reporting Echo Analysis
    print("[Stage 1C] Computing Pre-Recall MAUDE Early-Warning Lead Time & Post-Recall Echo across 10 landmark cascades...")
    cascade_results = []
    for cas in LANDMARK_CASCADES:
        rec_dt = cas["recall_date"]
        m0 = pd.Period(rec_dt[:7], freq="M")
        d_start = (m0 - 60).start_time.strftime("%Y%m%d")
        d_end = min(pd.Timestamp("2026-12-31"), (m0 + 36).end_time).strftime("%Y%m%d")
        # Split into 2-year sub-windows to guarantee 100% completeness without truncation
        yr0 = int(d_start[:4])
        yr1 = int(d_end[:4])
        all_daily = []
        for y in range(yr0, yr1 + 1, 2):
            y_s = max(d_start, f"{y}0101")
            y_e = min(d_end, f"{y+1}1231")
            sub_q = f"{cas['product_code_q']}+AND+{cas['brand_q']}+AND+date_received:[{y_s}+TO+{y_e}]"
            sub_d = q_get(sub_q, count="date_received")
            all_daily.extend(sub_d)
            time.sleep(0.18)

        monthly = parse_daily_counts_to_monthly(all_daily)
        metrics = compute_lead_time_and_echo(monthly, rec_dt)
        # Also pull Injury/Death proportion strictly BEFORE recall date
        pre_end = (pd.Timestamp(rec_dt) - pd.Timedelta(days=1)).strftime("%Y%m%d")
        pre_inj_d = q_get(f"{cas['product_code_q']}+AND+{cas['brand_q']}+AND+date_received:[{d_start}+TO+{pre_end}]+AND+event_type:(Injury+OR+Death)")
        row = {
            **cas,
            "pre_recall_injury_death_5yr": pre_inj_d,
            **metrics,
        }
        cascade_results.append(row)
        print(f"  Cascade {cas['id']:28s} ({rec_dt}): pre5yr={metrics['pre_recall_total_5yr']:6,}, pre12m={metrics['pre_recall_12m']:5,}, post12m={metrics['post_recall_12m']:6,}, lead_primary={metrics['lead_time_months_primary']} mo, echo={metrics['echo_ratio_12m']}x")

    payload = {
        "pulled_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "totals": {
            "hip_total_all_time": hip_tot_all,
            "knee_total_all_time": knee_tot_all,
            "all_10code_total_all_time": all10_tot_all,
            "hip_total_2003_2026": hip_tot_03,
            "knee_total_2003_2026": knee_tot_03,
            "all_10code_total_2003_2026": all10_tot_03,
            "pma_4code_total_2003_2026": pma_tot_03,
            "hip_event_types_2003_2026": hip_ev03,
            "knee_event_types_2003_2026": knee_ev03,
        },
        "code_stats": code_stats,
        "annual_series": annual_series,
        "top_device_problems_hip": top_dev_prob_hip,
        "top_device_problems_knee": top_dev_prob_knee,
        "top_patient_problems_hip": top_pat_prob_hip,
        "top_patient_problems_knee": top_pat_prob_knee,
        "failure_domains": domain_results,
        "landmark_cascades": cascade_results,
    }
    with gzip.open(out_p, "wt", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"\n[Stage 1C] Saved complete MAUDE surveillance -> {out_p.name}")


if __name__ == "__main__":
    main()

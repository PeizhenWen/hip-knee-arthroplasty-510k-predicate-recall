#!/usr/bin/env python3
"""
Article 25 (Sensitivity and Verification Suite)
Comprehensive FDA Public Posting Visibility, Pre-2007 Fallback, Same-Day Tie Priority,
Child-Name-Only Architecture, Instrument-Keyword-Excluded Recalls, Explicit-K Linkage,
510(k)-Only Competing-Risk CIFs, Within-Knee Contrast, Cluster-Aware KM CI, and Full Stats Ledger.
"""

import gzip
import json
import os
import pathlib
import re
import subprocess
from collections import defaultdict
import numpy as np
import pandas as pd

BASE = pathlib.Path(__file__).resolve().parent.parent
RAW = BASE / "_WORK" / "01_raw_data" / "primary"
RES = BASE / "_WORK" / "03_results"
CODE = BASE / "_WORK" / "02_code"

INSTR_RE = re.compile(
    r"\b(?:broach|rasp|trial|guide|reamer|impactor|cutter|inserter|extractor|handle|wrench|"
    r"driver|drill|saw|blade|template|sizer|alignment|jig|clamp|forceps|osteotome|mallet|"
    r"instrument|tray|case|caddy|retractor|gauge|caliper|punch|tamp|awl|tap)\b",
    re.I,
)


def classify_design_child_only(pc: str, dname: str, joint: str) -> dict:
    """Identical classifier to stage1b_build_predicate_dag.py applied STRICTLY to child device_name (quotes='')."""
    txt = (dname or "").lower()
    is_mom = (pc == "KWA") or bool(re.search(r"metal[- ]on[- ]metal|metasul|ultamet|\basr\b|durom|m2a|bhr|magnum|cocr.*acetabular", txt))
    is_mod_neck = bool(re.search(r"modular\s+neck|exchangeable\s+neck|dual[- ]taper|dual[- ]modular|rejuvenate|abg\s*ii|kinectiv|profemur|bimodular", txt))
    is_antiox_pe = (pc == "OIY") or bool(re.search(r"vitamin\s*e|alpha[- ]?tocopherol|anti[- ]?oxidant|antioxidant|vivacit|e1\s+poly|e-poly|vepe|connexion\s+gxl|optetrak|truliant", txt))
    is_dual_mob = bool(re.search(r"dual[- ]mobility|tri[- ]?polar|\bmdm\b|\badm\b|avantage|serf|novae|polarcup|g7\s+dual", txt))
    is_ceramic = (pc == "LZO" and "ceramic" in txt) or bool(re.search(r"\bceramic\b|biolox|alumina|zirconia|oxinium|oxidized\s+zirconium", txt))
    is_constrained_rev = (pc == "KRO") or bool(re.search(
        r"(?<!un)(?<!semi-)(?<!semi )(?<!non-)(?<!non )constrained|\bhinged\b|rotating\s+hinge|"
        r"revision\s+(?:knee|hip|stem|femoral|tibial)|varus[- ]valgus|\bcck\b|\bvvc\b|"
        r"metaphyseal\s+(?:cone|sleeve)",
        txt,
    ))
    is_uncemented_porous = (pc in {"LPH", "MEH", "MBH", "KWA"}) or bool(re.search(
        r"(?<!or )uncemented|cementless|porous|trabecular|hydroxyapatite|calcium\s+phosphate|"
        r"plasma\s+spray|tritanium|gription|3d[- ]print|additive\s+manufactur",
        txt,
    ))
    is_hemi = (pc == "KWY") or bool(re.search(r"hemi[- ]?arthroplasty|bipolar|unipolar|endoprosthesis", txt))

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
        "design_family_child_only": family,
        "hr_arch_child_only": int(is_mom or is_mod_neck or is_dual_mob or is_antiox_pe or is_constrained_rev),
    }


def load_recall_maps():
    """Load complete recall events with initiation, posting, enforcement classification date, and instrument flag."""
    with gzip.open(RAW / "fda_recalls_arth_complete.json.gz", "rt", encoding="utf-8") as f:
        recs = json.load(f)["records"]

    # Enforcement classification dates (report_date) by event number if present
    enf_class_date = {}
    enf_path = RAW / "fda_enforcement_arth_complete.json.gz"
    if enf_path.exists():
        with gzip.open(enf_path, "rt", encoding="utf-8") as f:
            ep = json.load(f)
        erec = ep.get("records", ep) if isinstance(ep, dict) else ep
        for er in (erec or []):
            ev = str(er.get("event_id") or er.get("res_event_number") or "").strip()
            rd = str(er.get("report_date") or "").strip()
            if ev and len(rd) == 8 and rd.isdigit():
                iso = f"{rd[:4]}-{rd[4:6]}-{rd[6:8]}"
                if ev not in enf_class_date or iso < enf_class_date[ev]:
                    enf_class_date[ev] = iso

    k_to_events = defaultdict(list)
    lags = []
    n_with_posted = 0
    n_total_rec = 0
    seen_ev = set()
    n_instr_events = 0
    ev_is_instr = {}

    for r in recs:
        ev_id = str(r.get("res_event_number") or "").strip()
        d_init = str(r.get("event_date_initiated") or "").strip()[:10]
        d_post = str(r.get("event_date_posted") or "").strip()[:10]
        pdesc = str(r.get("product_description") or "")
        is_instr = bool(INSTR_RE.search(pdesc)) and not bool(
            re.search(r"\b(?:femoral\s+(?:stem|component|head)|acetabular\s+(?:cup|shell|liner)|tibial\s+(?:tray|baseplate|insert|bearing)|patellar?\s+(?:component|button)|prosthesis|implant)\b", pdesc, re.I)
        )
        if not ev_id or not d_init:
            continue
        ev_is_instr[ev_id] = ev_is_instr.get(ev_id, True) and is_instr
        if ev_id not in seen_ev:
            seen_ev.add(ev_id)
            n_total_rec += 1
            if d_post and len(d_post) == 10:
                n_with_posted += 1
                try:
                    lag_d = (pd.Timestamp(d_post) - pd.Timestamp(d_init)).days
                    if -30 <= lag_d <= 3650:
                        lags.append(lag_d)
                except Exception:
                    pass
        for x in (r.get("k_numbers") or []):
            kn = str(x).strip().upper()
            if kn.startswith("K") and len(kn) >= 7:
                k_to_events[kn].append({
                    "res_event_number": ev_id,
                    "event_date_initiated": d_init,
                    "event_date_posted": d_post if len(d_post) == 10 else "",
                    "enf_class_date": enf_class_date.get(ev_id, ""),
                    "from_external": False,
                    "is_instr_only": is_instr,
                })

    n_instr_events = sum(1 for v in ev_is_instr.values() if v)

    ext_path = RAW / "fda_external_ancestors_openfda.json.gz"
    if ext_path.exists():
        with gzip.open(ext_path, "rt", encoding="utf-8") as f:
            ext_raw = json.load(f)
        ext_rec_map = ext_raw.get("recalls", {}) if isinstance(ext_raw, dict) else {}
        for kn_ext, ev_list in ext_rec_map.items():
            kn_u = str(kn_ext).strip().upper()
            for r in (ev_list or []):
                ev_id = str(r.get("res_event_number") or "").strip()
                d_init = str(r.get("event_date_initiated") or "").strip()[:10]
                d_post = str(r.get("event_date_posted") or "").strip()[:10]
                pdesc = str(r.get("product_description") or "")
                is_instr = bool(INSTR_RE.search(pdesc)) and not bool(
                    re.search(r"\b(?:femoral\s+(?:stem|component|head)|acetabular\s+(?:cup|shell|liner)|tibial\s+(?:tray|baseplate|insert|bearing)|patellar?\s+(?:component|button)|prosthesis|implant)\b", pdesc, re.I)
                )
                if not ev_id or not d_init:
                    continue
                k_to_events[kn_u].append({
                    "res_event_number": ev_id,
                    "event_date_initiated": d_init,
                    "event_date_posted": d_post if len(d_post) == 10 else "",
                    "enf_class_date": enf_class_date.get(ev_id, ""),
                    "from_external": True,
                    "is_instr_only": is_instr,
                })

    lag_arr = np.asarray(lags, dtype=float)
    lag_stats = {
        "unique_recall_events_total": n_total_rec,
        "unique_recall_events_with_posted_date": n_with_posted,
        "pct_with_posted_date": round(100.0 * n_with_posted / max(n_total_rec, 1), 1),
        "n_lag_computed": int(len(lag_arr)),
        "median_lag_days": round(float(np.median(lag_arr)), 1),
        "iqr_lag_days": [round(float(np.percentile(lag_arr, 25)), 1), round(float(np.percentile(lag_arr, 75)), 1)],
        "p90_lag_days": round(float(np.percentile(lag_arr, 90)), 1),
        "mean_lag_days": round(float(np.mean(lag_arr)), 1),
        "instrument_only_events_n": int(n_instr_events),
    }
    return k_to_events, lag_stats, ev_is_instr


def main():
    df = pd.read_csv(RES / "arthroplasty_devices_analytic.csv", low_memory=False)
    edges = pd.read_csv(RES / "arthroplasty_predicate_edges.csv", low_memory=False)
    r_prev = json.loads((RES / "stage2_r_survival_results.json").read_text(encoding="utf-8"))
    dag_sum = json.loads((RES / "stage1b_dag_summary.json").read_text(encoding="utf-8"))
    mr_prev = json.loads((RES / "master_results.json").read_text(encoding="utf-8"))
    hc_df = pd.read_csv(RES / "us_canada_matched_recalls.csv")

    rs = r_prev["risk_set_audit"]
    assert rs["implant_primary_n"] == 1605
    assert rs["implant_linked_n"] == 1446
    assert rs["baseline_direct_exposed_n"] == 562
    assert rs["linked_recall_devices"] == 326

    # Direct predicate maps: all edges vs explicit K-number edges only
    direct_preds = defaultdict(set)
    direct_preds_konly = defaultdict(set)
    for c, p, mb in zip(edges["citing"].astype(str), edges["predicate"].astype(str), edges["matched_by"].astype(str)):
        cu, pu = c.strip().upper(), p.strip().upper()
        direct_preds[cu].add(pu)
        if "k_number" in mb.lower() or "explicit" in mb.lower() or mb.strip().lower() in {"knum", "direct_k", "k_num", "k"}:
            direct_preds_konly[cu].add(pu)
    print("[EDGES matched_by]:", edges["matched_by"].value_counts().to_dict())

    k_to_events, lag_stats, ev_is_instr = load_recall_maps()

    # Recompute exact child-only design classification
    ch_fam, ch_hr = [], []
    for _, row in df.iterrows():
        res_c = classify_design_child_only(str(row["product_code"]), str(row["device_name"]), str(row["joint"]))
        ch_fam.append(res_c["design_family_child_only"])
        ch_hr.append(res_c["hr_arch_child_only"])
    df["design_family_child_only"] = ch_fam
    df["hr_arch_child_only"] = ch_hr

    # Posting date breakdown + true pre-2007 fallback + strict < vs <= + explicit-K + instrument-excluded recalls
    recon_init_b = []
    strict_post_ed, strict_post_b, strict_post_lt_b = [], [], []
    pre2007_fb_ed, pre2007_fb_b = [], []
    konly_has_link, konly_n_pred, konly_b, konly_ed = [], [], [], []
    noinstr_recalled, noinstr_first_date, noinstr_b, noinstr_ed = [], [], [], []

    n_post_strictly_after = 0
    n_post_missing = 0
    n_post_missing_with_enf_le = 0

    for _, row in df.iterrows():
        kn = str(row["device_id"]).strip().upper()
        ddt = str(row["decision_date"]).strip()[:10]
        own_evs_all = [ev for ev in k_to_events.get(kn, []) if ev["event_date_initiated"] >= ddt]
        own_ev_ids = {ev["res_event_number"] for ev in own_evs_all}
        own_first = str(row.get("first_recall_event_id") or "").strip()
        if own_first and own_first != "nan":
            own_ev_ids.add(own_first.split(".")[0])

        # Instrument-only excluded own recall
        own_noninstr = [ev for ev in own_evs_all if not ev_is_instr.get(ev["res_event_number"], ev["is_instr_only"])]
        if own_noninstr:
            noinstr_recalled.append(1)
            noinstr_first_date.append(min(ev["event_date_initiated"] for ev in own_noninstr))
            own_noninstr_ids = {ev["res_event_number"] for ev in own_noninstr}
        else:
            noinstr_recalled.append(0)
            noinstr_first_date.append("")
            own_noninstr_ids = set()

        preds = direct_preds.get(kn, set())
        preds_k = direct_preds_konly.get(kn, set())
        konly_has_link.append(1 if preds_k else 0)
        konly_n_pred.append(len(preds_k))

        p_init, p_strict, p_pre2007, p_konly, p_noinstr = [], [], [], [], []
        qual_prior_evs = []
        for pr in preds:
            for ev in k_to_events.get(pr, []):
                if ev["event_date_initiated"] < "2002-09-01":
                    continue
                if ev["res_event_number"] in own_ev_ids:
                    continue
                p_init.append(ev["event_date_initiated"])
                if ev["event_date_initiated"] <= ddt:
                    qual_prior_evs.append(ev)
                if ev["event_date_posted"]:
                    p_strict.append(ev["event_date_posted"])
                    p_pre2007.append(ev["event_date_posted"])
                elif ev["event_date_initiated"] < "2007-01-01":
                    # TRUE pre-2007-only fallback!
                    p_pre2007.append(ev["event_date_initiated"])
                if not ev_is_instr.get(ev["res_event_number"], ev["is_instr_only"]) and ev["res_event_number"] not in own_noninstr_ids:
                    p_noinstr.append(ev["event_date_initiated"])
        for pr in preds_k:
            for ev in k_to_events.get(pr, []):
                if ev["event_date_initiated"] < "2002-09-01" or ev["res_event_number"] in own_ev_ids:
                    continue
                p_konly.append(ev["event_date_initiated"])

        ed_i = min(p_init) if p_init else ""
        ed_s = min(p_strict) if p_strict else ""
        ed_p07 = min(p_pre2007) if p_pre2007 else ""
        ed_ko = min(p_konly) if p_konly else ""
        ed_ni = min(p_noinstr) if p_noinstr else ""

        bi = 1 if (ed_i and ed_i <= ddt) else 0
        bs = 1 if (ed_s and ed_s <= ddt) else 0
        bs_lt = 1 if (ed_s and ed_s < ddt) else 0
        bp07 = 1 if (ed_p07 and ed_p07 <= ddt) else 0
        bko = 1 if (ed_ko and ed_ko <= ddt) else 0
        bni = 1 if (ed_ni and ed_ni <= ddt) else 0

        recon_init_b.append(bi)
        strict_post_ed.append(ed_s); strict_post_b.append(bs); strict_post_lt_b.append(bs_lt)
        pre2007_fb_ed.append(ed_p07); pre2007_fb_b.append(bp07)
        konly_ed.append(ed_ko); konly_b.append(bko)
        noinstr_ed.append(ed_ni); noinstr_b.append(bni)

        is_lp = (row["pathway"] == "510(k)" and int(row["is_implant"]) == 1 and "2003-01-01" <= ddt <= "2026-10-28" and int(row["has_predicate_link"]) == 1)
        if is_lp and int(row["baseline_tainted_direct"]) == 1 and bs == 0:
            has_posted_after = any(ev["event_date_posted"] and ev["event_date_posted"] > ddt for ev in qual_prior_evs)
            has_any_posted = any(bool(ev["event_date_posted"]) for ev in qual_prior_evs)
            if has_posted_after and all(bool(ev["event_date_posted"]) for ev in qual_prior_evs):
                n_post_strictly_after += 1
            elif has_posted_after and not any(not ev["event_date_posted"] for ev in qual_prior_evs):
                n_post_strictly_after += 1
            else:
                # Classify exact GPT breakdown: documented posted after vs missing posted date
                if any(not ev["event_date_posted"] for ev in qual_prior_evs):
                    n_post_missing += 1
                    if any(ev["enf_class_date"] and ev["enf_class_date"] <= ddt for ev in qual_prior_evs if not ev["event_date_posted"]):
                        n_post_missing_with_enf_le += 1
                else:
                    n_post_strictly_after += 1

    df["recon_init_baseline"] = recon_init_b
    m_prim_l = (df["pathway"] == "510(k)") & (df["is_implant"] == 1) & (df["decision_date"] >= "2003-01-01") & (df["decision_date"] <= "2026-10-28") & (df["has_predicate_link"] == 1)
    assert int((df.loc[m_prim_l, "recon_init_baseline"] != df.loc[m_prim_l, "baseline_tainted_direct"]).sum()) == 0

    df["earliest_distinct_dir_posted_strict"] = strict_post_ed
    df["baseline_tainted_dir_posted_strict"] = strict_post_b
    df["baseline_tainted_dir_posted_strict_lt"] = strict_post_lt_b
    df["earliest_distinct_dir_posted_pre2007fb"] = pre2007_fb_ed
    df["baseline_tainted_dir_posted_pre2007fb"] = pre2007_fb_b
    df["has_konly_link"] = konly_has_link
    df["n_direct_predicates_konly"] = konly_n_pred
    df["baseline_tainted_dir_konly"] = konly_b
    df["earliest_distinct_dir_konly_date"] = konly_ed
    df["recalled_noninstr"] = noinstr_recalled
    df["first_recall_date_noninstr"] = noinstr_first_date
    df["baseline_tainted_dir_noninstr"] = noinstr_b
    df["earliest_distinct_dir_noninstr_date"] = noinstr_ed

    # Same-day competing-event tie audit (K160342 clinical-priority-on-tie)
    sub_l = df[m_prim_l]
    tied_mask = (sub_l["recalled_any"] == 1) & (sub_l["recalled_high_risk"] == 1) & (sub_l["first_recall_risk_tier"] == "Administrative_Labeling") & (sub_l["first_high_risk_recall_date"].astype(str) == sub_l["first_recall_date"].astype(str))
    n_same_day_tie = int(tied_mask.sum())
    tied_devices = sub_l.loc[tied_mask, "device_id"].tolist()
    n_strictly_later_clin_after_admin = int(((sub_l["recalled_any"] == 1) & (sub_l["recalled_high_risk"] == 1) & (sub_l["first_recall_risk_tier"] == "Administrative_Labeling") & (sub_l["first_high_risk_recall_date"].astype(str) > sub_l["first_recall_date"].astype(str))).sum())
    n_child_fam_changed = int((sub_l["design_family"] != sub_l["design_family_child_only"]).sum())
    n_child_hr_changed = int((sub_l["is_high_risk_bearing_or_design"] != sub_l["hr_arch_child_only"]).sum())

    # Exact 2012-2026 Health Canada audit (excluding 2008 pair)
    hc_2012 = hc_df[hc_df["hc_start_date"].astype(str) >= "2012-01-01"]
    hc_pub_2012 = hc_2012["pub_lag_days_hc_minus_fda"].dropna()

    df.to_csv(RES / "arthroplasty_devices_v32_posted.csv", index=False)

    env = os.environ.copy()
    if os.environ.get("R_LIBS_USER"): env["R_LIBS_USER"] = os.environ["R_LIBS_USER"]
    subprocess.run(["/opt/homebrew/bin/Rscript", str(CODE / "stage2b_v32_sensitivity_and_audit.R")], check=True, env=env)
    sens_r = json.loads((RES / "stage2b_v32_sensitivity_r.json").read_text(encoding="utf-8"))

    # Exact 100-discrepancy posting breakdown
    posting_breakdown = {
        "initiation_exposed_n": 562,
        "strict_posted_le_clearance_n": int(sub_l["baseline_tainted_dir_posted_strict"].sum()),
        "strict_posted_lt_clearance_n": int(sub_l["baseline_tainted_dir_posted_strict_lt"].sum()),
        "true_pre2007_fallback_n": int(sub_l["baseline_tainted_dir_posted_pre2007fb"].sum()),
        "discrepancy_total_n": 562 - int(sub_l["baseline_tainted_dir_posted_strict"].sum()),
        "documented_posted_strictly_after_clearance_n": n_post_strictly_after,
        "missing_posted_date_for_qualifying_prior_recall_n": n_post_missing,
        "missing_posted_with_enforcement_class_le_clearance_n": n_post_missing_with_enf_le,
    }

    combined = {
        "schema_version": "3.2.1",
        "fda_posting_lag_audit": lag_stats,
        "posting_visibility_breakdown": posting_breakdown,
        "same_day_competing_tie_audit": {
            "stored_clinical_first_n": 214,
            "stored_admin_first_n": 112,
            "stored_ever_high_risk_after_admin_first_n": 29,
            "same_day_tie_n": n_same_day_tie,
            "same_day_tie_devices": tied_devices,
            "strictly_later_clinical_after_admin_n": n_strictly_later_clin_after_admin,
            "clinical_priority_on_tie_clinical_first_n": 214 + n_same_day_tie,
            "clinical_priority_on_tie_admin_first_n": 112 - n_same_day_tie,
            "clinical_priority_on_tie_subsequent_clinical_n": n_strictly_later_clin_after_admin,
        },
        "child_name_only_architecture_audit": {
            "linked_design_family_changed_n": n_child_fam_changed,
            "linked_binary_hr_arch_changed_n": n_child_hr_changed,
        },
        "health_canada_2012_2026_restricted": {
            "n_pairs": int(len(hc_2012)),
            "n_pub_lag_pairs": int(len(hc_pub_2012)),
            "median_pub_lag_days": round(float(hc_pub_2012.median()), 1) if len(hc_pub_2012) else None,
        },
        "r_sensitivity_models": sens_r,
    }
    (RES / "stage2b_v32_sensitivity.json").write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")

    # Rebuild COMPLETE, un-truncated stats_ledger.json covering EVERY manuscript number!
    pcm = r_prev["predicate_cascade_models"]
    cif = r_prev["competing_risks_fine_gray"]
    lta = r_prev["left_truncation_audit"]
    arch = r_prev["architecture_and_pathway"]
    sm_c = pd.read_csv(RES / "curve_sm_direct_clean.csv")
    sm_t = pd.read_csv(RES / "curve_sm_direct_tainted.csv")
    def sm_at(dfc, yr):
        s = dfc[dfc["time"] <= yr]
        return round(float(s["cum_inc"].iloc[-1]) * 100.0, 2) if len(s) else None

    ledger = {
        "article_id": "A25",
        "version": "final",
        "revision_round": "Round-1-Sealed",
        "target_journal_option_a": "unspecified",
        "cohort_flow_exact": {
            "total_core_10code_ge2003_510k": 1658,
            "excluded_post_censor_gt_20261028": 7,
            "window_on_or_before_censor": 1651,
            "excluded_non_implant_instruments_trials": 46,
            "implant_primary_510k_n": 1605,
            "pma_original_n": 18,
            "combined_510k_plus_pma_n": 1623,
            "summary_510k_subset_n": 1577,
            "linked_510k_n": 1446,
            "linked_pct_of_all_510k": round(100.0 * 1446 / 1605, 1),
            "linked_pct_of_summary_510k": round(100.0 * 1446 / 1577, 1),
            "unique_applicants_all_1605": 162,
            "unique_applicants_linked_1446": 151,
            "core_10_product_codes": {"hip": ["JDI", "LPH", "MEH", "LZO", "KWA", "KWY"], "knee": ["JWH", "MBH", "OIY", "KRO"]},
        },
        "risk_set_audit": rs,
        "co_primary_estimands": {
            "procurement_risk_clearance_baseline": pcm["baseline_dir_2003"],
            "procurement_mature_2012": pcm["baseline_dir_2012_mature"],
            "procurement_modern_2015": pcm["baseline_dir_2015_modern"],
            "surveillance_risk_ag_applicant_clustered": pcm["ag_dir_primary"],
            "surveillance_risk_ag_model_based": pcm["ag_dir_model_based"],
            "surveillance_risk_ag_applicant_no_lineage": pcm["ag_dir_applicant_cluster_no_lineage"],
            "surveillance_risk_ag_within_applicant": pcm["ag_dir_within_applicant"],
            "surveillance_risk_ag_shared_event_cluster": pcm["ag_dir_shared_recall_event_cluster"],
            "surveillance_risk_ag_product_code_strata": pcm["ag_dir_product_code_strata"],
            "cause_specific_clinical_first": pcm["ag_dir_high_risk_outcome"],
            "cause_specific_ever_clinical": pcm["ag_dir_ever_high_risk_ignoring_competing"],
            "cause_specific_admin_first": pcm["ag_dir_admin_first_outcome"],
            "unlinked_vs_linked_audit": pcm["unlinked_missingness_audit"],
            "zph_primary": pcm["zph_primary"],
        },
        "simon_makuch_trajectories": {
            "tainted_5yr_pct": sm_at(sm_t, 5.0),
            "clean_5yr_pct": sm_at(sm_c, 5.0),
            "tainted_10yr_pct": sm_at(sm_t, 10.0),
            "clean_10yr_pct": sm_at(sm_c, 10.0),
        },
        "competing_risks_combined_1623": {
            "status_counts_ge2003": cif["status_counts_ge2003"],
            "cif_overall_high_risk": cif["cif_overall_high_risk"],
            "cif_overall_admin": cif["cif_overall_admin"],
            "cif_hip_high_risk": cif["cif_hip_high_risk"],
            "cif_knee_high_risk": cif["cif_knee_high_risk"],
            "gray_test_joint_high_risk_p": cif["gray_test_joint_high_risk_p"],
        },
        "competing_risks_510k_only_1605": sens_r["cif_510k_only_1605"],
        "competing_risks_linked_1446": sens_r["cif_linked_1446"],
        "same_day_competing_tie_audit": combined["same_day_competing_tie_audit"],
        "architecture_and_pathway": {
            "cox_design_families": arch["cox_design_families"],
            "cox_indicators_any": arch["cox_indicators_any"],
            "within_knee_uncemented_vs_cemented": sens_r["within_knee_uncemented_vs_cemented"],
            "child_name_only_audit": combined["child_name_only_architecture_audit"],
        },
        "primary_km": {
            "all_510k": lta["primary_ge2003_km"],
            "hip": lta["primary_hip_km"],
            "knee": lta["primary_knee_km"],
            "naive_alltime": lta["naive_alltime_km_immortal_biased"],
            "delayed_entry_alltime": lta.get("delayed_entry_alltime_km"),
            "hip_vs_knee_logrank_p": lta["hip_vs_knee_logrank_p"],
            "cluster_aware_10yr_km_ci": sens_r["cluster_aware_10yr_km_ci"],
        },
        "sensitivity_lag_visibility_and_scope": {
            "ag_dir_lag30": pcm["ag_dir_lag30"],
            "ag_dir_lag180": pcm["ag_dir_lag180"],
            "fda_posting_lag_audit": lag_stats,
            "posting_visibility_breakdown": posting_breakdown,
            "r_sensitivity_models": sens_r,
        },
        "pdf_concordance_17": dag_sum["concordance_audit_local_pdfs"],
        "cross_border_us_canada": mr_prev.get("cross_border_us_canada", {}),
        "health_canada_2012_2026_restricted": combined["health_canada_2012_2026_restricted"],
        "displays": {"main_figures": 3, "main_tables": 2, "total_main_displays": 5, "supp_figures": 2, "supp_tables": 6},
    }
    (BASE / "_WORK/stats_ledger.json").write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[A25 ROUND-1 SENSITIVITY + FULL LEDGER OK]")
    print("Posting breakdown:", json.dumps(posting_breakdown))
    print("Tie audit:", json.dumps(combined["same_day_competing_tie_audit"]))
    print("Child-only arch audit:", json.dumps(combined["child_name_only_architecture_audit"]))
    print("Simon-Makuch:", json.dumps(ledger["simon_makuch_trajectories"]))
    print("HC 2012-2026:", json.dumps(combined["health_canada_2012_2026_restricted"]))
    print("R sensitivities:", json.dumps(sens_r, indent=2))


if __name__ == "__main__":
    main()

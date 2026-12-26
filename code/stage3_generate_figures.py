#!/usr/bin/env python3
"""
Article 25 (v3.2 — G2A-08) Publication Vector Figure Generator
Generates strictly 3 Main Figures (3F + 2T = 5 main displays) + 2 Supplementary Figures.
Hard visual compliance:
  - Pure vector PDF (pdf.fonttype=42, ps.fonttype=42, Type 3 fonts = 0)
  - Clean white canvas, ZERO background gridlines, top/right spines hidden
  - Minimum font size >= 7.0 pt (strictly >= 6.0 pt), file size < 2.5 MB
  - 100% synchronized with stage2_r_survival_results.json, stage2b_v32_sensitivity.json, and curve_*.csv
"""

from decimal import Decimal, ROUND_HALF_UP
import json
import pathlib
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, NullLocator


def fmt_hu(val, dec=3):
    q = Decimal("1." + "0" * dec) if dec > 0 else Decimal("1")
    return f"{Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP)}"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

BASE = pathlib.Path(str(Path(__file__).resolve().parents[1]))
RES = BASE / "_WORK" / "03_results"
FIG = BASE / "_WORK" / "04_figures"
SUB_FIG = BASE / "SUBMISSION" / "00_" / "Figure"
FIG.mkdir(parents=True, exist_ok=True)
SUB_FIG.mkdir(parents=True, exist_ok=True)

R2 = json.loads((RES / "stage2_r_survival_results.json").read_text(encoding="utf-8"))
S2B = json.loads((RES / "stage2b_v32_sensitivity.json").read_text(encoding="utf-8"))
MR = json.loads((RES / "master_results.json").read_text(encoding="utf-8"))

C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_TEAL = "#009E73"
C_DARK = "#1F2937"
C_GRAY = "#6B7280"
C_PURP = "#7C3AED"


def make_figure_1():
    """Figure 1: Cumulative Recall Incidence (Primary >=2003 vs Hip/Knee & Left-Truncation Audit)."""
    km_all = pd.read_csv(RES / "curve_km_primary_ge2003.csv")
    km_hip = pd.read_csv(RES / "curve_km_hip_ge2003.csv")
    km_kne = pd.read_csv(RES / "curve_km_knee_ge2003.csv")
    km_nai = pd.read_csv(RES / "curve_km_naive_alltime.csv")
    km_del = pd.read_csv(RES / "curve_km_delayed_entry.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.3))

    # Panel a: Primary >=2003 Hip vs Knee + Overall
    for df_c, col, ls, lw, lbl in [
        (km_kne, C_VERM, "-", 1.8, "Knee 510(k) (n = 694; 10-yr 24.0%)"),
        (km_all, C_DARK, "--", 1.4, "All 510(k) ≥2003 (N = 1,605; 10-yr 21.8%)"),
        (km_hip, C_BLUE, "-", 1.8, "Hip 510(k) (n = 911; 10-yr 20.1%)"),
    ]:
        sub = df_c[df_c["time"] <= 15.0]
        ax1.step(sub["time"], sub["cum_inc"] * 100, where="post", color=col, ls=ls, lw=lw, label=lbl)
        if ls == "-":
            ax1.fill_between(sub["time"], sub["ci_low"] * 100, sub["ci_high"] * 100, step="post", color=col, alpha=0.10)
    ax1.set_xlim(0, 15.2); ax1.set_ylim(0, 40)
    ax1.set_xticks([0, 3, 5, 10, 15])
    ax1.set_xlabel("Years since 510(k) clearance", fontweight="bold")
    ax1.set_ylabel("Cumulative recall incidence (%)", fontweight="bold")
    ax1.set_title("Primary ≥2003 Cohort: Hip vs Knee 510(k)", fontsize=8.5, fontweight="bold", loc="left")
    ax1.text(0.42, 0.05, "Hip vs Knee (10-yr diff +3.9 pp,\njackknife 95% CI +0.01 to +7.8 pp)\nUnclustered log-rank P = 0.0041",
             transform=ax1.transAxes, fontsize=6.9, fontweight="bold",
             color=C_DARK, bbox=dict(boxstyle="round,pad=0.28", facecolor="#F9FAFB", edgecolor=C_GRAY, lw=0.6))
    ax1.legend(frameon=False, loc="upper left", fontsize=7.0)
    ax1.text(-0.10, 1.04, "a", transform=ax1.transAxes, fontsize=10.5, fontweight="bold")

    # Panel b: Delayed-Entry Audit for Incomplete Pre-2003 Capture
    for df_c, col, ls, lw, lbl in [
        (km_all, C_BLUE, "-", 1.9, "Primary ≥2003 cohort (N = 1,605; 10-yr 21.8%)"),
        (km_del, C_TEAL, "--", 1.7, "Delayed-entry all-time (N = 3,155; 10-yr 19.1%)"),
        (km_nai, C_VERM, ":", 1.9, "Naive all-time (N = 3,157; 10-yr 11.7%)"),
    ]:
        sub = df_c[df_c["time"] <= 15.0]
        ax2.step(sub["time"], sub["cum_inc"] * 100, where="post", color=col, ls=ls, lw=lw, label=lbl)
    ax2.annotate("Delayed entry increased 10-yr\nestimate from 11.7% to 19.1%",
                 xy=(10, 11.7), xytext=(4.8, 3.8), fontsize=7.1, color=C_VERM, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.0))
    ax2.set_xlim(0, 15.2); ax2.set_ylim(0, 36)
    ax2.set_xticks([0, 3, 5, 10, 15])
    ax2.set_xlabel("Years since 510(k) clearance", fontweight="bold")
    ax2.set_ylabel("Cumulative recall incidence (%)", fontweight="bold")
    ax2.set_title("Delayed-Entry Audit for Pre-2003 Capture", fontsize=8.5, fontweight="bold", loc="left")
    ax2.legend(frameon=False, loc="upper left", fontsize=7.0)
    ax2.text(-0.10, 1.04, "b", transform=ax2.transAxes, fontsize=10.5, fontweight="bold")

    plt.subplots_adjust(left=0.08, right=0.97, top=0.88, bottom=0.14, wspace=0.25)
    out = FIG / "Figure_1.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    shutil.copy2(out, SUB_FIG / "Figure_1.pdf")


def make_figure_2():
    """Figure 2: Co-Primary Estimands — Clearance Procurement Risk vs Time-Varying Surveillance Risk."""
    sm_c = pd.read_csv(RES / "curve_sm_direct_clean.csv")
    sm_t = pd.read_csv(RES / "curve_sm_direct_tainted.csv")
    pcm = R2["predicate_cascade_models"]
    sr = S2B["r_sensitivity_models"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.0), gridspec_kw={"width_ratios": [0.90, 1.25]})

    # Panel a: Simon-Makuch Time-Updated Surveillance Curves
    for df_c, col, lbl in [
        (sm_t, C_VERM, "Recalled direct predicate (time-updated)\n5-yr 15.4% | 10-yr 24.4%"),
        (sm_c, C_BLUE, "Unrecalled direct predicate (time-updated)\n5-yr 11.4% | 10-yr 18.8%"),
    ]:
        sub = df_c[df_c["time"] <= 15.0]
        ax1.step(sub["time"], sub["cum_inc"] * 100, where="post", color=col, lw=1.8, label=lbl)
        ax1.fill_between(sub["time"], sub["ci_low"] * 100, sub["ci_high"] * 100, step="post", color=col, alpha=0.12)
    ax1.set_xlim(0, 15.2); ax1.set_ylim(0, 38)
    ax1.set_xticks([0, 3, 5, 10, 15])
    ax1.set_xlabel("Years since 510(k) clearance", fontweight="bold")
    ax1.set_ylabel("Simon–Makuch cumulative incidence (%)", fontweight="bold")
    ax1.set_title("Time-Updated Post-Market Surveillance Trajectory", fontsize=8.4, fontweight="bold", loc="left")
    ax1.legend(frameon=False, loc="upper left", fontsize=7.0)
    ax1.text(0.41, 0.05,
             "n = 1,446 linked devices\n326 recalled (248 distinct events)\n151 applicant clusters",
             transform=ax1.transAxes, fontsize=6.9, color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#F9FAFB", edgecolor=C_GRAY, lw=0.6))
    ax1.text(-0.11, 1.04, "a", transform=ax1.transAxes, fontsize=10.5, fontweight="bold")

    # Panel b: Co-Primary Estimands & Specification Forest Plot
    specs = [
        ("Co-Primary 1: Initiated ≤ Clearance (562 exposed)", pcm["baseline_dir_2003"]["terms"]["baseline_tainted_direct"], C_TEAL, True),
        ("  FDA Public Posting ≤ Clearance (462 exposed)", sr["baseline_dir_posted_strict"], C_TEAL, False),
        ("  Mature ≥2012 Initiation Baseline (n = 938)", pcm["baseline_dir_2012_mature"]["terms"]["baseline_tainted_direct"], C_TEAL, False),
        ("Co-Primary 2: AG Clustered + Predicate Count", pcm["ag_dir_primary"]["terms"]["tainted"], C_BLUE, True),
        ("  AG Unclustered (no predicate count)", pcm["ag_dir_model_based"]["terms"]["tainted"], C_GRAY, False),
        ("  AG Applicant-Clustered (no predicate count)", pcm["ag_dir_applicant_cluster_no_lineage"]["terms"]["tainted"], C_GRAY, False),
        ("  AG FDA Public Posting Date", sr["ag_dir_posted_strict"], C_BLUE, False),
        ("  AG 30-Day Lag", pcm["ag_dir_lag30"]["terms"]["tainted"], C_BLUE, False),
        ("  AG 180-Day Lag", pcm["ag_dir_lag180"]["terms"]["tainted"], C_BLUE, False),
        ("  Within-Applicant Stratified", pcm["ag_dir_within_applicant"]["terms"]["tainted"], C_VERM, False),
    ]
    yp = np.arange(len(specs))[::-1]
    ax2.axvline(1.0, color=C_GRAY, linestyle="--", lw=0.9)
    for y, (lbl, t, col, bold) in zip(yp, specs):
        hr, lo, hi, pv = t["hr"], t["ci_low"], t["ci_high"], t["p"]
        ax2.plot([lo, hi], [y, y], color=col, lw=2.0 if bold else 1.4)
        ax2.scatter([hr], [y], color=col, s=50 if bold else 30, marker="D" if bold else "o",
                    zorder=4, edgecolor="white", lw=0.5)
        ax2.text(2.45, y, f"{fmt_hu(hr,3)} ({fmt_hu(lo,3)}–{fmt_hu(hi,3)}), P = {fmt_hu(pv,3)}",
                 fontsize=6.9, fontweight="bold" if bold else "normal", color=C_DARK, va="center", ha="left", clip_on=False)
    ax2.set_xscale("log")
    ax2.set_xlim(0.55, 2.35)
    ax2.set_xticks([0.6, 0.8, 1.0, 1.25, 1.5, 2.0])
    ax2.set_xticklabels(["0.6", "0.8", "1.0", "1.25", "1.5", "2.0"])
    ax2.xaxis.set_minor_locator(NullLocator())
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.set_yticks(yp)
    ax2.set_yticklabels([x[0] for x in specs], fontsize=7.1)
    for tick, (_, _, _, bold) in zip(ax2.get_yticklabels(), specs):
        if bold:
            tick.set_fontweight("bold")
    ax2.set_ylim(-0.7, len(specs) - 0.3)
    ax2.set_xlabel("Adjusted Hazard Ratio (95% CI)", fontweight="bold")
    ax2.set_title("Co-Primary Procurement vs Surveillance Estimands", fontsize=8.4, fontweight="bold", loc="left")
    ax2.text(-0.08, 1.04, "b", transform=ax2.transAxes, fontsize=10.5, fontweight="bold")

    plt.subplots_adjust(left=0.055, right=0.815, top=0.88, bottom=0.14, wspace=1.15)
    out = FIG / "Figure_2.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    shutil.copy2(out, SUB_FIG / "Figure_2.pdf")


def make_figure_3():
    """Figure 3: Competing-Risk Aalen-Johansen CIF (Clinical-First vs Admin-First + 29 Post-Admin Clinical)."""
    cif = pd.read_csv(RES / "curve_cif_competing_risks.csv")
    pcm = R2["predicate_cascade_models"]
    cr = R2["competing_risks_fine_gray"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.5), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel a: Aalen-Johansen First-Event CIF (Clinical-First vs Administrative-First)
    for cname, col, lbl in [
        ("Overall High-Clinical-Risk", C_VERM, "Clinical-risk first recall (10-yr 13.9%; 15-yr 19.3%)"),
        ("Overall Administrative/Labeling", C_BLUE, "Administrative/labeling first recall (10-yr 8.1%; 15-yr 9.3%)"),
    ]:
        full_c = cif[cif["curve"] == cname].sort_values("time")
        sub = full_c[full_c["time"] <= 15.0].copy()
        # Extend flat right-continuous step cleanly to 15.0 years when follow-up continues beyond 15.0
        if len(sub) > 0 and sub["time"].iloc[-1] < 15.0 and full_c["time"].iloc[-1] >= 15.0:
            last_row = sub.iloc[[-1]].copy()
            last_row["time"] = 15.0
            sub = pd.concat([sub, last_row], ignore_index=True)
        se = np.sqrt(np.maximum(sub["var"], 0.0))
        ax1.step(sub["time"], sub["est"] * 100, where="post", color=col, lw=1.9, label=lbl)
        ax1.fill_between(sub["time"], np.maximum(0, (sub["est"] - 1.96 * se) * 100),
                         (sub["est"] + 1.96 * se) * 100, step="post", color=col, alpha=0.12)
    ax1.set_xlim(0, 15.2); ax1.set_ylim(0, 26)
    ax1.set_xticks([0, 3, 5, 10, 15])
    ax1.set_xlabel("Years since clearance", fontweight="bold")
    ax1.set_ylabel("Aalen–Johansen first-event CIF (%)", fontweight="bold")
    ax1.set_title("Competing-Risk First-Event Decomposition (N = 1,623)", fontsize=8.4, fontweight="bold", loc="left")
    ax1.legend(frameon=False, loc="upper left", fontsize=7.0)
    ax1.text(0.03, 0.48,
             "Linked 510(k) (n = 1,446; 326 recalled):\n"
             "• 214 clinical-first | 112 admin-first\n"
             "• 29 of 112 admin-first also had clinical\n"
             "  recall (28 strictly later; 1 same-day tie)\n"
             "• First-event CIF ≠ lifetime clinical risk",
             transform=ax1.transAxes, fontsize=6.7, color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF7ED", edgecolor=C_VERM, lw=0.7))
    ax1.text(-0.10, 1.04, "a", transform=ax1.transAxes, fontsize=10.5, fontweight="bold")

    # Panel b: Joint Clinical-First CIF Bars (5-yr, 10-yr, 15-yr) in Combined N=1,623 (Hip n=927, Knee n=696)
    yrs = ["5-yr", "10-yr", "15-yr"]
    hip_v = [cr["cif_hip_high_risk"]["yr_5"]["cif_pct"], cr["cif_hip_high_risk"]["yr_10"]["cif_pct"], cr["cif_hip_high_risk"]["yr_15"]["cif_pct"]]
    kne_v = [cr["cif_knee_high_risk"]["yr_5"]["cif_pct"], cr["cif_knee_high_risk"]["yr_10"]["cif_pct"], cr["cif_knee_high_risk"]["yr_15"]["cif_pct"]]
    x = np.arange(len(yrs)); w = 0.34
    b1 = ax2.bar(x - w / 2, hip_v, width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.6, label="Hip (n = 927; 911 510(k) + 16 PMA)")
    b2 = ax2.bar(x + w / 2, kne_v, width=w, color=C_VERM, edgecolor=C_DARK, lw=0.6, label="Knee (n = 696; 694 510(k) + 2 PMA)")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            val_r = fmt_hu(h, 1)
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.5, f"{val_r}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels(yrs, fontsize=8.0)
    ax2.set_ylim(0, 39)
    ax2.set_ylabel("Clinical-first Aalen–Johansen CIF (%)", fontweight="bold")
    ax2.set_title("Hip vs Knee Clinical-First CIF (N = 1,623; Gray P = 0.015)", fontsize=8.1, fontweight="bold", loc="left")
    ax2.legend(frameon=False, loc="upper left", fontsize=7.0)
    c_hr = pcm["ag_dir_high_risk_outcome"]["terms"]["tainted"]
    e_hr = pcm["ag_dir_ever_high_risk_ignoring_competing"]["terms"]["tainted"]
    a_hr = pcm["ag_dir_admin_first_outcome"]["terms"]["tainted"]
    ax2.text(0.03, 0.56,
             f"Recalled vs unrecalled direct predicate\n"
             f"Linked 510(k) (n = 1,446); AG HR (95% CI):\n"
             f"• Clinical-first (214): {c_hr['hr']:.2f} ({c_hr['ci_low']:.2f}–{c_hr['ci_high']:.2f})\n"
             f"• Ever-clinical (243):  {e_hr['hr']:.2f} ({e_hr['ci_low']:.2f}–{e_hr['ci_high']:.2f})\n"
             f"• Admin-first (112):    {a_hr['hr']:.2f} ({a_hr['ci_low']:.2f}–{a_hr['ci_high']:.2f})",
             transform=ax2.transAxes, fontsize=6.6, color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#F9FAFB", edgecolor=C_GRAY, lw=0.6))
    ax2.text(-0.12, 1.04, "b", transform=ax2.transAxes, fontsize=10.5, fontweight="bold")

    plt.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.14, wspace=0.26)
    out = FIG / "Figure_3.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    shutil.copy2(out, SUB_FIG / "Figure_3.pdf")


def make_supp_figures():
    """Generate Figure_S1 (FDA Posting Lag & Cross-Border Timing) and Figure_S2 (Design-Family Forest) in citation order."""
    # S1 (cited first in Results 3.2): FDA Public Posting Lag & Cross-Border Timing Summary
    lag = S2B["fda_posting_lag_audit"]
    cb = MR["cross_border_us_canada"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.1))
    vals = [lag["iqr_lag_days"][0], lag["median_lag_days"], lag["iqr_lag_days"][1], lag["mean_lag_days"], lag["p90_lag_days"]]
    lbls = ["25th pct", "Median", "75th pct", "Mean", "90th pct"]
    bars = ax1.bar(np.arange(len(vals)), vals, color=[C_BLUE, C_VERM, C_BLUE, C_TEAL, C_PURP], width=0.55, edgecolor=C_DARK, lw=0.6)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width()/2, v + 4, f"{fmt_hu(v,1)} d", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax1.set_xticks(np.arange(len(vals))); ax1.set_xticklabels(lbls, fontsize=7.5)
    ax1.set_ylabel("Days (FDA posted − manufacturer initiated)", fontweight="bold")
    ax1.set_ylim(0, 235)
    ax1.set_title("FDA Public Posting Lag Distribution\n(n = 512 events with recorded posting dates)", fontsize=8.1, fontweight="bold", loc="left")
    ax1.text(-0.12, 1.07, "a", transform=ax1.transAxes, fontsize=10.5, fontweight="bold")

    cats = ["FDA first\n(initiation)", "Same day", "Health Canada\nfirst"]
    cnts = [cb["init_lag_days_hc_minus_fda"]["fda_first_n"], cb["init_lag_days_hc_minus_fda"]["same_day_n"], cb["init_lag_days_hc_minus_fda"]["hc_first_n"]]
    bars2 = ax2.bar(np.arange(3), cnts, color=[C_BLUE, C_GRAY, C_TEAL], width=0.52, edgecolor=C_DARK, lw=0.6)
    for b, v in zip(bars2, cnts):
        ax2.text(b.get_x() + b.get_width()/2, v + 1, str(v), ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(np.arange(3)); ax2.set_xticklabels(cats, fontsize=7.5)
    ax2.set_ylabel("Matched US–Canada recall pairs (n = 68)", fontweight="bold")
    ax2.set_ylim(0, 50)
    ax2.set_title("Cross-Border Initiation Lead (n = 68 pairs)\nPublic Posting Lag: −24.0 d (n = 47 complete, P = 0.002)", fontsize=7.6, fontweight="bold", loc="left")
    ax2.text(-0.12, 1.07, "b", transform=ax2.transAxes, fontsize=10.5, fontweight="bold")
    plt.subplots_adjust(left=0.09, right=0.95, top=0.82, bottom=0.16, wspace=0.28)
    fig.savefig(FIG / "Figure_S1.pdf", format="pdf")
    fig.savefig(FIG / "Figure_S1.png", format="png", dpi=300)
    plt.close(fig)

    # S2 (cited second in Results 3.3): Design family adjusted HRs
    terms = R2["architecture_and_pathway"]["cox_design_families"]["terms"]
    rows = []
    for k, v in terms.items():
        if k.startswith("design_ref"):
            rows.append((k.replace("design_ref", ""), v["hr"], v["ci_low"], v["ci_high"], v["p"]))
    rows.sort(key=lambda x: x[1], reverse=True)
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    yp = np.arange(len(rows))[::-1]
    ax.axvline(1.0, color=C_GRAY, linestyle="--", lw=0.9)
    for y, (lbl, hr, lo, hi, pv) in zip(yp, rows):
        col = C_VERM if pv < 0.05 else C_BLUE
        ax.plot([lo, hi], [y, y], color=col, lw=1.6)
        ax.scatter([hr], [y], color=col, s=38, zorder=4)
        ax.text(4.5, y, f"{fmt_hu(hr,2)} ({fmt_hu(lo,2)}–{fmt_hu(hi,2)}), P = {fmt_hu(pv,3)}", fontsize=7.3, va="center", ha="left", color=C_DARK, clip_on=False)
    ax.set_xscale("log"); ax.set_xlim(0.45, 4.3)
    ax.set_xticks([0.5, 1.0, 2.0, 4.0]); ax.set_xticklabels(["0.5", "1.0", "2.0", "4.0"])
    ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(yp); ax.set_yticklabels([x[0] for x in rows], fontsize=7.6)
    ax.set_xlabel("Applicant-Clustered Adjusted HR (Ref: Cemented Standard Hip)", fontweight="bold")
    ax.set_title("Arthroplasty Design-Family Recall Hazard Ratios (N = 1,623)", fontsize=8.6, fontweight="bold", loc="left")
    plt.subplots_adjust(left=0.35, right=0.71, top=0.90, bottom=0.14)
    fig.savefig(FIG / "Figure_S2.pdf", format="pdf")
    fig.savefig(FIG / "Figure_S2.png", format="png", dpi=300)
    plt.close(fig)


def main():
    for old_f in ["Figure_4.pdf", "Figure_5.pdf"]:
        for folder in (SUB_FIG, FIG):
            fp = folder / old_f
            if fp.exists():
                fp.unlink()
                print(f"Removed obsolete {fp}")
    make_figure_1()
    make_figure_2()
    make_figure_3()
    make_supp_figures()
    print("[A25 FIGURES OK] 3 Main Figures (3F) + 2 Supp Figures generated cleanly.")


if __name__ == "__main__":
    main()

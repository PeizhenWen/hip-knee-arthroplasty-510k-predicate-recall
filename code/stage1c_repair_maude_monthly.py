#!/usr/bin/env python3
"""Rebuild landmark MAUDE lead times from one complete count per month.

The original date_received histograms return only the most frequent dates, so
pre-recall totals can fall below the injury-or-death count. Monthly totals are
not truncated. Alarms are accepted only when the preceding 12 months were
actually queried.
"""
import datetime
import importlib.util
import json
import pathlib
import time

import pandas as pd

ARTICLE_DIR = pathlib.Path(__file__).resolve().parents[2]
CODE = pathlib.Path(__file__).resolve().parent
RES = ARTICLE_DIR / "_WORK" / "03_results"
OUT = RES / "maude_cascade_monthly_repaired.json"

spec = importlib.util.spec_from_file_location(
    "stage1c", CODE / "stage1c_pull_maude_signals.py"
)
s1c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s1c)


def month_total(search: str, month: pd.Period) -> int:
    start = month.start_time.strftime("%Y%m%d")
    end = month.end_time.strftime("%Y%m%d")
    q = f"{search}+AND+date_received:[{start}+TO+{end}]"
    val = s1c.q_get(q)
    time.sleep(0.22)
    return int(val or 0)


def pull_span(search: str, start: pd.Period, end: pd.Period) -> dict:
    out = {}
    for month in pd.period_range(start, end, freq="M"):
        out[str(month)] = month_total(search, month)
    return out


def metrics_from_monthly(monthly: dict, recall_date: str) -> dict:
    m0 = pd.Period(recall_date[:7], freq="M")
    series = {pd.Period(k, freq="M"): int(v) for k, v in monthly.items()}

    def alarm_for(rule: str):
        for m in pd.period_range(m0 - 60, m0 - 1, freq="M"):
            window = list(pd.period_range(m - 2, m, freq="M"))
            base = list(pd.period_range(m - 14, m - 3, freq="M"))
            if any(x not in series for x in window + base):
                continue
            r3 = float(sum(series[x] for x in window))
            base_3m = float(sum(series[x] for x in base) / 12.0 * 3.0)
            if rule == "primary":
                hit = (r3 >= 10 and base_3m > 0 and r3 >= 2.0 * base_3m) or (base_3m == 0 and r3 >= 15)
            else:
                hit = r3 >= 25
            if hit:
                return m
        return None

    alarm = alarm_for("primary")
    alarm_strict = alarm_for("strict25")
    pre5 = [m for m in pd.period_range(m0 - 60, m0 - 1, freq="M") if m in series]
    pre12 = [m for m in pd.period_range(m0 - 12, m0 - 1, freq="M") if m in series]
    post12 = [m for m in pd.period_range(m0 + 1, m0 + 12, freq="M") if m in series]
    post36 = [m for m in pd.period_range(m0 + 1, m0 + 36, freq="M") if m in series]
    pre5_n = int(sum(series[m] for m in pre5))
    pre12_n = int(sum(series[m] for m in pre12))
    post12_n = int(sum(series[m] for m in post12))
    echo = round(post12_n / pre12_n, 2) if pre12_n > 0 else None
    return {
        "total_reports_window": int(sum(series.values())),
        "pre_recall_total_5yr": pre5_n,
        "pre_recall_12m": pre12_n,
        "post_recall_12m": post12_n,
        "post_recall_36m": int(sum(series[m] for m in post36)),
        "lead_time_months_primary": int((m0 - alarm).n) if alarm is not None else None,
        "alarm_month_primary": str(alarm) if alarm is not None else None,
        "lead_time_months_strict25": int((m0 - alarm_strict).n) if alarm_strict is not None else None,
        "alarm_month_strict25": str(alarm_strict) if alarm_strict is not None else None,
        "echo_ratio_12m": echo,
        "baseline_complete": True,
        "monthly_series": {str(k): int(v) for k, v in series.items()},
    }


def background_alarm_rate(monthly: dict) -> dict:
    series = {pd.Period(k, freq="M"): int(v) for k, v in monthly.items()}
    months = sorted(series)
    if len(months) < 20:
        return {"months_evaluated": 0, "months_meeting_rule": 0, "alarm_episodes": 0}
    evaluated = 0
    hits = 0
    episodes = 0
    prev = False
    for m in months:
        window = list(pd.period_range(m - 2, m, freq="M"))
        base = list(pd.period_range(m - 14, m - 3, freq="M"))
        if any(x not in series for x in window + base):
            prev = False
            continue
        evaluated += 1
        r3 = float(sum(series[x] for x in window))
        base_3m = float(sum(series[x] for x in base) / 12.0 * 3.0)
        hit = (r3 >= 10 and base_3m > 0 and r3 >= 2.0 * base_3m) or (base_3m == 0 and r3 >= 15)
        hits += int(hit)
        if hit and not prev:
            episodes += 1
        prev = hit
    return {
        "months_evaluated": evaluated,
        "months_meeting_rule": hits,
        "alarm_episodes": episodes,
        "pct_months_meeting_rule": round(100.0 * hits / evaluated, 2) if evaluated else None,
    }


def main():
    cascades = []
    for cas in s1c.LANDMARK_CASCADES:
        m0 = pd.Period(cas["recall_date"][:7], freq="M")
        search = f"{cas['product_code_q']}+AND+{cas['brand_q']}"
        print(f"[MAUDE repair] {cas['id']}", flush=True)
        monthly = pull_span(search, m0 - 74, min(m0 + 36, pd.Period("2026-10", freq="M")))
        metrics = metrics_from_monthly(monthly, cas["recall_date"])
        # Align the injury count with the completed pre-recall months, not the partial recall month.
        pre_end = (m0 - 1).end_time.strftime("%Y%m%d")
        pre_start = (m0 - 60).start_time.strftime("%Y%m%d")
        inj_q = (
            f"{search}+AND+date_received:[{pre_start}+TO+{pre_end}]"
            "+AND+event_type:(Injury+OR+Death)"
        )
        inj = int(s1c.q_get(inj_q) or 0)
        time.sleep(0.22)
        compatible = inj <= metrics["pre_recall_total_5yr"]
        row = {
            "id": cas["id"],
            "label": cas["label"],
            "joint": cas["joint"],
            "mechanism": cas["mechanism"],
            "fda_event_id": cas["fda_event_id"],
            "recall_date": cas["recall_date"],
            "recall_class_label": cas["recall_class_label"],
            "pre_recall_injury_death_5yr": inj if compatible else None,
            "injury_death_exceeded_total": (not compatible),
            "count_method": "openFDA monthly total, not date histogram",
            **metrics,
        }
        cascades.append(row)
        print(
            f"  pre5={row['pre_recall_total_5yr']} inj={row['pre_recall_injury_death_5yr']} "
            f"lead={row['lead_time_months_primary']} echo={row['echo_ratio_12m']}",
            flush=True,
        )
        OUT.write_text(json.dumps({"cascades_partial": cascades}, indent=2), encoding="utf-8")

    print("[MAUDE repair] reference product codes JDI and JWH", flush=True)
    references = {}
    for code in ("JDI", "JWH"):
        monthly = pull_span(
            f"device.device_report_product_code:{code}",
            pd.Period("2003-01", freq="M"),
            pd.Period("2026-10", freq="M"),
        )
        references[code] = {
            "monthly_total": int(sum(monthly.values())),
            **background_alarm_rate(monthly),
        }
        print(f"  {code}: {references[code]}", flush=True)

    payload = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "method": (
            "Each month is a single openFDA count. The alarm requires a fully queried "
            "12-month baseline. Lead time is measured only inside the 60 months before recall."
        ),
        "cascades": cascades,
        "reference_product_code_alarm_burden": references,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[MAUDE repair] wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()

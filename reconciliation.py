"""
Investment operations analytics on the synthetic custodian-reconciliation
dataset: applies the same "independently generated systems of record that
should agree but don't" matching pattern used for the SAP Ariba-modeled PO vs.
invoice three-way match (supply-chain-ariba-analytics/analysis.py) to
investment operations — book of record vs. custodian bank statement.

Two layers, matching how real reconciliation platforms are actually built:
  1. Position-level match (this file, merge-based): independently re-derives
     every exception straight from comparing book vs. custodian numbers —
     it does not read the break log's labels to decide what's broken.
  2. Break log (data/break_log.csv): the persistent break-tracking inventory
     an ops team works exceptions out of over time, carrying opened/resolved
     dates that a single point-in-time snapshot can never provide on its own
     (aging and days-to-resolve are meaningless without a tracked history).
A cross-check at the end proves the two layers agree (0 mismatches), the same
style of validation used in fixed-income-analytics (YTM round-trip) and
clinical-data-interop (HL7v2/C-CDA reconciliation).
"""
import json

import numpy as np
import pandas as pd

ASOF_DATE = pd.Timestamp("2026-07-31")
PRICE_TOLERANCE_BPS = 1.0
ACCRUED_TOLERANCE_USD = 1.00


def bucket_days(age: int) -> str:
    if age <= 5:
        return "0-5 Days"
    elif age <= 15:
        return "6-15 Days"
    elif age <= 30:
        return "16-30 Days"
    return "30+ Days"


BUCKET_ORDER = ["0-5 Days", "6-15 Days", "16-30 Days", "30+ Days"]

book = pd.read_csv("data/book_of_record.csv")
custodian = pd.read_csv("data/custodian_statement.csv")
break_log = pd.read_csv("data/break_log.csv")
income_events = pd.read_csv("data/income_events.csv")
collateral = pd.read_csv("data/collateral_positions.csv")

# ==============================================================================
# 1. Position-level reconciliation (independent of the break log)
# ==============================================================================
book_cols = ["position_id", "cusip", "issuer", "sector", "coupon_rate", "maturity_date",
             "face_value", "book_price", "book_market_value", "book_accrued_interest", "book_quantity"]
cust_cols = ["position_id", "cusip", "issuer", "sector", "custodian_price", "custodian_quantity",
             "custodian_market_value", "custodian_accrued_interest"]

merged = book[book_cols].merge(
    custodian[cust_cols], on="position_id", how="outer", indicator=True, suffixes=("", "_cust")
)
# Positions that exist on only one side still need identifying fields (cusip/
# issuer/sector) -- coalesce from whichever side actually has the row.
for col in ("cusip", "issuer", "sector"):
    merged[col] = merged[col].combine_first(merged[f"{col}_cust"])
merged = merged.drop(columns=["cusip_cust", "issuer_cust", "sector_cust"])

merged["quantity_break"] = merged["custodian_quantity"] - merged["book_quantity"]
merged["price_break_bps"] = (merged["custodian_price"] - merged["book_price"]) / merged["book_price"] * 10000
merged["accrued_break_usd"] = merged["custodian_accrued_interest"] - merged["book_accrued_interest"]
merged["market_value_break_usd"] = merged["custodian_market_value"] - merged["book_market_value"]


def classify(row) -> str:
    if row["_merge"] == "left_only":
        return "Missing at Custodian"
    if row["_merge"] == "right_only":
        return "Extra at Custodian"
    if pd.notna(row["quantity_break"]) and abs(row["quantity_break"]) > 0:
        return "Quantity / Trade Timing"
    if pd.notna(row["price_break_bps"]) and abs(row["price_break_bps"]) > PRICE_TOLERANCE_BPS:
        return "Price Difference"
    if pd.notna(row["accrued_break_usd"]) and abs(row["accrued_break_usd"]) > ACCRUED_TOLERANCE_USD:
        return "Accrued Interest Difference"
    return "Clean"


merged["exception_type"] = merged.apply(classify, axis=1)
merged["has_exception"] = merged["exception_type"] != "Clean"
merged["break_dollar_value"] = np.where(
    merged["_merge"] == "left_only", merged["book_market_value"].fillna(0),
    np.where(merged["_merge"] == "right_only", merged["custodian_market_value"].fillna(0),
             merged["market_value_break_usd"].abs().fillna(0)),
)
# Accrued-interest-only breaks show $0 in market_value_break_usd (price/qty tie
# out); the exception's real dollar exposure there is the accrued difference.
accrued_only = merged["exception_type"] == "Accrued Interest Difference"
merged.loc[accrued_only, "break_dollar_value"] = merged.loc[accrued_only, "accrued_break_usd"].abs()

# ---- Attach aging from the break-tracking log (open breaks only) -----------
open_position_breaks = break_log[(break_log["status"] == "Open") & (break_log["break_type"] != "Corporate Action Timing")].copy()
open_position_breaks["days_outstanding"] = (ASOF_DATE - pd.to_datetime(open_position_breaks["opened_date"])).dt.days
open_position_breaks["aging_bucket"] = open_position_breaks["days_outstanding"].apply(bucket_days)

merged = merged.merge(
    open_position_breaks[["position_id", "days_outstanding", "aging_bucket", "opened_date"]],
    on="position_id", how="left",
)

# ---- Validation: independent merge-based detection vs. the tracked break log
merge_exceptions = set(merged.loc[merged["has_exception"], "position_id"])
log_exceptions = set(open_position_breaks["position_id"])
mismatches = merge_exceptions.symmetric_difference(log_exceptions)
validation = {
    "mergeDetectedExceptions": len(merge_exceptions),
    "breakLogOpenExceptions": len(log_exceptions),
    "mismatches": len(mismatches),
    "mismatchPositionIds": sorted(mismatches),
}

# ==============================================================================
# 2. Break log analytics: root cause, aging, days-to-resolve
# ==============================================================================
break_log["opened_date"] = pd.to_datetime(break_log["opened_date"])
break_log["resolved_date"] = pd.to_datetime(break_log["resolved_date"])
open_breaks = break_log[break_log["status"] == "Open"].copy()
resolved_breaks = break_log[break_log["status"] == "Resolved"].copy()

open_breaks["days_outstanding"] = (ASOF_DATE - open_breaks["opened_date"]).dt.days
open_breaks["aging_bucket"] = open_breaks["days_outstanding"].apply(bucket_days)
resolved_breaks["days_to_resolve"] = (resolved_breaks["resolved_date"] - resolved_breaks["opened_date"]).dt.days

by_root_cause = (
    break_log.groupby("break_type")
    .agg(totalEvents=("break_id", "count"), totalDollarValue=("dollar_value", "sum"))
    .reset_index()
    .rename(columns={"break_type": "breakType"})
)
open_by_type = open_breaks.groupby("break_type").size().rename("openCount")
resolved_by_type = resolved_breaks.groupby("break_type").size().rename("resolvedCount")
avg_age_by_type = open_breaks.groupby("break_type")["days_outstanding"].mean().round(1).rename("avgDaysOpen")
by_root_cause = by_root_cause.merge(open_by_type, left_on="breakType", right_index=True, how="left")
by_root_cause = by_root_cause.merge(resolved_by_type, left_on="breakType", right_index=True, how="left")
by_root_cause = by_root_cause.merge(avg_age_by_type, left_on="breakType", right_index=True, how="left")
by_root_cause[["openCount", "resolvedCount"]] = by_root_cause[["openCount", "resolvedCount"]].fillna(0).astype(int)
by_root_cause["avgDaysOpen"] = by_root_cause["avgDaysOpen"].fillna(0)
by_root_cause["totalDollarValue"] = by_root_cause["totalDollarValue"].round(2)
by_root_cause = by_root_cause.sort_values("totalDollarValue", ascending=False)

aging_summary = (
    open_breaks.groupby("aging_bucket")
    .agg(count=("break_id", "count"), dollarValue=("dollar_value", "sum"))
    .reindex(BUCKET_ORDER)
    .fillna(0)
    .reset_index()
    .rename(columns={"aging_bucket": "bucket"})
)
aging_summary["count"] = aging_summary["count"].astype(int)
aging_summary["dollarValue"] = aging_summary["dollarValue"].round(2)

# ==============================================================================
# 3. Income receivable aging (coupon income booked vs. cash actually received)
# ==============================================================================
outstanding_income = income_events[income_events["status"] == "Outstanding"].copy()
received_income = income_events[income_events["status"] == "Received"].copy()

income_aging = (
    outstanding_income.groupby("aging_bucket")
    .agg(count=("event_id", "count"), amount=("income_amount_booked", "sum"))
    .reindex(BUCKET_ORDER)
    .fillna(0)
    .reset_index()
    .rename(columns={"aging_bucket": "bucket"})
)
income_aging["count"] = income_aging["count"].astype(int)
income_aging["amount"] = income_aging["amount"].round(2)

income_summary = {
    "totalCouponEventsInPeriod": int(len(income_events)),
    "totalIncomeBookedInPeriod": round(float(income_events["income_amount_booked"].sum()), 2),
    "receivedOnOrBeforeAsOf": int(len(received_income)),
    "outstandingCount": int(len(outstanding_income)),
    "outstandingAmount": round(float(outstanding_income["income_amount_booked"].sum()), 2),
    "avgDaysLateWhenReceived": round(float(received_income["days_late_or_outstanding"].mean()), 2) if len(received_income) else 0.0,
    "oldestOutstandingDays": int(outstanding_income["days_late_or_outstanding"].max()) if len(outstanding_income) else 0,
}

# ==============================================================================
# 4. Collateral tracker
# ==============================================================================
collateral_summary = {
    "totalPositions": int(len(collateral)),
    "totalRequired": round(float(collateral["required_collateral"].sum()), 2),
    "totalPosted": round(float(collateral["posted_collateral"].sum()), 2),
    "netSurplusDeficit": round(float(collateral["surplus_deficit"].sum()), 2),
    "underCollateralizedCount": int((collateral["flag"] == "Under-Collateralized").sum()),
    "overCollateralizedCount": int((collateral["flag"] == "Over-Collateralized").sum()),
    "inToleranceCount": int((collateral["flag"] == "In Tolerance").sum()),
    "totalUnderCollateralizedShortfall": round(
        float(-collateral.loc[collateral["flag"] == "Under-Collateralized", "surplus_deficit"].sum()), 2
    ),
    "totalOverCollateralizedExcess": round(
        float(collateral.loc[collateral["flag"] == "Over-Collateralized", "surplus_deficit"].sum()), 2
    ),
}
collateral_by_counterparty = (
    collateral.groupby("counterparty")
    .agg(required=("required_collateral", "sum"), posted=("posted_collateral", "sum"))
    .reset_index()
)
collateral_by_counterparty["surplusDeficit"] = (collateral_by_counterparty["posted"] - collateral_by_counterparty["required"]).round(2)
collateral_by_counterparty = collateral_by_counterparty.round(2).sort_values("required", ascending=False)

# ==============================================================================
# 5. Headline KPIs
# ==============================================================================
total_positions = int(len(merged))
clean_positions = int((merged["exception_type"] == "Clean").sum())
exception_positions = int(merged["has_exception"].sum())
total_book_market_value = round(float(book["book_market_value"].sum()), 2)

kpis = {
    "asOfDate": ASOF_DATE.date().isoformat(),
    "totalPositions": total_positions,
    "cleanPositions": clean_positions,
    "exceptionPositions": exception_positions,
    "exceptionRatePct": round(exception_positions / total_positions * 100, 2),
    "totalPortfolioMarketValue": total_book_market_value,
    "totalOpenBreaks": int(len(open_breaks)),
    "totalBreaksThisPeriod": int(len(break_log)),
    "resolvedBreaksThisPeriod": int(len(resolved_breaks)),
    "openBreakDollarValue": round(float(open_breaks["dollar_value"].sum()), 2),
    "openBreakValuePctOfPortfolio": round(float(open_breaks["dollar_value"].sum()) / total_book_market_value * 100, 4),
    "avgDaysToResolve": round(float(resolved_breaks["days_to_resolve"].mean()), 1),
    "maxDaysToResolve": int(resolved_breaks["days_to_resolve"].max()),
    **{f"income_{k}": v for k, v in income_summary.items()},
    **{f"collateral_{k}": v for k, v in collateral_summary.items()},
}

# ==============================================================================
# Assemble output
# ==============================================================================
display_cols = ["position_id", "cusip", "issuer", "sector", "exception_type",
                 "book_price", "custodian_price", "price_break_bps",
                 "book_quantity", "custodian_quantity", "quantity_break",
                 "book_accrued_interest", "custodian_accrued_interest", "accrued_break_usd",
                 "break_dollar_value", "days_outstanding", "aging_bucket"]

exception_detail = merged.loc[merged["has_exception"], display_cols].sort_values(
    "break_dollar_value", ascending=False
)

results = {
    "kpis": kpis,
    "validation": validation,
    "exceptionDetail": (
        exception_detail.round(4).astype(object).where(exception_detail.notna(), None).to_dict(orient="records")
    ),
    "exceptionsByRootCause": by_root_cause.to_dict(orient="records"),
    "openBreakAging": aging_summary.to_dict(orient="records"),
    "incomeReceivableAging": income_aging.to_dict(orient="records"),
    "incomeSummary": income_summary,
    "outstandingIncomeDetail": outstanding_income[[
        "event_id", "position_id", "issuer", "sector", "expected_date",
        "income_amount_booked", "days_late_or_outstanding", "aging_bucket",
    ]].sort_values("days_late_or_outstanding", ascending=False).to_dict(orient="records"),
    "collateralSummary": collateral_summary,
    "collateralByCounterparty": collateral_by_counterparty.to_dict(orient="records"),
    "collateralDetail": collateral.to_dict(orient="records"),
    "sectorBreakdown": (
        merged.groupby("sector")
        .agg(positions=("position_id", "count"), exceptions=("has_exception", "sum"),
             marketValue=("book_market_value", "sum"))
        .reset_index()
        .assign(exceptionRatePct=lambda d: (d["exceptions"] / d["positions"] * 100).round(2))
        .round(2)
        .to_dict(orient="records")
    ),
}

with open("output/analysis_results.json", "w") as f:
    json.dump(results, f, indent=2, default=str)

print("=== KPI Summary ===")
for k, v in kpis.items():
    print(f"  {k}: {v}")
print()
print(f"Validation: {validation['mergeDetectedExceptions']} merge-detected exceptions vs. "
      f"{validation['breakLogOpenExceptions']} open in break log -- {validation['mismatches']} mismatches")
print()
print("Saved output/analysis_results.json")

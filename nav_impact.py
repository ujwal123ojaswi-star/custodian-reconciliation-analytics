"""
NAV dollar impact per reconciliation break, expressed in basis points of AUM
overall and per-account.

Ties directly to the base reconciliation engine's own numbers rather than
recomputing anything from scratch: the $9.22M open-break dollar value and
$542.5M total portfolio market value are read straight out of
output/analysis_results.json (produced by reconciliation.py), so the headline
bps-of-AUM figure is a real derived statistic of already-verified numbers, not
a new estimate.

Per-account breakdown requires the account dimension (account_mapping.py) the
base project didn't have; open breaks are joined to it by position_id.
"""
import json

import pandas as pd

with open("output/analysis_results.json") as f:
    results = json.load(f)

kpis = results["kpis"]
book = pd.read_csv("data/book_of_record.csv")
custodian = pd.read_csv("data/custodian_statement.csv")
break_log = pd.read_csv("data/break_log.csv")
mapping = pd.read_csv("data/account_mapping.csv")

# ==============================================================================
# 1. Headline: total open-break NAV impact in bps of AUM
# ==============================================================================
open_break_dollar_value = kpis["openBreakDollarValue"]          # $9,221,504.96
total_portfolio_market_value = kpis["totalPortfolioMarketValue"]  # $542,502,589.72
total_bps_of_aum = open_break_dollar_value / total_portfolio_market_value * 10000

headline = {
    "openBreakDollarValue": round(open_break_dollar_value, 2),
    "totalPortfolioMarketValue": round(total_portfolio_market_value, 2),
    "openBreakImpactBpsOfAum": round(total_bps_of_aum, 2),
}

# ==============================================================================
# 2. Per-account breakdown
# ==============================================================================
# AUM basis per account: book market value where the position is on the book;
# the 2 "Extra at Custodian" positions have no book value (nothing booked yet)
# so they contribute $0 to the AUM base -- same convention the base project's
# totalPortfolioMarketValue KPI already uses (book-only). Their break dollar
# value still counts as open exposure for that account, same as the headline
# $9.22M figure already includes them.
book_value_by_position = book.set_index("position_id")["book_market_value"]

acct_aum = (
    mapping.merge(book_value_by_position.rename("book_market_value"), on="position_id", how="left")
    .fillna({"book_market_value": 0.0})
    .groupby(["account_id", "account_name"])["book_market_value"]
    .sum()
    .rename("aumUsd")
    .reset_index()
)

open_breaks = break_log[break_log["status"] == "Open"].copy()
open_breaks_acct = open_breaks.merge(mapping[["position_id", "account_id"]], on="position_id", how="left")

# Sanity check: every open break must map to a known account (no orphaned
# position_ids from a mapping gap).
unmapped = open_breaks_acct[open_breaks_acct["account_id"].isna()]
if len(unmapped):
    raise SystemExit(f"{len(unmapped)} open breaks have no account mapping -- fix account_mapping.py")

acct_breaks = (
    open_breaks_acct.groupby("account_id")
    .agg(openBreakCount=("break_id", "count"), openBreakDollarValue=("dollar_value", "sum"))
    .reset_index()
)

by_account = acct_aum.merge(acct_breaks, on="account_id", how="left").fillna(
    {"openBreakCount": 0, "openBreakDollarValue": 0.0}
)
by_account["openBreakCount"] = by_account["openBreakCount"].astype(int)
by_account["openBreakDollarValue"] = by_account["openBreakDollarValue"].round(2)
by_account["aumUsd"] = by_account["aumUsd"].round(2)
by_account["openBreakImpactBpsOfAum"] = (
    by_account["openBreakDollarValue"] / by_account["aumUsd"] * 10000
).round(2)
by_account = by_account.sort_values("openBreakImpactBpsOfAum", ascending=False).reset_index(drop=True)

# Cross-check: per-account open-break dollar values must sum back to the
# headline $9.22M (every open break is assigned to exactly one account).
recomputed_total = round(float(by_account["openBreakDollarValue"].sum()), 2)
validation = {
    "headlineOpenBreakDollarValue": round(open_break_dollar_value, 2),
    "sumOfPerAccountOpenBreakDollarValue": recomputed_total,
    "matches": abs(recomputed_total - round(open_break_dollar_value, 2)) < 0.01,
}

results_out = {
    "headline": headline,
    "byAccount": by_account.to_dict(orient="records"),
    "validation": validation,
}

with open("output/nav_impact_results.json", "w") as f:
    json.dump(results_out, f, indent=2, default=str)

print("=== NAV Impact / Bps of AUM ===")
print(f"  Open break $ value: ${headline['openBreakDollarValue']:,.2f}")
print(f"  Total portfolio market value (AUM): ${headline['totalPortfolioMarketValue']:,.2f}")
print(f"  Open-break NAV impact: {headline['openBreakImpactBpsOfAum']:.2f} bps of AUM")
print()
print("By account:")
for _, r in by_account.iterrows():
    print(f"  {r['account_id']} {r['account_name']:<38} AUM ${r['aumUsd']:>14,.0f}  "
          f"open breaks {int(r['openBreakCount']):>2}  ${r['openBreakDollarValue']:>10,.2f}  "
          f"{r['openBreakImpactBpsOfAum']:>7.2f} bps")
print()
print(f"Validation: per-account open-break $ sums to ${recomputed_total:,.2f} vs. headline "
      f"${validation['headlineOpenBreakDollarValue']:,.2f} -- matches: {validation['matches']}")
print()
print("Saved output/nav_impact_results.json")

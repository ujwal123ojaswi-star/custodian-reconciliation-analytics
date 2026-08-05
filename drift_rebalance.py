"""
Drift / rebalance analysis: compares the book of record's actual sector and
duration-bucket weights against a target allocation for a representative
institutional core-plus fixed-income mandate, flags drift beyond a threshold,
and recommends concrete rebalancing trades.

Uses the same book_of_record.csv (book market value, sector, years_remaining)
already produced by generate_data.py off the real Treasury-curve-priced bond
universe shared with fixed-income-analytics -- no new data is invented, only
a target policy weight is layered on top of the real position-level data.

Target allocation rationale (documented, not tuned to flatter the result):
a core-plus mandate typically anchors on investment-grade credit and rates
duration, caps high yield to a modest sleeve, and carries a dedicated
municipal allocation for tax efficiency:
  US Treasury 30% / Agency 10% / Corporate IG 35% / Corporate HY 10% / Municipal 15%
Duration-bucket targets follow a similar core-plus laddering, moderately
short of a bullet 10yr average maturity:
  0-3y 20% / 3-7y 35% / 7-15y 30% / 15y+ 15%
"""
import json

import pandas as pd

DRIFT_THRESHOLD_PP = 3.0  # percentage points -- common institutional rebalancing trigger band

SECTOR_TARGETS_PCT = {
    "US Treasury": 30.0,
    "Agency": 10.0,
    "Corporate IG": 35.0,
    "Corporate HY": 10.0,
    "Municipal": 15.0,
}
assert abs(sum(SECTOR_TARGETS_PCT.values()) - 100.0) < 1e-9

DURATION_BUCKETS = [
    ("0-3y", 0, 3),
    ("3-7y", 3, 7),
    ("7-15y", 7, 15),
    ("15y+", 15, float("inf")),
]
DURATION_TARGETS_PCT = {
    "0-3y": 20.0,
    "3-7y": 35.0,
    "7-15y": 30.0,
    "15y+": 15.0,
}
assert abs(sum(DURATION_TARGETS_PCT.values()) - 100.0) < 1e-9


def bucket_of(years: float) -> str:
    for name, lo, hi in DURATION_BUCKETS:
        if lo <= years < hi:
            return name
    return DURATION_BUCKETS[-1][0]


book = pd.read_csv("data/book_of_record.csv")
total_mv = float(book["book_market_value"].sum())

# ==============================================================================
# 1. Sector drift
# ==============================================================================
sector_actual = (
    book.groupby("sector")["book_market_value"].sum() / total_mv * 100
).rename("actualPct")
sector_df = sector_actual.reset_index().rename(columns={"sector": "sector"})
sector_df["targetPct"] = sector_df["sector"].map(SECTOR_TARGETS_PCT)
sector_df["driftPp"] = (sector_df["actualPct"] - sector_df["targetPct"]).round(2)
sector_df["actualPct"] = sector_df["actualPct"].round(2)
sector_df["actualUsd"] = (sector_df["actualPct"] / 100 * total_mv).round(2)
sector_df["targetUsd"] = (sector_df["targetPct"] / 100 * total_mv).round(2)
sector_df["driftUsd"] = (sector_df["actualUsd"] - sector_df["targetUsd"]).round(2)
sector_df["flagged"] = sector_df["driftPp"].abs() > DRIFT_THRESHOLD_PP
sector_df = sector_df.sort_values("driftPp", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)

# ==============================================================================
# 2. Duration-bucket drift
# ==============================================================================
book["duration_bucket"] = book["years_remaining"].apply(bucket_of)
dur_actual = (
    book.groupby("duration_bucket")["book_market_value"].sum() / total_mv * 100
).rename("actualPct")
dur_df = dur_actual.reindex([b[0] for b in DURATION_BUCKETS]).fillna(0.0).reset_index()
dur_df = dur_df.rename(columns={"index": "bucket", "duration_bucket": "bucket"})
dur_df["targetPct"] = dur_df["bucket"].map(DURATION_TARGETS_PCT)
dur_df["driftPp"] = (dur_df["actualPct"] - dur_df["targetPct"]).round(2)
dur_df["actualPct"] = dur_df["actualPct"].round(2)
dur_df["actualUsd"] = (dur_df["actualPct"] / 100 * total_mv).round(2)
dur_df["targetUsd"] = (dur_df["targetPct"] / 100 * total_mv).round(2)
dur_df["driftUsd"] = (dur_df["actualUsd"] - dur_df["targetUsd"]).round(2)
dur_df["flagged"] = dur_df["driftPp"].abs() > DRIFT_THRESHOLD_PP

# ==============================================================================
# 3. Recommended rebalancing trades
# ==============================================================================
# Overweight sectors beyond threshold: recommend selling real, specific
# positions (largest market value first) from that sector until the trim
# target is met. Underweight sectors beyond threshold: recommend a sized
# dollar addition (no new CUSIPs are fabricated -- the existing universe
# doesn't contain candidate bonds to add, so the buy side is a sized
# instruction rather than a specific trade ticket).
sell_trades = []
buy_recommendations = []

for _, row in sector_df[sector_df["flagged"]].iterrows():
    sector = row["sector"]
    if row["driftUsd"] > 0:  # overweight -> sell down
        target_trim = row["driftUsd"]
        candidates = book[book["sector"] == sector].sort_values("book_market_value", ascending=False)
        running = 0.0
        for _, c in candidates.iterrows():
            if running >= target_trim:
                break
            sell_amt = min(c["book_market_value"], target_trim - running)
            sell_trades.append({
                "action": "SELL", "position_id": c["position_id"], "issuer": c["issuer"],
                "sector": sector, "positionMarketValue": round(float(c["book_market_value"]), 2),
                "recommendedSellUsd": round(float(sell_amt), 2),
            })
            running += sell_amt
    else:  # underweight -> add
        buy_recommendations.append({
            "action": "BUY", "sector": sector,
            "recommendedAddUsd": round(float(-row["driftUsd"]), 2),
            "rationale": f"{sector} is {abs(row['driftPp']):.2f}pp below its {row['targetPct']:.0f}% target "
                         f"weight; add exposure via new purchases (no existing underweight-sector position "
                         f"is large enough to reallocate from within the current book).",
        })

total_sell_usd = round(sum(t["recommendedSellUsd"] for t in sell_trades), 2)
total_buy_usd = round(sum(t["recommendedAddUsd"] for t in buy_recommendations), 2)

results = {
    "driftThresholdPp": DRIFT_THRESHOLD_PP,
    "sectorTargets": SECTOR_TARGETS_PCT,
    "durationTargets": DURATION_TARGETS_PCT,
    "sectorDrift": sector_df.to_dict(orient="records"),
    "durationDrift": dur_df.to_dict(orient="records"),
    "flaggedSectorCount": int(sector_df["flagged"].sum()),
    "flaggedDurationBucketCount": int(dur_df["flagged"].sum()),
    "recommendedTrades": {
        "sells": sell_trades,
        "buys": buy_recommendations,
        "totalSellUsd": total_sell_usd,
        "totalBuyUsd": total_buy_usd,
    },
}

with open("output/drift_rebalance_results.json", "w") as f:
    json.dump(results, f, indent=2, default=str)

print("=== Sector Drift vs. Target Allocation ===")
for _, r in sector_df.iterrows():
    flag = " <== FLAGGED" if r["flagged"] else ""
    print(f"  {r['sector']:<14} actual {r['actualPct']:>6.2f}%  target {r['targetPct']:>6.2f}%  "
          f"drift {r['driftPp']:>+6.2f}pp  (${r['driftUsd']:>+14,.0f}){flag}")
print()
print("=== Duration-Bucket Drift vs. Target Allocation ===")
for _, r in dur_df.iterrows():
    flag = " <== FLAGGED" if r["flagged"] else ""
    print(f"  {r['bucket']:<8} actual {r['actualPct']:>6.2f}%  target {r['targetPct']:>6.2f}%  "
          f"drift {r['driftPp']:>+6.2f}pp  (${r['driftUsd']:>+14,.0f}){flag}")
print()
print(f"Recommended trades: SELL ${total_sell_usd:,.0f} across {len(sell_trades)} positions, "
      f"BUY ${total_buy_usd:,.0f} across {len(buy_recommendations)} underweight sectors")
for t in sell_trades:
    print(f"  SELL {t['position_id']} ({t['issuer']}, {t['sector']}): ${t['recommendedSellUsd']:,.0f}")
for b in buy_recommendations:
    print(f"  BUY  {b['sector']}: ${b['recommendedAddUsd']:,.0f}")
print()
print("Saved output/drift_rebalance_results.json")

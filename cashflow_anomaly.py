"""
Cash-flow anomaly detection on the portfolio's daily net cash flow.

Data construction (documented honestly -- the base project only persisted a
150-day income-receivable lookback, not a full daily cash ledger, so this
module builds one):
  1. Real component: every position's actual semiannual coupon schedule
     (coupon_months/coupon_day/coupon_rate/face_value, already in
     book_of_record.csv, itself priced off the real Treasury curve) is
     projected across a rolling ~1-year window ending at the reconciliation
     as-of date, with each coupon's cash-receipt date jittered by a settlement
     lag drawn from the same lag distribution generate_data.py already uses
     for income_events (so this is not a new invented behavior, just the same
     modeled lag applied to a longer, fuller calendar than the 150-day window
     the base project persisted).
  2. Small modeled daily "other operational cash activity" noise (fees, minor
     trade-settlement odd lots) is layered on top, seeded and documented, so
     the series isn't a mostly-zero step function that would make anomaly
     detection trivial.
  3. A known number of synthetic anomalous days are then injected on top of
     that realistic baseline -- large unexplained inflows (e.g. an early
     redemption/duplicate payment) and large unexplained outflows (e.g. a
     failed-trade cash recall or an unscheduled margin call) -- with their
     dates recorded as ground truth.

Detection: scikit-learn IsolationForest on standardized daily flow + a
trailing z-score feature, contamination set to the true injected anomaly
rate. Compared against a simpler robust (median/MAD) z-score baseline.
Both are scored against the known injected-anomaly ground truth with real
precision/recall/F1 -- not asserted, computed.
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

ASOF_DATE = pd.Timestamp("2026-07-31")
WINDOW_DAYS = 365
WINDOW_START = ASOF_DATE - pd.Timedelta(days=WINDOW_DAYS)

rng = np.random.default_rng(123)  # independent stream from generate_data.py's rng(42)

book = pd.read_csv("data/book_of_record.csv")


def coupon_dates_in_window(coupon_months: str, coupon_day: int) -> list:
    m1, m2 = (int(x) for x in coupon_months.split("/"))
    dates = []
    for year in (WINDOW_START.year, WINDOW_START.year + 1, ASOF_DATE.year + 1):
        for m in (m1, m2):
            try:
                d = pd.Timestamp(year=year, month=m, day=coupon_day)
            except ValueError:
                d = pd.Timestamp(year=year, month=m, day=28)
            if WINDOW_START < d <= ASOF_DATE:
                dates.append(d)
    return sorted(set(dates))


# ==============================================================================
# 1. Real component: project each position's actual coupon schedule
# ==============================================================================
lag_choices = rng.random(size=10_000)
lag_idx = 0


def next_lag() -> int:
    global lag_idx
    p = lag_choices[lag_idx % len(lag_choices)]
    lag_idx += 1
    if p < 0.40:
        return 0
    elif p < 0.55:
        return int(rng.integers(1, 3))
    elif p < 0.70:
        return int(rng.integers(3, 6))
    elif p < 0.86:
        return int(rng.integers(6, 16))
    return int(rng.integers(16, 30))


coupon_cash_events = []
for _, row in book.iterrows():
    coupon_amount = row["face_value"] / 100 * row["coupon_rate"] / 2
    for sched_date in coupon_dates_in_window(row["coupon_months"], int(row["coupon_day"])):
        received = sched_date + pd.Timedelta(days=next_lag())
        if received > ASOF_DATE:
            received = ASOF_DATE
        coupon_cash_events.append({"date": received, "amount": coupon_amount})

coupon_df = pd.DataFrame(coupon_cash_events)
daily_coupon = coupon_df.groupby("date")["amount"].sum()

# ==============================================================================
# 2. Modeled daily "other operational cash activity" (documented, seeded)
# ==============================================================================
bdays = pd.bdate_range(WINDOW_START + pd.Timedelta(days=1), ASOF_DATE)
other_activity = pd.Series(rng.normal(loc=0, scale=45_000, size=len(bdays)), index=bdays)

daily_flow = pd.Series(0.0, index=bdays)
for d, amt in daily_coupon.items():
    d = pd.Timestamp(d)
    nearest = bdays[bdays.searchsorted(d, side="left")] if d not in bdays else d
    if d in daily_flow.index:
        daily_flow.loc[d] += amt
    else:
        # coupon landed on a weekend/holiday -- settles next business day, same
        # convention as real cash operations
        after = bdays[bdays >= d]
        target = after[0] if len(after) else bdays[-1]
        daily_flow.loc[target] += amt
daily_flow = daily_flow.add(other_activity, fill_value=0.0)

# ==============================================================================
# 3. Inject known synthetic anomalies (ground truth)
# ==============================================================================
INJECTED_ANOMALIES = [
    {"date": ASOF_DATE - pd.Timedelta(days=340), "amount": 2_450_000, "label": "Unexpected large inflow (early redemption proceeds)"},
    {"date": ASOF_DATE - pd.Timedelta(days=255), "amount": 1_890_000, "label": "Duplicate coupon payment posted twice"},
    {"date": ASOF_DATE - pd.Timedelta(days=170), "amount": 3_100_000, "label": "Unscheduled large inflow (collateral return lump sum)"},
    {"date": ASOF_DATE - pd.Timedelta(days=120), "amount": -2_200_000, "label": "Failed trade cash recall (unexpected outflow)"},
    {"date": ASOF_DATE - pd.Timedelta(days=60), "amount": -1_650_000, "label": "Unscheduled margin call outflow"},
    {"date": ASOF_DATE - pd.Timedelta(days=14), "amount": -1_950_000, "label": "Duplicate custodian debit (reversed days later)"},
]
ground_truth_dates = set()
for ev in INJECTED_ANOMALIES:
    d = ev["date"]
    # snap to nearest business day already in the index
    if d not in daily_flow.index:
        d = bdays[bdays.searchsorted(d)]
        ev["date"] = d
    daily_flow.loc[d] += ev["amount"]
    ground_truth_dates.add(d)

df = daily_flow.rename("net_cash_flow").reset_index().rename(columns={"index": "date"})
df["is_injected_anomaly"] = df["date"].isin(ground_truth_dates)
n_anomalies = int(df["is_injected_anomaly"].sum())
contamination = n_anomalies / len(df)

# ==============================================================================
# 4. Feature engineering
# ==============================================================================
df["rolling_mean_7"] = df["net_cash_flow"].rolling(7, min_periods=1).mean()
df["rolling_std_7"] = df["net_cash_flow"].rolling(7, min_periods=1).std().fillna(df["net_cash_flow"].std())
df["z_vs_rolling"] = (df["net_cash_flow"] - df["rolling_mean_7"]) / df["rolling_std_7"].replace(0, np.nan)
df["z_vs_rolling"] = df["z_vs_rolling"].fillna(0.0)

features = df[["net_cash_flow", "z_vs_rolling"]].to_numpy()
features_std = (features - features.mean(axis=0)) / features.std(axis=0)

# ==============================================================================
# 5. Method A: IsolationForest
# ==============================================================================
iso = IsolationForest(n_estimators=300, contamination=contamination, random_state=42)
iso_pred = iso.fit_predict(features_std)  # -1 = anomaly, 1 = normal
df["isolation_forest_score"] = -iso.decision_function(features_std)  # higher = more anomalous
df["isolation_forest_flag"] = iso_pred == -1

# ==============================================================================
# 6. Method B: robust median/MAD z-score baseline
# ==============================================================================
median = df["net_cash_flow"].median()
mad = (df["net_cash_flow"] - median).abs().median()
df["robust_z"] = 0.6745 * (df["net_cash_flow"] - median) / (mad if mad > 0 else 1.0)
ROBUST_Z_THRESHOLD = 3.5
df["robust_z_flag"] = df["robust_z"].abs() > ROBUST_Z_THRESHOLD


def score_method(flag_col: str) -> dict:
    tp = int((df[flag_col] & df["is_injected_anomaly"]).sum())
    fp = int((df[flag_col] & ~df["is_injected_anomaly"]).sum())
    fn = int((~df[flag_col] & df["is_injected_anomaly"]).sum())
    tn = int((~df[flag_col] & ~df["is_injected_anomaly"]).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"truePositives": tp, "falsePositives": fp, "falseNegatives": fn, "trueNegatives": tn,
            "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
            "flaggedCount": int(df[flag_col].sum())}


iso_scores = score_method("isolation_forest_flag")
robust_z_scores = score_method("robust_z_flag")

results = {
    "seriesLengthDays": int(len(df)),
    "windowStart": df["date"].min().date().isoformat(),
    "windowEnd": df["date"].max().date().isoformat(),
    "injectedAnomalyCount": n_anomalies,
    "contaminationRate": round(contamination, 5),
    "injectedAnomalies": [
        {"date": ev["date"].date().isoformat(), "amount": ev["amount"], "label": ev["label"]}
        for ev in INJECTED_ANOMALIES
    ],
    "isolationForest": iso_scores,
    "robustZScore": robust_z_scores,
    "dailySeries": df.assign(date=df["date"].dt.date.astype(str)).round(2).to_dict(orient="records"),
    "flaggedDaysIsolationForest": (
        df[df["isolation_forest_flag"]][["date", "net_cash_flow", "isolation_forest_score", "is_injected_anomaly"]]
        .assign(date=lambda d: d["date"].dt.date.astype(str))
        .sort_values("isolation_forest_score", ascending=False)
        .round(2)
        .to_dict(orient="records")
    ),
}

with open("output/cashflow_anomaly_results.json", "w") as f:
    json.dump(results, f, indent=2, default=str)

print("=== Cash-Flow Anomaly Detection ===")
print(f"  Series: {len(df)} business days, {df['date'].min().date()} to {df['date'].max().date()}")
print(f"  Injected ground-truth anomalies: {n_anomalies} (contamination rate {contamination:.4f})")
print()
print("  IsolationForest:", iso_scores)
print("  Robust z-score baseline:", robust_z_scores)
print()
print("Flagged days (IsolationForest):")
for r in results["flaggedDaysIsolationForest"]:
    tag = "TRUE ANOMALY" if r["is_injected_anomaly"] else "false positive"
    print(f"  {r['date']}  net_cash_flow=${r['net_cash_flow']:>13,.0f}  score={r['isolation_forest_score']:.3f}  [{tag}]")
print()
print("Saved output/cashflow_anomaly_results.json")

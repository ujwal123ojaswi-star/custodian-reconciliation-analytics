"""
Generates a synthetic fixed-income firm's internal book-of-record alongside a
separately-generated custodian bank statement for the same portfolio, with
realistic reconciliation breaks deliberately injected between the two — the
same "two independently generated systems of record that should agree but
don't" pattern used for the SAP Ariba-modeled PO/invoice three-way match in
supply-chain-ariba-analytics, applied here to investment operations.

The bond universe is priced with bond_pricing.py (vendored from the sibling
fixed-income-analytics project) off the same real, live-pulled US Treasury par
yield curve used there (data/yield_curve_history.csv, copied unchanged), so
this project's bond data is consistent with that existing real project rather
than reinvented from scratch. Sector credit spreads are layered on top of the
real Treasury curve to build out a diversified institutional portfolio
(Treasuries, Agencies, Investment Grade and High Yield Corporates, Municipals).

No real custodian, fund administrator, or client portfolio data is involved.
"""
import sys
import os

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bond_pricing import price_bond, load_curve, make_curve_yield_fn  # noqa: E402

rng = np.random.default_rng(42)

ASOF_DATE = pd.Timestamp("2026-07-31")  # month-end reconciliation date
HISTORY_START = ASOF_DATE - pd.Timedelta(days=45)  # trailing lookback window for the break log

curve = load_curve("data/yield_curve_history.csv")
curve_yield = make_curve_yield_fn(curve)

# ---- Sector universe: real curve + a credit spread on top -------------------
SECTORS = [
    # (sector, count, spread_bps_mean, spread_bps_std, years_lo, years_hi, day_count)
    ("US Treasury", 20, 0, 0, 1, 30, "ACT/ACT"),
    ("Agency", 12, 12, 4, 1, 20, "ACT/ACT"),
    ("Corporate IG", 28, 90, 30, 1, 15, "30/360"),
    ("Corporate HY", 14, 320, 60, 1, 10, "30/360"),
    ("Municipal", 6, 10, 15, 2, 20, "30/360"),
]

ISSUERS = {
    "US Treasury": ["US Treasury"],
    "Agency": ["FNMA", "FHLMC", "FHLB", "TVA"],
    "Corporate IG": ["Apex Industrials", "Meridian Capital", "Harborview Energy", "Northgate Financial",
                      "Cascade Utilities", "Sterling Health", "Vantage Telecom", "Oakmont Consumer"],
    "Corporate HY": ["Redline Logistics", "Ironclad Materials", "Frontier Media", "Blackstone Drilling"],
    "Municipal": ["State of Massachusetts", "City of Boston", "MA Turnpike Authority"],
}

COUPON_MONTH_PAIRS = [(1, 7), (2, 8), (3, 9), (4, 10), (5, 11), (6, 12)]


def days_360(d1: pd.Timestamp, d2: pd.Timestamp) -> int:
    """US (bond-basis) 30/360 day count."""
    d1d = min(d1.day, 30)
    d2d = min(d2.day, 30) if d1d == 30 else d2.day
    return (d2.year - d1.year) * 360 + (d2.month - d1.month) * 30 + (d2d - d1d)


def coupon_dates_around(asof: pd.Timestamp, months: tuple, day: int):
    candidates = []
    for year_offset in (-1, 0, 1):
        for m in months:
            try:
                candidates.append(pd.Timestamp(year=asof.year + year_offset, month=m, day=day))
            except ValueError:
                candidates.append(pd.Timestamp(year=asof.year + year_offset, month=m, day=28))
    candidates = sorted(candidates)
    last_coupon = max(d for d in candidates if d <= asof)
    next_coupon = min(d for d in candidates if d > asof)
    return last_coupon, next_coupon


def accrued_interest(face_value, coupon_rate, last_coupon, next_coupon, asof, convention):
    if convention == "30/360":
        accrued_days = days_360(last_coupon, asof)
        period_days = 180
    else:  # ACT/ACT approximated as Actual/Actual on the real semiannual period
        accrued_days = (asof - last_coupon).days
        period_days = (next_coupon - last_coupon).days
    return face_value / 100 * (coupon_rate / 2) * (accrued_days / period_days)


def bucket_days(age: int) -> str:
    if age <= 5:
        return "0-5 Days"
    elif age <= 15:
        return "6-15 Days"
    elif age <= 30:
        return "16-30 Days"
    return "30+ Days"


# ---- Build the bond universe (book of record) --------------------------------
positions = []
pos_id = 1
for sector, count, spread_mean, spread_std, y_lo, y_hi, convention in SECTORS:
    for _ in range(count):
        years_remaining = float(rng.uniform(y_lo, y_hi))
        spread_bps = max(0.0, rng.normal(spread_mean, spread_std)) if spread_std else float(spread_mean)
        ytm = curve_yield(years_remaining) + spread_bps / 10000
        coupon_rate = round(ytm / 0.00125) * 0.00125  # bonds trade in 1/8-point (0.125%) coupon increments
        book_price = price_bond(coupon_rate, years_remaining, ytm)

        issuer = rng.choice(ISSUERS[sector])
        maturity_date = ASOF_DATE + pd.Timedelta(days=round(years_remaining * 365.25))
        coupon_months = COUPON_MONTH_PAIRS[pos_id % len(COUPON_MONTH_PAIRS)]
        coupon_day = int(rng.integers(1, 28))
        last_coupon, next_coupon = coupon_dates_around(ASOF_DATE, coupon_months, coupon_day)

        face_value = round(rng.uniform(1_000_000, 12_000_000) / 50_000) * 50_000
        book_accrued = accrued_interest(face_value, coupon_rate, last_coupon, next_coupon, ASOF_DATE, convention)
        book_market_value = face_value / 100 * book_price

        positions.append({
            "position_id": f"POS-{pos_id:04d}",
            "cusip": f"{sector[:2].upper()}{pos_id:06d}",
            "issuer": issuer,
            "sector": sector,
            "day_count_convention": convention,
            "coupon_rate": round(coupon_rate, 5),
            "coupon_months": f"{coupon_months[0]}/{coupon_months[1]}",
            "coupon_day": coupon_day,
            "maturity_date": maturity_date.date().isoformat(),
            "years_remaining": round(years_remaining, 2),
            "ytm": round(ytm, 5),
            "last_coupon_date": last_coupon.date().isoformat(),
            "next_coupon_date": next_coupon.date().isoformat(),
            "face_value": face_value,
            "book_price": round(book_price, 4),
            "book_market_value": round(book_market_value, 2),
            "book_accrued_interest": round(book_accrued, 2),
            "book_quantity": face_value,  # quantity tracked in face-value terms
        })
        pos_id += 1

book = pd.DataFrame(positions)

# ==============================================================================
# Custodian statement: same universe, independently generated, with breaks
# ==============================================================================
custodian_rows = []
break_log_rows = []
break_id = 1

# Each position gets at most one *currently open* break type, so the position-
# level snapshot below and the break log stay perfectly consistent.
BREAK_TYPES = ["Clean", "Price Difference", "Quantity / Trade Timing",
               "Accrued Interest Difference", "Missing at Custodian"]
BREAK_PROBS = [0.80, 0.07, 0.06, 0.05, 0.02]
assigned = rng.choice(BREAK_TYPES, size=len(book), p=BREAK_PROBS)

for i, row in book.iterrows():
    btype = assigned[i]
    cust = row.to_dict()

    if btype == "Missing at Custodian":
        # Custodian hasn't set the position up yet -- omit entirely from the
        # custodian file. Logged as a break but no custodian row is emitted.
        opened = ASOF_DATE - pd.Timedelta(days=int(rng.integers(1, 6)))
        break_log_rows.append({
            "break_id": f"BRK-{break_id:05d}", "position_id": row["position_id"],
            "break_type": btype, "opened_date": opened.date().isoformat(),
            "resolved_date": None, "status": "Open",
            "dollar_value": round(row["book_market_value"], 2),
        })
        break_id += 1
        continue

    if btype == "Price Difference":
        offset_bps = rng.uniform(3, 45) * rng.choice([-1, 1])
        if rng.random() < 0.25:  # a stale-price outlier subset
            offset_bps *= rng.uniform(2, 4)
        cust["custodian_price"] = round(row["book_price"] * (1 + offset_bps / 10000), 4)
        cust["custodian_market_value"] = round(row["face_value"] / 100 * cust["custodian_price"], 2)
        cust["custodian_quantity"] = row["book_quantity"]
        cust["custodian_accrued_interest"] = row["book_accrued_interest"]
        opened = ASOF_DATE - pd.Timedelta(days=int(rng.integers(1, 9)))
        break_log_rows.append({
            "break_id": f"BRK-{break_id:05d}", "position_id": row["position_id"],
            "break_type": btype, "opened_date": opened.date().isoformat(),
            "resolved_date": None, "status": "Open",
            "dollar_value": round(abs(cust["custodian_market_value"] - row["book_market_value"]), 2),
        })
        break_id += 1

    elif btype == "Quantity / Trade Timing":
        settle_convention_days = 1 if row["sector"] in ("US Treasury", "Agency") else 2
        overdue = rng.random() < 0.30  # a subset are genuinely past expected settlement, not just in transit
        trade_par = round(rng.uniform(100_000, 2_000_000) / 25_000) * 25_000
        direction = rng.choice([-1, 1])  # buy not yet settled (+) vs sell not yet settled (-)
        cust["custodian_quantity"] = row["book_quantity"] - direction * trade_par
        cust["custodian_price"] = row["book_price"]
        cust["custodian_market_value"] = round(cust["custodian_quantity"] / 100 * row["book_price"], 2)
        cust["custodian_accrued_interest"] = round(
            cust["custodian_quantity"] / row["face_value"] * row["book_accrued_interest"], 2
        )
        if overdue:
            opened = ASOF_DATE - pd.Timedelta(days=int(rng.integers(settle_convention_days + 3, 18)))
        else:
            opened = ASOF_DATE - pd.Timedelta(days=int(rng.integers(0, settle_convention_days + 1)))
        break_log_rows.append({
            "break_id": f"BRK-{break_id:05d}", "position_id": row["position_id"],
            "break_type": btype, "opened_date": opened.date().isoformat(),
            "resolved_date": None, "status": "Open",
            "dollar_value": round(abs(cust["custodian_market_value"] - row["book_market_value"]), 2),
        })
        break_id += 1

    elif btype == "Accrued Interest Difference":
        other_convention = "30/360" if row["day_count_convention"] == "ACT/ACT" else "ACT/ACT"
        last_c = pd.Timestamp(row["last_coupon_date"])
        next_c = pd.Timestamp(row["next_coupon_date"])
        cust_accrued = accrued_interest(row["face_value"], row["coupon_rate"], last_c, next_c, ASOF_DATE, other_convention)
        cust["custodian_accrued_interest"] = round(cust_accrued, 2)
        cust["custodian_price"] = row["book_price"]
        cust["custodian_quantity"] = row["book_quantity"]
        cust["custodian_market_value"] = row["book_market_value"]
        opened = ASOF_DATE - pd.Timedelta(days=int(rng.integers(1, 12)))
        break_log_rows.append({
            "break_id": f"BRK-{break_id:05d}", "position_id": row["position_id"],
            "break_type": btype, "opened_date": opened.date().isoformat(),
            "resolved_date": None, "status": "Open",
            "dollar_value": round(abs(cust["custodian_accrued_interest"] - row["book_accrued_interest"]), 2),
        })
        break_id += 1

    else:  # Clean
        cust["custodian_price"] = row["book_price"]
        cust["custodian_quantity"] = row["book_quantity"]
        cust["custodian_market_value"] = row["book_market_value"]
        cust["custodian_accrued_interest"] = row["book_accrued_interest"]

    custodian_rows.append(cust)

# A handful of extra positions the custodian carries that the book hasn't
# booked yet (e.g. a corporate-action exchange processed by the custodian
# before the firm's accounting system caught up).
N_EXTRA = 2
extra_position_ids = []
for j in range(N_EXTRA):
    sector = "Corporate IG"
    years_remaining = float(rng.uniform(2, 8))
    ytm = curve_yield(years_remaining) + 0.009
    coupon_rate = round(ytm / 0.00125) * 0.00125
    price = price_bond(coupon_rate, years_remaining, ytm)
    face_value = round(rng.uniform(500_000, 2_000_000) / 25_000) * 25_000
    extra_id = f"POS-{pos_id:04d}"
    custodian_rows.append({
        "position_id": extra_id, "cusip": f"CI{pos_id:06d}", "issuer": rng.choice(ISSUERS["Corporate IG"]),
        "sector": sector, "day_count_convention": "30/360", "coupon_rate": round(coupon_rate, 5),
        "coupon_months": "3/9", "coupon_day": 15, "maturity_date": (ASOF_DATE + pd.Timedelta(days=round(years_remaining * 365.25))).date().isoformat(),
        "years_remaining": round(years_remaining, 2), "ytm": round(ytm, 5),
        "last_coupon_date": (ASOF_DATE - pd.Timedelta(days=30)).date().isoformat(),
        "next_coupon_date": (ASOF_DATE + pd.Timedelta(days=150)).date().isoformat(),
        "face_value": face_value, "book_price": np.nan, "book_market_value": np.nan,
        "book_accrued_interest": np.nan, "book_quantity": np.nan,
        "custodian_price": round(price, 4), "custodian_quantity": face_value,
        "custodian_market_value": round(face_value / 100 * price, 2), "custodian_accrued_interest": 0.0,
    })
    extra_position_ids.append(extra_id)
    opened = ASOF_DATE - pd.Timedelta(days=int(rng.integers(1, 8)))
    break_log_rows.append({
        "break_id": f"BRK-{break_id:05d}", "position_id": extra_id,
        "break_type": "Extra at Custodian", "opened_date": opened.date().isoformat(),
        "resolved_date": None, "status": "Open",
        "dollar_value": round(face_value / 100 * price, 2),
    })
    break_id += 1
    pos_id += 1

custodian = pd.DataFrame(custodian_rows)

# ---- Historical break log: already-resolved breaks earlier in the period ----
# These closed out before month-end, so they don't appear as a numeric diff in
# the snapshot above, but they're real reconciliation work the ops team did
# this period and feed total-breaks-this-period / avg-days-to-resolve KPIs.
RESOLVED_BREAK_TYPES = ["Price Difference", "Quantity / Trade Timing", "Accrued Interest Difference",
                         "Missing at Custodian", "Extra at Custodian"]
RESOLUTION_LAG_RANGE = {
    "Price Difference": (1, 5),
    "Quantity / Trade Timing": (1, 4),
    "Accrued Interest Difference": (2, 7),
    "Missing at Custodian": (4, 18),
    "Extra at Custodian": (3, 15),
}
N_RESOLVED = 38
resolved_positions = rng.choice(book["position_id"].values, size=N_RESOLVED, replace=True)
for pid in resolved_positions:
    btype = rng.choice(RESOLVED_BREAK_TYPES)
    lo, hi = RESOLUTION_LAG_RANGE[btype]
    opened = HISTORY_START + pd.Timedelta(days=int(rng.integers(0, 40)))
    resolved = opened + pd.Timedelta(days=int(rng.integers(lo, hi + 1)))
    if resolved > ASOF_DATE:
        resolved = ASOF_DATE - pd.Timedelta(days=1)
    dollar_value = round(rng.uniform(400, 45_000), 2)
    break_log_rows.append({
        "break_id": f"BRK-{break_id:05d}", "position_id": pid, "break_type": btype,
        "opened_date": opened.date().isoformat(), "resolved_date": resolved.date().isoformat(),
        "status": "Resolved", "dollar_value": dollar_value,
    })
    break_id += 1

break_log = pd.DataFrame(break_log_rows)

# ==============================================================================
# Income events: coupon accruals booked vs. cash actually received
# ==============================================================================
INCOME_LOOKBACK_DAYS = 150  # wider than the break-log window so enough coupon
# events fall close enough to month-end that a realistic handful are still
# genuinely outstanding across every aging bucket, not just received same-day.
INCOME_LOOKBACK_START = ASOF_DATE - pd.Timedelta(days=INCOME_LOOKBACK_DAYS)

income_rows = []
event_id = 1
for _, row in book.iterrows():
    last_coupon = pd.Timestamp(row["last_coupon_date"])
    if last_coupon < INCOME_LOOKBACK_START:
        continue  # no coupon event in the trailing lookback window
    coupon_amount = round(row["face_value"] / 100 * row["coupon_rate"] / 2, 2)
    lag_choice = rng.random()
    if lag_choice < 0.40:
        lag_days = 0
    elif lag_choice < 0.55:
        lag_days = int(rng.integers(1, 3))
    elif lag_choice < 0.70:
        lag_days = int(rng.integers(3, 6))
    elif lag_choice < 0.86:
        lag_days = int(rng.integers(6, 16))
    else:
        lag_days = int(rng.integers(16, 60))
    received_date = last_coupon + pd.Timedelta(days=lag_days)

    if received_date <= ASOF_DATE:
        status = "Received"
        age_days = lag_days
    else:
        status = "Outstanding"
        age_days = (ASOF_DATE - last_coupon).days

    income_rows.append({
        "event_id": f"INC-{event_id:05d}", "position_id": row["position_id"], "issuer": row["issuer"],
        "sector": row["sector"], "expected_date": last_coupon.date().isoformat(),
        "income_amount_booked": coupon_amount,
        "cash_received_date": received_date.date().isoformat() if status == "Received" else None,
        "status": status, "days_late_or_outstanding": age_days,
        "aging_bucket": bucket_days(age_days) if status == "Outstanding" else None,
    })
    event_id += 1

    # Feed genuinely late settlements (beyond a normal T+3 processing float)
    # into the break log as a Corporate Action Timing break, so the general
    # exception-by-root-cause view and the income receivable view reconcile
    # to the same underlying events.
    if age_days > 3:
        opened = last_coupon + pd.Timedelta(days=3)
        break_log_rows_extra = {
            "break_id": f"BRK-{break_id:05d}", "position_id": row["position_id"],
            "break_type": "Corporate Action Timing", "opened_date": opened.date().isoformat(),
            "resolved_date": received_date.date().isoformat() if status == "Received" else None,
            "status": "Resolved" if status == "Received" else "Open",
            "dollar_value": coupon_amount,
        }
        break_log_rows.append(break_log_rows_extra)
        break_id += 1

income_events = pd.DataFrame(income_rows)
break_log = pd.DataFrame(break_log_rows)  # rebuild including corporate-action rows

# ==============================================================================
# Collateral tracker: a small set of repo / derivative-margin positions
# ==============================================================================
COUNTERPARTIES = ["Meridian Prime Brokerage", "Harborview Bank NA", "Northgate Securities",
                   "Cascade Global Markets", "Sterling Clearing Corp", "Oakmont Prime Services"]
INSTRUMENTS = [("Repo", 0.02), ("IRS Margin", 0.06), ("TRS Margin", 0.08)]
COLLATERAL_TYPES = ["Cash (USD)", "US Treasury", "Agency MBS"]

collateral_rows = []
N_COLLATERAL = 18
for i in range(N_COLLATERAL):
    counterparty = COUNTERPARTIES[i % len(COUNTERPARTIES)]
    instrument, base_rate = INSTRUMENTS[i % len(INSTRUMENTS)]
    notional = round(rng.uniform(2_000_000, 40_000_000) / 100_000) * 100_000
    rate = base_rate * float(rng.uniform(0.85, 1.15))
    required = round(notional * rate, 2)

    discrepancy_choice = rng.random()
    if discrepancy_choice < 0.72:
        discrepancy_pct = rng.uniform(-0.015, 0.015)  # in tolerance
    elif discrepancy_choice < 0.86:
        discrepancy_pct = -rng.uniform(0.03, 0.12)  # under-collateralized
    else:
        discrepancy_pct = rng.uniform(0.03, 0.14)  # over-collateralized
    posted = round(required * (1 + discrepancy_pct), 2)

    if posted < required * 0.98:
        flag = "Under-Collateralized"
    elif posted > required * 1.02:
        flag = "Over-Collateralized"
    else:
        flag = "In Tolerance"

    collateral_rows.append({
        "collateral_id": f"COL-{i + 1:03d}", "counterparty": counterparty, "instrument_type": instrument,
        "notional": notional, "margin_rate_pct": round(rate * 100, 3), "required_collateral": required,
        "collateral_type": COLLATERAL_TYPES[i % len(COLLATERAL_TYPES)], "posted_collateral": posted,
        "surplus_deficit": round(posted - required, 2),
        "surplus_deficit_pct": round((posted - required) / required * 100, 2),
        "flag": flag, "valuation_date": ASOF_DATE.date().isoformat(),
    })

collateral = pd.DataFrame(collateral_rows)

# ==============================================================================
# Ground truth: which positions actually had a break injected at generation
# time, and what type -- persisted so the reconciliation engine's detection
# can be scored against a known answer key instead of just asserting it works.
# Built purely from bookkeeping already captured above (the `assigned` array
# and `extra_position_ids`); it does not consume any additional random draws,
# so it does not change any other generated figure in this file.
# ==============================================================================
ground_truth = pd.concat([
    pd.DataFrame({"position_id": book["position_id"].values, "injected_break_type": assigned}),
    pd.DataFrame({"position_id": extra_position_ids, "injected_break_type": ["Extra at Custodian"] * N_EXTRA}),
], ignore_index=True)
ground_truth["is_injected_exception"] = ground_truth["injected_break_type"] != "Clean"

# ---- Persist ------------------------------------------------------------------
book.to_csv("data/book_of_record.csv", index=False)
custodian.to_csv("data/custodian_statement.csv", index=False)
break_log.to_csv("data/break_log.csv", index=False)
income_events.to_csv("data/income_events.csv", index=False)
collateral.to_csv("data/collateral_positions.csv", index=False)
ground_truth.to_csv("data/injected_breaks_ground_truth.csv", index=False)

print(f"Book of record: {len(book)} positions")
print(f"Custodian statement: {len(custodian)} positions")
print(f"Break log: {len(break_log)} events ({(break_log['status'] == 'Open').sum()} open, "
      f"{(break_log['status'] == 'Resolved').sum()} resolved)")
print(f"Income events: {len(income_events)} coupon events "
      f"({(income_events['status'] == 'Outstanding').sum()} outstanding)")
print(f"Collateral positions: {len(collateral)} "
      f"({(collateral['flag'] != 'In Tolerance').sum()} flagged)")
print("Saved to data/*.csv")

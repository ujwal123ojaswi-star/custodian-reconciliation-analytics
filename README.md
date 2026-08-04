# Custodian Reconciliation & Portfolio Operations Analytics

Investment operations analytics for a fixed-income portfolio: a firm's internal book of record reconciled against a separately generated custodian bank statement, with realistic reconciliation breaks deliberately injected between the two — the same "independently generated systems of record that should agree but don't" three-way-match pattern used for the SAP Ariba-modeled PO vs. invoice reconciliation in [`supply-chain-ariba-analytics`](https://github.com/ujwal123ojaswi-star/supply-chain-ariba-analytics), applied here to back/middle-office investment operations instead of procurement.

**Data note:** no real custodian, fund administrator, or client portfolio data is involved. This is a self-directed project on synthetic data modeled after realistic custodian-reconciliation workflows, not a claim of professional back-office experience. The bond universe is priced with the same pricing engine and off the same real, live-pulled US Treasury par yield curve used in the companion [`fixed-income-analytics`](https://github.com/ujwal123ojaswi-star/fixed-income-analytics) project (`data/yield_curve_history.csv`, copied unchanged), rather than reinvented from scratch.

## What it does

**Bond universe (`data/generate_data.py`)** — 80 fixed-income positions across US Treasury, Agency, Corporate IG, Corporate HY, and Municipal sectors, priced off the real current Treasury curve plus a sector credit spread, with realistic 1/8-point coupon increments, semiannual coupon schedules, and accrued interest computed under ACT/ACT (Treasury/Agency) or 30/360 (Corporate/Muni) day-count conventions.

**Reconciliation engine (`reconciliation.py`)** — Two layers, matching how real reconciliation platforms are actually built:
1. **Position-level match**: independently re-derives every exception straight from comparing book vs. custodian numbers (price, quantity, accrued interest, and presence on each side via an outer merge) — it does not read any injected label to decide what's broken.
2. **Break-tracking log** (`data/break_log.csv`): the persistent break inventory an ops team works exceptions out of over time, carrying opened/resolved dates that a single point-in-time snapshot can never provide on its own (aging and days-to-resolve are meaningless without a tracked history).

A cross-check at the end proves the two layers agree exactly — **19 merge-detected exceptions vs. 19 open in the break log, 0 mismatches** — the same style of validation used in `fixed-income-analytics` (YTM round-trip) and `clinical-data-interop` (HL7v2/C-CDA reconciliation).

**Exception classification** by root cause: Price Difference, Quantity / Trade Timing (unsettled or overdue-settlement trades), Accrued Interest Difference (day-count convention mismatches), Missing at Custodian, Extra at Custodian, and Corporate Action Timing (late coupon cash vs. booked accrual).

**Open break aging** — every currently open exception aged by days outstanding into 0-5 / 6-15 / 16-30 / 30+ day buckets, sourced from the break-tracking log.

**Income receivable aging (`incomeReceivableAging`)** — coupon income booked vs. cash actually received from the custodian across 66 coupon events in the trailing period, with outstanding receivables aged into the same bucket scheme.

**Collateral tracker** — posted vs. required collateral across 18 repo and derivative-margin positions spanning 6 counterparties, flagging under- and over-collateralized positions.

**Headline results (as of the 2026-07-31 snapshot):**
- 82 positions reconciled (book ∪ custodian), 23.17% exception rate (19 positions)
- $542.5M total portfolio market value; $9.22M in open break dollar value (1.70% of the portfolio)
- 87 total breaks identified this period (64 resolved, 23 open); average 8.9 days to resolve
- $8,070 of income receivable outstanding across 4 events, oldest 18 days
- Collateral: $23.85M required vs. $23.62M posted (-$222K net), 4 under- and 2 over-collateralized positions flagged

**Deliverable** (`build_workbook.py` → `output/Custodian_Reconciliation_Workbook.xlsx`) — KPI Summary, Reconciliation Exceptions, Exceptions by Root Cause, Open Break Aging, Income Receivable Aging, Collateral Tracker, and Sector Breakdown tabs with native charts and conditional formatting.

## Stack

Python (`pandas`/`numpy`), openpyxl (Excel workbook with native charts and conditional formatting).

## Repo layout

```
bond_pricing.py          bond pricing engine, vendored from fixed-income-analytics
data/generate_data.py    synthetic book-of-record + custodian statement generator (with injected breaks)
reconciliation.py        position matching, exception classification, aging, income receivable, collateral, KPIs
build_workbook.py        Excel workbook build
data/, output/           generated data + analysis results
```

## Run it

```
pip install -r requirements.txt
python data/generate_data.py
python reconciliation.py
python build_workbook.py
```

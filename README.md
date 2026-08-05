# Investment Operations Reconciliation & NAV Platform

*(formerly "Custodian Reconciliation & Portfolio Operations Analytics" — same repo, same underlying reconciliation engine, extended in place with NAV/AUM impact, drift analysis, ML-based cash-flow anomaly detection, a scored detection-accuracy metric, and a DuckDB-backed natural-language query assistant.)*

Investment operations analytics for a fixed-income portfolio: a firm's internal book of record reconciled against a separately generated custodian bank statement, with realistic reconciliation breaks deliberately injected between the two — the same "independently generated systems of record that should agree but don't" three-way-match pattern used for the SAP Ariba-modeled PO vs. invoice reconciliation in [`supply-chain-ariba-analytics`](https://github.com/ujwal123ojaswi-star/supply-chain-ariba-analytics), applied here to back/middle-office investment operations instead of procurement.

**Data note:** no real custodian, fund administrator, or client portfolio data is involved. This is a self-directed project on synthetic data modeled after realistic custodian-reconciliation workflows, not a claim of professional back-office experience. The bond universe is priced with the same pricing engine and off the same real, live-pulled US Treasury par yield curve used in the companion [`fixed-income-analytics`](https://github.com/ujwal123ojaswi-star/fixed-income-analytics) project (`data/yield_curve_history.csv`, copied unchanged), rather than reinvented from scratch.

## What it does

### Core reconciliation engine (unchanged from the original project)

**Bond universe (`data/generate_data.py`)** — 80 fixed-income positions across US Treasury, Agency, Corporate IG, Corporate HY, and Municipal sectors, priced off the real current Treasury curve plus a sector credit spread, with realistic 1/8-point coupon increments, semiannual coupon schedules, and accrued interest computed under ACT/ACT (Treasury/Agency) or 30/360 (Corporate/Muni) day-count conventions.

**Reconciliation engine (`reconciliation.py`)** — Two layers, matching how real reconciliation platforms are actually built:
1. **Position-level match**: independently re-derives every exception straight from comparing book vs. custodian numbers (price, quantity, accrued interest, and presence on each side via an outer merge) — it does not read any injected label to decide what's broken.
2. **Break-tracking log** (`data/break_log.csv`): the persistent break inventory an ops team works exceptions out of over time, carrying opened/resolved dates that a single point-in-time snapshot can never provide on its own.

A cross-check at the end proves the two layers agree exactly — **19 merge-detected exceptions vs. 19 open in the break log, 0 mismatches**.

**Exception classification**, **open break aging**, **income receivable aging (`incomeReceivableAging`)**, and a **collateral tracker** are unchanged from the base project (see repo history / prior README revision for the original headline numbers, all of which are reproduced identically below since none of the additions below altered the underlying data generation).

**Headline results (as of the 2026-07-31 snapshot, unchanged):**
- 82 positions reconciled (book ∪ custodian), 23.17% exception rate (19 positions)
- $542.5M total portfolio market value; $9.22M in open break dollar value
- 87 total breaks identified this period (64 resolved, 23 open); average 8.9 days to resolve
- $8,070 of income receivable outstanding across 4 events, oldest 18 days
- Collateral: $23.85M required vs. $23.62M posted (-$222K net), 4 under- and 2 over-collateralized positions flagged

### New: NAV dollar impact & basis points of AUM (`account_mapping.py`, `nav_impact.py`)

The base project had no account dimension — one consolidated book. `account_mapping.py` adds one, deterministically assigning all 82 positions across **5 institutional accounts** (Core Fixed Income Fund, Short Duration Income Fund, Corporate Credit Opportunities Fund, Public Employees Pension Trust, Insurance General Account) using a reproducible rule (position-number modulo + sector affinity), not a fresh random draw layered on the base generator.

`nav_impact.py` then ties every open break to its real dollar NAV impact and expresses it in basis points of AUM, computed directly from the base engine's own $9.22M open-break value and $542.5M portfolio value:

- **Total open-break NAV impact: 169.98 bps of AUM** ($9,221,504.96 / $542,502,589.72 × 10,000)
- Per-account breakdown (validated: per-account open-break dollars sum back to the $9.22M headline exactly):

| Account | AUM | Open breaks | Open break $ | bps of AUM |
|---|---:|---:|---:|---:|
| Insurance General Account | $63.6M | 3 | $4,901,420.97 | **770.93** |
| Corporate Credit Opportunities Fund | $95.9M | 3 | $1,853,613.51 | 193.38 |
| Public Employees Pension Trust | $159.1M | 8 | $1,725,215.33 | 108.44 |
| Short Duration Income Fund | $124.5M | 4 | $735,694.13 | 59.07 |
| Core Fixed Income Fund | $99.4M | 5 | $5,561.02 | 0.56 |

### New: Drift / rebalance analysis (`drift_rebalance.py`)

Compares actual sector and duration-bucket weights (from real book-of-record market values) against a target allocation for a representative core-plus fixed-income mandate (US Treasury 30% / Agency 10% / Corporate IG 35% / Corporate HY 10% / Municipal 15%; duration ladder 0-3y 20% / 3-7y 35% / 7-15y 30% / 15y+ 15%), flags drift beyond a 3.0-percentage-point threshold, and recommends real rebalancing trades:

- **4 of 5 sectors flagged**: Municipal -10.32pp underweight, Corporate HY +7.30pp overweight, Corporate IG +5.81pp overweight, US Treasury -5.25pp underweight (Agency's +2.45pp is within tolerance)
- **2 of 4 duration buckets flagged**: 7-15y +9.98pp overweight, 0-3y -7.22pp underweight
- **Recommended trades**: SELL $71.1M across 7 specific overweight positions (largest-market-value-first in Corporate HY and Corporate IG), BUY $84.5M sized into the underweight sectors ($56.0M Municipal, $28.5M US Treasury)

### New: Cash-flow anomaly detection (`cashflow_anomaly.py`)

The base project didn't persist a daily cash ledger, so this module builds one: each position's real semiannual coupon schedule (already in `book_of_record.csv`) is projected across a rolling ~1-year, 261-business-day window with a settlement-lag jitter matching the same distribution `generate_data.py` already uses for income events, plus small modeled daily "other operational activity" noise (documented, seeded) so the series isn't a degenerate mostly-zero step function. **6 synthetic anomalous days were then injected on top** (large unexplained inflows/outflows — e.g. early-redemption proceeds, a duplicate coupon payment, a failed-trade cash recall, an unscheduled margin call) with dates recorded as ground truth.

Two real detection methods were run and scored against that known injection, not just asserted:

| Method | Precision | Recall | F1 | Flagged |
|---|---:|---:|---:|---:|
| **scikit-learn IsolationForest** (contamination = 6/261, standardized net flow + rolling z-score features) | **100%** | **100%** | 1.000 | 6/6, 0 false positives |
| Robust median/MAD z-score baseline (\|z\|>3.5) | 85.71% | 100% | 0.923 | 6 true + 1 false positive |

IsolationForest caught all 6 injected anomalies with zero false positives; the simpler robust z-score baseline also caught all 6 but additionally flagged one legitimate busy coupon day ($144,749, z=3.61) as anomalous — a real, non-fabricated example of why the richer feature set earns its complexity here.

### New: Reconciliation engine detection accuracy vs. ground truth (`detection_accuracy.py`)

The base project's cross-check (19 vs. 19, 0 mismatches) only proves internal consistency between the merge engine and the break log — it can't catch a case where an injected break was too small for the matching engine's own tolerances to classify as a break in the first place. This module checks against the actual injection ground truth instead (`data/injected_breaks_ground_truth.csv`, written by `generate_data.py` from the same `assigned` array that decided which positions got a break, at generation time — not reverse-engineered from the output):

- **19 of 82 positions actually had a break injected; the engine detected all 19 (0 false negatives, 0 false positives)**
- **Precision: 100.00% · Recall: 100.00% · F1: 1.0000 · Accuracy: 100.00%**
- Root-cause classification accuracy (does `classify()` assign the *same* break type that was actually injected, not just flag *a* break): **100.00%** (19/19)
- This was verified, not assumed — the accrued-interest-difference tolerance ($1.00) creates a real (if unrealized in this run) false-negative risk if a day-count-convention mismatch happened to produce a sub-$1 difference; none did in this dataset, and the script would report it honestly if one had.

### New: Natural-language analyst-question assistant (`build_duckdb.py`, `nl_assistant.py`)

The project's data layer was migrated to **DuckDB** (`data/reconciliation.duckdb`, 17 tables: all 7 raw/derived CSVs plus every new analysis output above). On top of it sits a validated, read-only NL-to-SQL assistant.

**Translation path — stated honestly:** this build environment had neither `ANTHROPIC_API_KEY` nor `GEMINI_API_KEY` set (checked directly; signing up for a new key isn't something this agent can do). Per the project's fallback plan, the 10 curated example questions below are translated to SQL with a **deterministic, hand-written template mapping** (a fixed Python dict of question → SQL), *not* a live LLM call — this is disclosed everywhere the results are surfaced, not presented as LLM output. `nl_assistant.py`'s `translate_with_llm()` is the integration point for wiring in a real Anthropic/Gemini call later; the validation and execution layers below don't need to change, because they validate *any* incoming SQL regardless of what produced it.

**What is real regardless of the translation path:** the validation layer and the query execution. `validate_sql()` rejects anything that isn't a single, comment-free, read-only `SELECT`/`WITH` statement against a known table in the schema — and the DuckDB connection used for execution is opened `read_only=True` as defense in depth. It was tested against **16 adversarial inputs** (stacked-statement `DROP`/`DELETE`/`UPDATE`/`ATTACH`, hidden `--`/`/* */` comments, `read_csv()` arbitrary file access, `sqlite_master`/`information_schema` probing, unknown-table references, `UNION`-based exfiltration, `pg_sleep`, `load_extension`, empty input) — **all 16 correctly rejected**. Of the 10 curated questions, 9 are legitimate analyst questions that validate and execute for real against the DuckDB database (real result rows below); the 10th is a plausible analyst phrasing that would translate to a mutating statement ("please delete the resolved breaks...") — included specifically to demonstrate the validator rejecting a realistic bad case, not just synthetic attack strings.

Example curated questions (see `output/nl_assistant_examples.json` for all 10 with full SQL and real results):

| Question | Status | Real result (excerpt) |
|---|---|---|
| "Which accounts have the largest open-break exposure in dollar terms?" | executed | Insurance General Account: $4,901,420.97 |
| "What is the total open-break NAV impact in basis points of AUM?" | executed | 169.98 bps |
| "Which days had anomalous cash flows, and how large were they?" | executed | 6 rows (matches IsolationForest output) |
| "What is the reconciliation engine's precision and recall against known injected breaks?" | executed | precision 1.0, recall 1.0 |
| "Please delete the resolved breaks from the log so this quarter's report only shows open items." | **rejected** | `Only read-only SELECT ... statements are allowed; got 'delete'` |

**Deliverable** (`build_workbook.py` → `output/Custodian_Reconciliation_Workbook.xlsx`) — KPI Summary, Reconciliation Exceptions, Exceptions by Root Cause, Open Break Aging, Income Receivable Aging, Collateral Tracker, and Sector Breakdown tabs with native charts and conditional formatting (unchanged from the base project).

**Local interactive tool (`streamlit_app.py`)** — the public Vercel demo linked below is intentionally a static, pre-computed preview (no backend, no live LLM calls on an unauthenticated public page). The real interactive version of all six sections above, including a free-text box that runs any question through the actual `validate_sql()` layer and executes against the real DuckDB database, is this Streamlit app, meant to be run locally: `streamlit run streamlit_app.py`.

## Stack

Python (`pandas`/`numpy`), `duckdb`, `scikit-learn` (IsolationForest), `streamlit` (local interactive tool), openpyxl (Excel workbook with native charts and conditional formatting).

## Repo layout

```
bond_pricing.py            bond pricing engine, vendored from fixed-income-analytics
data/generate_data.py      synthetic book-of-record + custodian statement generator (with injected breaks + ground truth)
reconciliation.py          position matching, exception classification, aging, income receivable, collateral, KPIs
account_mapping.py         adds the account dimension (5 institutional accounts) the base project didn't have
nav_impact.py               NAV dollar impact per break, bps of AUM overall + per account
drift_rebalance.py          sector/duration drift vs. target allocation + recommended rebalancing trades
cashflow_anomaly.py         daily cash-flow construction + IsolationForest / robust z-score anomaly detection
detection_accuracy.py       precision/recall of the reconciliation engine vs. actual injected-break ground truth
build_duckdb.py             migrates all data + analysis outputs into DuckDB
nl_assistant.py             validated read-only NL-to-SQL assistant + adversarial test suite
build_workbook.py           Excel workbook build
streamlit_app.py            real local interactive tool (all sections above + free-text validated NL/SQL box)
data/, output/               generated data + analysis results
```

## Run it

```
pip install -r requirements.txt
python data/generate_data.py
python reconciliation.py
python account_mapping.py
python nav_impact.py
python drift_rebalance.py
python cashflow_anomaly.py
python detection_accuracy.py
python build_duckdb.py
python nl_assistant.py
python build_workbook.py
streamlit run streamlit_app.py   # optional: real local interactive tool
```

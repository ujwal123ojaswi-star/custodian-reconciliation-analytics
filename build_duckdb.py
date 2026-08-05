"""
Migrates the project's data layer to DuckDB: every CSV data file plus every
derived analysis output (NAV impact, drift/rebalance, cash-flow anomalies,
detection accuracy, account mapping) is loaded into a single on-disk DuckDB
database, which is the read-only backing store the NL-to-SQL assistant
(nl_assistant.py) queries. Re-run any time after regenerating data/analysis
outputs to refresh it.
"""
import json

import duckdb
import pandas as pd

DB_PATH = "data/reconciliation.duckdb"

con = duckdb.connect(DB_PATH)

# ---- Raw data tables --------------------------------------------------------
book_of_record = pd.read_csv("data/book_of_record.csv")
custodian_statement = pd.read_csv("data/custodian_statement.csv")
break_log = pd.read_csv("data/break_log.csv")
income_events = pd.read_csv("data/income_events.csv")
collateral_positions = pd.read_csv("data/collateral_positions.csv")
account_mapping = pd.read_csv("data/account_mapping.csv")
injected_breaks_ground_truth = pd.read_csv("data/injected_breaks_ground_truth.csv")

con.execute("DROP TABLE IF EXISTS book_of_record")
con.execute("DROP TABLE IF EXISTS custodian_statement")
con.execute("DROP TABLE IF EXISTS break_log")
con.execute("DROP TABLE IF EXISTS income_events")
con.execute("DROP TABLE IF EXISTS collateral_positions")
con.execute("DROP TABLE IF EXISTS account_mapping")
con.execute("DROP TABLE IF EXISTS injected_breaks_ground_truth")
con.execute("CREATE TABLE book_of_record AS SELECT * FROM book_of_record")
con.execute("CREATE TABLE custodian_statement AS SELECT * FROM custodian_statement")
con.execute("CREATE TABLE break_log AS SELECT * FROM break_log")
con.execute("CREATE TABLE income_events AS SELECT * FROM income_events")
con.execute("CREATE TABLE collateral_positions AS SELECT * FROM collateral_positions")
con.execute("CREATE TABLE account_mapping AS SELECT * FROM account_mapping")
con.execute("CREATE TABLE injected_breaks_ground_truth AS SELECT * FROM injected_breaks_ground_truth")

# ---- Derived analysis tables -------------------------------------------------
with open("output/analysis_results.json") as f:
    analysis = json.load(f)
exception_detail = pd.DataFrame(analysis["exceptionDetail"])
exceptions_by_root_cause = pd.DataFrame(analysis["exceptionsByRootCause"])
open_break_aging = pd.DataFrame(analysis["openBreakAging"])
sector_breakdown = pd.DataFrame(analysis["sectorBreakdown"])

con.execute("DROP TABLE IF EXISTS exception_detail")
con.execute("DROP TABLE IF EXISTS exceptions_by_root_cause")
con.execute("DROP TABLE IF EXISTS open_break_aging")
con.execute("DROP TABLE IF EXISTS sector_breakdown")
con.execute("CREATE TABLE exception_detail AS SELECT * FROM exception_detail")
con.execute("CREATE TABLE exceptions_by_root_cause AS SELECT * FROM exceptions_by_root_cause")
con.execute("CREATE TABLE open_break_aging AS SELECT * FROM open_break_aging")
con.execute("CREATE TABLE sector_breakdown AS SELECT * FROM sector_breakdown")

with open("output/nav_impact_results.json") as f:
    nav_impact = json.load(f)
nav_impact_by_account = pd.DataFrame(nav_impact["byAccount"])
con.execute("DROP TABLE IF EXISTS nav_impact_by_account")
con.execute("CREATE TABLE nav_impact_by_account AS SELECT * FROM nav_impact_by_account")

with open("output/drift_rebalance_results.json") as f:
    drift = json.load(f)
sector_drift = pd.DataFrame(drift["sectorDrift"])
duration_drift = pd.DataFrame(drift["durationDrift"])
recommended_sell_trades = pd.DataFrame(drift["recommendedTrades"]["sells"])
con.execute("DROP TABLE IF EXISTS sector_drift")
con.execute("DROP TABLE IF EXISTS duration_drift")
con.execute("DROP TABLE IF EXISTS recommended_sell_trades")
con.execute("CREATE TABLE sector_drift AS SELECT * FROM sector_drift")
con.execute("CREATE TABLE duration_drift AS SELECT * FROM duration_drift")
if len(recommended_sell_trades):
    con.execute("CREATE TABLE recommended_sell_trades AS SELECT * FROM recommended_sell_trades")

with open("output/cashflow_anomaly_results.json") as f:
    cashflow = json.load(f)
cashflow_daily = pd.DataFrame(cashflow["dailySeries"])
con.execute("DROP TABLE IF EXISTS cashflow_daily")
con.execute("CREATE TABLE cashflow_daily AS SELECT * FROM cashflow_daily")

with open("output/detection_accuracy_results.json") as f:
    detection = json.load(f)
detection_accuracy_summary = pd.DataFrame([{
    "groundTruthTotalPositions": detection["groundTruthTotalPositions"],
    "groundTruthInjectedExceptions": detection["groundTruthInjectedExceptions"],
    "truePositives": detection["confusionMatrix"]["truePositives"],
    "falsePositives": detection["confusionMatrix"]["falsePositives"],
    "falseNegatives": detection["confusionMatrix"]["falseNegatives"],
    "trueNegatives": detection["confusionMatrix"]["trueNegatives"],
    "precision": detection["precision"],
    "recall": detection["recall"],
    "f1": detection["f1"],
    "rootCauseClassificationAccuracy": detection["rootCauseClassificationAccuracy"],
}])
con.execute("DROP TABLE IF EXISTS reconciliation_detection_accuracy")
con.execute("CREATE TABLE reconciliation_detection_accuracy AS SELECT * FROM detection_accuracy_summary")

tables = con.execute("SELECT table_name FROM information_schema.tables WHERE table_schema='main' ORDER BY 1").fetchall()
print(f"Built {DB_PATH} with {len(tables)} tables:")
for (t,) in tables:
    n = con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
    print(f"  {t}: {n} rows")

con.close()

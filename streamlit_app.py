"""
Real local analysis tool for this project (per the project's own stack note:
the public Vercel demo stays a static, no-backend preview of pre-computed
results for cost/abuse-safety reasons; this Streamlit app is the actual
interactive tool, meant to be run locally against the real DuckDB database
this repo builds).

Run with:  streamlit run streamlit_app.py
(requires: python data/generate_data.py && python reconciliation.py &&
python account_mapping.py && python nav_impact.py && python drift_rebalance.py
&& python cashflow_anomaly.py && python detection_accuracy.py &&
python build_duckdb.py  to have been run first, same as any other output/ consumer)
"""
import json

import duckdb
import pandas as pd
import streamlit as st

from nl_assistant import CURATED_QUESTIONS, get_allowed_tables, validate_sql

st.set_page_config(page_title="Investment Operations Reconciliation & NAV Platform", layout="wide")

DB_PATH = "data/reconciliation.duckdb"


@st.cache_resource
def get_connection():
    return duckdb.connect(DB_PATH, read_only=True)


@st.cache_data
def load_json(path: str):
    with open(path) as f:
        return json.load(f)


con = get_connection()
allowed_tables = get_allowed_tables(con)

st.title("Investment Operations Reconciliation & NAV Platform")
st.caption(
    "Local analysis tool backed by the real DuckDB database this repo builds. "
    "The public Vercel demo is a static preview of pre-computed results only; "
    "this app is the actual interactive tool."
)

tab_recon, tab_nav, tab_drift, tab_anomaly, tab_detect, tab_nl = st.tabs(
    ["Reconciliation", "NAV Impact / bps of AUM", "Drift & Rebalancing",
     "Cash-Flow Anomalies", "Detection Accuracy", "Ask a Question (NL -> SQL)"]
)

with tab_recon:
    analysis = load_json("output/analysis_results.json")
    k = analysis["kpis"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total positions", k["totalPositions"])
    c2.metric("Exception rate", f"{k['exceptionRatePct']:.2f}%")
    c3.metric("Open break $ value", f"${k['openBreakDollarValue']:,.0f}")
    c4.metric("Avg days to resolve", f"{k['avgDaysToResolve']:.1f}")
    st.dataframe(pd.DataFrame(analysis["exceptionDetail"]), use_container_width=True)

with tab_nav:
    nav = load_json("output/nav_impact_results.json")
    st.metric("Open-break NAV impact", f"{nav['headline']['openBreakImpactBpsOfAum']:.2f} bps of AUM",
              help=f"${nav['headline']['openBreakDollarValue']:,.2f} / ${nav['headline']['totalPortfolioMarketValue']:,.2f} AUM")
    st.dataframe(pd.DataFrame(nav["byAccount"]), use_container_width=True)
    st.caption(f"Validation: per-account sum = ${nav['validation']['sumOfPerAccountOpenBreakDollarValue']:,.2f} "
               f"vs. headline ${nav['validation']['headlineOpenBreakDollarValue']:,.2f} "
               f"(matches: {nav['validation']['matches']})")

with tab_drift:
    drift = load_json("output/drift_rebalance_results.json")
    st.subheader("Sector drift vs. target")
    st.dataframe(pd.DataFrame(drift["sectorDrift"]), use_container_width=True)
    st.subheader("Duration-bucket drift vs. target")
    st.dataframe(pd.DataFrame(drift["durationDrift"]), use_container_width=True)
    st.subheader("Recommended trades")
    st.write(f"SELL ${drift['recommendedTrades']['totalSellUsd']:,.0f} across "
             f"{len(drift['recommendedTrades']['sells'])} positions; "
             f"BUY ${drift['recommendedTrades']['totalBuyUsd']:,.0f} across "
             f"{len(drift['recommendedTrades']['buys'])} underweight sectors")
    st.dataframe(pd.DataFrame(drift["recommendedTrades"]["sells"]), use_container_width=True)
    st.dataframe(pd.DataFrame(drift["recommendedTrades"]["buys"]), use_container_width=True)

with tab_anomaly:
    cf = load_json("output/cashflow_anomaly_results.json")
    c1, c2 = st.columns(2)
    c1.json(cf["isolationForest"])
    c2.json(cf["robustZScore"])
    df = pd.DataFrame(cf["dailySeries"])
    df["date"] = pd.to_datetime(df["date"])
    st.line_chart(df.set_index("date")["net_cash_flow"])
    st.dataframe(pd.DataFrame(cf["flaggedDaysIsolationForest"]), use_container_width=True)

with tab_detect:
    det = load_json("output/detection_accuracy_results.json")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Precision", f"{det['precision'] * 100:.2f}%")
    c2.metric("Recall", f"{det['recall'] * 100:.2f}%")
    c3.metric("F1", f"{det['f1']:.4f}")
    c4.metric("Root-cause accuracy", f"{det['rootCauseClassificationAccuracy'] * 100:.2f}%")
    st.json(det["confusionMatrix"])

with tab_nl:
    st.write(
        "Type a question and pick the closest curated template, or write raw SQL directly -- "
        "either way it goes through the real `validate_sql()` validation layer and executes "
        "against the real DuckDB database. No live LLM call is made here (see README for why); "
        "this box exercises the same validation + execution path the curated demo examples use."
    )
    options = ["(write raw SQL below instead)"] + [q["question"] for q in CURATED_QUESTIONS]
    choice = st.selectbox("Curated question templates", options)
    default_sql = ""
    if choice != options[0]:
        default_sql = next(q["sql"] for q in CURATED_QUESTIONS if q["question"] == choice)
    sql = st.text_area("SQL to validate + execute", value=default_sql, height=100)
    if st.button("Run"):
        is_valid, reason = validate_sql(sql, allowed_tables)
        if not is_valid:
            st.error(f"Rejected by validation layer: {reason}")
        else:
            try:
                st.success("Validated -- executing against DuckDB (read-only connection)")
                result_df = con.execute(sql).fetchdf()
                st.dataframe(result_df, use_container_width=True)
            except Exception as e:  # noqa: BLE001
                st.error(f"Validation passed but DuckDB execution failed: {e}")

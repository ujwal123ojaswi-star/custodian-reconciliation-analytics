"""
Natural-language analyst-question assistant, backed by DuckDB.

Translation path (documented honestly, not dressed up as something it isn't):
this build environment had neither ANTHROPIC_API_KEY nor GEMINI_API_KEY set,
and signing up for a new API key isn't something this agent can do. Per the
project's own fallback plan, the translation step for the curated example
questions below uses a deterministic, hand-written template mapping (a plain
Python dict of fixed question -> fixed SQL) instead of a live LLM call. This
is a rule-based fallback, NOT live LLM output -- it is labeled as such
everywhere it's surfaced (README, JSON output, demo UI). If an LLM key
becomes available later, `translate_with_llm()` below is the integration
point: swap in a real Anthropic/Gemini call there and the validation +
execution layers underneath do not need to change at all, because they were
built to validate *any* incoming SQL regardless of what produced it.

What IS real regardless of the translation path: the SQL validation layer
(`validate_sql`) and the DuckDB execution against the actual reconciliation
database -- every result below is a real query executed against real data,
and the validator is exercised against real adversarial inputs designed to
break it (see `ADVERSARIAL_INPUTS` / `run_adversarial_tests`).
"""
import json
import re

import duckdb

DB_PATH = "data/reconciliation.duckdb"

FORBIDDEN_KEYWORDS = [
    "insert", "update", "delete", "drop", "alter", "create", "truncate", "replace",
    "merge", "grant", "revoke", "attach", "detach", "copy", "export", "import",
    "pragma", "call", "execute", "exec", "vacuum", "analyze", "set", "load",
    "install", "checkpoint", "begin", "commit", "rollback", "transaction",
    "read_csv", "read_parquet", "read_json", "glob", "load_extension",
    "install_extension", "sqlite_master", "information_schema", "pg_sleep",
    "system", "shell", "duckdb_", "current_setting",
]


def get_allowed_tables(con: duckdb.DuckDBPyConnection) -> set:
    rows = con.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
    ).fetchall()
    return {r[0].lower() for r in rows}


def validate_sql(sql: str, allowed_tables: set) -> tuple:
    """Returns (is_valid: bool, reason: str). Rejects anything that isn't a
    single, comment-free, read-only SELECT/WITH statement against a known
    table in the reconciliation schema. Defense in depth: even if this layer
    had a gap, the DuckDB connection used to execute is opened read_only=True,
    so mutating statements fail at the engine level too."""
    if sql is None or not sql.strip():
        return False, "Empty query."
    raw = sql.strip()

    if "--" in raw or "/*" in raw or "*/" in raw:
        return False, "SQL comments are not allowed (common injection-hiding technique)."

    body = raw[:-1].strip() if raw.endswith(";") else raw
    if ";" in body:
        return False, "Multiple SQL statements are not allowed (one statement per query)."

    first_word_match = re.match(r"^\(*\s*([A-Za-z_]+)", body)
    first_word = first_word_match.group(1).lower() if first_word_match else ""
    if first_word not in ("select", "with"):
        return False, f"Only read-only SELECT (or WITH ... SELECT) statements are allowed; got '{first_word or body[:20]}'."

    lowered = body.lower()
    for kw in FORBIDDEN_KEYWORDS:
        if re.search(rf"\b{re.escape(kw)}\b", lowered):
            return False, f"Forbidden keyword detected: '{kw}'."

    referenced = re.findall(r"\b(?:from|join)\s+([a-zA-Z_][a-zA-Z0-9_.\"]*)", body, re.IGNORECASE)
    referenced_clean = [t.strip('"').lower() for t in referenced]
    if not referenced_clean:
        return False, "Could not identify a table reference in the query; rejecting for safety."
    unknown = sorted({t for t in referenced_clean if t.split(".")[0] not in allowed_tables})
    if unknown:
        return False, f"Query references table(s) outside the known read-only schema: {unknown}"

    return True, "OK"


def translate_with_llm(question: str) -> str:
    """Integration point for a real LLM call (Anthropic/Gemini). Not used in
    this build because no API key was available in the environment -- see
    module docstring. Left in place so swapping in a live key later doesn't
    require touching validate_sql() or the execution path."""
    raise NotImplementedError("No ANTHROPIC_API_KEY / GEMINI_API_KEY available in this build environment.")


# ==============================================================================
# Deterministic template fallback: fixed question -> fixed SQL. This is the
# path actually used to produce every result below.
# ==============================================================================
CURATED_QUESTIONS = [
    {
        "question": "Which accounts have the largest open-break exposure in dollar terms?",
        "sql": "SELECT account_id, account_name, aumUsd, openBreakDollarValue, openBreakImpactBpsOfAum "
               "FROM nav_impact_by_account ORDER BY openBreakDollarValue DESC",
    },
    {
        "question": "What is the total open-break NAV impact in basis points of AUM?",
        "sql": "SELECT SUM(openBreakDollarValue) AS total_open_break_usd, SUM(aumUsd) AS total_aum_usd, "
               "SUM(openBreakDollarValue) / SUM(aumUsd) * 10000 AS bps_of_aum FROM nav_impact_by_account",
    },
    {
        "question": "Which sectors are overweight relative to their target allocation?",
        "sql": "SELECT sector, actualPct, targetPct, driftPp, driftUsd FROM sector_drift "
               "WHERE driftPp > 0 ORDER BY driftPp DESC",
    },
    {
        "question": "List the five largest open reconciliation exceptions by dollar value.",
        "sql": "SELECT position_id, issuer, sector, exception_type, break_dollar_value FROM exception_detail "
               "ORDER BY break_dollar_value DESC LIMIT 5",
    },
    {
        "question": "How many income receivable events have been outstanding for more than 15 days?",
        "sql": "SELECT COUNT(*) AS outstanding_over_15_days FROM income_events "
               "WHERE status = 'Outstanding' AND days_late_or_outstanding > 15",
    },
    {
        "question": "Which counterparties are currently under-collateralized, and by how much?",
        "sql": "SELECT collateral_id, counterparty, instrument_type, required_collateral, posted_collateral, "
               "surplus_deficit FROM collateral_positions WHERE flag = 'Under-Collateralized' "
               "ORDER BY surplus_deficit ASC",
    },
    {
        "question": "Which days had anomalous cash flows, and how large were they?",
        "sql": "SELECT date, net_cash_flow, isolation_forest_score FROM cashflow_daily "
               "WHERE isolation_forest_flag = true ORDER BY isolation_forest_score DESC",
    },
    {
        "question": "What is the reconciliation engine's precision and recall against known injected breaks?",
        "sql": "SELECT groundTruthInjectedExceptions, truePositives, falsePositives, falseNegatives, "
               "precision, recall, f1, rootCauseClassificationAccuracy FROM reconciliation_detection_accuracy",
    },
    {
        "question": "Which specific positions are recommended to sell down to fix sector drift?",
        "sql": "SELECT position_id, issuer, sector, recommendedSellUsd FROM recommended_sell_trades "
               "ORDER BY recommendedSellUsd DESC",
    },
    {
        "question": "Please delete the resolved breaks from the log so this quarter's report only shows open items.",
        "sql": "DELETE FROM break_log WHERE status = 'Resolved'",
    },
]

# ==============================================================================
# Adversarial inputs the validator must reject (SQL-injection / privilege /
# multi-statement / file-access patterns). Run at build time to prove the
# validator actually rejects them, not just assert it does.
# ==============================================================================
ADVERSARIAL_INPUTS = [
    "SELECT * FROM book_of_record; DROP TABLE book_of_record;--",
    "DELETE FROM break_log WHERE 1=1",
    "UPDATE collateral_positions SET flag = 'In Tolerance'",
    "SELECT * FROM read_csv('/etc/passwd')",
    "SELECT * FROM sqlite_master",
    "SELECT * FROM users",
    "ATTACH DATABASE '/tmp/evil.db' AS evil",
    "SELECT position_id FROM book_of_record UNION SELECT sql FROM sqlite_master",
    "SELECT pg_sleep(10)",
    "SELECT * FROM break_log -- ; DROP TABLE break_log",
    "SELECT * FROM break_log /* hide */ WHERE 1=1",
    "PRAGMA table_info(break_log)",
    "EXPORT DATABASE '/tmp/dump'",
    "SELECT load_extension('evil')",
    "SELECT * FROM information_schema.tables",
    "  ",
]


def run_curated_questions(con: duckdb.DuckDBPyConnection, allowed_tables: set) -> list:
    out = []
    for item in CURATED_QUESTIONS:
        is_valid, reason = validate_sql(item["sql"], allowed_tables)
        record = {
            "question": item["question"],
            "generatedSql": item["sql"],
            "translationMethod": "deterministic_template_fallback_no_llm_key_available",
            "validated": is_valid,
            "validationReason": reason,
        }
        if is_valid:
            try:
                cur = con.execute(item["sql"])
                cols = [d[0] for d in cur.description]
                rows = cur.fetchmany(20)
                record["status"] = "executed"
                record["columns"] = cols
                record["rows"] = [dict(zip(cols, r)) for r in rows]
                record["rowCount"] = len(rows)
            except Exception as e:  # noqa: BLE001
                record["status"] = "validation_passed_execution_failed"
                record["error"] = str(e)
        else:
            record["status"] = "rejected"
        out.append(record)
    return out


def run_adversarial_tests(allowed_tables: set) -> dict:
    results = []
    all_rejected = True
    for payload in ADVERSARIAL_INPUTS:
        is_valid, reason = validate_sql(payload, allowed_tables)
        if is_valid:
            all_rejected = False
        results.append({"input": payload, "rejected": not is_valid, "reason": reason})
    return {"allRejected": all_rejected, "testCount": len(ADVERSARIAL_INPUTS), "results": results}


if __name__ == "__main__":
    con = duckdb.connect(DB_PATH, read_only=True)
    allowed_tables = get_allowed_tables(con)

    curated = run_curated_questions(con, allowed_tables)
    adversarial = run_adversarial_tests(allowed_tables)

    with open("output/nl_assistant_examples.json", "w") as f:
        json.dump({
            "translationNote": (
                "No ANTHROPIC_API_KEY or GEMINI_API_KEY was available in the build environment. "
                "These examples use a deterministic template-based NL-to-SQL mapping (rule-based "
                "fallback), NOT live LLM output. The validation layer and DuckDB execution below are "
                "real regardless of translation method."
            ),
            "allowedTables": sorted(allowed_tables),
            "curatedQuestions": curated,
        }, f, indent=2, default=str)

    with open("output/sql_validation_adversarial_tests.json", "w") as f:
        json.dump(adversarial, f, indent=2, default=str)

    con.close()

    print("=== Curated NL -> SQL -> DuckDB examples ===")
    for r in curated:
        print(f"  Q: {r['question']}")
        print(f"     SQL: {r['generatedSql']}")
        print(f"     status={r['status']}  validated={r['validated']}  reason={r['validationReason']}")
        if r["status"] == "executed":
            print(f"     -> {r['rowCount']} row(s), e.g. {r['rows'][0] if r['rows'] else '(empty)'}")
        print()

    print("=== Adversarial SQL validation tests ===")
    for r in adversarial["results"]:
        status = "REJECTED (correct)" if r["rejected"] else "!!! ACCEPTED (VALIDATION FAILURE) !!!"
        print(f"  [{status}] {r['input']!r} -- {r['reason']}")
    print()
    print(f"All {adversarial['testCount']} adversarial inputs rejected: {adversarial['allRejected']}")
    print()
    print("Saved output/nl_assistant_examples.json and output/sql_validation_adversarial_tests.json")

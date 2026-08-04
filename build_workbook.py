"""Builds the investment operations Excel workbook: KPI Summary, Reconciliation
Exceptions, Exceptions by Root Cause, Open Break Aging, Income Receivable
Aging, Collateral Tracker, and Sector Breakdown tabs. Same conventions as
supply-chain-ariba-analytics/build_workbook.py (gold/dark header styling,
native openpyxl charts, conditional-formatting color scales)."""
import json

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, PieChart, Reference
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

with open("output/analysis_results.json") as f:
    r = json.load(f)

GOLD = "B8952E"
DARK = "111111"
HEADER_FILL = PatternFill("solid", fgColor=GOLD)
HEADER_FONT = Font(bold=True, color="FFFFFF")
TITLE_FONT = Font(bold=True, size=14, color=DARK)


def style_header_row(ws, row, n_cols):
    for j in range(1, n_cols + 1):
        c = ws.cell(row=row, column=j)
        c.font = HEADER_FONT
        c.fill = HEADER_FILL


def write_df(ws, df, start_row):
    for j, col in enumerate(df.columns, start=1):
        ws.cell(row=start_row, column=j, value=col)
    style_header_row(ws, start_row, len(df.columns))
    for i, row in enumerate(df.itertuples(index=False), start=start_row + 1):
        for j, val in enumerate(row, start=1):
            ws.cell(row=i, column=j, value=val)
    for j, col in enumerate(df.columns, start=1):
        ws.column_dimensions[get_column_letter(j)].width = max(14, len(str(col)) + 4)
    return start_row + len(df) + 1


wb = Workbook()

# ---- Tab 1: KPI Summary ------------------------------------------------------
ws1 = wb.active
ws1.title = "KPI Summary"
ws1["A1"] = "Custodian Reconciliation & Portfolio Operations Analytics — KPI Summary"
ws1["A1"].font = TITLE_FONT
k = r["kpis"]
v = r["validation"]
rows = [
    ("As-of Date", k["asOfDate"]),
    ("Total Positions (Book ∪ Custodian)", f"{k['totalPositions']:,}"),
    ("Clean Positions", f"{k['cleanPositions']:,}"),
    ("Exception Positions", f"{k['exceptionPositions']:,}"),
    ("Exception Rate", f"{k['exceptionRatePct']:.2f}%"),
    ("Total Portfolio Market Value", f"${k['totalPortfolioMarketValue']:,.0f}"),
    ("Open Breaks (as of month-end)", f"{k['totalOpenBreaks']:,}"),
    ("Total Breaks Identified This Period", f"{k['totalBreaksThisPeriod']:,}"),
    ("Resolved Breaks This Period", f"{k['resolvedBreaksThisPeriod']:,}"),
    ("Open Break $ Value", f"${k['openBreakDollarValue']:,.0f}"),
    ("Open Break Value % of Portfolio", f"{k['openBreakValuePctOfPortfolio']:.3f}%"),
    ("Avg Days to Resolve", f"{k['avgDaysToResolve']:.1f}"),
    ("Max Days to Resolve", f"{k['maxDaysToResolve']}"),
    ("", ""),
    ("Income Receivable — Total Coupon Events", f"{k['income_totalCouponEventsInPeriod']:,}"),
    ("Income Receivable — Total Booked", f"${k['income_totalIncomeBookedInPeriod']:,.0f}"),
    ("Income Receivable — Outstanding Count", f"{k['income_outstandingCount']:,}"),
    ("Income Receivable — Outstanding $", f"${k['income_outstandingAmount']:,.0f}"),
    ("Income Receivable — Oldest Outstanding (Days)", f"{k['income_oldestOutstandingDays']}"),
    ("", ""),
    ("Collateral — Positions Tracked", f"{k['collateral_totalPositions']:,}"),
    ("Collateral — Required", f"${k['collateral_totalRequired']:,.0f}"),
    ("Collateral — Posted", f"${k['collateral_totalPosted']:,.0f}"),
    ("Collateral — Net Surplus/(Deficit)", f"${k['collateral_netSurplusDeficit']:,.0f}"),
    ("Collateral — Under-Collateralized Positions", f"{k['collateral_underCollateralizedCount']}"),
    ("Collateral — Over-Collateralized Positions", f"{k['collateral_overCollateralizedCount']}"),
    ("", ""),
    ("Validation: Merge-Detected vs. Break-Log Open Exceptions", f"{v['mergeDetectedExceptions']} vs. {v['breakLogOpenExceptions']} ({v['mismatches']} mismatches)"),
]
for i, (label, val) in enumerate(rows, start=3):
    ws1.cell(row=i, column=1, value=label)
    ws1.cell(row=i, column=2, value=val)
ws1.column_dimensions["A"].width = 46
ws1.column_dimensions["B"].width = 26

# ---- Tab 2: Reconciliation Exceptions ----------------------------------------
ws2 = wb.create_sheet("Reconciliation Exceptions")
ws2["A1"] = "Open Reconciliation Exceptions — Book of Record vs. Custodian Statement"
ws2["A1"].font = TITLE_FONT
exc_df = pd.DataFrame(r["exceptionDetail"])
exc_df = exc_df.rename(columns={
    "position_id": "Position", "cusip": "CUSIP", "issuer": "Issuer", "sector": "Sector",
    "exception_type": "Exception Type", "book_price": "Book Price", "custodian_price": "Custodian Price",
    "price_break_bps": "Price Break (bps)", "book_quantity": "Book Qty", "custodian_quantity": "Custodian Qty",
    "quantity_break": "Qty Break", "book_accrued_interest": "Book Accrued", "custodian_accrued_interest": "Custodian Accrued",
    "accrued_break_usd": "Accrued Break ($)", "break_dollar_value": "Break $ Value",
    "days_outstanding": "Days Outstanding", "aging_bucket": "Aging Bucket",
})
end_row2 = write_df(ws2, exc_df, 3)
dollar_col = exc_df.columns.get_loc("Break $ Value") + 1
dollar_letter = get_column_letter(dollar_col)
ws2.conditional_formatting.add(
    f"{dollar_letter}4:{dollar_letter}{end_row2 - 1}",
    ColorScaleRule(start_type="min", start_color="63BE7B", end_type="max", end_color="F8696B"),
)

# ---- Tab 3: Exceptions by Root Cause -------------------------------------------
ws3 = wb.create_sheet("Exceptions by Root Cause")
ws3["A1"] = "Exceptions by Root Cause (This Period — Open + Resolved)"
ws3["A1"].font = TITLE_FONT
rc_df = pd.DataFrame(r["exceptionsByRootCause"]).rename(columns={
    "breakType": "Break Type", "totalEvents": "Total Events", "totalDollarValue": "Total $ Value",
    "openCount": "Open", "resolvedCount": "Resolved", "avgDaysOpen": "Avg Days Open",
})
end_row3 = write_df(ws3, rc_df, 3)

pie = PieChart()
pie.title = "Break $ Value by Root Cause"
data = Reference(ws3, min_col=3, min_row=3, max_row=2 + len(rc_df))
cats = Reference(ws3, min_col=1, min_row=4, max_row=3 + len(rc_df))
pie.add_data(data, titles_from_data=True)
pie.set_categories(cats)
pie.width, pie.height = 16, 10
ws3.add_chart(pie, f"A{end_row3 + 2}")

# ---- Tab 4: Open Break Aging ---------------------------------------------------
ws4 = wb.create_sheet("Open Break Aging")
ws4["A1"] = "Open Reconciliation Breaks — Aging by Days Outstanding"
ws4["A1"].font = TITLE_FONT
aging_df = pd.DataFrame(r["openBreakAging"]).rename(columns={
    "bucket": "Aging Bucket", "count": "# Open Breaks", "dollarValue": "$ Value",
})
end_row4 = write_df(ws4, aging_df, 3)

chart4 = BarChart()
chart4.title = "Open Break $ Value by Age Bucket"
data = Reference(ws4, min_col=3, min_row=3, max_row=2 + len(aging_df))
cats = Reference(ws4, min_col=1, min_row=4, max_row=3 + len(aging_df))
chart4.add_data(data, titles_from_data=True)
chart4.set_categories(cats)
chart4.width, chart4.height = 18, 9
ws4.add_chart(chart4, "F3")

# ---- Tab 5: Income Receivable Aging --------------------------------------------
ws5 = wb.create_sheet("Income Receivable Aging")
ws5["A1"] = "Income Receivable Aging — Coupon Income Booked vs. Cash Received"
ws5["A1"].font = TITLE_FONT
inc_df = pd.DataFrame(r["incomeReceivableAging"]).rename(columns={
    "bucket": "Aging Bucket", "count": "# Outstanding Events", "amount": "$ Outstanding",
})
end_row5 = write_df(ws5, inc_df, 3)

chart5 = BarChart()
chart5.title = "Outstanding Income Receivable by Age Bucket"
data = Reference(ws5, min_col=3, min_row=3, max_row=2 + len(inc_df))
cats = Reference(ws5, min_col=1, min_row=4, max_row=3 + len(inc_df))
chart5.add_data(data, titles_from_data=True)
chart5.set_categories(cats)
chart5.width, chart5.height = 18, 9
ws5.add_chart(chart5, "F3")

ws5.cell(row=end_row5 + 1, column=1, value="Outstanding Income Receivable Detail").font = Font(bold=True, size=12)
detail_df = pd.DataFrame(r["outstandingIncomeDetail"]).rename(columns={
    "event_id": "Event ID", "position_id": "Position", "issuer": "Issuer", "sector": "Sector",
    "expected_date": "Expected Date", "income_amount_booked": "Income Booked",
    "days_late_or_outstanding": "Days Outstanding", "aging_bucket": "Aging Bucket",
})
write_df(ws5, detail_df, end_row5 + 3)

# ---- Tab 6: Collateral Tracker --------------------------------------------------
ws6 = wb.create_sheet("Collateral Tracker")
ws6["A1"] = "Collateral Tracker — Repo & Derivative Margin Positions"
ws6["A1"].font = TITLE_FONT
col_df = pd.DataFrame(r["collateralDetail"]).rename(columns={
    "collateral_id": "ID", "counterparty": "Counterparty", "instrument_type": "Instrument",
    "notional": "Notional", "margin_rate_pct": "Margin Rate %", "required_collateral": "Required",
    "collateral_type": "Collateral Type", "posted_collateral": "Posted",
    "surplus_deficit": "Surplus/(Deficit)", "surplus_deficit_pct": "Surplus/(Deficit) %",
    "flag": "Flag", "valuation_date": "Valuation Date",
})
end_row6 = write_df(ws6, col_df, 3)
flag_col = col_df.columns.get_loc("Surplus/(Deficit) %") + 1
flag_letter = get_column_letter(flag_col)
ws6.conditional_formatting.add(
    f"{flag_letter}4:{flag_letter}{end_row6 - 1}",
    ColorScaleRule(start_type="min", start_color="F8696B", end_type="max", end_color="63BE7B"),
)

ws6.cell(row=end_row6 + 1, column=1, value="Collateral by Counterparty").font = Font(bold=True, size=12)
cp_df = pd.DataFrame(r["collateralByCounterparty"]).rename(columns={
    "counterparty": "Counterparty", "required": "Required", "posted": "Posted", "surplusDeficit": "Surplus/(Deficit)",
})
write_df(ws6, cp_df, end_row6 + 3)

# ---- Tab 7: Sector Breakdown -----------------------------------------------------
ws7 = wb.create_sheet("Sector Breakdown")
ws7["A1"] = "Portfolio & Exception Breakdown by Sector"
ws7["A1"].font = TITLE_FONT
sec_df = pd.DataFrame(r["sectorBreakdown"]).rename(columns={
    "sector": "Sector", "positions": "Positions", "exceptions": "Exceptions",
    "marketValue": "Market Value", "exceptionRatePct": "Exception Rate %",
})
end_row7 = write_df(ws7, sec_df, 3)

chart7 = BarChart()
chart7.title = "Market Value by Sector"
data = Reference(ws7, min_col=4, min_row=3, max_row=2 + len(sec_df))
cats = Reference(ws7, min_col=1, min_row=4, max_row=3 + len(sec_df))
chart7.add_data(data, titles_from_data=True)
chart7.set_categories(cats)
chart7.width, chart7.height = 18, 9
ws7.add_chart(chart7, "G3")

wb.save("output/Custodian_Reconciliation_Workbook.xlsx")
print("Saved output/Custodian_Reconciliation_Workbook.xlsx")

"""
Adds the account dimension this project didn't have: the base reconciliation
engine tracks one consolidated fixed-income book, but a real custodian
relationship almost always services several separately-administered accounts
(funds/mandates) under one master relationship. This module assigns every
position to one of 5 institutional accounts so NAV impact can be broken down
per-account, without touching any existing generated number.

Assignment is deterministic (position_id numeric suffix mod 5), not another
random draw layered on top of generate_data.py's rng -- reruns always produce
the same mapping, and it does not depend on / interfere with that script's
random state. Positions are additionally weighted so account composition
still looks like a real institutional lineup (e.g. the Treasury Liquidity
account skews toward Treasuries/Agencies rather than being an even random mix)
by using a secondary deterministic rule (sector-based nudge) on top of the
base round-robin.
"""
import pandas as pd

ACCOUNTS = [
    ("ACCT-01", "Core Fixed Income Fund"),
    ("ACCT-02", "Short Duration Income Fund"),
    ("ACCT-03", "Corporate Credit Opportunities Fund"),
    ("ACCT-04", "Public Employees Pension Trust"),
    ("ACCT-05", "Insurance General Account"),
]
N_ACCOUNTS = len(ACCOUNTS)

# Sector affinity nudges: each sector's positions are biased toward the
# account(s) that would realistically hold them (a pension trust and an
# insurance general account carry more IG/munis; a short-duration income fund
# avoids long high-yield paper; a credit-opportunities fund is the natural
# home for high yield), while every account still holds a diversified mix.
SECTOR_PRIMARY_ACCOUNT_IDX = {
    "US Treasury": 1,      # Short Duration Income Fund
    "Agency": 0,           # Core Fixed Income Fund
    "Corporate IG": 3,     # Public Employees Pension Trust
    "Corporate HY": 2,     # Corporate Credit Opportunities Fund
    "Municipal": 4,        # Insurance General Account
}


def position_number(position_id: str) -> int:
    return int(position_id.split("-")[1])


def assign_account(position_id: str, sector: str) -> int:
    n = position_number(position_id)
    # Every 3rd position in a sector goes to that sector's primary account
    # (concentration), the rest round-robin across all 5 accounts for
    # diversification -- deterministic, reproducible, no rng.
    if n % 3 == 0:
        return SECTOR_PRIMARY_ACCOUNT_IDX.get(sector, n % N_ACCOUNTS)
    return n % N_ACCOUNTS


def build_account_mapping() -> pd.DataFrame:
    book = pd.read_csv("data/book_of_record.csv")
    custodian = pd.read_csv("data/custodian_statement.csv")
    # Union of position_id x sector across book and custodian (covers the 2
    # "Extra at Custodian" positions that never appear in the book).
    ids = pd.concat([
        book[["position_id", "sector"]],
        custodian[["position_id", "sector"]],
    ]).drop_duplicates(subset="position_id").sort_values("position_id").reset_index(drop=True)

    rows = []
    for _, r in ids.iterrows():
        idx = assign_account(r["position_id"], r["sector"])
        acct_id, acct_name = ACCOUNTS[idx]
        rows.append({"position_id": r["position_id"], "sector": r["sector"],
                      "account_id": acct_id, "account_name": acct_name})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    mapping = build_account_mapping()
    mapping.to_csv("data/account_mapping.csv", index=False)
    print(f"Assigned {len(mapping)} positions across {N_ACCOUNTS} accounts")
    print(mapping.groupby(["account_id", "account_name"]).size().rename("positions"))
    print("Saved data/account_mapping.csv")

"""
Bond pricing primitives, vendored/extended from the sibling `fixed-income-analytics`
project (`bond_analytics.py`) so this project's bond universe is priced with the same
engine and the same real, live-pulled US Treasury par yield curve
(`data/yield_curve_history.csv`, copied unchanged from that project) rather than
reinvented from scratch. Only the pieces needed here (present-value pricing and
curve interpolation) are carried over; duration/convexity and YTM solving live in
the original project.
"""
import numpy as np
import pandas as pd

FACE = 100.0


def price_bond(coupon_rate: float, years: float, ytm: float, freq: int = 2) -> float:
    """Prices a bond given its annual coupon rate, years to maturity, yield to
    maturity (annualized), and coupon frequency per year. Identical engine to
    fixed-income-analytics/bond_analytics.py."""
    n_periods = round(years * freq)
    if n_periods <= 0:
        return FACE
    c = coupon_rate / freq * FACE
    y = ytm / freq
    t = np.arange(1, n_periods + 1)
    discount = (1 + y) ** t
    pv_coupons = np.sum(c / discount)
    pv_face = FACE / (1 + y) ** n_periods
    return pv_coupons + pv_face


def load_curve(path: str = "data/yield_curve_history.csv") -> pd.DataFrame:
    curve_df = pd.read_csv(path)
    current_snapshot = [s for s in curve_df["snapshot"].unique() if s.startswith("Current")][0]
    return curve_df[curve_df["snapshot"] == current_snapshot]


def make_curve_yield_fn(current_curve: pd.DataFrame):
    """Returns a function that linearly interpolates the real current par yield
    curve at any maturity in years — same convention as bond_analytics.py."""
    xs = current_curve["maturity_years"].values
    ys = current_curve["yield_pct"].values / 100

    def curve_yield(maturity_years: float) -> float:
        return float(np.interp(maturity_years, xs, ys))

    return curve_yield

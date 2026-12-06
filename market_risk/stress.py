"""Instantaneous stress scenarios; the bond is repriced with duration AND convexity."""
import pandas as pd

EQUITY_USD, FX_USD = 5_000_000, 3_000_000
DV01, BOND_PRICE, CONVEXITY = 4_500, 10_000_000, 25.0

SCENARIOS = {                                             # (equity return, yield change bp, EURUSD return)
    "Rates +200bp":                                 (0.00, 200, 0.00),
    "Equity -20%":                                  (-0.20, 0, 0.00),
    "EUR -10% vs USD":                              (0.00, 0, -0.10),
    "Inflation shock (eq -15%, +150bp, EUR -5%)":   (-0.15, 150, -0.05),
    "Flight to quality (eq -25%, -100bp, EUR -8%)": (-0.25, -100, -0.08),
}


def bond_pnl(dy_bp: float) -> float:
    """Price change ~ -DV01 x dy(bp) + 0.5 x convexity x price x dy^2."""
    dy = dy_bp / 10_000
    return -DV01 * dy_bp + 0.5 * CONVEXITY * BOND_PRICE * dy ** 2


def run(scenarios: dict = SCENARIOS, var_reference: float | None = None) -> pd.DataFrame:
    rows = []
    for name, (eq, dy, fx) in scenarios.items():
        e, r, f = EQUITY_USD * eq, bond_pnl(dy), FX_USD * fx
        row = {"scenario": name, "equity_pnl": e, "rates_pnl": r, "fx_pnl": f, "total_pnl": e + r + f,
               "rates_pnl_linear_only": -DV01 * dy, "convexity_effect": r + DV01 * dy}
        if var_reference:
            row["multiple_of_var"] = round(-(e + r + f) / var_reference, 1)
        rows.append(row)
    return pd.DataFrame(rows).round(2)

"""Market risk analytics: VaR, Expected Shortfall, backtesting and stress testing."""

__version__ = "2.0.0"

# Portfolio sensitivities (USD P&L per unit move of each risk factor)
SENSITIVITIES = {
    "equity_ret":   5_000_000,   # long $5m equity index: P&L = 5,000,000 x index return
    "yield_chg_bp": -4_500,      # long $10m 5y bond, DV01 $4,500: P&L = -4,500 x yield change (bp)
    "eurusd_ret":   3_000_000,   # long EUR, $3m equivalent: P&L = 3,000,000 x EURUSD return
}
ASSET_NAMES = {"equity_ret": "Equity", "yield_chg_bp": "Rates", "eurusd_ret": "FX"}

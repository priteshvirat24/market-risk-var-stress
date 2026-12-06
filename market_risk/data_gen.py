"""Synthetic daily risk-factor moves with realistic features.

* correlated factors (equity-yield +0.30, equity-EUR +0.20, yield-EUR -0.10) via Cholesky
* fat tails: Student-t with 4 degrees of freedom, scaled to unit variance
* a 50-day volatile period (volatility x 2.5) to mimic a sell-off
Because the true properties are known, we can check whether each VaR model detects them.
"""
from pathlib import Path

import numpy as np
import pandas as pd

FACTORS = ["equity_ret", "yield_chg_bp", "eurusd_ret"]


def generate(seed: int = 2026, n_days: int = 1000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    vols = np.array([0.011, 6.0, 0.005])            # daily vol: equity 1.1%, yield 6bp, EURUSD 0.5%
    corr = np.array([[1.0, 0.30, 0.20],
                     [0.30, 1.0, -0.10],
                     [0.20, -0.10, 1.0]])
    cov = np.outer(vols, vols) * corr
    chol = np.linalg.cholesky(cov)
    df_t = 4
    z = rng.standard_t(df_t, size=(n_days, 3)) / np.sqrt(df_t / (df_t - 2))
    regime = np.ones(n_days)
    regime[880:930] = 2.5
    moves = (z @ chol.T) * regime[:, None]
    dates = pd.bdate_range(end="2026-11-30", periods=n_days)
    return pd.DataFrame(moves, index=pd.Index(dates.strftime("%Y-%m-%d"), name="date"), columns=FACTORS)


def write(data_dir: Path, seed: int = 2026) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    generate(seed).to_csv(data_dir / "factor_moves.csv", float_format="%.12g")

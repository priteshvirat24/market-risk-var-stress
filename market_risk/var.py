"""Value at Risk and Expected Shortfall. Convention: loss = -P&L (positive = money lost)."""
import numpy as np
import pandas as pd
from scipy import stats


def pnl_series(factors: pd.DataFrame, sens: dict) -> pd.Series:
    """Daily portfolio P&L = factor moves (days x 3) @ sensitivities (3)."""
    s = pd.Series(sens)[factors.columns]
    return (factors * s).sum(axis=1)


def historical(losses: pd.Series, conf: float = 0.99) -> tuple[float, float]:
    """VaR = the conf-quantile of losses; ES = average loss at or beyond VaR."""
    var = float(np.quantile(losses, conf))
    es = float(losses[losses >= var].mean())
    return var, es


def parametric(factors: pd.DataFrame, sens: dict, conf: float = 0.99, include_mean: bool = True) -> dict:
    """Variance-covariance (normal) VaR and ES: sigma_p = sqrt(s' Cov s)."""
    s = pd.Series(sens)[factors.columns].values
    cov = factors.cov().values
    sigma = float(np.sqrt(s @ cov @ s))
    mu_loss = float(-(factors.values @ s).mean()) if include_mean else 0.0
    z = stats.norm.ppf(conf)                                   # 2.3263 at 99%
    return {"sigma": sigma, "mu_loss": mu_loss,
            "var": mu_loss + z * sigma,
            "es": mu_loss + sigma * stats.norm.pdf(z) / (1 - conf)}


def component_var(factors: pd.DataFrame, sens: dict, conf: float = 0.99) -> pd.DataFrame:
    """Euler allocation: each position's contribution; components sum to the (zero-mean) portfolio VaR."""
    s = pd.Series(sens)[factors.columns].values
    cov = factors.cov().values
    sigma = np.sqrt(s @ cov @ s)
    z = stats.norm.ppf(conf)
    component = s * (cov @ s) / sigma * z
    standalone = np.abs(s) * np.sqrt(np.diag(cov)) * z
    out = pd.DataFrame({"standalone_var": standalone, "component_var": component}, index=factors.columns)
    out["pct_of_portfolio"] = out["component_var"] / out["component_var"].sum()
    return out

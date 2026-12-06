"""Out-of-sample VaR backtest with the Kupiec POF test and the Basel traffic light."""
import numpy as np
import pandas as pd
from scipy import stats


def rolling(losses: pd.Series, window: int = 250, conf: float = 0.99) -> pd.DataFrame:
    """For each day t, forecast VaR using ONLY days t-window..t-1, then compare with day t's loss."""
    z = stats.norm.ppf(conf)
    rows = []
    for t in range(window, len(losses)):
        past = losses.iloc[t - window:t]                        # no look-ahead
        rows.append({"date": losses.index[t], "loss": losses.iloc[t],
                     "hist_var": np.quantile(past, conf),
                     "para_var": past.mean() + z * past.std(ddof=1)})
    bt = pd.DataFrame(rows).set_index("date")
    bt["hist_exception"] = (bt["loss"] > bt["hist_var"]).astype(int)
    bt["para_exception"] = (bt["loss"] > bt["para_var"]).astype(int)
    return bt


def kupiec_pof(exceptions: int, n: int, p: float = 0.01) -> tuple[float, float]:
    """Likelihood-ratio test of the exception rate; LR ~ chi-squared(1), 5% critical value 3.84."""
    x = exceptions
    if x == 0:
        lr = -2 * n * np.log(1 - p)
    elif x == n:
        lr = -2 * n * np.log(p)
    else:
        phat = x / n
        lr = -2 * ((n - x) * np.log(1 - p) + x * np.log(p) - (n - x) * np.log(1 - phat) - x * np.log(phat))
    return float(lr), float(1 - stats.chi2.cdf(lr, df=1))


def traffic_light(exceptions_250: int) -> str:
    """Basel zones for 250 observations at 99%: green 0-4, yellow 5-9, red 10+."""
    return "GREEN" if exceptions_250 <= 4 else ("YELLOW" if exceptions_250 <= 9 else "RED")


def summary(bt: pd.DataFrame, conf: float = 0.99) -> pd.DataFrame:
    last250 = bt.iloc[-250:]
    rows = []
    for m, name in [("hist", "Historical"), ("para", "Parametric")]:
        x, n = int(bt[f"{m}_exception"].sum()), len(bt)
        lr, pval = kupiec_pof(x, n, 1 - conf)
        x250 = int(last250[f"{m}_exception"].sum())
        rows.append({"method": name, "observations": n, "expected_exceptions": round(n * (1 - conf), 1),
                     "actual_exceptions": x, "kupiec_LR": round(lr, 2), "p_value": round(pval, 3),
                     "result_5pct": "Reject" if pval < 0.05 else "Accept",
                     "last250_exceptions": x250, "basel_zone": traffic_light(x250)})
    return pd.DataFrame(rows)

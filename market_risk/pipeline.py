"""Market data -> P&L -> VaR/ES -> drivers -> backtest -> stress -> charts and commentary."""
from pathlib import Path

import numpy as np
import pandas as pd

from . import ASSET_NAMES, SENSITIVITIES, backtest, charts, stress, var

CONF, WINDOW, BT_WINDOW = 0.99, 500, 250


def run(data_dir: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    factors = pd.read_csv(data_dir / "factor_moves.csv", index_col="date")
    if factors.isna().any().any():
        raise ValueError("Market data contains missing values; fix the feed before computing risk")

    pnl = var.pnl_series(factors, SENSITIVITIES)
    loss = -pnl
    recent, recent_f = loss.iloc[-WINDOW:], factors.iloc[-WINDOW:]

    h_var, h_es = var.historical(recent, CONF)
    para = var.parametric(recent_f, SENSITIVITIES, CONF)
    cv = var.component_var(recent_f, SENSITIVITIES, CONF).rename(index=ASSET_NAMES)
    bt = backtest.rolling(loss, BT_WINDOW, CONF)
    bt_sum = backtest.summary(bt, CONF)
    st = stress.run(var_reference=h_var)

    metrics = pd.DataFrame({
        "metric": ["Historical VaR 99% 1d", "Historical ES 99% 1d", "Parametric VaR 99% 1d",
                   "Parametric ES 99% 1d", "Historical VaR 99% 10d (sqrt-time)", "Portfolio daily sigma"],
        "usd": [h_var, h_es, para["var"], para["es"], h_var * np.sqrt(10), para["sigma"]]}).round(0)

    pd.DataFrame({"pnl": pnl, "loss": loss}).to_csv(out_dir / "pnl_series.csv")
    metrics.to_csv(out_dir / "risk_metrics.csv", index=False)
    cv.round({"standalone_var": 0, "component_var": 0, "pct_of_portfolio": 3}).to_csv(out_dir / "component_var.csv")
    bt.to_csv(out_dir / "backtest.csv")
    bt_sum.to_csv(out_dir / "backtest_summary.csv", index=False)
    st.to_csv(out_dir / "stress_results.csv", index=False)

    charts.pnl_histogram(recent, h_var, h_es, out_dir / "pnl_histogram.png")
    charts.backtest(bt, out_dir / "backtest.png")
    charts.stress(st, out_dir / "stress.png")
    charts.components(cv, out_dir / "component_var.png")

    worst = st.loc[st["total_pnl"].idxmin()]
    hb, pb = bt_sum.iloc[0], bt_sum.iloc[1]
    top = cv["component_var"].idxmax()
    note = f"""# Market Risk Summary - {factors.index[-1]}

**VaR (1-day, 99%):** historical USD {h_var:,.0f}; parametric USD {para['var']:,.0f}.
**Expected Shortfall:** historical USD {h_es:,.0f} ({h_es / h_var - 1:.0%} above VaR, a heavy tail).

**Drivers:** {top} contributes {cv.loc[top, 'pct_of_portfolio']:.0%} of VaR. Diversification benefit
{1 - cv['component_var'].sum() / cv['standalone_var'].sum():.0%} (stand-alone sum USD {cv['standalone_var'].sum():,.0f}
vs portfolio USD {cv['component_var'].sum():,.0f}).

**Backtest ({hb['observations']} days, {hb['expected_exceptions']} exceptions expected):** historical
{hb['actual_exceptions']} (Kupiec p = {hb['p_value']}, {hb['result_5pct']}); parametric {pb['actual_exceptions']}
(p = {pb['p_value']}, {pb['result_5pct']}). Last 250 days: {hb['last250_exceptions']} / {pb['last250_exceptions']}
exceptions, Basel {hb['basel_zone']} / {pb['basel_zone']} zone. The normal model understates fat-tailed losses, so
historical VaR is the primary measure.

**Stress:** worst scenario is "{worst['scenario']}" at USD {worst['total_pnl']:,.0f}, about {worst['multiple_of_var']}x VaR.
"""
    (out_dir / "risk_commentary.md").write_text(note)
    return {"hist_var": h_var, "hist_es": h_es, "para_var": para["var"], "para_es": para["es"],
            "sigma": para["sigma"], "backtest": bt_sum, "stress": st, "components": cv}

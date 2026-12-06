import numpy as np
import pandas as pd
import pytest

from market_risk import SENSITIVITIES, backtest, data_gen, pipeline, stress, var


def test_daily_pnl_by_hand():
    """equity -2%, yield +10bp, EUR -1% -> -100,000 - 45,000 - 30,000 = -175,000."""
    f = pd.DataFrame({"equity_ret": [-0.02], "yield_chg_bp": [10.0], "eurusd_ret": [-0.01]})
    assert var.pnl_series(f, SENSITIVITIES).iloc[0] == pytest.approx(-175_000)


def test_historical_var_and_es_on_known_data():
    losses = pd.Series(np.arange(1, 101, dtype=float))        # 1..100
    v, es = var.historical(losses, 0.99)
    assert v == pytest.approx(99.01)                           # linear-interpolated 99th percentile
    assert es == pytest.approx(100.0)                          # only the 100 loss is beyond VaR


def test_normal_var_textbook_value():
    """Zero mean, sigma 10,000 -> 99% VaR = 2.3263 x 10,000 and ES = 2.665 x 10,000."""
    rng = np.random.default_rng(0)
    f = pd.DataFrame({"x": rng.standard_normal(200_000)})
    f["x"] = (f["x"] - f["x"].mean()) / f["x"].std()
    r = var.parametric(f, {"x": 10_000}, include_mean=False)
    assert r["var"] == pytest.approx(23_263, rel=1e-3)
    assert r["es"] == pytest.approx(26_652, rel=1e-3)


def test_component_var_sums_to_portfolio_var():
    f = data_gen.generate().iloc[-500:]
    cv = var.component_var(f, SENSITIVITIES)
    zero_mean = var.parametric(f, SENSITIVITIES, include_mean=False)["var"]
    assert cv["component_var"].sum() == pytest.approx(zero_mean)
    assert cv["standalone_var"].sum() > zero_mean              # diversification


def test_kupiec_and_traffic_light():
    lr, p = backtest.kupiec_pof(5, 500)                        # exactly the expected rate
    assert lr == pytest.approx(0.0, abs=1e-9) and p == pytest.approx(1.0)
    assert backtest.kupiec_pof(16, 750)[1] < 0.05
    assert [backtest.traffic_light(x) for x in (4, 5, 9, 10)] == ["GREEN", "YELLOW", "YELLOW", "RED"]


def test_backtest_has_no_look_ahead():
    loss = pd.Series([0.0] * 250 + [1e9])                      # a huge loss on the test day itself
    bt = backtest.rolling(loss, window=250)
    assert bt["hist_var"].iloc[0] == 0.0 and bt["hist_exception"].iloc[0] == 1


def test_convexity_reduces_loss_for_large_rate_rise():
    assert stress.bond_pnl(200) == pytest.approx(-850_000)    # -900,000 linear + 50,000 convexity
    assert stress.bond_pnl(-100) == pytest.approx(462_500)


def test_end_to_end_results(tmp_path):
    data_gen.write(tmp_path)
    r = pipeline.run(tmp_path, tmp_path / "out")
    assert round(r["hist_var"]) == 170_768 and round(r["para_var"]) == 144_873
    assert round(r["hist_es"]) == 228_142
    bt = r["backtest"].set_index("method")
    assert bt.loc["Historical", "actual_exceptions"] == 13 and bt.loc["Parametric", "actual_exceptions"] == 16
    assert bt.loc["Parametric", "result_5pct"] == "Reject"
    assert r["stress"]["total_pnl"].min() == pytest.approx(-1_546_875)

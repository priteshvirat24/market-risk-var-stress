"""python -m market_risk [--regenerate]"""
import argparse
from pathlib import Path

from . import data_gen, pipeline

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser(description="VaR, Expected Shortfall, backtesting and stress testing")
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--out", type=Path, default=ROOT / "outputs")
    p.add_argument("--regenerate", action="store_true", help="rebuild the synthetic market data")
    a = p.parse_args()
    if a.regenerate or not (a.data / "factor_moves.csv").exists():
        data_gen.write(a.data)
    r = pipeline.run(a.data, a.out)
    print(f"Historical VaR 99% 1d USD {r['hist_var']:,.0f} | ES USD {r['hist_es']:,.0f}")
    print(f"Parametric VaR 99% 1d USD {r['para_var']:,.0f} | ES USD {r['para_es']:,.0f}")
    print(r["backtest"][["method", "actual_exceptions", "expected_exceptions", "p_value", "basel_zone"]].to_string(index=False))
    print(f"Outputs in {a.out}")


if __name__ == "__main__":
    main()

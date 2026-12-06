"""Charts for risk stakeholders."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def pnl_histogram(losses: pd.Series, var: float, es: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.hist(-losses, bins=60, color="#7a9cc6", edgecolor="white")
    ax.axvline(-var, color="#c0392b", lw=2, label=f"Historical VaR 99% = -USD {var:,.0f}")
    ax.axvline(-es, color="#7b241c", lw=2, ls="--", label=f"Historical ES 99% = -USD {es:,.0f}")
    ax.set_title("Daily portfolio P&L, last 500 days (left tail = losses)")
    ax.set_xlabel("P&L (USD)"); ax.set_ylabel("Number of days"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def backtest(bt: pd.DataFrame, path: Path) -> None:
    idx = pd.to_datetime(bt.index)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(idx, bt["loss"], color="#9aa7b4", lw=0.8, label="Actual daily loss")
    ax.plot(idx, bt["hist_var"], color="#c0392b", lw=1.6, label="Historical VaR 99% (prior 250d)")
    ax.plot(idx, bt["para_var"], color="#1f6f8b", lw=1.2, ls="--", label="Parametric VaR 99%")
    exc = bt["hist_exception"] == 1
    ax.scatter(idx[exc], bt.loc[exc, "loss"], color="#c0392b", zorder=3, s=22, label="Exception (loss > VaR)")
    ax.set_title("Backtest: did actual losses exceed the VaR forecast?")
    ax.set_ylabel("USD"); ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def stress(st: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    labels = [s.split(" (")[0] for s in st["scenario"]]
    colours = ["#c0392b" if v < 0 else "#2e8b57" for v in st["total_pnl"]]
    ax.barh(labels, st["total_pnl"], color=colours)
    for i, v in enumerate(st["total_pnl"]):
        ax.text(v, i, f" USD {v:,.0f} ", va="center", ha="right" if v < 0 else "left", fontsize=9)
    ax.axvline(0, color="black", lw=0.8); ax.invert_yaxis()
    ax.set_title("Stress test: portfolio P&L under each scenario"); ax.set_xlabel("USD")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def components(cv: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.2))
    x = np.arange(len(cv))
    ax.bar(x - 0.2, cv["standalone_var"], 0.4, label="Stand-alone VaR", color="#b8c7d9")
    ax.bar(x + 0.2, cv["component_var"], 0.4, label="Component VaR (sums to total)", color="#1f6f8b")
    ax.set_xticks(x, cv.index); ax.set_ylabel("USD"); ax.legend(frameon=False)
    ax.set_title(f"Diversification: stand-alone sum USD {cv['standalone_var'].sum():,.0f} "
                 f"vs portfolio USD {cv['component_var'].sum():,.0f}")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)

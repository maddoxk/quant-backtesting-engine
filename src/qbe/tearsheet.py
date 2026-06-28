"""Tearsheet plotting: equity curve, rolling Sharpe, drawdown, monthly heatmap."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import metrics as M

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
})


def plot_equity_curve(results, path, benchmark=None, log=True):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for res in results:
        ax.plot(res.equity.index, res.equity.values, label=res.name, lw=1.4)
    if benchmark is not None:
        ax.plot(benchmark.index, benchmark.values, label="Buy & Hold SPY",
                lw=1.2, ls="--", color="0.4")
    if log:
        ax.set_yscale("log")
    ax.set_title("Equity Curve (growth of $1, net of costs)")
    ax.set_ylabel("Portfolio value ($)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_rolling_sharpe(results, path, window=126):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for res in results:
        rs = M.rolling_sharpe(res.returns, window=window)
        ax.plot(rs.index, rs.values, label=res.name, lw=1.2)
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_title(f"Rolling Sharpe Ratio ({window}-day window, annualized)")
    ax.set_ylabel("Sharpe")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_drawdown(results, path):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for res in results:
        dd = M.drawdown_series(res.returns).astype(float) * 100.0
        ax.plot(dd.index, dd.values, label=res.name, lw=1.0)
        ax.fill_between(dd.index, dd.values, 0.0, alpha=0.12)
    ax.set_title("Drawdown")
    ax.set_ylabel("Drawdown (%)")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_monthly_heatmap(result, path):
    table = M.monthly_return_table(result.returns) * 100.0
    fig, ax = plt.subplots(figsize=(9, max(3, 0.5 * len(table) + 1.5)))
    data = table.values.astype(float)
    vmax = np.nanmax(np.abs(data)) if np.isfinite(data).any() else 1.0
    im = ax.imshow(data, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    ax.set_xticks(range(12)); ax.set_xticklabels(months)
    ax.set_yticks(range(len(table))); ax.set_yticklabels(table.index)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                        color="black")
    ax.set_title(f"Monthly Returns Heatmap (%) - {result.name}")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="% return")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)

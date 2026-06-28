"""Backtest orchestration: strategy -> weights -> portfolio -> metrics."""
from dataclasses import dataclass
import pandas as pd

from .portfolio import simulate_portfolio
from .metrics import tearsheet_metrics, equity_curve


@dataclass
class BacktestResult:
    name: str
    returns: pd.Series
    gross_returns: pd.Series
    weights: pd.DataFrame
    turnover: pd.Series
    costs: pd.Series
    equity: pd.Series
    metrics: dict

    def summary(self):
        return pd.Series(self.metrics, name=self.name)


class Backtest:
    """Run a strategy callable that maps a price panel to target weights."""

    def __init__(self, prices, cost_bps=1.0, slippage_bps=1.0, lag=1,
                 risk_free=0.0, periods_per_year=252):
        self.prices = prices.sort_index()
        self.cost_bps = cost_bps
        self.slippage_bps = slippage_bps
        self.lag = lag
        self.risk_free = risk_free
        self.periods_per_year = periods_per_year

    def run(self, strategy, name=None):
        weights = strategy(self.prices)
        if not isinstance(weights, pd.DataFrame):
            raise TypeError("strategy must return a DataFrame of weights")
        sim = simulate_portfolio(
            self.prices, weights,
            cost_bps=self.cost_bps, slippage_bps=self.slippage_bps, lag=self.lag,
        )
        metrics = tearsheet_metrics(
            sim["returns"], risk_free=self.risk_free,
            periods_per_year=self.periods_per_year,
        )
        metrics["Avg Daily Turnover"] = float(sim["turnover"].mean())
        metrics["Total Cost Drag"] = float(sim["costs"].sum())
        return BacktestResult(
            name=name or getattr(strategy, "name", "strategy"),
            returns=sim["returns"],
            gross_returns=sim["gross_returns"],
            weights=sim["weights"],
            turnover=sim["turnover"],
            costs=sim["costs"],
            equity=equity_curve(sim["returns"]),
            metrics=metrics,
        )

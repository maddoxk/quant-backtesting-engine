import numpy as np
import pandas as pd

from qbe import load_universe, Backtest
from strategies import MovingAverageCrossover, CrossSectionalMomentum, MeanReversion

TICKERS = ["SPY", "AAPL", "MSFT", "GOOGL", "AMZN", "JPM", "XOM", "JNJ", "PG", "KO"]


def test_data_loads_offline():
    prices = load_universe(TICKERS)
    assert prices.shape[1] == len(TICKERS)
    assert prices.shape[0] > 2000          # ~11 years of trading days
    assert not prices.isna().any().any()


def test_each_strategy_returns_valid_weights():
    prices = load_universe(TICKERS)
    # Max gross leverage: long-only books cap at 1x, the long/short momentum
    # book at 2x (1x long + 1x short).
    caps = {"MA Crossover": 1.0, "Cross-Sectional Momentum": 2.0,
            "Mean Reversion": 1.0}
    for strat in [MovingAverageCrossover(), CrossSectionalMomentum(), MeanReversion()]:
        w = strat(prices)
        assert isinstance(w, pd.DataFrame)
        assert list(w.columns) == list(prices.columns)
        assert len(w) == len(prices)
        gross = w.abs().sum(axis=1)
        assert gross.max() <= caps[strat.name] + 1e-9


def test_long_only_strategy_has_nonnegative_weights():
    prices = load_universe(TICKERS)
    w = MovingAverageCrossover().__call__(prices)
    assert (w >= -1e-12).all().all()


def test_momentum_is_dollar_neutral_on_rebalance():
    prices = load_universe(TICKERS)
    w = CrossSectionalMomentum(long_short=True)(prices)
    net = w.sum(axis=1)
    active = net[w.abs().sum(axis=1) > 0]
    # Long/short equal-weight legs => net exposure ~0.
    assert active.abs().max() < 1e-9


def test_backtest_runs_and_metrics_finite():
    prices = load_universe(TICKERS)
    bt = Backtest(prices, cost_bps=1.0, slippage_bps=1.0)
    res = bt.run(MovingAverageCrossover(), name="MA")
    assert len(res.returns) == len(prices)
    for key in ["CAGR", "Sharpe", "Sortino", "Max Drawdown", "Annual Volatility"]:
        assert np.isfinite(res.metrics[key])
    # Equity curve reconciles with net returns.
    assert res.equity.iloc[-1] == (1.0 + res.returns).prod()


def test_costs_reduce_strategy_pnl():
    prices = load_universe(TICKERS)
    cheap = Backtest(prices, cost_bps=0, slippage_bps=0).run(MovingAverageCrossover())
    pricey = Backtest(prices, cost_bps=20, slippage_bps=10).run(MovingAverageCrossover())
    assert pricey.returns.sum() < cheap.returns.sum()
